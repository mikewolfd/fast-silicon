"""Bisect MLX 0.32.4 vs 0.32.5 hidden-state drift across layers and sub-ops in fast-qwen3."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


DEFAULT_CASE_INDICES: tuple[int, ...] = (0, 4, 6, 9, 16, 17, 18, 27)


def _default_qwen_model_dir() -> Path:
    revision = "4d4b423e71999777417dd587f429c9ad06e15dc0"
    return (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen3.5-4B-OptiQ-4bit"
        / "snapshots"
        / revision
    )


def _parse_indices(raw: str | None, total: int) -> list[int]:
    if not raw or raw.strip().lower() == "all":
        return list(range(total))
    out: list[int] = []
    for part in raw.split(","):
        idx = int(part.strip())
        if idx < 0 or idx >= total:
            raise ValueError(f"Case index {idx} out of range [0, {total})")
        if idx not in out:
            out.append(idx)
    return out


def _as_np_f32(arr: Any) -> np.ndarray:
    import mlx.core as mx

    return np.asarray(arr.astype(mx.float32), dtype=np.float32)


def _tensor_stats(arr_np: np.ndarray) -> dict[str, float]:
    return {
        "max_abs": float(np.max(np.abs(arr_np))) if arr_np.size else 0.0,
        "mean": float(np.mean(arr_np)) if arr_np.size else 0.0,
        "l2": float(np.linalg.norm(arr_np.astype(np.float64))) if arr_np.size else 0.0,
    }


@contextmanager
def _install_layer_taps(
    model: Any,
    *,
    capture_subops_layers: Sequence[int] = (0, 1, 2, 3),
) -> Iterator[dict[str, Any]]:
    """Temporarily wrap model submodules and kernels to tap intermediate float32 tensors without altering math."""
    import fast_qwen3.model as fq_model
    import mlx.core as mx

    state: dict[str, Any] = {
        "last_tok": {},
        "full_seq": {},
        "subops": {},
        "active_layer": None,
        "chunk_idx": -1,
        "record_full": False,
        "record_subops": False,
    }
    restores: list[tuple[Any, str, Any]] = []
    target_layers = set(int(i) for i in capture_subops_layers)

    class _CallableTap:
        def __init__(self, inner: Any, fn: Any) -> None:
            self._inner = inner
            self._fn = fn

        def __getattr__(self, item: str) -> Any:
            return getattr(self._inner, item)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

    def _swap(obj: Any, attr: str, new_fn: Any) -> None:
        orig = getattr(obj, attr)
        restores.append((obj, attr, orig))
        setattr(obj, attr, _CallableTap(orig, new_fn) if callable(orig) else new_fn)

    def _tap(name: str, tensor: Any, *, subop: bool = False) -> None:
        if not hasattr(tensor, "shape"):
            return
        if tensor.ndim >= 2:
            state["last_tok"][name] = tensor[:, -1, :].astype(mx.float32) if tensor.ndim == 3 else tensor.astype(mx.float32)
        else:
            state["last_tok"][name] = tensor.astype(mx.float32)
        if state["record_full"] and (subop or name in ("embed_tokens", "final_norm") or name.endswith(".out")):
            c_idx = max(0, int(state["chunk_idx"]))
            state["full_seq"][f"ch{c_idx}__{name}"] = tensor.astype(mx.float32)

    def _wrap_forward_hidden(
        input_ids: Any = None,
        cache: Any = None,
        *,
        inputs_embeds: Any = None,
        valid_token_scale: Any = None,
        valid_lengths: Any = None,
        attn_mask: Any = "causal",
        rope_trig: Any = None,
        rope_offset_delta: int = 0,
    ) -> Any:
        state["chunk_idx"] += 1
        if inputs_embeds is not None:
            h = inputs_embeds
        elif input_ids is not None:
            h = model.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")
        _tap("embed_tokens", h)
        if cache is None:
            for layer in model.layers:
                h = layer(
                    h,
                    None,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                )
        else:
            for layer, c in zip(model.layers, cache):
                h = layer(
                    h,
                    c,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                )
        out = model.norm(h)
        _tap("final_norm", out)
        return out

    _swap(model, "forward_hidden", _wrap_forward_hidden)

    def _wrap_layer(idx: int, layer: Any) -> None:
        pfx = f"L{idx:02d}"
        orig_call = type(layer).__call__

        orig_in_norm = layer.input_layernorm
        def _in_norm_fn(x: Any, *args: Any, _orig=orig_in_norm, _p=pfx, **kwargs: Any) -> Any:
            out = _orig(x, *args, **kwargs)
            _tap(f"{_p}.in_norm", out)
            return out
        _swap(layer, "input_layernorm", _in_norm_fn)

        attn_attr = "linear_attn" if layer.is_linear else "self_attn"
        orig_attn = getattr(layer, attn_attr)
        def _attn_fn(x: Any, *args: Any, _orig=orig_attn, _p=pfx, _idx=idx, **kwargs: Any) -> Any:
            prev = state["active_layer"]
            state["active_layer"] = _idx
            try:
                out = _orig(x, *args, **kwargs)
            finally:
                state["active_layer"] = prev
            _tap(f"{_p}.attn", out)
            return out
        _swap(layer, attn_attr, _attn_fn)

        orig_post_norm = layer.post_attention_layernorm
        def _post_norm_fn(x: Any, *args: Any, _orig=orig_post_norm, _p=pfx, **kwargs: Any) -> Any:
            _tap(f"{_p}.post_attn_res", x)
            out = _orig(x, *args, **kwargs)
            _tap(f"{_p}.post_norm", out)
            return out
        _swap(layer, "post_attention_layernorm", _post_norm_fn)

        orig_mlp = layer.mlp
        def _mlp_fn(x: Any, *args: Any, _orig=orig_mlp, _p=pfx, _idx=idx, **kwargs: Any) -> Any:
            prev = state["active_layer"]
            state["active_layer"] = _idx
            try:
                out = _orig(x, *args, **kwargs)
            finally:
                state["active_layer"] = prev
            _tap(f"{_p}.mlp", out)
            return out
        _swap(layer, "mlp", _mlp_fn)

        # Wrap module instance via subclass wrapper on __call__? MLX nn.Module uses __call__ on class,
        # so tap layer output via post_norm + mlp: out = post_attn_res + mlp.
        # Record layer output explicitly after mlp via wrapper on layer.mlp return? No, post_attn_res is saved!
        # Let's also wrap the layer list item cleanly by hooking layers[idx] call wrapper:
        class _LayerTapProxy:
            def __init__(self, inner: Any, name: str, li: int) -> None:
                self._inner = inner
                self._name = name
                self._li = li

            def __getattr__(self, item: str) -> Any:
                return getattr(self._inner, item)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                out = self._inner(*args, **kwargs)
                _tap(f"{self._name}.out", out)
                return out

        _ = orig_call
        model.layers[idx] = _LayerTapProxy(layer, pfx, idx)
        restores.append((model.layers, idx, layer))

        if idx in target_layers:
            if layer.is_linear:
                la = orig_attn
                orig_in_grp = la.in_group
                def _in_grp(x: Any, _orig=orig_in_grp, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        for k, v in res.items():
                            _tap(f"{_p}.gdn.in_{k}", v, subop=True)
                    return res
                _swap(la, "in_group", _in_grp)

                orig_conv = la.conv1d
                def _conv(x: Any, _orig=orig_conv, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.gdn.conv1d", res, subop=True)
                    return res
                _swap(la, "conv1d", _conv)

                orig_gnorm = la.norm
                def _gnorm(y: Any, z: Any, _orig=orig_gnorm, _p=pfx, **kw: Any) -> Any:
                    res = _orig(y, z, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.gdn.rmsnorm_gated", res, subop=True)
                    return res
                _swap(la, "norm", _gnorm)

                orig_outp = la.out_proj
                def _outp(x: Any, _orig=orig_outp, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.gdn.out_proj", res, subop=True)
                    return res
                _swap(la, "out_proj", _outp)
            else:
                sa = orig_attn
                orig_qkvg = sa.qkvg_group
                def _qkvg(x: Any, _orig=orig_qkvg, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        for k, v in res.items():
                            _tap(f"{_p}.attn.proj_{k}", v, subop=True)
                    return res
                _swap(sa, "qkvg_group", _qkvg)

                orig_qn = sa.q_norm
                def _qn(x: Any, _orig=orig_qn, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.attn.q_norm", res.transpose(0, 2, 1, 3).reshape(res.shape[0], res.shape[1], -1), subop=True)
                    return res
                _swap(sa, "q_norm", _qn)

                orig_kn = sa.k_norm
                def _kn(x: Any, _orig=orig_kn, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.attn.k_norm", res.transpose(0, 2, 1, 3).reshape(res.shape[0], res.shape[1], -1), subop=True)
                    return res
                _swap(sa, "k_norm", _kn)

                orig_o = sa.o_proj
                def _o_proj(x: Any, _orig=orig_o, _p=pfx, **kw: Any) -> Any:
                    res = _orig(x, **kw)
                    if state["record_subops"]:
                        _tap(f"{_p}.attn.o_proj", res, subop=True)
                    return res
                _swap(sa, "o_proj", _o_proj)

            mlp = orig_mlp
            orig_gu = mlp.gate_up
            def _gu(x: Any, _orig=orig_gu, _p=pfx, **kw: Any) -> Any:
                res = _orig(x, **kw)
                if state["record_subops"]:
                    _tap(f"{_p}.mlp.gate", res["gate"], subop=True)
                    _tap(f"{_p}.mlp.up", res["up"], subop=True)
                return res
            _swap(mlp, "gate_up", _gu)

            orig_down = mlp.down_proj
            def _down(x: Any, _orig=orig_down, _p=pfx, **kw: Any) -> Any:
                if state["record_subops"]:
                    _tap(f"{_p}.mlp.swiglu", x, subop=True)
                res = _orig(x, **kw)
                if state["record_subops"]:
                    _tap(f"{_p}.mlp.down_proj", res, subop=True)
                return res
            _swap(mlp, "down_proj", _down)

    for idx, layer in enumerate(list(model.layers)):
        _wrap_layer(idx, layer)

    orig_norm_qk = fq_model.normalize_gdn_qk
    def _norm_qk(q: Any, k: Any, inv_scale: float, rms_eps: float) -> tuple[Any, Any]:
        qo, ko = orig_norm_qk(q, k, inv_scale, rms_eps)
        li = state["active_layer"]
        if state["record_subops"] and li in target_layers:
            _tap(f"L{li:02d}.gdn.q_norm", qo.reshape(qo.shape[0], qo.shape[1], -1), subop=True)
            _tap(f"L{li:02d}.gdn.k_norm", ko.reshape(ko.shape[0], ko.shape[1], -1), subop=True)
        return qo, ko
    _swap(fq_model, "normalize_gdn_qk", _norm_qk)

    orig_gates = fq_model.compute_gdn_gates
    def _gates(A_log: Any, a: Any, dt_bias: Any, b: Any) -> tuple[Any, Any]:
        go, bo = orig_gates(A_log, a, dt_bias, b)
        li = state["active_layer"]
        if state["record_subops"] and li in target_layers:
            _tap(f"L{li:02d}.gdn.gate_g", go, subop=True)
            _tap(f"L{li:02d}.gdn.gate_beta", bo, subop=True)
        return go, bo
    _swap(fq_model, "compute_gdn_gates", _gates)

    orig_rec = fq_model._run_gdn_recurrence
    def _rec(q: Any, k: Any, v: Any, g: Any, beta: Any, prev_rec: Any, *, state_mode: str) -> Any:
        y, new_rec = orig_rec(q, k, v, g, beta, prev_rec, state_mode=state_mode)
        li = state["active_layer"]
        if state["record_subops"] and li in target_layers:
            _tap(f"L{li:02d}.gdn.y", y.reshape(y.shape[0], y.shape[1], -1), subop=True)
            if hasattr(new_rec, "dtype"):
                _tap(f"L{li:02d}.gdn.rec_state", new_rec.reshape(-1), subop=True)
        return y, new_rec
    _swap(fq_model, "_run_gdn_recurrence", _rec)

    orig_sig_gate = fq_model.fused_sigmoid_attn_gate
    def _sig_gate(attn_out: Any, gate: Any) -> Any:
        li = state["active_layer"]
        if state["record_subops"] and li in target_layers:
            _tap(f"L{li:02d}.attn.sdpa", attn_out, subop=True)
        res = orig_sig_gate(attn_out, gate)
        if state["record_subops"] and li in target_layers:
            _tap(f"L{li:02d}.attn.sig_gated", res, subop=True)
        return res
    _swap(fq_model, "fused_sigmoid_attn_gate", _sig_gate)

    try:
        yield state
    finally:
        for obj, attr_or_idx, orig in reversed(restores):
            if isinstance(attr_or_idx, int):
                obj[attr_or_idx] = orig
            else:
                setattr(obj, attr_or_idx, orig)


def _eval_and_extract(arr_map: Mapping[str, Any]) -> dict[str, np.ndarray]:
    import mlx.core as mx

    if not arr_map:
        return {}
    keys = list(arr_map.keys())
    tensors = [arr_map[k] for k in keys]
    mx.eval(*tensors)
    return {k: np.asarray(t, dtype=np.float32) for k, t in zip(keys, tensors, strict=True)}


def _run_capture(args: argparse.Namespace) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import mlx.core as mx

    mx.set_memory_limit(18_500_000_000)
    mx.set_cache_limit(256 << 20)

    import fast_decision_models
    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models.calibration import CalibrationProfile
    from fast_decision_models.genrm import GenRMScorer, load_ragtruth_profile
    import fast_qwen3
    from fast_qwen3.engine import FastQwen3Engine

    if args.assert_root is not None:
        root_res = str(args.assert_root.resolve())
        for mod_name, mod in (("fast_decision_models", fast_decision_models), ("fast_qwen3", fast_qwen3)):
            mod_file = str(Path(mod.__file__).resolve())
            if not mod_file.startswith(root_res):
                raise AssertionError(f"{mod_name}.__file__={mod_file} does not live under {root_res}")

    all_cases = list(fixture.JUDGE_CASES)
    indices = _parse_indices(args.case_indices, len(all_cases))
    cases = [all_cases[i] for i in indices]
    subop_indices = set(_parse_indices(args.subop_case_indices, len(all_cases))) if args.subop_case_indices else {indices[0]}
    model_dir = args.model_dir or _default_qwen_model_dir()
    numeric = CalibrationProfile("bisect", "ragtruth", "platt", threshold=load_ragtruth_profile().threshold)

    out_json: Path = args.output
    out_npz = args.npz or out_json.with_suffix(".npz")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    with acquire_hw_lock("bisect_qwen3_mlx_drift"):
        t0 = time.perf_counter()
        with FastQwen3Engine(
            model_dir=model_dir,
            default_mode="auto",
            default_enable_thinking=False,
            kv_i8="auto",
            local_files_only=True,
            warmup=True,
        ) as engine:
            scorer_fp32 = GenRMScorer(engine=engine, batch_size=1, fp32_candidate_head=True)
            scorer_bf16 = GenRMScorer(engine=engine, batch_size=1, fp32_candidate_head=False)

            mx.reset_peak_memory()
            base_fp32 = scorer_fp32.decide_ragtruth_faithfulness(cases, profile=numeric)
            base_bf16 = scorer_bf16.decide_ragtruth_faithfulness(cases, profile=numeric)

            npz_arrays: dict[str, np.ndarray] = {}
            case_records: list[dict[str, Any]] = []
            subop_layers = [int(x) for x in args.subop_layers.split(",") if x.strip()]

            with _install_layer_taps(engine.model, capture_subops_layers=subop_layers) as tap_state:
                for pos, (case_idx, case) in enumerate(zip(indices, cases, strict=True)):
                    tap_state["last_tok"].clear()
                    tap_state["full_seq"].clear()
                    tap_state["chunk_idx"] = -1
                    is_subop_case = case_idx in subop_indices
                    tap_state["record_full"] = is_subop_case
                    tap_state["record_subops"] = is_subop_case

                    traced_rows = scorer_fp32.decide_ragtruth_faithfulness([case], profile=numeric)
                    last_np = _eval_and_extract(tap_state["last_tok"])
                    full_np = _eval_and_extract(tap_state["full_seq"]) if is_subop_case else {}

                    score_unhooked = float(base_fp32[pos].score)
                    score_hooked = float(traced_rows[0].score)
                    hook_diff = abs(score_hooked - score_unhooked)
                    if hook_diff > 1e-6:
                        raise RuntimeError(
                            f"Tap changed score for case {case_idx}: unhooked={score_unhooked} hooked={score_hooked}"
                        )

                    for tap_name, arr in last_np.items():
                        npz_arrays[f"c{case_idx}__{tap_name}"] = arr
                    for tap_name, arr in full_np.items():
                        npz_arrays[f"full_c{case_idx}__{tap_name}"] = arr

                    case_records.append(
                        {
                            "case_idx": case_idx,
                            "id": case["id"],
                            "token_count": traced_rows[0].token_count,
                            "score_fp32_head": score_unhooked,
                            "score_bf16_head": float(base_bf16[pos].score),
                            "hook_diff": hook_diff,
                            "last_tok_stats": {k: _tensor_stats(v) for k, v in last_np.items()},
                            "fingerprint": dict(traced_rows[0].fingerprint or {}),
                        }
                    )

            peak_mlx_gb = round(float(mx.get_peak_memory()) / (1024**3), 4)
            mpp_stats = engine.model.mpp_linear_stats()
            wall_sec = round(time.perf_counter() - t0, 4)

    np.savez(out_npz, **npz_arrays)
    payload = {
        "config_label": args.label,
        "mlx_version": str(mx.__version__),
        "env": {
            key: os.environ.get(key)
            for key in (
                "FAST_SILICON_QWEN3_MPP",
                "FAST_SILICON_QWEN3_MPP_W8A8",
                "FAST_SILICON_MPP_W8A8",
                "FAST_QWEN3_USE_GDN_METAL",
                "FAST_QWEN3_GDN_STATE_MODE",
                "MLX_ENABLE_TF32",
                "MLX_METAL_NO_NAX",
            )
        },
        "indices": indices,
        "subop_indices": sorted(subop_indices),
        "subop_layers": subop_layers,
        "wall_sec": wall_sec,
        "peak_mlx_gb": peak_mlx_gb,
        "mpp_stats": mpp_stats,
        "fast_qwen3_file": str(Path(fast_qwen3.__file__).resolve()),
        "fast_decision_models_file": str(Path(fast_decision_models.__file__).resolve()),
        "npz_path": str(out_npz.name),
        "cases": case_records,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, "mlx": mx.__version__, "wall_sec": wall_sec, "mpp": mpp_stats}))
    return 0


def _compare_pair(json_a: Path, json_b: Path, *, threshold: float = 1e-4) -> dict[str, Any]:
    meta_a = json.loads(json_a.read_text(encoding="utf-8"))
    meta_b = json.loads(json_b.read_text(encoding="utf-8"))
    npz_a = np.load(json_a.parent / meta_a["npz_path"])
    npz_b = np.load(json_b.parent / meta_b["npz_path"])

    cases_a = {r["case_idx"]: r for r in meta_a["cases"]}
    cases_b = {r["case_idx"]: r for r in meta_b["cases"]}
    shared_idx = sorted(cases_a.keys() & cases_b.keys())

    score_diffs_fp32: list[float] = []
    score_diffs_bf16: list[float] = []
    short_diffs: list[float] = []
    long_diffs: list[float] = []
    for idx in shared_idx:
        ra, rb = cases_a[idx], cases_b[idx]
        d_f = abs(float(ra["score_fp32_head"]) - float(rb["score_fp32_head"]))
        d_b = abs(float(ra["score_bf16_head"]) - float(rb["score_bf16_head"]))
        score_diffs_fp32.append(d_f)
        score_diffs_bf16.append(d_b)
        if str(ra["id"]).endswith("-short"):
            short_diffs.append(d_f)
        else:
            long_diffs.append(d_f)

    # Aggregate layer progression across all shared cases (ordered).
    sample_idx = shared_idx[0]
    prefix = f"c{sample_idx}__"
    tap_names = [k[len(prefix) :] for k in npz_a.files if k.startswith(prefix)]

    def _tap_sort_key(name: str) -> tuple[int, int, str]:
        if name == "embed_tokens":
            return (0, 0, name)
        if name == "final_norm":
            return (999, 0, name)
        if name.startswith("L") and len(name) >= 4 and name[1:3].isdigit():
            li = int(name[1:3])
            order_map = {
                "in_norm": 1,
                "gdn.in_qkv": 2,
                "gdn.in_z": 3,
                "gdn.in_b": 4,
                "gdn.in_a": 5,
                "gdn.conv1d": 6,
                "gdn.q_norm": 7,
                "gdn.k_norm": 8,
                "gdn.gate_g": 9,
                "gdn.gate_beta": 10,
                "gdn.y": 11,
                "gdn.rec_state": 12,
                "gdn.rmsnorm_gated": 13,
                "gdn.out_proj": 14,
                "attn.proj_q": 2,
                "attn.proj_k": 3,
                "attn.proj_v": 4,
                "attn.proj_gate": 5,
                "attn.q_norm": 6,
                "attn.k_norm": 7,
                "attn.sdpa": 8,
                "attn.sig_gated": 9,
                "attn.o_proj": 10,
                "attn": 20,
                "post_attn_res": 21,
                "post_norm": 22,
                "mlp.gate": 23,
                "mlp.up": 24,
                "mlp.swiglu": 25,
                "mlp.down_proj": 26,
                "mlp": 30,
                "out": 40,
            }
            sub = name[4:]
            return (1 + li, order_map.get(sub, 50), sub)
        return (500, 0, name)

    all_keys_a = set(npz_a.files)
    all_keys_b = set(npz_b.files)

    # Collect canonical non-subop taps present for all shared cases, plus full_c* taps for subop cases.
    layer_trace: list[dict[str, Any]] = []
    seen_taps: set[str] = set()
    for idx in shared_idx:
        pfx = f"c{idx}__"
        for k in all_keys_a & all_keys_b:
            if k.startswith(pfx):
                seen_taps.add(k[len(pfx) :])

    first_nonzero_tap: dict[str, Any] | None = None
    first_gt_thresh_tap: dict[str, Any] | None = None
    for tap in sorted(seen_taps, key=_tap_sort_key):
        max_diffs: list[float] = []
        mean_diffs: list[float] = []
        l2_diffs: list[float] = []
        for idx in shared_idx:
            key = f"c{idx}__{tap}"
            if key not in all_keys_a or key not in all_keys_b:
                continue
            va = npz_a[key].astype(np.float64)
            vb = npz_b[key].astype(np.float64)
            if va.shape != vb.shape:
                continue
            diff = np.abs(va - vb)
            max_diffs.append(float(np.max(diff)))
            mean_diffs.append(float(np.mean(diff)))
            l2_diffs.append(float(np.linalg.norm(va - vb)))
        if not max_diffs:
            continue
        rec = {
            "tap": tap,
            "n_cases": len(max_diffs),
            "max_abs_diff": max(max_diffs),
            "mean_case_max_abs_diff": sum(max_diffs) / len(max_diffs),
            "mean_abs_diff": sum(mean_diffs) / len(mean_diffs),
            "max_l2_diff": max(l2_diffs),
        }
        layer_trace.append(rec)
        if first_nonzero_tap is None and rec["max_abs_diff"] > 0.0:
            first_nonzero_tap = rec
        if first_gt_thresh_tap is None and rec["max_abs_diff"] > threshold:
            first_gt_thresh_tap = rec

    # Also inspect full-sequence tensors for subop cases.
    full_trace: list[dict[str, Any]] = []
    def _full_sort_key(fk: str) -> tuple[int, int, int, str]:
        cpart, rest = fk.split("__", 1)
        case_i = int(cpart[6:])
        if rest.startswith("ch") and "__" in rest:
            ch_str, tname = rest.split("__", 1)
            ch_i = int(ch_str[2:])
        else:
            ch_i, tname = 0, rest
        l_k, o_k, s_k = _tap_sort_key(tname)
        return (case_i, ch_i, l_k * 100 + o_k, s_k)

    full_keys = sorted(
        (k for k in (all_keys_a & all_keys_b) if k.startswith("full_c")),
        key=_full_sort_key,
    )
    for fk in full_keys:
        va = npz_a[fk].astype(np.float64)
        vb = npz_b[fk].astype(np.float64)
        if va.shape != vb.shape:
            continue
        diff = np.abs(va - vb)
        cpart, tname = fk.split("__", 1)
        full_trace.append(
            {
                "case_idx": int(cpart[6:]),
                "tap": tname,
                "shape": list(va.shape),
                "max_abs_diff": float(np.max(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "l2_diff": float(np.linalg.norm(va - vb)),
            }
        )

    return {
        "label_a": meta_a["config_label"],
        "mlx_a": meta_a["mlx_version"],
        "label_b": meta_b["config_label"],
        "mlx_b": meta_b["mlx_version"],
        "mpp_a": meta_a["mpp_stats"],
        "mpp_b": meta_b["mpp_stats"],
        "n_cases": len(shared_idx),
        "fp32_head_score_diff": {
            "mean": sum(score_diffs_fp32) / len(score_diffs_fp32),
            "max": max(score_diffs_fp32),
            "short_max": max(short_diffs) if short_diffs else None,
            "long_max": max(long_diffs) if long_diffs else None,
            "per_case": [
                {
                    "case_idx": idx,
                    "id": cases_a[idx]["id"],
                    "tokens": cases_a[idx]["token_count"],
                    "score_a": cases_a[idx]["score_fp32_head"],
                    "score_b": cases_b[idx]["score_fp32_head"],
                    "abs_diff": abs(cases_a[idx]["score_fp32_head"] - cases_b[idx]["score_fp32_head"]),
                }
                for idx in shared_idx
            ],
        },
        "bf16_head_score_diff": {
            "mean": sum(score_diffs_bf16) / len(score_diffs_bf16),
            "max": max(score_diffs_bf16),
        },
        "first_nonzero_tap": first_nonzero_tap,
        "first_gt_threshold_tap": first_gt_thresh_tap,
        "threshold": threshold,
        "layer_trace": layer_trace,
        "full_seq_trace": full_trace,
    }


def _run_compare(args: argparse.Namespace) -> int:
    comparisons = []
    for pair in args.pair:
        pa, pb = pair.split(":", 1)
        comparisons.append(_compare_pair(Path(pa), Path(pb), threshold=args.threshold))
    payload = {"comparisons": comparisons}
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    for comp in comparisons:
        f_gt = comp["first_gt_threshold_tap"]
        f_nz = comp["first_nonzero_tap"]
        print(
            f"[{comp['label_a']} ({comp['mlx_a']}) vs {comp['label_b']} ({comp['mlx_b']})] "
            f"fp32_head mean={comp['fp32_head_score_diff']['mean']:.6f} max={comp['fp32_head_score_diff']['max']:.6f} "
            f"first_nz={f_nz['tap'] if f_nz else None}({f_nz['max_abs_diff']:.6g}) "
            f"first_gt={f_gt['tap'] if f_gt else None}({f_gt['max_abs_diff']:.6g})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("capture", help="Capture layer/sub-op activations and GenRM scores on JUDGE_CASES")
    pc.add_argument("--label", required=True)
    pc.add_argument("--output", type=Path, required=True)
    pc.add_argument("--npz", type=Path, default=None)
    pc.add_argument("--model-dir", type=Path, default=None)
    pc.add_argument("--assert-root", type=Path, default=None)
    pc.add_argument("--case-indices", default=",".join(str(i) for i in DEFAULT_CASE_INDICES))
    pc.add_argument("--subop-case-indices", default="9,17")
    pc.add_argument("--subop-layers", default="0,1,2,3")
    pc.set_defaults(func=_run_capture)

    pm = sub.add_parser("compare", help="Compare pairs of capture JSON/NPZ receipts")
    pm.add_argument("--pair", action="append", required=True, help="PATH_A:PATH_B")
    pm.add_argument("--threshold", type=float, default=1e-4)
    pm.add_argument("--output", type=Path, default=None)
    pm.set_defaults(func=_run_compare)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
