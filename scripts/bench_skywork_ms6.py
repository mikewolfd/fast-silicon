"""Benchmark Skywork-1.7B MS-5b batched suffix ABBA, fp32_kv_prefix profile, and MS-6 W8 quantization."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import replace
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _default_reward_model_dir() -> Path:
    return (
        Path.home()
        / ".cache"
        / "fast-silicon"
        / "outcome-benchmarks"
        / "skywork-reward-1.7b-e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc"
    )


def _assert_import_roots(assert_reward_root: Path | None) -> None:
    import fast_decision_models.reward_model as rm

    if assert_reward_root is not None:
        exp = str(assert_reward_root.resolve())
        got = str(Path(rm.__file__).resolve())
        if not got.startswith(exp):
            raise AssertionError(f"reward_model.__file__={got} does not live under {exp}")


def _setup_mlx() -> Any:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx

    mx.set_memory_limit(18_500_000_000)
    mx.set_cache_limit(256 << 20)
    return mx


def _lead(scores: Sequence[float]) -> float:
    ranked = sorted((float(x) for x in scores), reverse=True)
    return ranked[0] - ranked[1]


def _make_skewed_items(
    n_items: int,
    k: int,
    *,
    prefix_sents: int = 38,
    long_sents: int = 44,
    short_sents: int = 2,
    reverse_cands: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx in range(n_items):
        prompt_body = " ".join(
            f"Record {idx:02d} section {j:02d} notes {(idx * 7 + j) % 19 + 1} verified items in archive tray {(j % 5) + 1}."
            for j in range(prefix_sents)
        )
        prompt = f"{prompt_body}\n\nSelect the clearest factual summary for record {idx:02d}."
        long_cand = " ".join(
            f"Summary detail {j:02d} confirms record {idx:02d} matches ledger page {10 + (j % 9)} with signed verification."
            for j in range(long_sents)
        )
        cands = [long_cand]
        for c_i in range(1, k):
            cands.append(
                " ".join(
                    f"Option {c_i} notes record {idx:02d} matches ledger entry {(idx + c_i + j) % 13}."
                    for j in range(short_sents)
                )
            )
        if reverse_cands:
            cands = list(reversed(cands))
        items.append({"id": f"skew-k{k}-{'rev' if reverse_cands else 'fwd'}-{idx:02d}", "prompt": prompt, "candidates": cands})
    return items


def _cmd_ms5b_abba(args: argparse.Namespace) -> int:
    mx = _setup_mlx()
    _assert_import_roots(args.assert_reward_root)

    from fast_decision_models._common import acquire_hw_lock
    import fast_decision_models.reward_model as rm
    from fast_decision_models.reward_model import RewardModelScorer, load_reward_profile
    from fast_shared.bench import get_unified_memory_footprint

    model_dir = args.model_dir or _default_reward_model_dir()
    parity_items = json.loads(args.parity_items.read_text(encoding="utf-8"))[:16]
    numeric = replace(load_reward_profile(), fingerprint=None, verified_on=None, behaviour_digest=None)

    suites: list[tuple[str, list[dict[str, Any]]]] = [
        ("rb2_k4_fwd", [{"id": r["id"], "prompt": r["prompt"], "candidates": list(r["candidates"])} for r in parity_items]),
        ("rb2_k4_rev", [{"id": r["id"], "prompt": r["prompt"], "candidates": list(reversed(r["candidates"]))} for r in parity_items]),
        ("skewed_k2_fwd", _make_skewed_items(12, 2, reverse_cands=False)),
        ("skewed_k2_rev", _make_skewed_items(12, 2, reverse_cands=True)),
        ("skewed_k4_fwd", _make_skewed_items(12, 4, reverse_cands=False)),
        ("skewed_k4_rev", _make_skewed_items(12, 4, reverse_cands=True)),
        ("skewed_k8_fwd", _make_skewed_items(8, 8, reverse_cands=False)),
        ("skewed_k8_rev", _make_skewed_items(8, 8, reverse_cands=True)),
    ]

    orig_batched_fn = rm._score_batched_suffixes
    suite_reports: dict[str, Any] = {}

    with acquire_hw_lock("ms5b_gpu_abba"):
        # Measure lm_head presence & drop behavior on Skywork checkpoint.
        from mlx_lm.utils import load_model

        raw_model, _ = load_model(model_dir, lazy=False, strict=False)
        mx.eval(raw_model.parameters())
        has_lm_head = getattr(raw_model, "lm_head", None) is not None
        tied = bool(getattr(getattr(raw_model, "args", None), "tie_word_embeddings", False))
        active_before = int(mx.get_active_memory())
        if not tied and has_lm_head:
            raw_model.lm_head = None
            mx.clear_cache()
        active_after = int(mx.get_active_memory())
        del raw_model
        gc.collect()
        mx.clear_cache()

        # Reference float32_nocache on rb2_k4_fwd & skewed_k4_fwd for lead parity.
        fp32_refs: dict[str, list[tuple[float, ...]]] = {}
        with RewardModelScorer(
            model_dir=model_dir, local_files_only=True, profile=numeric,
            backbone_dtype="float32", reuse_prompt_cache=False,
        ) as fp32_scorer:
            _ = fp32_scorer.score_best_of_k(suites[0][1][:1])
            for ref_name in ("rb2_k4_fwd", "skewed_k4_fwd"):
                ref_items = dict(suites)[ref_name]
                fp32_refs[ref_name] = [r.scores for r in fp32_scorer.score_best_of_k(ref_items)]

        mx.reset_peak_memory()
        with RewardModelScorer(
            model_dir=model_dir, local_files_only=True, profile=numeric,
            backbone_dtype="auto", reuse_prompt_cache=True,
        ) as scorer:
            _ = scorer.score_best_of_k(suites[0][1][:2])
            mx.synchronize()
            mx.clear_cache()

            for s_idx, (sname, sitems) in enumerate(suites):
                order = ("seq", "batch", "batch", "seq") if (s_idx % 2 == 0) else ("batch", "seq", "seq", "batch")
                seq_times: list[float] = []
                batch_times: list[float] = []
                seq_scores: list[tuple[float, ...]] | None = None
                batch_scores: list[tuple[float, ...]] | None = None

                for arm in order:
                    if arm == "seq":
                        rm._score_batched_suffixes = lambda *_a, **_kw: None  # type: ignore[assignment]
                    else:
                        rm._score_batched_suffixes = orig_batched_fn
                    mx.synchronize()
                    mx.clear_cache()
                    t0 = time.perf_counter()
                    res = scorer.score_best_of_k(sitems)
                    mx.synchronize()
                    dt = time.perf_counter() - t0
                    scores_vec = [r.scores for r in res]
                    if arm == "seq":
                        seq_times.append(dt)
                        seq_scores = scores_vec
                    else:
                        batch_times.append(dt)
                        batch_scores = scores_vec

                assert seq_scores is not None and batch_scores is not None
                raw_d = [abs(a - b) for sa, sb in zip(seq_scores, batch_scores, strict=True) for a, b in zip(sa, sb, strict=True)]
                lead_d = [abs(_lead(sa) - _lead(sb)) for sa, sb in zip(seq_scores, batch_scores, strict=True)]
                flips = sum(
                    max(range(len(sa)), key=sa.__getitem__) != max(range(len(sb)), key=sb.__getitem__)
                    for sa, sb in zip(seq_scores, batch_scores, strict=True)
                )
                seq_med = float(sum(seq_times) / len(seq_times))
                batch_med = float(sum(batch_times) / len(batch_times))
                entry: dict[str, Any] = {
                    "n_items": len(sitems),
                    "k": len(sitems[0]["candidates"]),
                    "abba_order": list(order),
                    "seq_trials_sec": [round(x, 4) for x in seq_times],
                    "batch_trials_sec": [round(x, 4) for x in batch_times],
                    "seq_mean_sec": round(seq_med, 4),
                    "batch_mean_sec": round(batch_med, 4),
                    "speedup": round(seq_med / max(batch_med, 1e-9), 4),
                    "max_raw_diff_vs_seq": max(raw_d) if raw_d else 0.0,
                    "max_lead_diff_vs_seq": max(lead_d) if lead_d else 0.0,
                    "flips_vs_seq": flips,
                    "batch_scores": [list(s) for s in batch_scores],
                }
                if sname in fp32_refs:
                    f_ref = fp32_refs[sname]
                    lead_fp32 = [abs(_lead(sb) - _lead(sf)) for sb, sf in zip(batch_scores, f_ref, strict=True)]
                    flips_fp32 = sum(
                        max(range(len(sb)), key=sb.__getitem__) != max(range(len(sf)), key=sf.__getitem__)
                        for sb, sf in zip(batch_scores, f_ref, strict=True)
                    )
                    entry["max_lead_diff_vs_fp32_nocache"] = max(lead_fp32)
                    entry["flips_vs_fp32_nocache"] = flips_fp32
                suite_reports[sname] = entry

            peak_mlx_gb = round(float(mx.get_peak_memory()) / (1024**3), 4)
            fp_now = get_unified_memory_footprint()

        rm._score_batched_suffixes = orig_batched_fn

    # Check forward vs reversed score symmetry.
    symmetry: dict[str, Any] = {}
    for base in ("rb2_k4", "skewed_k2", "skewed_k4", "skewed_k8"):
        f_s = suite_reports[f"{base}_fwd"]["batch_scores"]
        r_s = suite_reports[f"{base}_rev"]["batch_scores"]
        rev_diffs = [
            abs(a - b)
            for sa, sb in zip(f_s, r_s, strict=True)
            for a, b in zip(sa, reversed(sb), strict=True)
        ]
        symmetry[base] = {"max_abs_rev_diff": max(rev_diffs) if rev_diffs else 0.0}
        del suite_reports[f"{base}_fwd"]["batch_scores"]
        del suite_reports[f"{base}_rev"]["batch_scores"]

    payload = {
        "reward_model_file": str(Path(rm.__file__).resolve()),
        "mlx_version": str(mx.__version__),
        "lm_head_probe": {
            "tie_word_embeddings": tied,
            "has_lm_head_attr": has_lm_head,
            "active_bytes_before_drop": active_before,
            "active_bytes_after_drop": active_after,
            "saved_bytes_on_skywork_1_7b": active_before - active_after,
        },
        "peak_mlx_gb": peak_mlx_gb,
        "peak_footprint_gb": round(float(fp_now["peak_footprint_gb"]), 4),
        "suites": suite_reports,
        "candidate_order_symmetry": symmetry,
    }
    _emit(payload, args.output)
    return 0


def _cmd_fp32_kv_profile(args: argparse.Namespace) -> int:
    mx = _setup_mlx()
    _assert_import_roots(args.assert_reward_root)

    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models._determinism import behaviour_digest, reward_observations, shuffled_observations
    import fast_decision_models.reward_model as rm
    from fast_decision_models.reward_model import RewardModelScorer, load_reward_profile
    from fast_shared.bench import get_unified_memory_footprint

    model_dir = args.model_dir or _default_reward_model_dir()
    cases = list(fixture.REWARD_CASES)
    numeric = replace(load_reward_profile(), fingerprint=None, verified_on=None, behaviour_digest=None)
    orig_batched_fn = rm._score_batched_suffixes

    def _run_mode(cache_flag: bool, *, allow_batch: bool) -> dict[str, Any]:
        if allow_batch:
            rm._score_batched_suffixes = orig_batched_fn
        else:
            rm._score_batched_suffixes = lambda *_a, **_kw: None  # type: ignore[assignment]
        mx.clear_cache()
        mx.reset_peak_memory()
        with RewardModelScorer(
            model_dir=model_dir, local_files_only=True, profile=numeric,
            backbone_dtype="float32", reuse_prompt_cache=cache_flag,
        ) as scorer:
            _ = scorer.score_best_of_k(cases[:1])
            mx.synchronize()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            grouped = reward_observations(scorer, cases, single=False)
            mx.synchronize()
            wall = time.perf_counter() - t0
            shuffled = shuffled_observations(cases, lambda cs, single=True: reward_observations(scorer, cs, single=single))
            peak_gb = round(float(mx.get_peak_memory()) / (1024**3), 4)
        g_scores = [o.scores for o in grouped]
        s_scores = [o.scores for o in shuffled]
        g_dig = behaviour_digest(g_scores)
        s_dig = behaviour_digest(s_scores)
        return {
            "wall_sec": round(wall, 4),
            "peak_mlx_gb": peak_gb,
            "fingerprint": grouped[0].fingerprint,
            "grouped_digest": g_dig,
            "shuffled_digest": s_dig,
            "score_bits_identical": g_dig == s_dig,
            "scores": [list(s) for s in g_scores],
            "shuffled_scores": [list(s) for s in s_scores],
        }

    with acquire_hw_lock("fp32_kv_profile"):
        nocache = _run_mode(False, allow_batch=True)
        kv_batched = _run_mode(True, allow_batch=True)
        kv_seq = _run_mode(True, allow_batch=False)
        rm._score_batched_suffixes = orig_batched_fn
        fp_now = get_unified_memory_footprint()

    def _cmp(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
        sa, sb = a["scores"], b["scores"]
        raw_d = [abs(x - y) for va, vb in zip(sa, sb, strict=True) for x, y in zip(va, vb, strict=True)]
        lead_d = [abs(_lead(va) - _lead(vb)) for va, vb in zip(sa, sb, strict=True)]
        flips = sum(
            max(range(len(va)), key=va.__getitem__) != max(range(len(vb)), key=vb.__getitem__)
            for va, vb in zip(sa, sb, strict=True)
        )
        return {
            "max_raw_diff": max(raw_d) if raw_d else 0.0,
            "max_lead_diff": max(lead_d) if lead_d else 0.0,
            "winner_flips": flips,
        }

    payload = {
        "n_cases": len(cases),
        "reward_model_file": str(Path(rm.__file__).resolve()),
        "mlx_version": str(mx.__version__),
        "peak_footprint_gb": round(float(fp_now["peak_footprint_gb"]), 4),
        "float32_nocache": {k: v for k, v in nocache.items() if k != "shuffled_scores"},
        "float32_kv_prefix_batched": {k: v for k, v in kv_batched.items() if k != "shuffled_scores"},
        "float32_kv_prefix_sequential": {k: v for k, v in kv_seq.items() if k != "shuffled_scores"},
        "nocache_vs_kv_batched": _cmp(nocache, kv_batched),
        "nocache_vs_kv_sequential": _cmp(nocache, kv_seq),
    }
    _emit(payload, args.output)
    return 0


def _cmd_build_w8(args: argparse.Namespace) -> int:
    mx = _setup_mlx()
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model

    src = args.model_dir or _default_reward_model_dir()
    dst: Path = args.out_dir
    dst.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(src, lazy=False, strict=False)
    if getattr(model, "lm_head", None) is not None:
        model.lm_head = None
    nn.quantize(model.model, group_size=64, bits=8)
    mx.eval(model.parameters())

    from fast_decision_models.reward_model import _read_safetensors_tensor

    score_w = mx.array(_read_safetensors_tensor(src / "model.safetensors", "score.weight"), dtype=mx.float32)
    mx.eval(score_w)
    flat_weights = {f"model.{k}": v for k, v in tree_flatten(model.model.parameters())}
    flat_weights["score.weight"] = score_w
    mx.save_safetensors(str(dst / "model.safetensors"), flat_weights)

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["quantization"] = {"group_size": 64, "bits": 8}
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for name in (
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "chat_template.jinja",
        "added_tokens.json",
        "special_tokens_map.json",
    ):
        sp = src / name
        if sp.is_file():
            shutil.copy2(sp, dst / name)

    size_bytes = (dst / "model.safetensors").stat().st_size
    print(json.dumps({"out_dir": str(dst), "safetensors_bytes": size_bytes, "safetensors_gb": round(size_bytes / 1e9, 4)}))
    return 0


def _load_skywork_arm(
    *,
    arm: str,
    model_dir: Path,
    w8_model_dir: Path | None,
    mpp_min_m: int,
    mx_mod: Any,
) -> tuple[Any, dict[str, Any]]:
    from mlx.utils import tree_map
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer
    from fast_decision_models.reward_model import (
        _MAX_TOKENS,
        _read_safetensors_tensor,
        _score_candidates_with_prefix_cache,
        _truncate_conversation_ids,
    )

    is_w8 = arm.startswith("w8_")
    use_mpp = arm.startswith("w8_mpp")
    use_kv = arm.endswith("_kv_prefix")
    backbone_fp32 = arm.startswith("float32")
    load_dir = w8_model_dir if (is_w8 and w8_model_dir is not None) else model_dir

    tokenizer = AutoTokenizer.from_pretrained(load_dir, local_files_only=True, trust_remote_code=False)
    model, _ = load_model(load_dir, lazy=False, strict=False)
    if getattr(model, "lm_head", None) is not None:
        model.lm_head = None
        mx_mod.clear_cache()

    if is_w8 and w8_model_dir is None:
        import mlx.nn as nn

        nn.quantize(model.model, group_size=64, bits=8)
        mx_mod.eval(model.parameters())
        mx_mod.clear_cache()
    elif backbone_fp32:
        if hasattr(model, "set_dtype"):
            model.set_dtype(mx_mod.float32)
        else:
            model.update(
                tree_map(lambda x: x.astype(mx_mod.float32) if mx_mod.issubdtype(x.dtype, mx_mod.floating) else x, model.parameters())
            )
        mx_mod.eval(model.parameters())
        mx_mod.clear_cache()

    mpp_state = None
    if use_mpp:
        from fast_shared.mpp_linear import wrap_quantized_linears_with_mpp

        def _min_m_fn(k: int, n: int, b: int) -> int | None:
            if b == 8 and k >= 1536 and n >= 1536 and (k * n) >= 8_000_000:
                return int(mpp_min_m)
            return None

        mpp_state = wrap_quantized_linears_with_mpp(
            model.model,
            min_m_fn=_min_m_fn,
            allow_w8a8=True,
            enabled=True,
            skip_attr_substrings=("embed_tokens", "lm_head"),
        )

    head = mx_mod.array(_read_safetensors_tensor(model_dir / "model.safetensors", "score.weight"), dtype=mx_mod.float32)
    mx_mod.eval(head)

    def score_ids(ids: Sequence[int]) -> tuple[float, int]:
        hidden = model.model(mx_mod.array([list(ids)], dtype=mx_mod.int32))
        score = mx_mod.matmul(hidden[:, -1, :].astype(mx_mod.float32), head.T)
        return float(score.item()), len(ids)

    def score_item(prompt: str, candidates: Sequence[str]) -> tuple[list[float], list[int]]:
        if use_kv:
            seqs = [_truncate_conversation_ids(tokenizer, prompt, c, max_tokens=_MAX_TOKENS) for c in candidates]
            pairs = _score_candidates_with_prefix_cache(seqs, score_ids, make_prompt_cache, model.model, head, mx_mod)
        else:
            pairs = [score_ids(_truncate_conversation_ids(tokenizer, prompt, c, max_tokens=_MAX_TOKENS)) for c in candidates]
        scores, lens = zip(*pairs, strict=True)
        return [float(x) for x in scores], [int(x) for x in lens]

    def stats_fn() -> dict[str, Any]:
        if mpp_state is None:
            return {"enabled": False}
        return {
            "enabled": bool(mpp_state.enabled),
            "allow_w8a8": bool(mpp_state.allow_w8a8),
            "packed_modules": len(mpp_state.packed_weights),
            "packed_bytes": int(mpp_state.packed_bytes),
            "w8_calls": int(mpp_state.w8_calls),
            "shared_quant_calls": int(mpp_state.shared_quant_calls),
            "budget_skips": int(mpp_state.budget_skips),
        }

    meta = {"model_dir": str(load_dir), "arm": arm, "stats_fn": stats_fn, "model_ref": model}
    return score_item, meta


def _cmd_eval_arm(args: argparse.Namespace) -> int:
    mx = _setup_mlx()
    _assert_import_roots(args.assert_reward_root)

    from fast_decision_models._common import acquire_hw_lock
    from fast_shared.bench import get_unified_memory_footprint

    model_dir = args.model_dir or _default_reward_model_dir()
    if args.dataset == "reward_cases":
        from fast_decision_models import _determinism_cases as fixture

        items = [dict(x) for x in fixture.REWARD_CASES]
    else:
        items = json.loads(args.items_json.read_text(encoding="utf-8"))

    if args.limit is not None:
        items = items[: int(args.limit)]

    with acquire_hw_lock("ms6_eval_arm"):
        t_load0 = time.perf_counter()
        score_item, meta = _load_skywork_arm(
            arm=args.arm,
            model_dir=model_dir,
            w8_model_dir=args.w8_model_dir,
            mpp_min_m=args.mpp_min_m,
            mx_mod=mx,
        )
        load_sec = time.perf_counter() - t_load0
        active_after_load = int(mx.get_active_memory())

        # Warmup on first item before resetting peak & timing.
        _ = score_item(items[0]["prompt"], items[0]["candidates"])
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()

        rows: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for idx, row in enumerate(items):
            scores, lens = score_item(row["prompt"], row["candidates"])
            pick = max(range(len(scores)), key=scores.__getitem__)
            rows.append(
                {
                    "id": row["id"],
                    "subset": row.get("subset"),
                    "gold": row.get("gold_idx"),
                    "tokens": lens,
                    "scores": scores,
                    "pick": pick,
                }
            )
            if (idx + 1) % 200 == 0:
                mx.clear_cache()
                print(f"[{args.arm}/{args.dataset}] {idx + 1}/{len(items)}", flush=True)
        mx.synchronize()
        wall_sec = time.perf_counter() - t0
        peak_mlx_gb = round(float(mx.get_peak_memory()) / (1024**3), 4)
        fp = get_unified_memory_footprint()
        mpp_stats = meta["stats_fn"]()

    payload = {
        "arm": args.arm,
        "dataset": args.dataset,
        "n": len(rows),
        "load_sec": round(load_sec, 4),
        "wall_sec": round(wall_sec, 4),
        "active_after_load_gb": round(active_after_load / (1024**3), 4),
        "peak_mlx_gb": peak_mlx_gb,
        "peak_footprint_gb": round(float(fp["peak_footprint_gb"]), 4),
        "mpp_stats": mpp_stats,
        "mlx_version": str(mx.__version__),
        "items": rows,
    }
    _emit(payload, args.output)
    return 0


def _cmd_e2e_abba(args: argparse.Namespace) -> int:
    mx = _setup_mlx()
    _assert_import_roots(args.assert_reward_root)

    from fast_decision_models._common import acquire_hw_lock
    from fast_shared.bench import get_unified_memory_footprint

    model_dir = args.model_dir or _default_reward_model_dir()
    items = json.loads(args.items_json.read_text(encoding="utf-8"))
    if args.limit is not None:
        items = items[: int(args.limit)]

    # Measure each arm's latency in interleaved ABBA order across fresh loads or repeated passes.
    # For clean E2E ABBA latency without thermal bias, run 4 alternating blocks (A -> B -> B -> A)
    # where each block warms 2 items then times all `items`.
    arms = list(args.arms.split(","))
    if len(arms) != 2:
        raise ValueError(f"Expected 2 comma-separated arms for ABBA, got {arms}")
    arm_a, arm_b = arms[0].strip(), arms[1].strip()
    schedule = (arm_a, arm_b, arm_b, arm_a)

    timings: dict[str, list[float]] = {arm_a: [], arm_b: []}
    peaks_mlx: dict[str, list[float]] = {arm_a: [], arm_b: []}
    load_secs: dict[str, list[float]] = {arm_a: [], arm_b: []}
    mpp_last: dict[str, Any] = {}

    with acquire_hw_lock("ms6_e2e_abba"):
        for step_i, arm in enumerate(schedule):
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            t_load0 = time.perf_counter()
            score_item, meta = _load_skywork_arm(
                arm=arm,
                model_dir=model_dir,
                w8_model_dir=args.w8_model_dir,
                mpp_min_m=args.mpp_min_m,
                mx_mod=mx,
            )
            load_secs[arm].append(round(time.perf_counter() - t_load0, 4))
            _ = score_item(items[0]["prompt"], items[0]["candidates"])
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            for row in items:
                _ = score_item(row["prompt"], row["candidates"])
            mx.synchronize()
            dt = time.perf_counter() - t0
            timings[arm].append(round(dt, 4))
            peaks_mlx[arm].append(round(float(mx.get_peak_memory()) / (1024**3), 4))
            mpp_last[arm] = meta["stats_fn"]()
            del score_item, meta
            gc.collect()
            mx.clear_cache()
            print(f"[ABBA {step_i+1}/4] arm={arm} wall={dt:.4f}s peak_mlx={peaks_mlx[arm][-1]:.4f} GB", flush=True)
        fp = get_unified_memory_footprint()

    mean_a = sum(timings[arm_a]) / len(timings[arm_a])
    mean_b = sum(timings[arm_b]) / len(timings[arm_b])
    payload = {
        "n_items": len(items),
        "schedule": list(schedule),
        "arms": {
            arm_a: {"trials_sec": timings[arm_a], "mean_sec": round(mean_a, 4), "load_secs": load_secs[arm_a], "peak_mlx_gb": peaks_mlx[arm_a], "mpp_stats": mpp_last[arm_a]},
            arm_b: {"trials_sec": timings[arm_b], "mean_sec": round(mean_b, 4), "load_secs": load_secs[arm_b], "peak_mlx_gb": peaks_mlx[arm_b], "mpp_stats": mpp_last[arm_b]},
        },
        "speedup_b_over_a": round(mean_a / max(mean_b, 1e-9), 4),
        "process_peak_footprint_gb": round(float(fp["peak_footprint_gb"]), 4),
    }
    _emit(payload, args.output)
    return 0


def _compare_pair_scores(cand: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    c_map = {str(r["id"]): r for r in cand["items"]}
    r_map = {str(r["id"]): r for r in ref["items"]}
    shared = sorted(c_map.keys() & r_map.keys())
    raw_diffs: list[float] = []
    lead_diffs: list[float] = []
    flips = 0
    for ident in shared:
        cs = c_map[ident]["scores"]
        rs = r_map[ident]["scores"]
        raw_diffs.extend(abs(a - b) for a, b in zip(cs, rs, strict=True))
        lead_diffs.append(abs(_lead(cs) - _lead(rs)))
        if c_map[ident]["pick"] != r_map[ident]["pick"]:
            flips += 1
    lead_sorted = sorted(lead_diffs)
    return {
        "n": len(shared),
        "max_raw_diff": max(raw_diffs) if raw_diffs else 0.0,
        "max_lead_diff": max(lead_diffs) if lead_diffs else 0.0,
        "median_lead_diff": lead_sorted[len(lead_sorted) // 2] if lead_sorted else 0.0,
        "winner_flips": flips,
    }


def _selective_eval(
    cand: Mapping[str, Any],
    fp32_ref: Mapping[str, Any] | None,
    *,
    cutoff: float,
    band: float = 0.15,
) -> dict[str, Any]:
    c_map = {str(r["id"]): r for r in cand["items"]}
    f_map = {str(r["id"]): r for r in fp32_ref["items"]} if fp32_ref is not None else {}
    n = len(c_map)
    all_hits = sum(1 for r in c_map.values() if r["pick"] == r["gold"])
    ans_alone = 0
    hits_alone = 0
    rescore_cutoff = 0
    rescore_tie = 0
    ans_sel = 0
    hits_sel = 0
    for ident, row in c_map.items():
        ld = _lead(row["scores"])
        if ld > cutoff:
            ans_alone += 1
            if row["pick"] == row["gold"]:
                hits_alone += 1
        near_cut = abs(ld - cutoff) <= band
        near_tie = ld <= band
        if near_cut:
            rescore_cutoff += 1
        if near_tie:
            rescore_tie += 1
        eff_row = f_map[ident] if (near_cut and ident in f_map) else row
        if _lead(eff_row["scores"]) > cutoff:
            ans_sel += 1
            if eff_row["pick"] == eff_row["gold"]:
                hits_sel += 1
    return {
        "n": n,
        "cutoff": cutoff,
        "band": band,
        "overall_acc": all_hits / n if n else 0.0,
        "standalone_answered": ans_alone,
        "standalone_coverage": ans_alone / n if n else 0.0,
        "standalone_selective_acc": hits_alone / ans_alone if ans_alone else 0.0,
        "rescore_near_cutoff_count": rescore_cutoff,
        "rescore_near_cutoff_frac": rescore_cutoff / n if n else 0.0,
        "rescore_near_tie_count": rescore_tie,
        "rescore_near_tie_frac": rescore_tie / n if n else 0.0,
        "selective_answered": ans_sel,
        "selective_coverage": ans_sel / n if n else 0.0,
        "selective_acc": hits_sel / ans_sel if ans_sel else 0.0,
    }


def _cmd_summarize_ms6(args: argparse.Namespace) -> int:
    out_dir: Path = args.outputs_dir
    in_dir: Path = args.inputs_dir
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    def _load_opt(p: Path) -> dict[str, Any] | None:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    fp32_32 = _load_opt(out_dir / "parity_32__float32_kv_prefix.json")
    fp32_rc = _load_opt(out_dir / "reward_cases__float32_kv_prefix.json")
    fp32_128 = _load_opt(out_dir / "more_parity_128__float32_kv_prefix.json")
    fp32_rb2 = _load_opt(out_dir / "rb2_unseen__float32_kv_prefix.json")
    auto_32 = _load_opt(out_dir / "parity_32__auto_nocache.json")
    auto_128 = _load_opt(out_dir / "more_parity_128__auto_nocache.json")
    auto_rb2 = _load_opt(out_dir / "rb2_unseen__auto_nocache.json") or _load_opt(in_dir / "unseen-original-reward.json")
    torch_32 = _load_opt(in_dir / "parity-torch.json")
    torch_128 = _load_opt(in_dir / "more-parity-torch.json")
    sel_128 = _load_opt(in_dir / "more-parity-selection.json")
    pref_fit = _load_opt(in_dir / "preference-fit-frozen.json")
    cutoff_68 = (
        float(pref_fit["lead_noise_band"]) + float(pref_fit["curve"]["0.68"])
        if pref_fit is not None
        else 1.105200409889221
    )
    shipped_cutoff = 1.7237801551818845 + 1.9073486328125e-06

    closest_ids = set(sel_128["closest"]) if sel_128 else set()
    control_ids = set(sel_128["control"]) if sel_128 else set()

    summary: dict[str, Any] = {
        "cutoff_68": cutoff_68,
        "shipped_cutoff": shipped_cutoff,
        "arms": {},
    }
    if auto_rb2 is not None:
        summary["baseline_auto_rb2_68"] = _selective_eval(auto_rb2, None, cutoff=cutoff_68)
        summary["baseline_auto_rb2_shipped"] = _selective_eval(auto_rb2, None, cutoff=shipped_cutoff)
    if fp32_rb2 is not None:
        summary["baseline_fp32_kv_rb2_68"] = _selective_eval(fp32_rb2, None, cutoff=cutoff_68)

    for arm in arms:
        arm_rep: dict[str, Any] = {}
        d_32 = _load_opt(out_dir / f"parity_32__{arm}.json")
        d_rc = _load_opt(out_dir / f"reward_cases__{arm}.json")
        d_128 = _load_opt(out_dir / f"more_parity_128__{arm}.json")
        d_rb2 = _load_opt(out_dir / f"rb2_unseen__{arm}.json")
        if d_32 is not None:
            arm_rep["parity_32_mem_time"] = {
                "wall_sec": d_32["wall_sec"],
                "active_after_load_gb": d_32["active_after_load_gb"],
                "peak_mlx_gb": d_32["peak_mlx_gb"],
                "peak_footprint_gb": d_32["peak_footprint_gb"],
                "mpp_stats": d_32.get("mpp_stats"),
            }
            if fp32_32 is not None:
                arm_rep["parity_32_vs_fp32_kv"] = _compare_pair_scores(d_32, fp32_32)
            if torch_32 is not None:
                arm_rep["parity_32_vs_torch"] = _compare_pair_scores(d_32, torch_32)
        if d_rc is not None and fp32_rc is not None:
            arm_rep["reward_cases_vs_fp32_kv"] = _compare_pair_scores(d_rc, fp32_rc)
        if d_128 is not None and fp32_128 is not None:
            arm_rep["more_parity_128_vs_fp32_kv"] = _compare_pair_scores(d_128, fp32_128)
            if closest_ids:
                d_cl = {"items": [r for r in d_128["items"] if r["id"] in closest_ids]}
                f_cl = {"items": [r for r in fp32_128["items"] if r["id"] in closest_ids]}
                arm_rep["closest_64_vs_fp32_kv"] = _compare_pair_scores(d_cl, f_cl)
            if control_ids:
                d_ct = {"items": [r for r in d_128["items"] if r["id"] in control_ids]}
                f_ct = {"items": [r for r in fp32_128["items"] if r["id"] in control_ids]}
                arm_rep["control_64_vs_fp32_kv"] = _compare_pair_scores(d_ct, f_ct)
            if torch_128 is not None:
                arm_rep["more_parity_128_vs_torch"] = _compare_pair_scores(d_128, torch_128)
        if d_rb2 is not None:
            arm_rep["rb2_unseen_mem_time"] = {
                "wall_sec": d_rb2["wall_sec"],
                "active_after_load_gb": d_rb2["active_after_load_gb"],
                "peak_mlx_gb": d_rb2["peak_mlx_gb"],
                "peak_footprint_gb": d_rb2["peak_footprint_gb"],
                "mpp_stats": d_rb2.get("mpp_stats"),
            }
            arm_rep["rb2_68"] = _selective_eval(d_rb2, fp32_rb2, cutoff=cutoff_68)
            arm_rep["rb2_shipped"] = _selective_eval(d_rb2, fp32_rb2, cutoff=shipped_cutoff)
            if fp32_rb2 is not None:
                arm_rep["rb2_vs_fp32_kv"] = _compare_pair_scores(d_rb2, fp32_rb2)

        # Evaluate keep/kill gates if baseline & measurements are present.
        abba_path = out_dir / f"e2e_abba__{arm}.json"
        if abba_path.is_file():
            abba = json.loads(abba_path.read_text(encoding="utf-8"))
            arm_rep["e2e_abba"] = abba

        if d_32 is not None and d_128 is not None and auto_32 is not None and fp32_32 is not None and fp32_128 is not None:
            m32 = arm_rep.get("parity_32_vs_fp32_kv", {}).get("max_lead_diff", 999.0)
            mrc = arm_rep.get("reward_cases_vs_fp32_kv", {}).get("max_lead_diff", m32)
            m128 = arm_rep.get("more_parity_128_vs_fp32_kv", {}).get("max_lead_diff", 999.0)
            pass_lead = max(m32, mrc) <= 0.15 and m128 <= 0.15
            pass_acc = True
            if d_rb2 is not None and "baseline_auto_rb2_68" in summary:
                base_sel_acc = summary["baseline_auto_rb2_68"]["standalone_selective_acc"]
                cand_sel_acc = arm_rep["rb2_68"]["selective_acc"]
                pass_acc = cand_sel_acc >= base_sel_acc
            ram_cut_mlx = 1.0 - (d_32["peak_mlx_gb"] / auto_32["peak_mlx_gb"])
            ram_cut_fp = 1.0 - (d_32["peak_footprint_gb"] / auto_32["peak_footprint_gb"])
            pass_ram = ram_cut_mlx >= 0.35 or ram_cut_fp >= 0.35
            speedup = arm_rep.get("e2e_abba", {}).get("speedup_b_over_a", d_32["wall_sec"] and (auto_32["wall_sec"] / d_32["wall_sec"]))
            pass_speed = float(speedup) >= 1.20
            arm_rep["gate"] = {
                "lead_32_max": max(m32, mrc),
                "lead_128_max": m128,
                "pass_lead_le_0_15": pass_lead,
                "pass_rb2_zero_regression": pass_acc,
                "ram_cut_mlx_frac": round(ram_cut_mlx, 4),
                "ram_cut_footprint_frac": round(ram_cut_fp, 4),
                "pass_ram_ge_35pct": pass_ram,
                "speedup_vs_auto_nocache": round(float(speedup), 4),
                "pass_speed_ge_1_2x": pass_speed,
                "verdict": "KEEP" if (pass_lead and pass_acc and pass_ram and pass_speed) else "KILL",
            }
        summary["arms"][arm] = arm_rep

    _emit(summary, args.output)
    return 0


def _emit(payload: Mapping[str, Any], output: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("ms5b-abba", help="Run MS-5b batched vs sequential suffix ABBA on Skywork-1.7B")
    p1.add_argument("--model-dir", type=Path, default=None)
    p1.add_argument("--parity-items", type=Path, required=True)
    p1.add_argument("--assert-reward-root", type=Path, default=None)
    p1.add_argument("--output", type=Path, required=True)
    p1.set_defaults(func=_cmd_ms5b_abba)

    p2 = sub.add_parser("fp32-kv-profile", help="Certify standalone float32_kv_prefix profile on 32 REWARD_CASES")
    p2.add_argument("--model-dir", type=Path, default=None)
    p2.add_argument("--assert-reward-root", type=Path, default=None)
    p2.add_argument("--output", type=Path, required=True)
    p2.set_defaults(func=_cmd_fp32_kv_profile)

    p3 = sub.add_parser("build-w8", help="Quantize Skywork-1.7B backbone to W8 group64 and save safetensors")
    p3.add_argument("--model-dir", type=Path, default=None)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.set_defaults(func=_cmd_build_w8)

    p4 = sub.add_parser("eval-arm", help="Evaluate one Skywork arm on one dataset in a fresh process")
    p4.add_argument(
        "--arm",
        required=True,
        choices=(
            "auto_nocache",
            "auto_kv_prefix",
            "float32_nocache",
            "float32_kv_prefix",
            "w8_qmm_nocache",
            "w8_qmm_kv_prefix",
            "w8_mpp_nocache",
            "w8_mpp_kv_prefix",
        ),
    )
    p4.add_argument("--dataset", required=True, choices=("reward_cases", "parity_32", "more_parity_128", "rb2_unseen"))
    p4.add_argument("--items-json", type=Path, default=None)
    p4.add_argument("--model-dir", type=Path, default=None)
    p4.add_argument("--w8-model-dir", type=Path, default=None)
    p4.add_argument("--mpp-min-m", type=int, default=64)
    p4.add_argument("--limit", type=int, default=None)
    p4.add_argument("--assert-reward-root", type=Path, default=None)
    p4.add_argument("--output", type=Path, required=True)
    p4.set_defaults(func=_cmd_eval_arm)

    p5 = sub.add_parser("e2e-abba", help="Paired ABBA throughput between two Skywork arms")
    p5.add_argument("--arms", required=True, help="ARM_A,ARM_B")
    p5.add_argument("--items-json", type=Path, required=True)
    p5.add_argument("--model-dir", type=Path, default=None)
    p5.add_argument("--w8-model-dir", type=Path, default=None)
    p5.add_argument("--mpp-min-m", type=int, default=64)
    p5.add_argument("--limit", type=int, default=None)
    p5.add_argument("--assert-reward-root", type=Path, default=None)
    p5.add_argument("--output", type=Path, required=True)
    p5.set_defaults(func=_cmd_e2e_abba)

    p6 = sub.add_parser("summarize-ms6", help="Evaluate all MS-6 keep/kill bars from saved arm outputs")
    p6.add_argument("--outputs-dir", type=Path, required=True)
    p6.add_argument("--inputs-dir", type=Path, required=True)
    p6.add_argument("--arms", required=True)
    p6.add_argument("--output", type=Path, required=True)
    p6.set_defaults(func=_cmd_summarize_ms6)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
