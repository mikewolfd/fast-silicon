"""GPU hardware tests for PrefixTree reuse bit-exactness in `Gemma4RollingSlotBackend` (`fs-9y3j`, `fs-ef3o`).

Verifies on Apple Silicon Metal GPU (serialized via the chip-aware GPU validation lock, zero downloads):
1. Real local Gemma-4-E2B 4-bit (`k_eq_v=False`, `local_files_only=True`):
   - Solo (`B=1`) PrefixTree restore + suffix prefill vs fresh prefill at a shared prefix crossing >= 3
     chunk boundaries (`chunk_tokens=256`, `L_prefix=768`) and wrapping the 512-token SWA ring:
     * 0-ULP bit-exact tokens, prefill+decode logits, and all 15 KV layers (`[0, L)`) at equal Early14 pass structure;
     * 0-ULP bit-exact prefix `[0, L_prefix)` and non-final suffix `[L_prefix, L-1)` KV under default fused Early14.
   - Grouped-4 (`B=4`) admission:
     * All 4 slots' restored prefix region `[0, L_prefix)` matches fresh `Bg=1` prefill at 0 ULP across all 15 KV layers;
     * Warm `4/4` PrefixTree hit vs cold `PrefixTree` populate at identical grouped-4 suffix+decode matches at 0 ULP
       for tokens, prefill+decode logits, and all 15 KV layers across all 4 slots.
   - Mandatory negative control: monkeypatching a 1-slot SWA ring offset in `_scatter_pkv_into_slot` causes the
     exactness check to fail deterministically with an explicit SWA KV mismatch.
2. Real Metal GPU `attention_k_eq_v=True` (single-buffer V-only global layers, `fs-ef3o`):
   - Tiny real safetensors Gemma-4 checkpoint (`D_swa=256`, `D_full=512`, `8:1` GQA, `partial_rotary_factor=0.25`,
     `sliding_window=512`, `attention_k_eq_v=True`) running production Metal kernels (`v_only=True`, `c['k'] is None`).
   - Asserts 0-ULP bit-exact reuse (tokens, logits, all KV layers) for solo full-prefix hit, partial-LCP incremental
     `extend_prefix_kv` (`512 -> 768`), and grouped-4 admission, plus a regression negative control proving that
     unaligned `prefill_prefix` K reconstruction breaks `s0 >= 256` exactness immediately.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import FastGemma4Model
from fast_gemma4.packager import array_to_raw_tensor, write_safetensors_dir
from fast_gemma4.paths import resolve_paths
from fast_shared.bench import is_gpu_lock_inherited
from fast_shared.hw_bench_cli import resolve_default_gpu_lock_path
from fast_shared.prefix_tree import PrefixTree
from fast_shared.rolling_server import Gemma4RollingSlotBackend, PreparedStreamRequest

pytestmark = pytest.mark.gpu_ane

_CHUNK_TOKENS = 256
_DECODE_STEPS = 8


@contextmanager
def _gpu_lock() -> Iterator[None]:
    """Serialize GPU hardware tests via the chip-aware lock (no-op when inherited from `fast-worker`)."""
    lock_path = resolve_default_gpu_lock_path()
    if is_gpu_lock_inherited(lock_path):
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        prev_held = os.environ.get("FAST_SILICON_GPU_LOCK_HELD")
        prev_path = os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH")
        os.environ["FAST_SILICON_GPU_LOCK_HELD"] = "1"
        os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = str(lock_path)
        try:
            yield
        finally:
            if prev_held is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD"] = prev_held
            if prev_path is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD_PATH", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD_PATH"] = prev_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _to_f32_np(arr: mx.array | None) -> np.ndarray | None:
    if arr is None:
        return None
    return np.asarray(arr, dtype=np.float32)


def _snapshot_slot_kv(
    cache: dict[str, Any],
    sid: int,
    n_pos: int,
    n_layers: int,
) -> list[dict[str, Any]]:
    """Capture per-layer K/V tensors and logical token positions for slot `sid`."""
    staged: list[tuple[int, bool, bool, int, mx.array | None, mx.array | None, np.ndarray]] = []
    eval_bufs: list[mx.array] = []
    for li, c in enumerate(cache["layers"][:n_layers]):
        ring = bool(c.get("ring", False))
        v_only = bool(c.get("v_only", False))
        cap = int(c["cap"])

        k_arr = None if v_only else c.get("k")
        v_arr = c.get("v")
        k_f32 = None if k_arr is None else (k_arr[sid] if ring else k_arr[sid, :n_pos]).astype(mx.float32)
        v_f32 = None if v_arr is None else (v_arr[sid] if ring else v_arr[sid, :n_pos]).astype(mx.float32)
        if k_f32 is not None:
            eval_bufs.append(k_f32)
        if v_f32 is not None:
            eval_bufs.append(v_f32)

        if ring:
            j = np.arange(cap, dtype=np.int64)
            last = n_pos - 1
            pos = np.where(j <= last, j + cap * ((last - j) // cap), -1)
        else:
            pos = np.arange(n_pos, dtype=np.int64)
        staged.append((li, ring, v_only, cap, k_f32, v_f32, pos))

    if eval_bufs:
        mx.eval(*eval_bufs)
    return [
        {
            "layer": li,
            "ring": ring,
            "v_only": v_only,
            "cap": cap,
            "k": _to_f32_np(k_f32),
            "v": _to_f32_np(v_f32),
            "pos": pos,
        }
        for li, ring, v_only, cap, k_f32, v_f32, pos in staged
    ]


def _assert_kv_bit_exact(
    ref: list[dict[str, Any]],
    cur: list[dict[str, Any]],
    *,
    pos_hi_exclusive: int | None = None,
    label: str = "",
) -> None:
    """Assert 0-ULP bit-equality across all KV layers for valid positions `< pos_hi_exclusive`."""
    assert len(ref) == len(cur), f"{label}: layer count mismatch {len(ref)} vs {len(cur)}"
    for r, c in zip(ref, cur):
        li = int(r["layer"])
        kind = "SWA ring" if r["ring"] else ("global v_only" if r["v_only"] else "global")
        r_pos = r["pos"]
        c_pos = c["pos"]
        if pos_hi_exclusive is None:
            assert np.array_equal(r_pos, c_pos), f"{label} L{li} ({kind}): ring/linear position map mismatch"
            r_valid = r_pos >= 0
            c_valid = c_pos >= 0
            p_v = r_pos[r_valid]
        elif r["ring"]:
            # Two prompts of slightly different suffix lengths share identical ring slot indices
            # for every prefix token `< pos_hi_exclusive` still live in both SWA rings.
            both = (r_pos >= 0) & (c_pos >= 0) & (r_pos < pos_hi_exclusive) & (c_pos < pos_hi_exclusive)
            assert np.any(both), f"{label} L{li} ({kind}): no overlapping ring prefix slots < {pos_hi_exclusive}"
            assert np.array_equal(r_pos[both], c_pos[both]), f"{label} L{li} ({kind}): ring position alignment mismatch"
            r_valid = both
            c_valid = both
            p_v = r_pos[both]
        else:
            r_valid = (r_pos >= 0) & (r_pos < pos_hi_exclusive)
            c_valid = (c_pos >= 0) & (c_pos < pos_hi_exclusive)
            assert np.array_equal(r_pos[r_valid], c_pos[c_valid]), f"{label} L{li} ({kind}): linear prefix span mismatch"
            p_v = r_pos[r_valid]
        if not np.any(r_valid):
            continue
        for key in ("k", "v"):
            a, b = r[key], c[key]
            if a is None and b is None:
                continue
            assert a is not None and b is not None, f"{label} L{li} ({kind}) {key}: None vs array mismatch"
            av, bv = a[r_valid], b[c_valid]
            assert av.shape == bv.shape, f"{label} L{li} ({kind}) {key}: shape mismatch {av.shape} vs {bv.shape}"
            if not np.array_equal(av, bv):
                diff = np.abs(av - bv).reshape(av.shape[0], -1).max(axis=1)
                bad_mask = diff > 0.0
                worst_idx = int(np.argmax(diff))
                first_bad_pos = int(p_v[bad_mask].min())
                raise AssertionError(
                    f"{label} L{li} ({kind}) {key} KV mismatch: "
                    f"max_abs={float(diff[worst_idx]):.6g} at pos={int(p_v[worst_idx])}, "
                    f"first_diff_pos={first_bad_pos}, frac_pos_differ={float(np.mean(bad_mask)):.4f}"
                )


def _eval_step_logits(model: FastGemma4Model, cache: dict[str, Any]) -> np.ndarray:
    """Evaluate exact softcapped logits from `cache['_last_x_in']` as float32 NumPy."""
    lg = model._apply_lm_head(cache["_last_x_in"], apply_softcap=True)
    lg_f32 = lg.reshape(int(lg.shape[0]), -1)[:, : int(model.vocab_size)].astype(mx.float32)
    mx.eval(lg_f32)
    return np.asarray(lg_f32, dtype=np.float32)


def _run_grouped_rollout(
    backend: Gemma4RollingSlotBackend,
    reqs: list[PreparedStreamRequest],
    *,
    decode_steps: int = _DECODE_STEPS,
) -> tuple[dict[int, list[int]], list[np.ndarray], dict[int, list[dict[str, Any]]]]:
    """Prefill all `reqs` together in slots `0..len(reqs)-1` and decode greedily for `decode_steps`."""
    n_slots = len(reqs)
    n_kv = int(backend.model.first_kv_shared)
    outs = backend.prefill_slots([(sid, reqs[sid]) for sid in range(n_slots)])
    assert backend._cache is not None
    kv_snaps = {
        sid: _snapshot_slot_kv(backend._cache, sid, len(reqs[sid].prompt_ids), n_kv)
        for sid in range(n_slots)
    }
    logits_hist: list[np.ndarray] = [_eval_step_logits(backend.model, backend._cache)]
    toks: dict[int, list[int]] = {sid: [int(t) for t in outs[sid].token_ids] for sid in range(n_slots)}

    active = [sid for sid in range(n_slots) if not outs[sid].done]
    for _ in range(max(0, decode_steps - 1)):
        if not active:
            break
        step_out = backend.decode_step_slots(active)
        logits_hist.append(_eval_step_logits(backend.model, backend._cache))
        next_active: list[int] = []
        for sid in active:
            toks[sid].extend(int(t) for t in step_out[sid].token_ids)
            if not step_out[sid].done:
                next_active.append(sid)
        active = next_active

    for sid in range(n_slots):
        backend.release_slot(sid)
    return toks, logits_hist, kv_snaps


def _assert_rollout_bit_exact(
    ref_toks: dict[int, list[int]],
    ref_logits: list[np.ndarray],
    ref_kv: dict[int, list[dict[str, Any]]],
    cur_toks: dict[int, list[int]],
    cur_logits: list[np.ndarray],
    cur_kv: dict[int, list[dict[str, Any]]],
    *,
    label: str,
) -> None:
    """Assert 0-ULP bit-equality of tokens, every prefill/decode logit vector, and all per-layer KV tensors."""
    assert ref_toks == cur_toks, f"{label}: token mismatch ref={ref_toks} cur={cur_toks}"
    assert len(ref_logits) == len(cur_logits), (
        f"{label}: logit step count mismatch {len(ref_logits)} vs {len(cur_logits)}"
    )
    for step_idx, (lg_a, lg_b) in enumerate(zip(ref_logits, cur_logits)):
        if not np.array_equal(lg_a, lg_b):
            max_d = float(np.max(np.abs(lg_a - lg_b)))
            raise AssertionError(f"{label} step={step_idx}: logit mismatch max_abs={max_d:.6g}")
    assert set(ref_kv) == set(cur_kv)
    for sid in sorted(ref_kv):
        _assert_kv_bit_exact(ref_kv[sid], cur_kv[sid], label=f"{label} slot={sid}")


def _build_shared_system_prompt(engine: FastGemma4Engine, *, min_tokens: int = 820) -> str:
    """Construct a deterministic system prompt exceeding `min_tokens` (> 512 SWA and >= 3 x 256 chunks)."""
    filler = (
        "Systems engineering specification note: deterministic 256-token chunk alignment "
        "preserves exact KV reuse across sliding-window rings and global full-attention layers. "
    )
    parts: list[str] = []
    for idx in range(1, 120):
        parts.append(f"[Section {idx}] {filler}")
        cand = " ".join(parts)
        ids = engine.encode_prompts(
            [[{"role": "system", "content": cand}, {"role": "user", "content": "ok"}]],
            use_chat_template=True,
            enable_thinking=False,
        )[0]
        if len(ids) >= min_tokens:
            return cand
    return " ".join(parts)


def _common_chunk_aligned_prefix(reqs: list[PreparedStreamRequest], chunk_tokens: int = _CHUNK_TOKENS) -> int:
    lcp = min(len(r.prompt_ids) for r in reqs)
    for k in range(lcp):
        if len({r.prompt_ids[k] for r in reqs}) > 1:
            lcp = k
            break
    return (lcp // chunk_tokens) * chunk_tokens


def _write_tiny_keqv_checkpoint(dst: Path, *, seed: int = 20261210) -> Path:
    """Write a real tiny BF16 Gemma-4 safetensors checkpoint with `attention_k_eq_v=True` (V-only global layers)."""
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    num_layers = 6
    num_kv_shared = 2
    first_kv_shared = num_layers - num_kv_shared
    layer_types = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    vocab_size = 256
    hidden_size = 128
    intermediate_size = 256
    head_dim = 256
    global_head_dim = 512
    n_q_heads = 8
    n_kv_heads = 1
    sliding_window = 512

    cfg: dict[str, Any] = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {
            "num_hidden_layers": num_layers,
            "num_kv_shared_layers": num_kv_shared,
            "layer_types": layer_types,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "hidden_size_per_layer_input": 0,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "num_attention_heads": n_q_heads,
            "num_key_value_heads": n_kv_heads,
            "num_global_key_value_heads": n_kv_heads,
            "sliding_window": sliding_window,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "attention_k_eq_v": True,
            "rope_parameters": {
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
                "sliding_attention": {"rope_theta": 10_000.0},
            },
        },
    }
    p = "language_model.model"
    tensors: dict[str, Any] = {
        f"{p}.embed_tokens.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.15, (vocab_size, hidden_size)).astype(np.float32), "BF16"
        ),
        f"{p}.norm.weight": array_to_raw_tensor(
            (1.0 + rng.normal(0.0, 0.1, (hidden_size,))).astype(np.float32), "BF16"
        ),
    }
    for i in range(num_layers):
        lp = f"{p}.layers.{i}"
        is_full = layer_types[i] == "full_attention"
        hd = global_head_dim if is_full else head_dim
        is_shared = i >= first_kv_shared
        tensors[f"{lp}.input_layernorm.weight"] = array_to_raw_tensor(
            (1.0 + rng.normal(0.0, 0.1, (hidden_size,))).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.post_attention_layernorm.weight"] = array_to_raw_tensor(
            (1.0 + rng.normal(0.0, 0.1, (hidden_size,))).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.pre_feedforward_layernorm.weight"] = array_to_raw_tensor(
            (1.0 + rng.normal(0.0, 0.1, (hidden_size,))).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.post_feedforward_layernorm.weight"] = array_to_raw_tensor(
            (1.0 + rng.normal(0.0, 0.1, (hidden_size,))).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.layer_scalar"] = array_to_raw_tensor(np.array([0.95], dtype=np.float32), "BF16")
        tensors[f"{lp}.self_attn.q_norm.weight"] = array_to_raw_tensor(
            (0.5 + rng.uniform(0.0, 2.0, (hd,))).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.self_attn.q_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (n_q_heads * hd, hidden_size)).astype(np.float32), "BF16"
        )
        if not is_shared:
            # Heterogeneous k_norm weights (realistic Gemma-4 distribution) stress K-from-V parity.
            tensors[f"{lp}.self_attn.k_norm.weight"] = array_to_raw_tensor(
                (0.4 + rng.uniform(0.0, 3.0, (hd,))).astype(np.float32), "BF16"
            )
            tensors[f"{lp}.self_attn.k_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.08, (n_kv_heads * hd, hidden_size)).astype(np.float32), "BF16"
            )
            if not is_full:
                tensors[f"{lp}.self_attn.v_proj.weight"] = array_to_raw_tensor(
                    rng.normal(0.0, 0.08, (n_kv_heads * hd, hidden_size)).astype(np.float32), "BF16"
                )
        tensors[f"{lp}.self_attn.o_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (hidden_size, n_q_heads * hd)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.gate_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.up_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.down_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (hidden_size, intermediate_size)).astype(np.float32), "BF16"
        )

    write_safetensors_dir(dst, tensors)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return dst


class _StubTokenizer:
    stop_token_ids = (1,)
    bos_token_id = 2

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(x) for x in ids)


@pytest.fixture(scope="module")
def e2b_engine() -> Iterator[FastGemma4Engine]:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU is not available")
    paths = resolve_paths()
    try:
        paths.resolve_model_dir(local_files_only=True)
    except Exception:
        pytest.skip("Local Gemma-4-E2B checkpoint is not cached (local_files_only=True)")
    with _gpu_lock():
        eng = FastGemma4Engine(
            home=paths.home,
            default_mode="gpu",
            local_files_only=True,
            warmup=True,
            warmup_ane=False,
            mtp_drafter=False,
            prefix_cache_mb=256,
        )
        try:
            yield eng
        finally:
            eng.close()


@pytest.mark.parametrize("chunk_size", [None, 1024], ids=["default", "explicit"])
def test_long_prefill_chunk_boundaries_gpu(e2b_engine: FastGemma4Engine, chunk_size: int | None) -> None:
    boundaries = []
    prompt = [2] * 1025
    result = e2b_engine.model.prefill_prefix(
        prompt, chunk_sz=chunk_size,
        on_chunk=lambda start, stop, _k, _v: boundaries.append((start, stop)),
    )
    width = 256 if chunk_size is None else chunk_size
    assert boundaries == [(start, min(start + width, len(prompt))) for start in range(0, len(prompt), width)]
    assert result["l_sys"] == len(prompt)


def test_prefix_tree_reuse_bit_exact_solo_grouped4_and_ring_neg_control_gpu(
    e2b_engine: FastGemma4Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-9y3j`: PrefixTree reuse is 0-ULP bit-exact vs fresh prefill on E2B (solo, grouped-4, and SWA negative control)."""
    with _gpu_lock():
        assert e2b_engine.prefix_tree is not None
        assert int(e2b_engine.prefix_tree.chunk_tokens) == _CHUNK_TOKENS
        sys_prompt = _build_shared_system_prompt(e2b_engine, min_tokens=820)
        prep_be = Gemma4RollingSlotBackend(
            e2b_engine, max_slots=4, use_prefix_tree=False, repeat_4gram_breaker=False
        )
        questions = (
            "Explain how mergesort achieves O(n log n) runtime in one sentence.",
            "Describe how B-trees minimize disk reads in one sentence.",
            "Summarize how TCP AIMD shares bandwidth in one sentence.",
            "Explain how virtual memory page tables map addresses in one sentence.",
        )
        reqs = [
            prep_be.prepare_request(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                max_tokens=_DECODE_STEPS,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                kwargs={},
            )
            for q in questions
        ]
        l_prefix = _common_chunk_aligned_prefix(reqs, _CHUNK_TOKENS)
        assert l_prefix >= 3 * _CHUNK_TOKENS, f"Expected >= 3 chunks (768+ tok), got {l_prefix}"
        assert l_prefix > int(e2b_engine.model.window_size), (
            f"Expected prefix {l_prefix} > SWA window {e2b_engine.model.window_size}"
        )

        orig_fuse = bool(getattr(e2b_engine.model, "_fuse_single_pass_early14", True))
        try:
            # ------------------------------------------------------------------
            # (a1) Solo B=1 at equal Early14 pass structure: FULL 0-ULP parity
            #      across tokens, prefill+decode logits, and all 15 KV layers [0, L).
            # ------------------------------------------------------------------
            e2b_engine.model._fuse_single_pass_early14 = False
            e2b_engine.prefix_tree.clear()

            be_fresh = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=False, repeat_4gram_breaker=False
            )
            toks_f, lg_f, kv_f = _run_grouped_rollout(be_fresh, [reqs[1]])
            be_fresh.reset_cache()

            be_reuse = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False
            )
            # Prime PrefixTree with reqs[0] (2 sightings pass default 2-hit admission).
            be_reuse.prefill_slots([(0, reqs[0])])
            be_reuse.release_slot(0)
            be_reuse.prefill_slots([(0, reqs[0])])
            be_reuse.release_slot(0)
            hits_before = be_reuse.prefix_hits_total
            reused_before = be_reuse.prefix_reused_tokens_total

            toks_r, lg_r, kv_r = _run_grouped_rollout(be_reuse, [reqs[1]])
            assert be_reuse.prefix_hits_total == hits_before + 1
            assert be_reuse.prefix_reused_tokens_total - reused_before == l_prefix
            be_reuse.reset_cache()

            _assert_rollout_bit_exact(
                toks_f, lg_f, kv_f, toks_r, lg_r, kv_r, label="e2b_solo_twopass"
            )

            # ------------------------------------------------------------------
            # (a2) Solo B=1 under default fused Early14: prefix [0, L_prefix) and
            #      non-final suffix [L_prefix, L - 1) remain 0-ULP across all 15 layers.
            # ------------------------------------------------------------------
            e2b_engine.model._fuse_single_pass_early14 = orig_fuse
            be_fresh_def = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=False, repeat_4gram_breaker=False
            )
            _, _, kv_f_def = _run_grouped_rollout(be_fresh_def, [reqs[0]], decode_steps=1)
            be_fresh_def.reset_cache()

            be_reuse_def = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False
            )
            _, _, kv_r_def = _run_grouped_rollout(be_reuse_def, [reqs[0]], decode_steps=1)
            assert be_reuse_def.prefix_hits_total == 1
            assert be_reuse_def.prefix_reused_tokens_total == l_prefix
            be_reuse_def.reset_cache()

            _assert_kv_bit_exact(
                kv_f_def[0],
                kv_r_def[0],
                pos_hi_exclusive=len(reqs[0].prompt_ids) - 1,
                label="e2b_solo_default_prefix_and_suffix",
            )

            # ------------------------------------------------------------------
            # (b) Grouped-4 (B=4):
            #     1) Prefix region [0, L_prefix) in ALL 4 slots matches fresh Bg=1
            #        slot prefill at 0 ULP across all 15 KV layers (zero cross-slot drift).
            #     2) Warm 4/4 PrefixTree hit vs cold PrefixTree populate at identical
            #        grouped-4 suffix+decode matches at 0 ULP (tokens, logits, all KV).
            # ------------------------------------------------------------------
            e2b_engine.prefix_tree.clear()
            be_cold4 = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False
            )
            toks_c4, lg_c4, kv_c4 = _run_grouped_rollout(be_cold4, reqs)
            assert be_cold4.prefix_misses_total == 1
            assert be_cold4.prefix_hits_total == 3
            assert be_cold4.prefix_inserted_chunks_total == l_prefix // _CHUNK_TOKENS
            be_cold4.reset_cache()

            be_warm4 = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False
            )
            toks_w4, lg_w4, kv_w4 = _run_grouped_rollout(be_warm4, reqs)
            assert be_warm4.prefix_misses_total == 0
            assert be_warm4.prefix_hits_total == 4
            assert be_warm4.prefix_inserted_chunks_total == 0
            assert be_warm4.prefix_reused_tokens_total == 4 * l_prefix
            be_warm4.reset_cache()

            _assert_rollout_bit_exact(
                toks_c4, lg_c4, kv_c4, toks_w4, lg_w4, kv_w4, label="e2b_grouped4_warm_vs_cold"
            )
            for sid in range(4):
                _assert_kv_bit_exact(
                    kv_f_def[0],
                    kv_w4[sid],
                    pos_hi_exclusive=l_prefix,
                    label=f"e2b_grouped4_slot{sid}_prefix_vs_fresh",
                )

            # ------------------------------------------------------------------
            # (c) Mandatory negative control: monkeypatch a 1-slot SWA ring offset
            #     in `_scatter_pkv_into_slot` and verify the exactness check FAILS
            #     with a clear SWA ring KV error.
            # ------------------------------------------------------------------
            e2b_engine.model._fuse_single_pass_early14 = False
            be_bad = Gemma4RollingSlotBackend(
                e2b_engine, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False
            )
            orig_scatter = be_bad._scatter_pkv_into_slot

            def _shifted_swa_ring_scatter(
                cache: dict[str, Any],
                sid: int,
                pkv: Any,
            ) -> int:
                total_len = orig_scatter(cache, sid, pkv)
                if total_len > 0:
                    eval_bufs: list[mx.array] = []
                    for c in cache["layers"]:
                        if c.get("ring", False):
                            cap = int(c["cap"])
                            # Rotate SWA ring slots by +1 (simulating an off-by-one ring scatter bug).
                            shift_idx = (mx.arange(cap, dtype=mx.int32) - 1) & (cap - 1)
                            if c.get("k") is not None:
                                c["k"][sid] = c["k"][sid, shift_idx]
                                eval_bufs.append(c["k"])
                            c["v"][sid] = c["v"][sid, shift_idx]
                            eval_bufs.append(c["v"])
                    if eval_bufs:
                        mx.eval(*eval_bufs)
                return total_len

            monkeypatch.setattr(be_bad, "_scatter_pkv_into_slot", _shifted_swa_ring_scatter)
            _, _, kv_bad = _run_grouped_rollout(be_bad, [reqs[1]], decode_steps=1)
            be_bad.reset_cache()

            with pytest.raises(AssertionError, match=r"SWA ring.*KV mismatch"):
                _assert_kv_bit_exact(
                    kv_f[0],
                    kv_bad[0],
                    pos_hi_exclusive=l_prefix,
                    label="e2b_neg_control_ring_offset",
                )
        finally:
            e2b_engine.model._fuse_single_pass_early14 = orig_fuse
            e2b_engine.prefix_tree.clear()


def test_prefix_tree_reuse_bit_exact_keqv_v_only_global_layers_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-ef3o`: PrefixTree reuse is 0-ULP bit-exact on real Metal GPU `attention_k_eq_v=True` V-only global layers."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU is not available")
    with _gpu_lock():
        ckpt = _write_tiny_keqv_checkpoint(tmp_path / "tiny_gemma4_keqv", seed=20261210)
        model = FastGemma4Model(
            model_dir=ckpt,
            ple_mmap=False,
            ple_tier_profile="off",
            use_mpp=False,
            lm_head_mode="bf16_mpp",
            use_fused_softcap_argmax=False,
        )
        keqv_capable = [
            i
            for i in range(model.first_kv_shared)
            if model._can_use_keqv_v_only_layer(model.layers[i], use_kv_i8=False)
        ]
        assert keqv_capable == [1, 3], f"Expected V-only global layers [1, 3], got {keqv_capable}"

        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = model
        eng.tokenizer = _StubTokenizer()
        eng.prefix_tree = PrefixTree(
            chunk_tokens=_CHUNK_TOKENS,
            byte_budget=64 << 20,
            admission_min_hits=1,
        )

        rng = np.random.default_rng(777)
        prefix_768 = rng.integers(3, 250, size=3 * _CHUNK_TOKENS).tolist()  # 768 > W=512, crosses s0=256 & 512
        warm_full = prefix_768 + rng.integers(3, 250, size=25).tolist()
        warm_partial = prefix_768[: 2 * _CHUNK_TOKENS] + rng.integers(3, 250, size=30).tolist()
        reqs = [
            PreparedStreamRequest(
                prompt_ids=prefix_768 + rng.integers(3, 250, size=30 + k * 3).tolist(),
                max_tokens=_DECODE_STEPS,
                temperature=0.0,
                top_p=1.0,
                seed=42,
                prompt_tokens=len(prefix_768) + 30 + k * 3,
            )
            for k in range(4)
        ]
        req_warm_full = PreparedStreamRequest(
            prompt_ids=warm_full,
            max_tokens=_DECODE_STEPS,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            prompt_tokens=len(warm_full),
        )
        req_warm_partial = PreparedStreamRequest(
            prompt_ids=warm_partial,
            max_tokens=_DECODE_STEPS,
            temperature=0.0,
            top_p=1.0,
            seed=42,
            prompt_tokens=len(warm_partial),
        )

        orig_fuse = bool(getattr(model, "_fuse_single_pass_early14", True))
        try:
            # ------------------------------------------------------------------
            # (a) Solo B=1 full-prefix hit (768 reused) vs fresh prefill
            # ------------------------------------------------------------------
            model._fuse_single_pass_early14 = False
            be_f = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=False, repeat_4gram_breaker=False)
            toks_f, lg_f, kv_f = _run_grouped_rollout(be_f, [reqs[0]])
            assert be_f._cache is not None
            assert [bool(c.get("v_only", False)) for c in be_f._cache["layers"]] == [False, True, False, True]
            assert be_f._cache["layers"][1]["k"] is None and be_f._cache["layers"][3]["k"] is None
            be_f.reset_cache()

            eng.prefix_tree.clear()
            be_r = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False)
            be_r.prefill_slots([(0, req_warm_full)])
            be_r.release_slot(0)
            toks_r, lg_r, kv_r = _run_grouped_rollout(be_r, [reqs[0]])
            assert be_r.prefix_hits_total == 1
            assert be_r.prefix_reused_tokens_total == 3 * _CHUNK_TOKENS
            be_r.reset_cache()

            _assert_rollout_bit_exact(
                toks_f, lg_f, kv_f, toks_r, lg_r, kv_r, label="keqv_solo_full_hit"
            )

            # ------------------------------------------------------------------
            # (b) Solo B=1 partial-LCP incremental `extend_prefix_kv` (512 -> 768)
            # ------------------------------------------------------------------
            eng.prefix_tree.clear()
            be_p = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False)
            be_p.prefill_slots([(0, req_warm_partial)])
            be_p.release_slot(0)
            ins_before = be_p.prefix_inserted_chunks_total
            toks_p, lg_p, kv_p = _run_grouped_rollout(be_p, [reqs[0]])
            assert be_p.prefix_hits_total == 1
            assert be_p.prefix_reused_tokens_total == 2 * _CHUNK_TOKENS
            assert be_p.prefix_inserted_chunks_total == ins_before + 1
            be_p.reset_cache()

            _assert_rollout_bit_exact(
                toks_f, lg_f, kv_f, toks_p, lg_p, kv_p, label="keqv_solo_partial_extend"
            )

            # ------------------------------------------------------------------
            # (c) Default fused Early14 + Grouped-4 (B=4)
            # ------------------------------------------------------------------
            model._fuse_single_pass_early14 = orig_fuse
            be_f_def = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=False, repeat_4gram_breaker=False)
            _, _, kv_f_def = _run_grouped_rollout(be_f_def, [reqs[0]], decode_steps=1)
            be_f_def.reset_cache()

            eng.prefix_tree.clear()
            be_c4 = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False)
            toks_c4, lg_c4, kv_c4 = _run_grouped_rollout(be_c4, reqs)
            be_c4.reset_cache()

            be_w4 = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False)
            toks_w4, lg_w4, kv_w4 = _run_grouped_rollout(be_w4, reqs)
            assert be_w4.prefix_hits_total == 4
            assert be_w4.prefix_reused_tokens_total == 4 * 3 * _CHUNK_TOKENS
            be_w4.reset_cache()

            _assert_rollout_bit_exact(
                toks_c4, lg_c4, kv_c4, toks_w4, lg_w4, kv_w4, label="keqv_grouped4_warm_vs_cold"
            )
            for sid in range(4):
                _assert_kv_bit_exact(
                    kv_f_def[0],
                    kv_w4[sid],
                    pos_hi_exclusive=3 * _CHUNK_TOKENS,
                    label=f"keqv_grouped4_slot{sid}_prefix_vs_fresh",
                )

            # ------------------------------------------------------------------
            # (d) Regression negative control: disable aligned K reconstruction
            #     ONLY inside `prefill_prefix` (simulating the pre-fix fs-ef3o bug)
            #     and confirm exactness fails immediately at chunk 1 (pos >= 256).
            # ------------------------------------------------------------------
            model._fuse_single_pass_early14 = False
            eng.prefix_tree.clear()
            be_reg = Gemma4RollingSlotBackend(eng, max_slots=4, use_prefix_tree=True, repeat_4gram_breaker=False)
            orig_can_v_only = model._can_use_keqv_v_only_layer
            orig_extend = model.extend_prefix_kv

            def _unaligned_extend(*args: Any, **kwargs: Any) -> dict[str, Any]:
                monkeypatch.setattr(model, "_can_use_keqv_v_only_layer", lambda *_a, **_kw: False)
                try:
                    return orig_extend(*args, **kwargs)
                finally:
                    monkeypatch.setattr(model, "_can_use_keqv_v_only_layer", orig_can_v_only)

            monkeypatch.setattr(model, "extend_prefix_kv", _unaligned_extend)
            be_reg.prefill_slots([(0, req_warm_full)])
            be_reg.release_slot(0)
            _, _, kv_reg = _run_grouped_rollout(be_reg, [reqs[0]], decode_steps=1)
            be_reg.reset_cache()

            with pytest.raises(AssertionError, match=r"L[23].*KV mismatch"):
                _assert_kv_bit_exact(
                    kv_f[0],
                    kv_reg[0],
                    pos_hi_exclusive=3 * _CHUNK_TOKENS,
                    label="keqv_neg_control_unaligned_prefill",
                )
        finally:
            model._fuse_single_pass_early14 = orig_fuse
            eng.prefix_tree.clear()
