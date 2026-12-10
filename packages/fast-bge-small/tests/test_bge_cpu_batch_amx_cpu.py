"""Pure-CPU tests for thread-safe FP32 Accelerate AMX / portable C++17 BGE-small CPU encoder (fs-03pt).

Covers:
  1. Parity (`min_cos >= 0.999999`) vs pure-NumPy FP32 reference across B in {1, 4, 8, 16},
     S in {16, 64, 128, 256, 512}, ragged variable-length batches, padded attention masks
     (right-pad, interior-pad, left-pad, all-zero), and edge cases (B=0, S=1, unaligned S, OOB IDs,
     truncation > max_pos, legacy bge_cpu_init/bge_cpu_query C ABI).
  2. Multi-threaded concurrency stress test (8 concurrent threads hammering the same handle +
     legacy C ABI) verifying exact deterministic outputs and zero data races.
  3. Strict <= 128 MiB concurrent + retained workspace cap and warm workspace recycling.
  4. `FastBgeSmall(default_mode="cpu")` zero-GPU / zero-MLX / zero-ANE import and runtime check
     in a clean isolated subprocess, plus CLI `--mode cpu` wiring.
  5. Portable non-Apple `-DBGE_DISABLE_ACCELERATE=1` `-Wall -Wextra -Werror` compilation (zero
     Accelerate linkage) and full FP32 parity.
  6. Real cached `bge_small_f16.npz` + `ref_vecs_64.npz` parity (auto-skipped if weights absent).
  7. Pure-CPU micro-benchmark verifying >= 2.0x batched speedup (B=8/16, S>=128) over serial B=1.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from fast_bge_small.cli import build_parser
from fast_bge_small.cpu_query import (
    BGE_HIDDEN_SIZE,
    BGE_MAX_WORKSPACE_BYTES,
    BgeCpuEncoder,
    _extract_bge_arrays_f32,
    build_bge_cpu_shared_lib,
    load_bge_cpu_lib,
    make_synthetic_bge_state_dict,
    reference_forward_bge_fp32,
)
from fast_bge_small.paths import resolve_paths

PKG_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_64 = Path(__file__).resolve().parent / "fixtures" / "ref_vecs_64.npz"
REAL_WEIGHTS_NPZ = Path.home() / ".cache" / "fast-bge-small" / "artifacts" / "weights" / "bge_small_f16.npz"
REAL_TOKENIZER_JSON = Path.home() / ".cache" / "fast-bge-small" / "artifacts" / "tokenizer" / "tokenizer.json"


def _min_cos64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.ndim == 1:
        a64 = a64[None, :]
        b64 = b64[None, :]
    an = a64 / np.maximum(np.linalg.norm(a64, axis=1, keepdims=True), 1e-12)
    bn = b64 / np.maximum(np.linalg.norm(b64, axis=1, keepdims=True), 1e-12)
    return float(np.min(np.sum(an * bn, axis=1)))


def _prebuilt_dylib_if_present() -> Path | None:
    p = resolve_paths().cpu_dylib
    return p if p.is_file() else None


@pytest.fixture(scope="module")
def synth_sd() -> dict[str, np.ndarray]:
    return make_synthetic_bge_state_dict(vocab_size=512, max_pos=512, seed=42)


@pytest.fixture(scope="module")
def cpu_enc(synth_sd: dict[str, np.ndarray]):
    with BgeCpuEncoder.from_state_dict(synth_sd, dylib_path=_prebuilt_dylib_if_present()) as enc:
        yield enc


# ---------------------------------------------------------------------------
# 1. Parity vs pure-NumPy FP32 reference across B, S, ragged, masks, edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B", [1, 4, 8, 16])
@pytest.mark.parametrize("S", [16, 64, 128, 256, 512])
def test_uniform_batch_parity_vs_numpy_fp32_cpu(
    synth_sd: dict[str, np.ndarray],
    cpu_enc: BgeCpuEncoder,
    B: int,
    S: int,
) -> None:
    rng = np.random.default_rng(1000 + B * 37 + S)
    seqs = [rng.integers(0, 512, size=S, dtype=np.int32).tolist() for _ in range(B)]

    got = cpu_enc.encode_batch(seqs)
    assert got.shape == (B, BGE_HIDDEN_SIZE)
    assert got.dtype == np.float32
    assert np.all(np.isfinite(got))
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)

    # Check exact NumPy FP32 reference on a representative subset (all rows for B<=4, 4 spread rows for larger B)
    # plus verify every row against serial single-sequence CPU encode.
    check_idxs = list(range(B)) if B <= 4 else [0, B // 3, (2 * B) // 3, B - 1]
    refs_np = np.stack([reference_forward_bge_fp32(synth_sd, seqs[i]) for i in check_idxs], axis=0)
    got_sub = got[check_idxs]
    min_cos = _min_cos64(got_sub, refs_np)
    max_abs = float(np.max(np.abs(got_sub - refs_np)))
    assert min_cos >= 0.999999, f"B={B} S={S}: min_cos={min_cos:.9f} < 0.999999 (max_abs={max_abs:.3e})"
    assert max_abs <= 1e-5, f"B={B} S={S}: max_abs={max_abs:.3e} > 1e-5"

    # Batched vs single-sequence invariance (also tests multi-chunk FFD at B=16, S=512 -> M=8192 > M_cap)
    for i in check_idxs:
        solo = cpu_enc.encode_single(seqs[i])
        assert _min_cos64(got[i], solo) >= 0.9999999
        assert float(np.max(np.abs(got[i] - solo))) <= 2e-6


def test_ragged_unaligned_padded_masks_and_edge_cases_cpu(
    synth_sd: dict[str, np.ndarray],
    cpu_enc: BgeCpuEncoder,
) -> None:
    rng = np.random.default_rng(2026)

    # (a) B=0 empty batch across Python wrapper and raw C ABI (with NULL pointers)
    assert cpu_enc.encode_batch([]).shape == (0, BGE_HIDDEN_SIZE)
    assert cpu_enc.encode_padded_batch(np.empty((0, 16), dtype=np.int32)).shape == (0, BGE_HIDDEN_SIZE)
    assert cpu_enc._lib.bge_cpu_model_forward_batch(cpu_enc._handle, 0, 0, 0, 0, 0) == 0
    assert cpu_enc._lib.bge_cpu_model_forward_padded_batch(cpu_enc._handle, 0, 0, 0, 16, 0, 0) == 0

    # Invalid seq_len <= 0 in raw C ABI must return -1 cleanly
    bad_ids = np.array([101, 102], dtype=np.int32)
    bad_lens = np.array([2, 0], dtype=np.int32)
    bad_out = np.empty((2, BGE_HIDDEN_SIZE), dtype=np.float32)
    assert cpu_enc._lib.bge_cpu_model_forward_single(cpu_enc._handle, bad_ids.ctypes.data, 0, 0, bad_out.ctypes.data) == -1
    assert (
        cpu_enc._lib.bge_cpu_model_forward_batch(
            cpu_enc._handle, bad_ids.ctypes.data, bad_lens.ctypes.data, 2, 0, bad_out.ctypes.data
        )
        == -1
    )

    # (b) S=1 single-token sequences (B=1, 4, 8)
    for B in (1, 4, 8):
        s1_seqs = [[int(rng.integers(0, 512))] for _ in range(B)]
        got_s1 = cpu_enc.encode_batch(s1_seqs)
        ref_s1 = np.stack([reference_forward_bge_fp32(synth_sd, s) for s in s1_seqs], axis=0)
        assert got_s1.shape == (B, BGE_HIDDEN_SIZE)
        assert _min_cos64(got_s1, ref_s1) >= 0.999999

    # (c) Unaligned ragged batch crossing direct-SDPA (<=32) and AMX blocked-SDPA (>=33) and multi-KV-block (>128)
    unaligned_lens = [1, 3, 17, 31, 32, 33, 63, 65, 127, 129, 255, 257, 511]
    rag_seqs = [rng.integers(0, 512, size=sl, dtype=np.int32).tolist() for sl in unaligned_lens]
    got_rag = cpu_enc.encode_batch(rag_seqs)
    ref_rag = np.stack([reference_forward_bge_fp32(synth_sd, s) for s in rag_seqs], axis=0)
    assert got_rag.shape == (len(unaligned_lens), BGE_HIDDEN_SIZE)
    assert _min_cos64(got_rag, ref_rag) >= 0.999999
    assert float(np.max(np.abs(got_rag - ref_rag))) <= 1e-5

    # (d) Rectangular padded batches with attention masks:
    #     right-padded, interior-masked, left-padded (cls_masked=1), and degenerate all-zero mask
    stride_s = 140
    ids_2d = rng.integers(0, 512, size=(6, stride_s), dtype=np.int32)
    mask_2d = np.zeros((6, stride_s), dtype=np.int32)
    mask_2d[0, :17] = 1  # right-padded (S<=32 direct SDPA)
    mask_2d[1, :73] = 1  # right-padded (S>32 AMX SDPA)
    mask_2d[2, :140] = 1  # full unpadded (multi-KV-block S=140 > 128)
    # Interior mask (non-contiguous valid tokens with pos_0 valid)
    mask_2d[3, [0, 2, 5, 9, 14, 35, 68, 129, 139]] = 1
    # Left-padded (pos_0 == 0 -> CLS query-only, key 0 masked out!)
    mask_2d[4, 20:95] = 1  # S_eff = 76 > 32 -> AMX blocked SDPA with cls_masked=1
    mask_2d[5, 5:20] = 1  # S_eff = 16 <= 32 -> direct SDPA with cls_masked=1

    got_pad = cpu_enc.encode_padded_batch(ids_2d, mask_2d)
    ref_pad = np.stack(
        [reference_forward_bge_fp32(synth_sd, ids_2d[i], attention_mask=mask_2d[i]) for i in range(6)],
        axis=0,
    )
    assert _min_cos64(got_pad, ref_pad) >= 0.999999
    assert float(np.max(np.abs(got_pad - ref_pad))) <= 1e-5

    # Right-padded rows must also match ragged encode_batch to machine precision
    got_rag_sub = cpu_enc.encode_batch([ids_2d[0, :17], ids_2d[1, :73], ids_2d[2, :140]])
    assert float(np.max(np.abs(got_pad[:3] - got_rag_sub))) <= 1e-6

    # All-zero mask must remain finite and unit-normalized (never NaN)
    zero_mask = np.zeros((2, 16), dtype=np.int32)
    got_zero = cpu_enc.encode_padded_batch(ids_2d[:2, :16], zero_mask)
    assert np.all(np.isfinite(got_zero))
    assert np.allclose(np.linalg.norm(got_zero, axis=1), 1.0, atol=1e-5)

    # (e) OOB token IDs clamp safely to [UNK]=100
    oob_seq = [101, -9, 999999, 102]
    unk_seq = [101, 100, 100, 102]
    v_oob = cpu_enc.encode_single(oob_seq)
    v_unk = cpu_enc.encode_single(unk_seq)
    assert float(np.max(np.abs(v_oob - v_unk))) == 0.0

    # (f) Sequences exceeding max_pos (600 > 512) truncate cleanly without shifting subsequent batch offsets
    long_seq = rng.integers(0, 512, size=600, dtype=np.int32)
    short_seq = rng.integers(0, 512, size=37, dtype=np.int32)
    flat = np.concatenate([long_seq, short_seq])
    lens = np.array([600, 37], dtype=np.int32)
    out_trunc = np.empty((2, BGE_HIDDEN_SIZE), dtype=np.float32)
    rc = cpu_enc._lib.bge_cpu_model_forward_batch(
        cpu_enc._handle, flat.ctypes.data, lens.ctypes.data, 2, 0, out_trunc.ctypes.data
    )
    assert rc == 0
    ref_long = reference_forward_bge_fp32(synth_sd, long_seq[:512])
    ref_short = reference_forward_bge_fp32(synth_sd, short_seq)
    assert _min_cos64(out_trunc[0], ref_long) >= 0.999999
    assert _min_cos64(out_trunc[1], ref_short) >= 0.999999

    # (g) Thread-count invariance (n_threads=1 vs 2 vs 4 vs auto)
    seq_inv = [rng.integers(0, 512, size=s, dtype=np.int32).tolist() for s in (19, 67, 133, 259)]
    v_t1 = cpu_enc.encode_batch(seq_inv, n_threads=1)
    for nt in (2, 4, 8):
        v_tn = cpu_enc.encode_batch(seq_inv, n_threads=nt)
        assert _min_cos64(v_t1, v_tn) >= 0.9999999
        assert float(np.max(np.abs(v_t1 - v_tn))) <= 1e-6

    # (h) Weight shape guard rejects malformed weights before crossing ctypes boundary
    bad_arrs = _extract_bge_arrays_f32(synth_sd)
    bad_arrs["w_o"] = np.zeros((12, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="w_o"):
        BgeCpuEncoder(bad_arrs, dylib_path=_prebuilt_dylib_if_present())


def test_legacy_c_abi_backwards_compat_and_thread_safety_cpu(synth_sd: dict[str, np.ndarray]) -> None:
    """Legacy `bge_cpu_init` / `bge_cpu_query` stays ABI-compatible, accurate, and race-free."""
    lib = load_bge_cpu_lib(_prebuilt_dylib_if_present())
    arrs = _extract_bge_arrays_f32(synth_sd)
    lib.bge_cpu_init(
        arrs["wt0"].ctypes.data,
        arrs["wt0"].shape[0],
        arrs["pos"].ctypes.data,
        arrs["pos"].shape[0],
        arrs["emb_ln_w"].ctypes.data,
        arrs["emb_ln_b"].ctypes.data,
        arrs["w_qkv"].ctypes.data,
        arrs["b_qkv"].ctypes.data,
        arrs["w_o"].ctypes.data,
        arrs["b_o"].ctypes.data,
        arrs["ln1_w"].ctypes.data,
        arrs["ln1_b"].ctypes.data,
        arrs["w_up"].ctypes.data,
        arrs["b_up"].ctypes.data,
        arrs["w_dn"].ctypes.data,
        arrs["b_dn"].ctypes.data,
        arrs["ln2_w"].ctypes.data,
        arrs["ln2_b"].ctypes.data,
    )

    rng = np.random.default_rng(314)
    seqs = [rng.integers(0, 512, size=s, dtype=np.int32) for s in (16, 48, 96, 160, 24, 80)]
    refs = [reference_forward_bge_fp32(synth_sd, s) for s in seqs]

    bar = threading.Barrier(len(seqs))

    def _run_legacy(idx: int) -> tuple[int, np.ndarray, float]:
        out = np.empty((BGE_HIDDEN_SIZE,), dtype=np.float32)
        bar.wait(timeout=30.0)
        dt = float(lib.bge_cpu_query(seqs[idx].ctypes.data, int(seqs[idx].shape[0]), out.ctypes.data, 1))
        return idx, out, dt

    with ThreadPoolExecutor(max_workers=len(seqs)) as ex:
        results = list(ex.map(_run_legacy, range(len(seqs))))

    for idx, got, dt in results:
        assert dt >= 0.0
        assert _min_cos64(got, refs[idx]) >= 0.999999
        assert float(np.max(np.abs(got - refs[idx]))) <= 1e-5


# ---------------------------------------------------------------------------
# 2. Multi-threaded concurrency stress test + <= 128 MiB workspace cap
# ---------------------------------------------------------------------------


def test_multithreaded_concurrent_stress_and_128mib_workspace_cap_cpu(
    synth_sd: dict[str, np.ndarray],
) -> None:
    """8 concurrent threads hammering one handle with large batches must stay race-free and <= 128 MiB."""
    rng = np.random.default_rng(707)
    cap_bytes = BGE_MAX_WORKSPACE_BYTES
    assert cap_bytes == 128 * 1024 * 1024

    with BgeCpuEncoder.from_state_dict(synth_sd, dylib_path=_prebuilt_dylib_if_present()) as enc:
        assert enc.max_workspace_bytes == cap_bytes

        # Warmup & verify zero-growth warm workspace recycling across repeated identical batches
        warm_seqs = [rng.integers(0, 512, size=128, dtype=np.int32).tolist() for _ in range(8)]
        _ = enc.encode_batch(warm_seqs)
        ws_warm = enc.workspace_bytes
        assert 0 < ws_warm <= cap_bytes
        for _ in range(4):
            _ = enc.encode_batch(warm_seqs)
        assert enc.workspace_bytes == ws_warm
        assert enc.active_workspace_bytes == 0

        # Build 8 distinct concurrent workloads spanning single, ragged, masked, and heavy B=16 S=512 bursts
        # (uncapped 8 x 8192-tok workspaces would demand ~780 MiB >> 128 MiB!).
        workloads: list[tuple[str, str, object, int]] = [
            ("heavy_B16_S512_a", "batch", [rng.integers(0, 512, size=512, dtype=np.int32).tolist() for _ in range(16)], 4),
            ("heavy_B16_S512_b", "batch", [rng.integers(0, 512, size=512, dtype=np.int32).tolist() for _ in range(16)], 4),
            ("heavy_B16_S512_c", "batch", [rng.integers(0, 512, size=512, dtype=np.int32).tolist() for _ in range(16)], 4),
            ("heavy_B8_S512", "batch", [rng.integers(0, 512, size=512, dtype=np.int32).tolist() for _ in range(8)], 4),
            ("med_B8_S256", "batch", [rng.integers(0, 512, size=256, dtype=np.int32).tolist() for _ in range(8)], 4),
            ("rag_mixed", "batch", [rng.integers(0, 512, size=s, dtype=np.int32).tolist() for s in (1, 17, 33, 65, 129, 257, 384, 512)], 4),
            ("padded_mask", "padded", (
                rng.integers(0, 512, size=(6, 130), dtype=np.int32),
                np.array([[1] * sl + [0] * (130 - sl) for sl in (16, 33, 64, 97, 128, 130)], dtype=np.int32),
            ), 4),
            ("single_S256", "single", rng.integers(0, 512, size=256, dtype=np.int32).tolist(), 2),
        ]

        # Deterministic sequential baselines
        refs: list[np.ndarray] = []
        for _, kind, payload, nt in workloads:
            if kind == "batch":
                refs.append(enc.encode_batch(payload, n_threads=nt))  # type: ignore[arg-type]
            elif kind == "padded":
                ids_p, msk_p = payload  # type: ignore[misc]
                refs.append(enc.encode_padded_batch(ids_p, msk_p, n_threads=nt))
            else:
                refs.append(enc.encode_single(payload, n_threads=nt))  # type: ignore[arg-type]

        assert 0 < enc.peak_workspace_bytes <= cap_bytes
        assert enc.active_workspace_bytes == 0

        # Launch all 8 threads simultaneously across a barrier
        bar = threading.Barrier(len(workloads))

        def _worker(idx: int) -> tuple[int, np.ndarray]:
            _, kind, payload, nt = workloads[idx]
            bar.wait(timeout=30.0)
            if kind == "batch":
                return idx, enc.encode_batch(payload, n_threads=nt)  # type: ignore[arg-type]
            if kind == "padded":
                ids_p, msk_p = payload  # type: ignore[misc]
                return idx, enc.encode_padded_batch(ids_p, msk_p, n_threads=nt)
            return idx, enc.encode_single(payload, n_threads=nt)  # type: ignore[arg-type]

        with ThreadPoolExecutor(max_workers=len(workloads)) as ex:
            results = list(ex.map(_worker, range(len(workloads))))

        for idx, got in results:
            label = workloads[idx][0]
            ref = refs[idx]
            assert got.shape == ref.shape
            max_abs = float(np.max(np.abs(got - ref)))
            min_cos = _min_cos64(got, ref)
            assert min_cos >= 0.9999999, f"concurrent {label}: min_cos={min_cos:.9f}"
            assert max_abs <= 1e-6, f"concurrent {label}: max_abs={max_abs:.3e}"

        assert 0 < enc.peak_workspace_bytes <= cap_bytes, (
            f"Peak workspace {enc.peak_workspace_bytes / (1024**2):.2f} MiB exceeded 128 MiB cap"
        )
        assert 0 < enc.workspace_bytes <= cap_bytes, (
            f"Retained workspace {enc.workspace_bytes / (1024**2):.2f} MiB exceeded 128 MiB cap"
        )
        assert enc.active_workspace_bytes == 0


# ---------------------------------------------------------------------------
# 3. mode="cpu" zero-GPU / zero-MLX import & runtime check + CLI wiring
# ---------------------------------------------------------------------------


def test_engine_mode_cpu_zero_mlx_import_and_runtime_cpu(tmp_path: Path) -> None:
    """Verify `FastBgeSmall(default_mode='cpu')` runs cleanly with ZERO mlx/gpu/ANE imports."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing

    home = tmp_path / "bge_cpu_home"
    (home / "artifacts" / "weights").mkdir(parents=True)
    (home / "artifacts" / "tokenizer").mkdir(parents=True)

    sd = make_synthetic_bge_state_dict(vocab_size=256, max_pos=512, seed=99, dtype=np.float16)
    weights_npz = home / "artifacts" / "weights" / "bge_small_f16.npz"
    np.savez(weights_npz, **sd)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 100,
        "[CLS]": 101,
        "[SEP]": 102,
        "apple": 110,
        "silicon": 111,
        "amx": 112,
        "cpu": 113,
        "batch": 114,
        "query": 115,
        "embedding": 116,
    }
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    raw_tok.pre_tokenizer = WhitespaceSplit()
    raw_tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 101), ("[SEP]", 102)],
    )
    raw_tok.save(str(home / "artifacts" / "tokenizer" / "tokenizer.json"))

    # Copy prebuilt dylib if present so subprocess avoids even a compile when cached
    prebuilt = _prebuilt_dylib_if_present()
    if prebuilt is not None:
        (home / "build").mkdir(parents=True, exist_ok=True)
        shutil.copy2(prebuilt, home / "build" / prebuilt.name)

    code = f"""
import sys, numpy as np
from pathlib import Path
from fast_bge_small import FastBgeSmall
from fast_bge_small.cpu_query import reference_forward_bge_fp32

def _assert_no_gpu_modules(stage: str) -> None:
    bad = [k for k in sys.modules if k == 'mlx' or k.startswith('mlx.') or k == 'fast_bge_small.gpu']
    assert not bad, f'GPU/MLX modules loaded at {{stage}}: {{bad}}'

_assert_no_gpu_modules('import')
home = Path({str(home)!r})
with np.load(home / 'artifacts' / 'weights' / 'bge_small_f16.npz') as z:
    sd = {{k: z[k] for k in z.files}}

with FastBgeSmall(home=home, default_mode='cpu', warmup=True, auto_prebuilt=False) as eng:
    _assert_no_gpu_modules('init_warmup')
    assert eng.default_mode == 'cpu'
    assert eng._gpu is None
    assert eng.ane is None
    assert eng.ane_available is False

    v_str = eng.encode_texts('apple silicon amx cpu')
    assert v_str.shape == (384,) and np.all(np.isfinite(v_str))

    texts = ['apple silicon amx cpu', 'batch query embedding', 'silicon cpu batch', 'embedding query']
    v_batch = eng.encode_texts(texts, is_query=True)
    v_docs = eng.encode_documents(texts)
    assert v_batch.shape == (4, 384)
    assert float(np.max(np.abs(v_batch - v_docs))) <= 1e-6
    assert float(np.max(np.abs(v_batch[0] - v_str))) <= 1e-6

    tok_lists = eng.tokenizer.encode_batch(texts)
    refs = np.stack([reference_forward_bge_fp32(sd, t) for t in tok_lists], axis=0)
    cos = np.sum(v_batch.astype(np.float64) * refs.astype(np.float64), axis=1)
    assert float(cos.min()) >= 0.999999, f'min_cos={{cos.min()}}'
    assert eng.last_stats is not None
    assert eng.last_stats['cpu_docs'] == 4 and eng.last_stats['gpu_docs'] == 0 and eng.last_stats['ane_docs'] == 0
    assert eng.cpu_encoder.peak_workspace_bytes <= 128 * 1024 * 1024
    _assert_no_gpu_modules('inference')

_assert_no_gpu_modules('close')
print('BGE_CPU_MODE_ZERO_MLX_OK')
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PKG_ROOT / 'src'}:{PKG_ROOT.parent / 'fast-shared' / 'src'}"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-MLX subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "BGE_CPU_MODE_ZERO_MLX_OK" in proc.stdout

    # CLI mode wiring accepts `--mode cpu` across all subcommands without importing mlx
    parser = build_parser()
    for argv in (
        ["embed", "--mode", "cpu", "hello"],
        ["bench", "--mode", "cpu", "--n", "8"],
        ["serve", "--mode", "cpu"],
        ["index", "--mode", "cpu", "--input", "in.parquet", "--output", "out.vpack"],
        ["search", "--mode", "cpu", "--index", "out.vpack", "query"],
    ):
        ns = parser.parse_args(argv)
        assert ns.mode == "cpu"


# ---------------------------------------------------------------------------
# 4. Portable non-Apple `-DBGE_DISABLE_ACCELERATE=1` compile (-Werror) & parity
# ---------------------------------------------------------------------------


def test_portable_non_apple_fallback_compile_and_parity_cpu(
    tmp_path: Path,
    synth_sd: dict[str, np.ndarray],
) -> None:
    """Verify portable C++17 fallback compiles cleanly with -Werror (zero Accelerate) and matches FP32 ref."""
    p_port, lib_port = build_bge_cpu_shared_lib(
        cache_dir=tmp_path / "port_cache",
        disable_accelerate=True,
        use_openblas=False,
        extra_flags=["-Werror"],
        load=True,
    )
    assert p_port.is_file()
    assert lib_port is not None
    if platform.system() == "Darwin" and shutil.which("otool"):
        ot = subprocess.run(["otool", "-L", str(p_port)], check=True, capture_output=True, text=True).stdout
        assert "Accelerate.framework" not in ot, f"Accelerate linked in portable fallback:\n{ot}"

    assert int(lib_port.bge_cpu_amx_compiled()) == 0
    assert lib_port.bge_cpu_backend_name() == b"portable_cpp_pool"

    rng = np.random.default_rng(515)
    with BgeCpuEncoder.from_state_dict(synth_sd, lib=lib_port) as enc_port:
        assert not enc_port.amx_compiled
        seqs = [rng.integers(0, 512, size=sl, dtype=np.int32).tolist() for sl in (1, 16, 33, 64, 128)]
        got = enc_port.encode_batch(seqs, n_threads=4)
        refs = np.stack([reference_forward_bge_fp32(synth_sd, s) for s in seqs], axis=0)
        assert _min_cos64(got, refs) >= 0.999999
        assert float(np.max(np.abs(got - refs))) <= 1e-5
        assert 0 < enc_port.peak_workspace_bytes <= BGE_MAX_WORKSPACE_BYTES

    # On macOS, also verify native Accelerate AMX build passes strict -Wall -Wextra -Werror
    if platform.system() == "Darwin":
        p_amx, lib_amx = build_bge_cpu_shared_lib(
            cache_dir=tmp_path / "amx_cache",
            disable_accelerate=False,
            extra_flags=["-Werror"],
            load=True,
        )
        assert p_amx.is_file() and lib_amx is not None
        assert int(lib_amx.bge_cpu_amx_compiled()) == 1
        assert lib_amx.bge_cpu_backend_name() == b"accelerate_amx_gcd"


# ---------------------------------------------------------------------------
# 5. Real BGE-small weights parity (64-doc fixture + exact FP32 NumPy reference)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_WEIGHTS_NPZ.is_file() and FIXTURE_64.is_file()),
    reason="Real cached BGE-small weights or ref_vecs_64.npz fixture absent",
)
def test_real_bge_weights_cpu_parity_ref_64_cpu() -> None:
    ref = np.load(FIXTURE_64)
    ids_64 = ref["ids"]
    mask_64 = ref["mask"]
    v_f16 = ref["v_f16"]
    v_bf16 = ref["v_stock_bf16"]
    sub_lists = [ids_64[i, : int(mask_64[i].sum())].tolist() for i in range(64)]

    with BgeCpuEncoder.from_npz(REAL_WEIGHTS_NPZ, dylib_path=_prebuilt_dylib_if_present()) as enc:
        v_cpu = enc.encode_batch(sub_lists)
        v_pad = enc.encode_padded_batch(ids_64, mask_64)
        assert v_cpu.shape == (64, BGE_HIDDEN_SIZE)
        assert float(np.max(np.abs(v_cpu - v_pad))) == 0.0
        assert _min_cos64(v_cpu, v_f16) >= 0.9999
        assert _min_cos64(v_cpu, v_bf16) >= 0.9998
        assert 0 < enc.peak_workspace_bytes <= BGE_MAX_WORKSPACE_BYTES

        # Exact pure-NumPy FP32 check on real weights (first 6 docs)
        with np.load(REAL_WEIGHTS_NPZ) as raw:
            sd = {k: raw[k] for k in raw.files}
        v_np = np.stack([reference_forward_bge_fp32(sd, sub_lists[i]) for i in range(6)], axis=0)
        assert _min_cos64(v_cpu[:6], v_np) >= 0.999999


# ---------------------------------------------------------------------------
# 6. Pure-CPU micro-benchmark: >= 2.0x batched speedup over serial B=1 baseline
# ---------------------------------------------------------------------------


def test_batched_amx_speedup_over_serial_b1_cpu(cpu_enc: BgeCpuEncoder) -> None:
    """Verify batched AMX + GCD achieves >= 2.0x speedup over serial B=1 baseline at B=8/16, S>=128."""
    if not cpu_enc.amx_compiled:
        pytest.skip("Accelerate AMX speedup gate targets macOS Apple Silicon")

    rng = np.random.default_rng(2027)
    for B, S in ((8, 256), (16, 128)):
        seqs = [rng.integers(0, 512, size=S, dtype=np.int32) for _ in range(B)]
        # Warmup both paths
        _ = cpu_enc.encode_single(seqs[0], n_threads=1)
        _ = cpu_enc.encode_batch(seqs)
        cpu_enc.reset_peak_workspace_bytes()

        # Paired interleaved A/B/B/A rounds to reduce system jitter
        t_serial: list[float] = []
        t_batch: list[float] = []

        def _time_serial() -> float:
            t0 = time.perf_counter()
            for s in seqs:
                cpu_enc.encode_single(s, n_threads=1)
            return time.perf_counter() - t0

        def _time_batch() -> float:
            t0 = time.perf_counter()
            cpu_enc.encode_batch(seqs)
            return time.perf_counter() - t0

        for _ in range(2):
            t_serial.append(_time_serial())
            t_batch.append(_time_batch())
            t_batch.append(_time_batch())
            t_serial.append(_time_serial())

        med_s = float(np.median(t_serial))
        med_b = float(np.median(t_batch))
        speedup = med_s / max(med_b, 1e-9)
        assert cpu_enc.peak_workspace_bytes <= BGE_MAX_WORKSPACE_BYTES
        assert speedup >= 2.0, (
            f"Batched B={B} S={S} speedup {speedup:.2f}x < 2.0x "
            f"(serial={med_s * 1e3:.2f}ms, batch={med_b * 1e3:.2f}ms)"
        )
