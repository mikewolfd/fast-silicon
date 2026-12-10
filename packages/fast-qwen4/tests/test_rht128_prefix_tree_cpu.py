"""Pure-CPU unit, edge-case, PrefixTree/PrefixDiskStore, and rolling-engine tests for RHT-128 resting GDN snapshots (`fs-u342` Part B)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen4.model as q4_model
from fast_qwen4 import (
    DeltaSlotCache,
    DeltaSlotSnapshot,
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Cache,
    Qwen4Config,
    Qwen4Tokenizer,
    RollingDeltaSlotCache,
)
from fast_qwen4.model import (
    RESTING_GDN_CODEC_RHT128,
    resolve_resting_gdn_codec,
    restore_cache_prefix,
    snapshot_cache_prefix,
    snapshot_nbytes,
)
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key, payload_nbytes

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(41)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _snr_db(ref: np.ndarray, got: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    e = r - np.asarray(got, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum(e * e))
    if err == 0.0:
        return float("inf")
    if sig == 0.0:
        return float("-inf")
    return 10.0 * float(np.log10(sig / err))


def _make_heavy_tail_state(rng: np.random.Generator, shape: tuple[int, ...], *, crest: float = 5.5) -> np.ndarray:
    """Synthetic realistic heavy-tailed GDN state matching live Student-t / channel-outlier regimes."""
    base = rng.standard_t(df=4.5, size=shape).astype(np.float32) * np.float32(0.18)
    # Inject a few hot key channels to mirror live DeltaNet key outliers
    dk = shape[-1]
    if dk >= 16:
        hot_cols = [3, 19, dk - 7]
        for col in hot_cols:
            base[..., col] *= np.float32(crest * 0.65)
    return np.ascontiguousarray(base, dtype=np.float32)


def test_rht128_codec_selector_and_30layer_shrink_and_prefix_tree_capacity_cpu() -> None:
    """Verify Qwen4-35B 30-layer GDN resting snapshots shrink 60 MiB -> <= 18.5 MiB (>= 3.2x) and hold >= 14 branches in 256 MiB."""
    # Verify module exports and codec selector validation (`auto` stays opt-in `"none"` fail-closed)
    assert Path(q4_model.__file__).name == "model.py"
    assert resolve_resting_gdn_codec("auto") == "none"
    assert resolve_resting_gdn_codec(True) == RESTING_GDN_CODEC_RHT128
    assert resolve_resting_gdn_codec("rht128") == RESTING_GDN_CODEC_RHT128
    assert resolve_resting_gdn_codec(RESTING_GDN_CODEC_RHT128) == RESTING_GDN_CODEC_RHT128
    assert resolve_resting_gdn_codec(False) == "none"
    assert resolve_resting_gdn_codec("none") == "none"
    assert resolve_resting_gdn_codec("raw") == "none"
    assert resolve_resting_gdn_codec("fp32") == "none"
    for bad in ("bogus", "", 123, 1.5, None):
        with pytest.raises(ValueError):
            resolve_resting_gdn_codec(bad)  # type: ignore[arg-type]

    rng = np.random.default_rng(123)
    n_gdn_layers = 30
    hv, dv, dk = 32, 128, 128
    conv_depth, channels = 3, 8192

    # Build a 30-layer Qwen4-35B-shaped GDN cache (single slot, active FP32)
    layers: list[RollingDeltaSlotCache] = []
    ref_states: dict[int, np.ndarray] = {}
    ref_convs: dict[int, np.ndarray] = {}
    for li in range(n_gdn_layers):
        c = RollingDeltaSlotCache(
            1,
            conv_depth,
            channels,
            hv,
            dv,
            dk,
            state_mode="fp32",
            conv_dtype=mx.bfloat16,
            layer_idx=li,
            resting_snapshot_codec="auto",
        )
        st_np = _make_heavy_tail_state(rng, (1, hv, dv, dk), crest=5.5)
        cv_np = (rng.standard_normal((1, conv_depth, channels)).astype(np.float32) * 0.25)
        c.rec_state = mx.array(st_np)
        c.conv_state = mx.array(cv_np).astype(mx.bfloat16)
        mx.eval(c.rec_state, c.conv_state)
        ref_states[li] = st_np
        ref_convs[li] = np.array(c.conv_state.astype(mx.float32), dtype=np.float32)
        layers.append(c)

    q4_cache = Qwen4Cache(layers=layers, ple_states={})
    snap_raw = snapshot_cache_prefix(q4_cache, 0, compress_gdn_state=False)
    snap_cmp = snapshot_cache_prefix(q4_cache, 0, compress_gdn_state=True)

    raw_bytes = snapshot_nbytes(snap_raw)
    cmp_bytes = snapshot_nbytes(snap_cmp)
    assert raw_bytes == payload_nbytes(snap_raw)
    assert cmp_bytes == payload_nbytes(snap_cmp)

    # 30 * (2 MiB rec + 48 KiB conv) = 61.406 MiB raw -> <= 18.5 MiB compressed (>= 3.2x shrink)
    raw_rec_bytes = sum(int(s.rec.nbytes) for s in snap_raw["gdn"].values())
    cmp_rec_bytes = sum(
        sum(int(p.nbytes) for p in s.rec) if isinstance(s.rec, tuple) else int(s.rec.nbytes)
        for s in snap_cmp["gdn"].values()
    )
    assert raw_rec_bytes == 60 * (1 << 20)
    assert cmp_rec_bytes <= int(17.5 * (1 << 20))
    assert cmp_bytes <= int(18.5 * (1 << 20))
    assert (raw_bytes / cmp_bytes) >= 3.2
    assert (raw_rec_bytes / cmp_rec_bytes) >= 3.5

    # Layer 0 uses FP16 passthrough; layers 1..29 use RHT-128 with read-only NumPy payloads
    assert snap_cmp["gdn"][0].kind == "gdn_fp16"
    assert snap_cmp["gdn"][0].is_compressed
    assert isinstance(snap_cmp["gdn"][0].rec, np.ndarray)
    assert snap_cmp["gdn"][0].rec.flags.writeable is False
    assert len(snap_cmp["gdn"][0].arrays()) == 1  # conv mx.array only

    for li in range(1, n_gdn_layers):
        gs = snap_cmp["gdn"][li]
        assert gs.kind == "gdn_rht128"
        assert gs.is_compressed
        assert isinstance(gs.rec, tuple) and len(gs.rec) == 2
        assert gs.rec[0].flags.writeable is False and gs.rec[1].flags.writeable is False
        assert gs.codec_meta is not None and len(gs.codec_meta) == 2
        assert len(gs.arrays()) == 1  # conv mx.array only

    # PrefixTree 256 MiB budget capacity: 4 raw branches vs >= 14 compressed branches
    budget = 256 << 20
    tree_raw = PrefixTree(chunk_tokens=256, byte_budget=budget)
    tree_cmp = PrefixTree(chunk_tokens=256, byte_budget=budget)
    for b_idx in range(14):
        toks = [b_idx * 1000 + t for t in range(256)]
        k_r = tree_raw.insert(parent=None, depth=1, tokens=toks, chunk=())
        assert k_r is not None
        tree_raw.attach_snapshot(k_r, snap_raw)
        k_c = tree_cmp.insert(parent=None, depth=1, tokens=toks, chunk=())
        assert k_c is not None
        assert tree_cmp.attach_snapshot(k_c, snap_cmp)
    assert tree_raw.snapshot_count == 4
    assert tree_cmp.snapshot_count == 14
    assert tree_cmp.bytes_held <= budget
    assert (tree_cmp.snapshot_count / tree_raw.snapshot_count) >= 3.2

    # Restore compressed snapshot into fresh FP32 cache and verify every layer SNR & active FP32 dtype
    dst_layers = [
        RollingDeltaSlotCache(
            2, conv_depth, channels, hv, dv, dk, state_mode="fp32", conv_dtype=mx.bfloat16, layer_idx=li
        )
        for li in range(n_gdn_layers)
    ]
    dst_cache = Qwen4Cache(layers=dst_layers, ple_states={})
    restore_cache_prefix(dst_cache, 1, snap_cmp)
    mx.eval(*(lc.rec_state for lc in dst_layers), *(lc.conv_state for lc in dst_layers))

    for li, lc in enumerate(dst_layers):
        assert lc.rec_state is not None and lc.rec_state.dtype == mx.float32
        got_rec = np.array(lc.rec_state[1:2], dtype=np.float32)
        got_conv = np.array(lc.conv_state[1:2].astype(mx.float32), dtype=np.float32)
        assert np.array_equal(got_conv, ref_convs[li])
        snr = _snr_db(ref_states[li], got_rec)
        if li == 0:
            assert snr >= 70.0, f"Layer 0 FP16 passthrough SNR too low: {snr:.2f} dB"
        else:
            assert snr >= 45.0, f"Layer {li} RHT-128 SNR too low: {snr:.2f} dB"
        # Untouched slot 0 remains exact zeros
        assert float(mx.max(mx.abs(lc.rec_state[0]))) == 0.0
        # Active source cache remained 100% unmodified
        assert np.array_equal(np.array(layers[li].rec_state, dtype=np.float32), ref_states[li])


def test_rht128_adaptive_fallback_nonfinite_and_edge_cases_cpu() -> None:
    """Verify adaptive <min_snr_db FP16 fallback, NaN/Inf/FP16-overflow FP32 fallback, non-128 Dk, None/empty, and aliasing."""
    rng = np.random.default_rng(77)

    # 1. Adaptive <min_snr_db fallback (force min_snr_db=60.0 -> RHT-128 ~45.5 dB < 60 -> falls back to gdn_fp16 ~74 dB!)
    c_adapt = RollingDeltaSlotCache(1, 3, 64, 4, 32, 128, state_mode="fp32", layer_idx=5)
    st = _make_heavy_tail_state(rng, (1, 4, 32, 128))
    c_adapt.rec_state = mx.array(st)
    mx.eval(c_adapt.rec_state, c_adapt.conv_state)
    snap_hi = c_adapt.snapshot_slot(0, compress_gdn_state=True, min_snr_db=60.0)
    assert snap_hi.kind == "gdn_fp16"
    c_dst = RollingDeltaSlotCache(1, 3, 64, 4, 32, 128, state_mode="fp32", layer_idx=5)
    c_dst.restore_slot(0, snap_hi)
    mx.eval(c_dst.rec_state)
    assert _snr_db(st, np.array(c_dst.rec_state, dtype=np.float32)) >= 70.0

    # 2. NaN / +Inf / -Inf / FP16-overflow fall back bit-exact to raw FP32 (`gdn_raw`)
    for tag, mut_val in (("nan", np.float32("nan")), ("inf", np.float32("inf")), ("ninf", np.float32("-inf")), ("ovf", np.float32(1e20))):
        bad = st.copy()
        bad[0, 1, 5, 17] = mut_val
        c_adapt.rec_state = mx.array(bad)
        mx.eval(c_adapt.rec_state)
        sn = c_adapt.snapshot_slot(0, compress_gdn_state=True)
        assert sn.kind == "gdn_raw", f"Expected raw FP32 fallback for {tag}, got {sn.kind}"
        assert isinstance(sn.rec, mx.array) and sn.rec.dtype == mx.float32
        c_dst.restore_slot(0, sn)
        mx.eval(c_dst.rec_state)
        got = np.array(c_dst.rec_state, dtype=np.float32)
        assert np.array_equal(got, bad, equal_nan=True), f"Bit-exact FP32 fallback failed for {tag}"

    # 3. Non-128 Dk stays raw FP32; Dk=256 (multiple of 128) compresses cleanly
    for dk_non128 in (32, 64, 96, 192):
        c_small = RollingDeltaSlotCache(1, 3, 64, 2, 16, dk_non128, state_mode="fp32", layer_idx=2)
        x_s = rng.standard_normal((1, 2, 16, dk_non128)).astype(np.float32)
        c_small.rec_state = mx.array(x_s)
        mx.eval(c_small.rec_state, c_small.conv_state)
        sn_s = c_small.snapshot_slot(0, compress_gdn_state=True)
        assert sn_s.kind == "gdn_raw"
        assert isinstance(sn_s.rec, mx.array) and sn_s.rec.dtype == mx.float32
        assert np.array_equal(np.array(sn_s.rec, dtype=np.float32), x_s)

    c_256 = RollingDeltaSlotCache(1, 3, 64, 2, 16, 256, state_mode="fp32", layer_idx=2)
    x_256 = _make_heavy_tail_state(rng, (1, 2, 16, 256))
    c_256.rec_state = mx.array(x_256)
    mx.eval(c_256.rec_state, c_256.conv_state)
    sn_256 = c_256.snapshot_slot(0, compress_gdn_state=True)
    assert sn_256.kind == "gdn_rht128"
    c_256_dst = RollingDeltaSlotCache(1, 3, 64, 2, 16, 256, state_mode="fp32", layer_idx=2)
    c_256_dst.restore_slot(0, sn_256)
    mx.eval(c_256_dst.rec_state)
    assert _snr_db(x_256, np.array(c_256_dst.rec_state, dtype=np.float32)) >= 45.0

    # 4. Transposed / non-contiguous rec_state encodes without scrambling elements
    c_nc = RollingDeltaSlotCache(1, 3, 64, 2, 128, 128, state_mode="fp32", layer_idx=3)
    x_orig = _make_heavy_tail_state(rng, (1, 2, 128, 128))
    # Build a transposed view whose logical values equal x_orig
    x_t_src = mx.array(np.swapaxes(x_orig, -1, -2).copy())
    mx.eval(x_t_src)
    c_nc.rec_state = mx.swapaxes(x_t_src, -1, -2)  # non-contiguous view!
    sn_nc = c_nc.snapshot_slot(0, compress_gdn_state=True)
    assert sn_nc.kind == "gdn_rht128"
    c_nc_dst = RollingDeltaSlotCache(1, 3, 64, 2, 128, 128, state_mode="fp32", layer_idx=3)
    c_nc_dst.restore_slot(0, sn_nc)
    mx.eval(c_nc_dst.rec_state)
    assert _snr_db(x_orig, np.array(c_nc_dst.rec_state, dtype=np.float32)) >= 45.0

    # 5. Empty / None DeltaSlotCache states and conv=None edge cases
    c_empty = Qwen4Cache(
        layers=[
            DeltaSlotCache("fp32", conv_state=None, rec_state=None, layer_idx=0),
            DeltaSlotCache("fp32", conv_state=None, rec_state=mx.array(st), layer_idx=1),
        ],
        ple_states={},
    )
    sn_emp = snapshot_cache_prefix(c_empty, 0, compress_gdn_state=True)
    assert sn_emp["gdn"][0][0] == "delta_b1" and sn_emp["gdn"][0][3] is None
    assert isinstance(sn_emp["gdn"][1], DeltaSlotSnapshot)
    assert sn_emp["gdn"][1].kind == "gdn_rht128"
    assert sn_emp["gdn"][1].conv is None
    assert sn_emp["gdn"][1].arrays() == []
    assert sn_emp["gdn"][1].nbytes == int(sn_emp["gdn"][1].rec[0].nbytes) + int(sn_emp["gdn"][1].rec[1].nbytes)
    c_empty_dst = Qwen4Cache(
        layers=[DeltaSlotCache("fp32", layer_idx=0), DeltaSlotCache("fp32", layer_idx=1)],
        ple_states={},
    )
    restore_cache_prefix(c_empty_dst, 0, sn_emp)
    assert c_empty_dst.layers[0].conv_state is None and c_empty_dst.layers[0].rec_state is None
    assert c_empty_dst.layers[1].conv_state is None
    assert c_empty_dst.layers[1].rec_state is not None and c_empty_dst.layers[1].rec_state.dtype == mx.float32
    mx.eval(c_empty_dst.layers[1].rec_state)
    assert _snr_db(st, np.array(c_empty_dst.layers[1].rec_state, dtype=np.float32)) >= 45.0

    # 6. extract_b1_cache ALWAYS returns active uncompressed FP32 state (0.0 ULP)
    c_b1 = RollingDeltaSlotCache(2, 3, 64, 4, 32, 128, state_mode="fp32", layer_idx=4, resting_snapshot_codec=True)
    c_b1.rec_state[1] = mx.array(st[0])
    mx.eval(c_b1.rec_state, c_b1.conv_state)
    b1_cache = c_b1.extract_b1_cache(1)
    assert isinstance(b1_cache, DeltaSlotCache)
    assert isinstance(b1_cache.rec_state, mx.array) and b1_cache.rec_state.dtype == mx.float32
    mx.eval(b1_cache.rec_state)
    assert np.array_equal(np.array(b1_cache.rec_state, dtype=np.float32), st)


def test_rht128_legacy_compat_attach_shared_and_fail_closed_validation_cpu() -> None:
    """Verify legacy raw FP32 restore, attach_shared_prefix 1-shot decode, non-FP32 modes, and fail-closed errors."""
    rng = np.random.default_rng(99)
    hv, dv, dk = 4, 32, 128
    st0 = _make_heavy_tail_state(rng, (1, hv, dv, dk))
    st1 = _make_heavy_tail_state(rng, (1, hv, dv, dk))
    cv = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(cv)

    # 1. Legacy 3-arg DeltaSlotSnapshot("gdn_raw", conv, rec_f32) restores bit-exact
    legacy_snap = DeltaSlotSnapshot("gdn_raw", cv, mx.array(st1))
    assert legacy_snap.codec_meta is None and not legacy_snap.is_compressed
    rc = RollingDeltaSlotCache(2, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=1)
    rc.restore_slot(1, legacy_snap)
    mx.eval(rc.rec_state, rc.conv_state)
    assert np.array_equal(np.array(rc.rec_state[1:2], dtype=np.float32), st1)

    # 2. attach_shared_prefix broadcasts compressed Layer-0 FP16 + Layer-1 RHT-128 across B=4 slots
    src_cache = Qwen4Cache(
        layers=[
            RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=0),
            RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=1),
        ],
        ple_states={},
    )
    src_cache.layers[0].rec_state = mx.array(st0)
    src_cache.layers[0].conv_state = cv
    src_cache.layers[1].rec_state = mx.array(st1)
    src_cache.layers[1].conv_state = cv
    mx.eval(src_cache.layers[0].rec_state, src_cache.layers[1].rec_state)
    snap_cmp = snapshot_cache_prefix(src_cache, 0, compress_gdn_state=True)
    assert snap_cmp["gdn"][0].kind == "gdn_fp16"
    assert snap_cmp["gdn"][1].kind == "gdn_rht128"

    dst_b4 = Qwen4Cache(
        layers=[
            RollingDeltaSlotCache(4, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=0),
            RollingDeltaSlotCache(4, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=1),
        ],
        ple_states={},
    )
    dst_b4.attach_shared_prefix(snap_cmp)
    mx.eval(dst_b4.layers[0].rec_state, dst_b4.layers[1].rec_state)
    for s in range(4):
        assert _snr_db(st0, np.array(dst_b4.layers[0].rec_state[s : s + 1], dtype=np.float32)) >= 70.0
        assert _snr_db(st1, np.array(dst_b4.layers[1].rec_state[s : s + 1], dtype=np.float32)) >= 45.0

    # Also test attach_shared_prefix into B=1 DeltaSlotCache
    dst_b1 = Qwen4Cache(layers=[DeltaSlotCache("fp32", layer_idx=0), DeltaSlotCache("fp32", layer_idx=1)], ple_states={})
    dst_b1.attach_shared_prefix(snap_cmp)
    mx.eval(dst_b1.layers[0].rec_state, dst_b1.layers[1].rec_state)
    assert _snr_db(st0, np.array(dst_b1.layers[0].rec_state, dtype=np.float32)) >= 70.0
    assert _snr_db(st1, np.array(dst_b1.layers[1].rec_state, dtype=np.float32)) >= 45.0

    # 3. Non-FP32 modes stay untouched and reject compressed FP32 snapshots fail-closed
    for mode in ("bf16", "int8_blk32", "int8_ef4"):
        c_m = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode=mode, layer_idx=1)
        sn_m = c_m.snapshot_slot(0, compress_gdn_state=True)
        assert not sn_m.is_compressed
        with pytest.raises(ValueError):
            c_m.restore_slot(0, snap_cmp["gdn"][1])
        with pytest.raises(ValueError):
            c_m.restore_slot(0, snap_cmp["gdn"][0])

    # 4. Corrupt / mismatched snapshots fail closed without mutating existing slot state
    before = np.array(rc.rec_state[1:2], dtype=np.float32).copy()
    bad_snaps = [
        DeltaSlotSnapshot("gdn_rht128", cv, (np.zeros((1, hv, dv, dk), dtype=np.float32), np.zeros((1, hv, dv, dk // 32), dtype=np.uint16)), codec_meta=(1, 32)),  # wrong codes dtype
        DeltaSlotSnapshot("gdn_rht128", cv, (np.zeros((1, hv, dv, dk), dtype=np.int8), np.zeros((1, hv, dv, dk // 32), dtype=np.float32)), codec_meta=(1, 32)),  # wrong scales dtype
        DeltaSlotSnapshot("gdn_rht128", cv, (np.zeros((1, hv, dv, dk), dtype=np.int8), np.zeros((1, hv, dv, dk // 32), dtype=np.uint16)), codec_meta=None),  # missing meta
        DeltaSlotSnapshot("gdn_rht128", cv, (np.zeros((1, hv, dv, dk), dtype=np.int8), np.zeros((1, hv, dv, dk // 32), dtype=np.uint16)), codec_meta=(True, 32)),  # bool seed
        DeltaSlotSnapshot("gdn_rht128", cv, (np.zeros((1, hv, dv, dk), dtype=np.int8), np.zeros((1, hv, dv, 1), dtype=np.uint16)), codec_meta=(1, 32)),  # bad scales shape
        DeltaSlotSnapshot("gdn_fp16", cv, np.zeros((1, hv, dv, dk), dtype=np.float32)),  # wrong fp16 dtype
        DeltaSlotSnapshot("gdn_fp16", cv, np.zeros((1, hv, dv - 1, dk), dtype=np.uint16)),  # wrong shape
    ]
    for bsn in bad_snaps:
        with pytest.raises(ValueError):
            rc.restore_slot(1, bsn)
    mx.eval(rc.rec_state)
    assert np.array_equal(np.array(rc.rec_state[1:2], dtype=np.float32), before)

    # Verify per-layer resting_snapshot_codec=True is honored by Qwen4Cache.snapshot_slot(0) when compress_gdn_state=None
    c_optin = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2, resting_snapshot_codec=True)
    c_optin.rec_state = mx.array(st1)
    c_optin.conv_state = cv
    mx.eval(c_optin.rec_state, c_optin.conv_state)
    sn_optin = snapshot_cache_prefix(Qwen4Cache(layers=[c_optin], ple_states={}), 0)
    assert sn_optin["gdn"][0].kind == "gdn_fp16"  # layer index 0 in Qwen4Cache -> Layer-0 FP16 guard
    sn_optin_direct = c_optin.snapshot_slot(0)
    assert sn_optin_direct.kind == "gdn_rht128"  # direct cache uses layer_idx=2 -> RHT-128

    # Non-contiguous float16 scales & FP16 payloads decode cleanly (no NumPy view stride error)
    nc_scales = np.asfortranarray(sn_optin_direct.rec[1].view(np.float16))
    sn_nc_scales = DeltaSlotSnapshot("gdn_rht128", cv, (sn_optin_direct.rec[0], nc_scales), codec_meta=sn_optin_direct.codec_meta)
    rc_nc = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
    rc_nc.restore_slot(0, sn_nc_scales)
    mx.eval(rc_nc.rec_state)
    assert _snr_db(st1, np.array(rc_nc.rec_state, dtype=np.float32)) >= 45.0

    nc_f16 = np.asfortranarray(sn_optin["gdn"][0].rec.view(np.float16))
    sn_nc_f16 = DeltaSlotSnapshot("gdn_fp16", cv, nc_f16)
    rc_nc.restore_slot(0, sn_nc_f16)
    mx.eval(rc_nc.rec_state)
    assert _snr_db(st1, np.array(rc_nc.rec_state, dtype=np.float32)) >= 70.0

    # Unknown DeltaSlotSnapshot kind rejected fail-closed on DeltaSlotCache restore & attach_shared_prefix
    bad_kind_snap = {"gdn": {0: DeltaSlotSnapshot("gdn_unknown", cv, mx.array(st1))}, "qsa": {}, "ple": {}}
    with pytest.raises(ValueError):
        dst_b1.restore_slot(0, bad_kind_snap)
    with pytest.raises(ValueError):
        dst_b1.attach_shared_prefix(bad_kind_snap)

    # Out-of-range slot_id rejected fail-closed on DeltaSlotCache snapshot
    with pytest.raises(ValueError):
        snapshot_cache_prefix(dst_b1, 1, compress_gdn_state=False)

    # Bool slot_id / layer_idx rejected fail-closed
    with pytest.raises(ValueError):
        rc.snapshot_slot(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, layer_idx=True)  # type: ignore[arg-type]


def test_rht128_compressed_delta_snapshot_prefix_disk_roundtrip_cpu(tmp_path: Path) -> None:
    """Verify RAM-compressed DeltaSlotSnapshot round-trips cleanly through PrefixDiskStore (.pfxs) with zero double-encoding."""
    rng = np.random.default_rng(303)
    hv, dv, dk = 8, 64, 128
    layers = [
        RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=li)
        for li in range(4)
    ]
    refs = {}
    for li, lc in enumerate(layers):
        arr = _make_heavy_tail_state(rng, (1, hv, dv, dk))
        lc.rec_state = mx.array(arr)
        lc.conv_state = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(lc.rec_state, lc.conv_state)
        refs[li] = arr

    cache = Qwen4Cache(layers=layers, ple_states={})
    snap_cmp = snapshot_cache_prefix(cache, 0, compress_gdn_state=True)
    snap_raw = snapshot_cache_prefix(cache, 0, compress_gdn_state=False)

    for disk_codec in ("none", "rht128_vint8_g32_fp16"):
        ds = PrefixDiskStore(
            tmp_path / f"disk_{disk_codec}",
            min_disk_tokens=1024,
            pin_session=True,
            snapshot_codec=disk_codec,
        )
        toks = list(range(100, 356))
        key_cmp = chain_key(ROOT_KEY, toks)
        assert ds.put_snapshot(
            chain_key=key_cmp, depth=4, chunk_tokens=256, tokens=toks, snapshot=snap_cmp, pin_session=True
        )
        # Already-compressed RAM DeltaSlotSnapshots should NOT be double-encoded by PrefixDiskStore!
        assert ds.statetier_encoded_tensors == 0
        reloaded = ds.get_snapshot(key_cmp, expected_depth=4)
        assert reloaded is not None
        assert reloaded["gdn"][0].kind == "gdn_fp16"
        for li in (1, 2, 3):
            assert reloaded["gdn"][li].kind == "gdn_rht128"
            assert reloaded["gdn"][li].codec_meta == snap_cmp["gdn"][li].codec_meta

        dst_layers = [
            RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=li)
            for li in range(4)
        ]
        restore_cache_prefix(Qwen4Cache(layers=dst_layers, ple_states={}), 0, reloaded)
        mx.eval(*(lc.rec_state for lc in dst_layers))
        for li, lc in enumerate(dst_layers):
            snr = _snr_db(refs[li], np.array(lc.rec_state, dtype=np.float32))
            assert snr >= (70.0 if li == 0 else 45.0)

        # Verify disk file size for RAM-compressed snapshot is >= 3.0x smaller than raw FP32 snapshot
        key_raw = chain_key(ROOT_KEY, [t + 500 for t in toks])
        ds_raw = PrefixDiskStore(
            tmp_path / f"disk_raw_{disk_codec}",
            min_disk_tokens=1024,
            pin_session=True,
            snapshot_codec="none",
        )
        assert ds_raw.put_snapshot(
            chain_key=key_raw, depth=4, chunk_tokens=256, tokens=[t + 500 for t in toks], snapshot=snap_raw, pin_session=True
        )
        assert ds_raw.written_bytes / ds.written_bytes >= 3.0


def test_rht128_rolling_engine_dk128_prefix_tree_parity_and_shrink_cpu(
    monkeypatch: pytest.MonkeyPatch,
    toy_dir: Path,  # noqa: F811
) -> None:
    """End-to-end FastQwen4RollingEngine with Dk=128 GDN layers verifies opt-in RAM shrink & 0 greedy flips on branch resume."""
    from fast_qwen4 import Qwen4LanguageModel

    tok = Qwen4Tokenizer(toy_dir)
    cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=tok.mapped_vocab_size,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=128,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    mx.random.seed(111)
    model_128 = Qwen4LanguageModel(cfg)
    mx.eval(model_128.parameters())

    shared = [((i * 11 + 5) % (tok.mapped_vocab_size - 4)) + 2 for i in range(256)]
    docs = [shared + [3 + j, 4 + j, 5 + j, 6 + j] for j in range(4)]

    with FastQwen4Engine(
        model=model_128, tokenizer=tok, prefill_chunk_size=128, gdn_state_mode="fp32"
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        # 1. Default auto stays lossless raw FP32 ("gdn_raw")
        warm_raw = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=16 << 20, ple_cache_bytes=0
        )
        assert warm_raw.prefix_tree is not None
        r_cold = cold.generate_batch(docs, max_tokens=8, loop_abort=False)
        r_warm_raw = warm_raw.generate_batch(docs, max_tokens=8, loop_abort=False)
        match_raw = warm_raw.prefix_tree.match(shared, limit=256, needs_snapshot=True)
        assert match_raw.snapshot is not None
        for li in (0, 1, 2):
            assert match_raw.snapshot["gdn"][li].kind == "gdn_raw"
        for idx in range(len(docs)):
            assert r_warm_raw.items[idx].token_ids == r_cold.items[idx].token_ids

        # 2. Opt-in RHT-128 resting compression shrinks Layer 0 (FP16) & Layers 1..2 (RHT-128) in PrefixTree
        monkeypatch.setattr(q4_model, "_AUTO_RESTING_GDN_CODEC", RESTING_GDN_CODEC_RHT128)
        warm = FastQwen4RollingEngine(
            engine, b_slots=2, gdn_state_mode="fp32", prefix_budget_bytes=16 << 20, ple_cache_bytes=0
        )
        assert warm.prefix_tree is not None

        r_warm = warm.generate_batch(docs, max_tokens=8, loop_abort=False)
        assert r_warm.stats["prefix_published"] == 1
        assert r_warm.stats["prefix_hits"] == 2

        match = warm.prefix_tree.match(shared, limit=256, needs_snapshot=True)
        assert match.snapshot is not None
        gdn_snaps = match.snapshot["gdn"]
        assert gdn_snaps[0].kind == "gdn_fp16"
        assert gdn_snaps[1].kind == "gdn_rht128"
        assert gdn_snaps[2].kind == "gdn_rht128"
        # Compare resting GDN byte footprint vs uncompressed FP32 baseline
        raw_gdn_bytes = 3 * (2 * 32 * 128 * 4)
        cmp_gdn_rec_bytes = sum(
            sum(int(p.nbytes) for p in s.rec) if isinstance(s.rec, tuple) else int(s.rec.nbytes)
            for s in gdn_snaps.values()
        )
        assert raw_gdn_bytes / cmp_gdn_rec_bytes >= 2.8
        assert warm.prefix_tree.bytes_held < warm_raw.prefix_tree.bytes_held

        for idx in range(len(docs)):
            assert r_warm.items[idx].token_ids == r_cold.items[idx].token_ids


def test_rht128_concurrent_thread_safety_cpu() -> None:
    """Verify concurrent snapshot_slot / restore_slot across 8 threads is deterministic and scratch-safe."""
    rng = np.random.default_rng(505)
    hv, dv, dk = 4, 32, 128
    inputs = [_make_heavy_tail_state(rng, (1, hv, dv, dk)) for _ in range(8)]

    def _run_one(tid: int) -> tuple[bytes, bytes, float]:
        src = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=tid + 1)
        dst = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=tid + 1)
        src.rec_state = mx.array(inputs[tid])
        mx.eval(src.rec_state, src.conv_state)
        sn = src.snapshot_slot(0, compress_gdn_state=True)
        assert sn.kind == "gdn_rht128"
        dst.restore_slot(0, sn)
        mx.eval(dst.rec_state)
        got = np.array(dst.rec_state, dtype=np.float32)
        return sn.rec[0].tobytes(), sn.rec[1].tobytes(), _snr_db(inputs[tid], got)

    # Single-threaded golden reference
    golden = [_run_one(i) for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(_run_one, range(8)))

    for i in range(8):
        assert parallel[i][0] == golden[i][0]
        assert parallel[i][1] == golden[i][1]
        assert parallel[i][2] >= 45.0


def _attach_pending_replay_ring(
    cache_obj: RollingDeltaSlotCache | DeltaSlotCache,
    *,
    b_slots: int,
    hv: int,
    dv: int,
    dk: int,
) -> None:
    """Attach a synthetic pending ReplaySsmRingBuffer entry without flushing."""
    from fast_shared.gdn_kernels import ReplaySsmRingBuffer

    ring = ReplaySsmRingBuffer(window_size=8)
    k_acc = mx.ones((b_slots, 1, max(1, hv // 2), dk), dtype=mx.bfloat16) * 0.05
    vt_acc = mx.ones((b_slots, 1, hv, dv), dtype=mx.bfloat16) * 0.05
    g_acc = mx.ones((b_slots, 1, hv), dtype=mx.float32) * 0.95  # guard: allow-fp32
    if isinstance(cache_obj, RollingDeltaSlotCache):
        ring.append_ragged(k_acc, vt_acc, valid_lengths=[1] * b_slots, g=g_acc)
    else:
        ring.append(k_acc, vt_acc, g=g_acc)
    assert ring.has_pending
    cache_obj.replay_ring = ring


def test_rht128_two_phase_multilayer_atomicity_restore_and_attach_cpu() -> None:
    """P1-1: Mid-way GDN, multi-QSA layer-2, and late-PLE failures mutate ZERO prior layers in restore_slot & attach_shared_prefix."""
    from dataclasses import replace

    from fast_qwen4.ple import PLESnapshot, PLEState
    from fast_qwen4.qsa import BatchQSAKVCache

    rng = np.random.default_rng(611)
    hv, dv, dk = 4, 32, 128

    def _make_qsa(b_slots: int, *, fill_tokens: int = 0, cap: int = 32, kv_mode: str = "bf16") -> BatchQSAKVCache:
        q = BatchQSAKVCache(
            b_slots,
            cap,
            n_kv_heads=1,
            head_dim=32,
            index_head_dim=16,
            compress_ratio=4,
            dtype=mx.bfloat16,
            kv_mode=kv_mode,
        )
        if fill_tokens > 0:
            k_in = mx.array(rng.standard_normal((b_slots, fill_tokens, 1, 32)).astype(np.float32)).astype(mx.bfloat16)
            v_in = mx.array(rng.standard_normal((b_slots, fill_tokens, 1, 32)).astype(np.float32)).astype(mx.bfloat16)
            ik_in = mx.array(rng.standard_normal((b_slots, fill_tokens, 16)).astype(np.float32)).astype(mx.bfloat16)
            q.append(k_in, v_in, ik_in)
            mx.eval(q.k_buf, q.v_buf, q.index_keys, q.pooled_keys)
        return q

    def _make_5layer_cache(b_slots: int, *, fill_qsa: int = 0) -> Qwen4Cache:
        l0 = RollingDeltaSlotCache(b_slots, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=0)
        l0.rec_state = mx.array(_make_heavy_tail_state(rng, (b_slots, hv, dv, dk)))
        l0.conv_state = mx.array(rng.standard_normal((b_slots, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
        l1 = _make_qsa(b_slots, fill_tokens=fill_qsa)
        l2 = RollingDeltaSlotCache(b_slots, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
        l2.rec_state = mx.array(_make_heavy_tail_state(rng, (b_slots, hv, dv, dk)))
        l2.conv_state = mx.array(rng.standard_normal((b_slots, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
        l3 = _make_qsa(b_slots, fill_tokens=fill_qsa)
        l4 = RollingDeltaSlotCache(b_slots, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=4)
        l4.rec_state = mx.array(_make_heavy_tail_state(rng, (b_slots, hv, dv, dk)))
        l4.conv_state = mx.array(rng.standard_normal((b_slots, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
        ple2 = PLEState(b_slots, 64, state_len=3, context_len=2, eos_token_id=0, dtype=mx.bfloat16)
        ple2.conv = mx.array(rng.standard_normal((b_slots, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
        ple2.prev_tokens[:] = rng.integers(1, 50, size=(b_slots, 2), dtype=np.int32)
        mx.eval(l0.rec_state, l0.conv_state, l2.rec_state, l2.conv_state, l4.rec_state, l4.conv_state, ple2.conv)
        return Qwen4Cache(layers=[l0, l1, l2, l3, l4], ple_states={2: ple2})

    # Capture a valid compressed snapshot with 8 QSA tokens + 3 GDN layers + PLE
    src = _make_5layer_cache(1, fill_qsa=8)
    good_snap = snapshot_cache_prefix(src, 0, compress_gdn_state=True)
    assert good_snap["gdn"][0].kind == "gdn_fp16"
    assert good_snap["gdn"][2].kind == "gdn_rht128"
    assert good_snap["gdn"][4].kind == "gdn_rht128"

    # Build 3 distinct mid/late failure snapshots:
    # (A) Late GDN failure (Layer 4 bad codec_meta)
    bad_gdn_snap = {
        "gdn": {
            0: good_snap["gdn"][0],
            2: good_snap["gdn"][2],
            4: DeltaSlotSnapshot("gdn_rht128", good_snap["gdn"][4].conv, good_snap["gdn"][4].rec, codec_meta=(-1, 32)),
        },
        "qsa": dict(good_snap["qsa"]),
        "ple": dict(good_snap["ple"]),
    }
    # (B) Multi-QSA layer-2 failure (Layer 1 QSA valid, Layer 3 QSA has wrong kv_mode / empty pooled_keys)
    bad_qsa_restore_snap = {
        "gdn": dict(good_snap["gdn"]),
        "qsa": {1: good_snap["qsa"][1], 3: replace(good_snap["qsa"][3], kv_mode="q8")},
        "ple": dict(good_snap["ple"]),
    }
    bad_qsa_attach_snap = {
        "gdn": dict(good_snap["gdn"]),
        "qsa": {1: good_snap["qsa"][1], 3: replace(good_snap["qsa"][3], pooled_keys=mx.zeros((1, 0, 16), dtype=mx.bfloat16))},
        "ple": dict(good_snap["ple"]),
    }
    # (C) Late PLE failure (ALL GDN + BOTH QSA layers valid, PLE conv has wrong shape / wrong dtype / wrong prev_tokens)
    bad_ple_snaps = [
        {
            "gdn": dict(good_snap["gdn"]),
            "qsa": dict(good_snap["qsa"]),
            "ple": {2: PLESnapshot(conv=mx.zeros((1, 2, 64), dtype=mx.bfloat16), prev_tokens=good_snap["ple"][2].prev_tokens)},
        },
        {
            "gdn": dict(good_snap["gdn"]),
            "qsa": dict(good_snap["qsa"]),
            "ple": {2: PLESnapshot(conv=mx.zeros((1, 3, 64), dtype=mx.float32), prev_tokens=good_snap["ple"][2].prev_tokens)},
        },
        {
            "gdn": dict(good_snap["gdn"]),
            "qsa": dict(good_snap["qsa"]),
            "ple": {2: PLESnapshot(conv=good_snap["ple"][2].conv, prev_tokens=np.zeros((1, 5), dtype=np.int32))},
        },
    ]

    def _snapshot_state(c: Qwen4Cache) -> dict[str, object]:
        return {
            "l0_rec": np.array(c.layers[0].rec_state, dtype=np.float32).copy(),
            "l0_conv": np.array(c.layers[0].conv_state.astype(mx.float32), dtype=np.float32).copy(),
            "l1_off": list(c.layers[1].offsets),
            "l1_k": np.array(c.layers[1].k_buf.astype(mx.float32), dtype=np.float32).copy(),
            "l1_sp": c.layers[1]._shared_prefix,
            "l2_rec": np.array(c.layers[2].rec_state, dtype=np.float32).copy(),
            "l3_off": list(c.layers[3].offsets),
            "l3_k": np.array(c.layers[3].k_buf.astype(mx.float32), dtype=np.float32).copy(),
            "l3_sp": c.layers[3]._shared_prefix,
            "l4_rec": np.array(c.layers[4].rec_state, dtype=np.float32).copy(),
            "ple_conv": np.array(c.ple_states[2].conv.astype(mx.float32), dtype=np.float32).copy(),
            "ple_toks": c.ple_states[2].prev_tokens.copy(),
        }

    def _assert_unchanged(c: Qwen4Cache, before: dict[str, object]) -> None:
        assert c.layers[0].replay_ring is not None and c.layers[0].replay_ring.has_pending
        assert c.layers[2].replay_ring is not None and c.layers[2].replay_ring.has_pending
        assert np.array_equal(np.array(c.layers[0].rec_state, dtype=np.float32), before["l0_rec"])
        assert np.array_equal(np.array(c.layers[0].conv_state.astype(mx.float32), dtype=np.float32), before["l0_conv"])
        assert list(c.layers[1].offsets) == before["l1_off"]
        assert np.array_equal(np.array(c.layers[1].k_buf.astype(mx.float32), dtype=np.float32), before["l1_k"])
        assert c.layers[1]._shared_prefix is before["l1_sp"]
        assert np.array_equal(np.array(c.layers[2].rec_state, dtype=np.float32), before["l2_rec"])
        assert list(c.layers[3].offsets) == before["l3_off"]
        assert np.array_equal(np.array(c.layers[3].k_buf.astype(mx.float32), dtype=np.float32), before["l3_k"])
        assert c.layers[3]._shared_prefix is before["l3_sp"]
        assert np.array_equal(np.array(c.layers[4].rec_state, dtype=np.float32), before["l4_rec"])
        assert np.array_equal(np.array(c.ple_states[2].conv.astype(mx.float32), dtype=np.float32), before["ple_conv"])
        assert np.array_equal(c.ple_states[2].prev_tokens, before["ple_toks"])

    # 1. restore_slot atomicity across late-GDN, multi-QSA layer-2, and all 3 late-PLE failures
    dst_r = _make_5layer_cache(2, fill_qsa=4)
    _attach_pending_replay_ring(dst_r.layers[0], b_slots=2, hv=hv, dv=dv, dk=dk)
    _attach_pending_replay_ring(dst_r.layers[2], b_slots=2, hv=hv, dv=dv, dk=dk)
    before_r = _snapshot_state(dst_r)
    for failing_snap in (bad_gdn_snap, bad_qsa_restore_snap, *bad_ple_snaps):
        with pytest.raises(ValueError):
            dst_r.restore_slot(0, failing_snap)
        _assert_unchanged(dst_r, before_r)

    # 2. attach_shared_prefix atomicity across late-GDN, multi-QSA layer-2, and all 3 late-PLE failures
    dst_a = _make_5layer_cache(2, fill_qsa=0)
    _attach_pending_replay_ring(dst_a.layers[0], b_slots=2, hv=hv, dv=dv, dk=dk)
    _attach_pending_replay_ring(dst_a.layers[2], b_slots=2, hv=hv, dv=dv, dk=dk)
    before_a = _snapshot_state(dst_a)
    for failing_snap in (bad_gdn_snap, bad_qsa_restore_snap, bad_qsa_attach_snap, *bad_ple_snaps):
        with pytest.raises(ValueError):
            dst_a.attach_shared_prefix(failing_snap)
        _assert_unchanged(dst_a, before_a)


def test_rht128_delta_b1_slot_bounds_legacy_mode_arity_and_preflush_cpu() -> None:
    """P1-2, P2-1, P2-2: Validate DeltaSlotCache B=1/slot_id bounds, legacy mode/arity, gdn_raw dtype/rank, pending-ring pre-flush, and uppercase FP32."""
    rng = np.random.default_rng(909)
    hv, dv, dk = 4, 32, 128
    st = _make_heavy_tail_state(rng, (1, hv, dv, dk))
    cv = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
    rec_f32 = mx.array(st)
    mx.eval(cv, rec_f32)

    valid_snap = {"gdn": {0: DeltaSlotSnapshot("gdn_raw", cv, rec_f32)}, "qsa": {}, "ple": {}}

    # P1-2a: restore_slot(5, snap) on B=1 DeltaSlotCache fails closed and leaves slot 0 untouched
    orig_rec = mx.ones((1, hv, dv, dk), dtype=mx.float32) * 4.5
    orig_conv = mx.ones((1, 3, 64), dtype=mx.bfloat16) * 1.5
    mx.eval(orig_rec, orig_conv)
    c_b1 = Qwen4Cache(layers=[DeltaSlotCache("fp32", conv_state=orig_conv, rec_state=orig_rec, layer_idx=0)], ple_states={})
    with pytest.raises(ValueError):
        c_b1.restore_slot(5, valid_snap)
    assert float(mx.mean(c_b1.layers[0].rec_state)) == pytest.approx(4.5)
    assert float(mx.mean(c_b1.layers[0].conv_state.astype(mx.float32))) == pytest.approx(1.5)

    # P1-2b: restore_slot(0/1, snap) on B=2 DeltaSlotCache fails closed (never truncates [2,...] to [1,...])
    b2_conv = mx.ones((2, 3, 64), dtype=mx.bfloat16) * 2.5
    b2_rec = mx.ones((2, hv, dv, dk), dtype=mx.float32) * 3.5
    mx.eval(b2_conv, b2_rec)
    c_b2 = Qwen4Cache(layers=[DeltaSlotCache("fp32", conv_state=b2_conv, rec_state=b2_rec, layer_idx=0)], ple_states={})
    for sid in (0, 1):
        with pytest.raises(ValueError, match="B=1"):
            c_b2.restore_slot(sid, valid_snap)
    assert c_b2.layers[0].conv_state.shape == (2, 3, 64)
    assert c_b2.layers[0].rec_state.shape == (2, hv, dv, dk)
    assert float(mx.mean(c_b2.layers[0].rec_state)) == pytest.approx(3.5)

    # Also test B=2 pending replay_ring on an otherwise-empty DeltaSlotCache
    b2_ring_only = DeltaSlotCache("fp32", conv_state=None, rec_state=None, layer_idx=0)
    _attach_pending_replay_ring(b2_ring_only, b_slots=2, hv=hv, dv=dv, dk=dk)
    c_b2_ring = Qwen4Cache(layers=[b2_ring_only], ple_states={})
    with pytest.raises(ValueError, match="B=1"):
        c_b2_ring.restore_slot(0, valid_snap)
    assert b2_ring_only.replay_ring is not None and b2_ring_only.replay_ring.has_pending

    # P2-1: Legacy delta_b1 mode/arity/dtype/rank checks & uncompressed gdn_raw dtype/rank checks
    c_fp32 = Qwen4Cache(layers=[DeltaSlotCache("fp32", layer_idx=0)], ple_states={})
    c_bf16 = Qwen4Cache(layers=[DeltaSlotCache("bf16", layer_idx=0)], ple_states={})
    c_i8 = Qwen4Cache(layers=[DeltaSlotCache("int8_blk32", layer_idx=1)], ple_states={})
    c_ef4 = Qwen4Cache(layers=[DeltaSlotCache("int8_ef4", layer_idx=1)], ple_states={})

    rec_bf16 = rec_f32.astype(mx.bfloat16)
    rec_b2 = mx.repeat(rec_f32, 2, axis=0)
    conv_b2 = mx.repeat(cv, 2, axis=0)
    i8_pair = (mx.zeros((1, hv, dv, dk), dtype=mx.int8), mx.zeros((1, hv, dv, dk // 32), dtype=mx.bfloat16))
    i8_triple = (*i8_pair, mx.zeros((1, hv, dv, dk // 4), dtype=mx.uint16))
    mx.eval(rec_bf16, rec_b2, conv_b2, *i8_triple)

    # Mode mismatch on legacy delta_b1
    with pytest.raises(ValueError, match="does not match"):
        c_fp32.restore_slot(0, {"gdn": {0: ("delta_b1", "bf16", cv, rec_bf16)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="does not match"):
        c_fp32.restore_slot(0, {"gdn": {0: ("delta_b1", "int8_ef4", cv, i8_triple)}, "qsa": {}, "ple": {}})
    # Wrong arity on legacy delta_b1
    with pytest.raises(ValueError):
        c_fp32.restore_slot(0, {"gdn": {0: ("delta_b1", "fp32", cv, i8_pair)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError):
        c_i8.restore_slot(0, {"gdn": {0: ("delta_b1", "int8_blk32", cv, i8_triple)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError):
        c_ef4.restore_slot(0, {"gdn": {0: ("delta_b1", "int8_ef4", cv, i8_pair)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError):
        c_i8.restore_slot(0, {"gdn": {0: ("delta_b1", "int8_blk32", cv, rec_f32)}, "qsa": {}, "ple": {}})
    # Wrong dtype or batch dim/rank on legacy delta_b1 & uncompressed gdn_raw
    with pytest.raises(ValueError, match="dtype"):
        c_fp32.restore_slot(0, {"gdn": {0: ("delta_b1", "fp32", cv, rec_bf16)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="dtype"):
        c_fp32.restore_slot(0, {"gdn": {0: DeltaSlotSnapshot("gdn_raw", cv, rec_bf16)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="dtype"):
        c_bf16.restore_slot(0, {"gdn": {0: DeltaSlotSnapshot("gdn_raw", cv, rec_f32)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="batch dim 1"):
        c_fp32.restore_slot(0, {"gdn": {0: DeltaSlotSnapshot("gdn_raw", cv, rec_b2)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="batch dim 1"):
        c_fp32.restore_slot(0, {"gdn": {0: DeltaSlotSnapshot("gdn_raw", conv_b2, rec_f32)}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="batch dim 1"):
        c_fp32.restore_slot(0, {"gdn": {0: DeltaSlotSnapshot("gdn_raw", cv, mx.array(1.0, dtype=mx.float32))}, "qsa": {}, "ple": {}})

    # P2-2a: Pre-flush slot validation inspects pending replay_ring when conv/rec are None
    b1_ring_only = DeltaSlotCache("fp32", conv_state=None, rec_state=None, layer_idx=1)
    _attach_pending_replay_ring(b1_ring_only, b_slots=1, hv=hv, dv=dv, dk=dk)
    c_ring_snap = Qwen4Cache(layers=[b1_ring_only], ple_states={})
    with pytest.raises(ValueError):
        c_ring_snap.snapshot_slot(1, compress_gdn_state=True)
    assert b1_ring_only.replay_ring is not None and b1_ring_only.replay_ring.has_pending

    # P2-2b: Uppercase "FP32" state_mode on DeltaSlotCache is normalized and compresses via RHT-128
    c_upper = Qwen4Cache(
        layers=[
            DeltaSlotCache("FP32", conv_state=cv, rec_state=rec_f32, layer_idx=0),
            DeltaSlotCache("FP32", conv_state=cv, rec_state=rec_f32, layer_idx=1),
        ],
        ple_states={},
    )
    sn_upper = snapshot_cache_prefix(c_upper, 0, compress_gdn_state=True)
    assert isinstance(sn_upper["gdn"][0], DeltaSlotSnapshot) and sn_upper["gdn"][0].kind == "gdn_fp16"
    assert isinstance(sn_upper["gdn"][1], DeltaSlotSnapshot) and sn_upper["gdn"][1].kind == "gdn_rht128"


def test_rht128_codec_meta_bounds_and_delta_b1_fail_closed_cpu() -> None:
    """P1-2 & P1-3: Validate seed/rph integer bounds and fail-closed DeltaSlotCache kind/container/type checks."""
    rng = np.random.default_rng(707)
    hv, dv, dk = 4, 32, 128
    st = _make_heavy_tail_state(rng, (1, hv, dv, dk))
    cv = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(cv)

    src_rc = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
    src_rc.rec_state = mx.array(st)
    src_rc.conv_state = cv
    mx.eval(src_rc.rec_state)
    valid_sn = src_rc.snapshot_slot(0, compress_gdn_state=True)
    assert valid_sn.kind == "gdn_rht128"

    # P1-2: Out-of-bounds seed/rows_per_head rejected fail-closed
    for bad_meta in (
        (-1, 32),
        (1 << 64, 32),
        (42, -1),
        (42, 1 << 63),
        (True, 32),
        (42, False),
    ):
        bad_sn = DeltaSlotSnapshot("gdn_rht128", cv, valid_sn.rec, codec_meta=bad_meta)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            src_rc.restore_slot(0, bad_sn)

    # Boundary valid values (seed=0, seed=2^64-1, rph=0) decode cleanly
    from fast_shared._state_codec_neon import rht128_encode

    for edge_seed, edge_rph in ((0, 0), ((1 << 64) - 1, dv)):
        enc = rht128_encode(st, seed=edge_seed, rows_per_head=edge_rph, compute_snr=True)
        sn_edge = DeltaSlotSnapshot("gdn_rht128", cv, (enc.codes_i8, enc.scales_u16), codec_meta=(edge_seed, edge_rph))
        dst_rc = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
        dst_rc.restore_slot(0, sn_edge)
        mx.eval(dst_rc.rec_state)
        assert _snr_db(st, np.array(dst_rc.rec_state, dtype=np.float32)) >= 45.0

    # P1-3: DeltaSlotCache fail-closed validation (unknown container, kind mismatch, non-mx.array conv/rec)
    orig_conv = mx.ones((1, 3, 64), dtype=mx.bfloat16) * 2.0
    orig_rec = mx.ones((1, hv, dv, dk), dtype=mx.float32) * 3.0
    mx.eval(orig_conv, orig_rec)
    b1_fp32 = DeltaSlotCache("fp32", conv_state=orig_conv, rec_state=orig_rec, layer_idx=1)
    q4_b1 = Qwen4Cache(layers=[b1_fp32], ple_states={})

    for bad_container in ({"unexpected": 1}, 12345, ("wrong_tag", "fp32", orig_conv, orig_rec), "bad"):
        with pytest.raises(TypeError):
            q4_b1.restore_slot(0, {"gdn": {0: bad_container}, "qsa": {}, "ple": {}})
        with pytest.raises(TypeError):
            q4_b1.attach_shared_prefix({"gdn": {0: bad_container}, "qsa": {}, "ple": {}})

    # Kind mismatch: packed snapshot into fp32 DeltaSlotCache, raw snapshot into int8_ef4 DeltaSlotCache
    packed_i8 = DeltaSlotSnapshot("gdn_i8", cv, (mx.zeros((1, hv, dv, dk), dtype=mx.int8), mx.zeros((1, hv, dv, dk // 32), dtype=mx.bfloat16)))
    with pytest.raises(ValueError, match="does not match DeltaSlotCache mode"):
        q4_b1.restore_slot(0, {"gdn": {0: packed_i8}, "qsa": {}, "ple": {}})

    b1_ef4 = DeltaSlotCache("int8_ef4", layer_idx=1)
    q4_ef4 = Qwen4Cache(layers=[b1_ef4], ple_states={})
    raw_sn = DeltaSlotSnapshot("gdn_raw", cv, mx.array(st))
    with pytest.raises(ValueError, match="does not match DeltaSlotCache mode"):
        q4_ef4.restore_slot(0, {"gdn": {0: raw_sn}, "qsa": {}, "ple": {}})
    with pytest.raises(ValueError, match="does not match DeltaSlotCache mode"):
        q4_ef4.attach_shared_prefix({"gdn": {0: packed_i8}, "qsa": {}, "ple": {}})

    # Non-mx.array conv or rec on uncompressed DeltaSlotSnapshot / legacy delta_b1 rejected BEFORE mutating conv_state
    bad_rec_snap = DeltaSlotSnapshot("gdn_raw", cv, np.zeros((1, hv, dv, dk), dtype=np.float32))
    with pytest.raises(TypeError):
        q4_b1.restore_slot(0, {"gdn": {0: bad_rec_snap}, "qsa": {}, "ple": {}})
    bad_conv_snap = DeltaSlotSnapshot("gdn_raw", np.zeros((1, 3, 64), dtype=np.float32), mx.array(st))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        q4_b1.restore_slot(0, {"gdn": {0: bad_conv_snap}, "qsa": {}, "ple": {}})
    bad_legacy = ("delta_b1", "fp32", cv, np.zeros((1, hv, dv, dk), dtype=np.float32))
    with pytest.raises(TypeError):
        q4_b1.restore_slot(0, {"gdn": {0: bad_legacy}, "qsa": {}, "ple": {}})
    # Original conv_state and rec_state remained completely untouched
    assert float(mx.mean(b1_fp32.conv_state.astype(mx.float32))) == pytest.approx(2.0)
    assert float(mx.mean(b1_fp32.rec_state)) == pytest.approx(3.0)


def test_rht128_pre_flush_validation_min_snr_and_snapshot_nbytes_cpu() -> None:
    """P2-1, P2-2, P2-3: Validate args before flushing replay rings, reject bool min_snr_db, and fail-closed snapshot_nbytes."""
    hv, dv, dk = 4, 32, 128
    rc = RollingDeltaSlotCache(2, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=1)
    _attach_pending_replay_ring(rc, b_slots=2, hv=hv, dv=dv, dk=dk)

    # P2-1 & P2-3: Invalid slot_id, layer_idx, compress_gdn_state, or min_snr_db MUST NOT flush replay_ring!
    for bad_kwargs in (
        {"slot_id": 2},
        {"slot_id": True},
        {"slot_id": 0, "layer_idx": -1},
        {"slot_id": 0, "compress_gdn_state": "invalid_codec"},
        {"slot_id": 0, "compress_gdn_state": True, "min_snr_db": True},
        {"slot_id": 0, "compress_gdn_state": True, "min_snr_db": False},
        {"slot_id": 0, "compress_gdn_state": True, "min_snr_db": float("nan")},
        {"slot_id": 0, "compress_gdn_state": True, "min_snr_db": float("inf")},
    ):
        with pytest.raises(ValueError):
            rc.snapshot_slot(**bad_kwargs)  # type: ignore[arg-type]
        assert rc.replay_ring is not None and rc.replay_ring.has_pending

    # Same pre-flush guarantee on Qwen4Cache.snapshot_slot
    b1 = DeltaSlotCache("fp32", conv_state=mx.zeros((1, 3, 64), dtype=mx.bfloat16), rec_state=mx.zeros((1, hv, dv, dk), dtype=mx.float32), layer_idx=1)
    _attach_pending_replay_ring(b1, b_slots=1, hv=hv, dv=dv, dk=dk)
    q4c = Qwen4Cache(layers=[rc, b1], ple_states={})
    for bad_call in (
        {"slot_id": 1},  # out-of-bounds for b1 (batch=1)
        {"slot_id": 0, "compress_gdn_state": "nope"},
        {"slot_id": 0, "compress_gdn_state": True, "min_snr_db": True},
    ):
        with pytest.raises(ValueError):
            q4c.snapshot_slot(**bad_call)  # type: ignore[arg-type]
        assert rc.replay_ring is not None and rc.replay_ring.has_pending
        assert b1.replay_ring is not None and b1.replay_ring.has_pending

    # P2-2: snapshot_nbytes handles NumPy scalars cleanly and raises TypeError on unknown / bool-nbytes objects
    assert snapshot_nbytes(None) == 0
    assert snapshot_nbytes(np.float32(1.5)) == 0
    assert snapshot_nbytes(np.int64(9)) == 0
    assert snapshot_nbytes(np.bool_(True)) == 0
    assert snapshot_nbytes(mx.float32) == 0
    assert snapshot_nbytes(np.dtype("float32")) == 0
    assert snapshot_nbytes(b"abcd") == 4
    with pytest.raises(TypeError):
        snapshot_nbytes(object())

    class _BoolNbytes:
        nbytes = True

    with pytest.raises(TypeError):
        snapshot_nbytes(_BoolNbytes())


def test_rht128_scratch_bypass_mx_array_decode_and_legacy_delta_b1_cpu() -> None:
    """P2-4: Exercise >8 MiB scratch-bypass path, mx.array decode branches, and non-empty legacy delta_b1 restore/attach."""
    rng = np.random.default_rng(808)

    # 1. > 8 MiB scratch-bypass decode path (32 * 513 * 128 = 2,101,248 elems > 2,097,152 = 8 MiB cap)
    hv_big, dv_big, dk_big = 32, 513, 128
    assert hv_big * dv_big * dk_big > q4_model._MAX_THREAD_SCRATCH_ELEMS
    big_x = rng.standard_normal((1, hv_big, dv_big, dk_big)).astype(np.float32) * np.float32(0.2)
    c_big_src = RollingDeltaSlotCache(1, 3, 16, hv_big, dv_big, dk_big, state_mode="fp32", layer_idx=2)
    c_big_src.rec_state = mx.array(big_x)
    mx.eval(c_big_src.rec_state, c_big_src.conv_state)
    sn_big = c_big_src.snapshot_slot(0, compress_gdn_state=True)
    assert sn_big.kind == "gdn_rht128"
    c_big_dst = RollingDeltaSlotCache(1, 3, 16, hv_big, dv_big, dk_big, state_mode="fp32", layer_idx=2)
    c_big_dst.restore_slot(0, sn_big)
    mx.eval(c_big_dst.rec_state)
    assert _snr_db(big_x, np.array(c_big_dst.rec_state, dtype=np.float32)) >= 45.0

    # 2. mx.array decode branches in _decode_resting_gdn_snapshot_rec (both gdn_rht128 and gdn_fp16, uint16 & float16)
    hv, dv, dk = 4, 32, 128
    st = _make_heavy_tail_state(rng, (1, hv, dv, dk))
    cv = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(cv)

    c_rht = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
    c_rht.rec_state = mx.array(st)
    c_rht.conv_state = cv
    mx.eval(c_rht.rec_state)
    sn_rht_np = c_rht.snapshot_slot(0, compress_gdn_state=True)
    sn_f16_np = c_rht.snapshot_slot(0, compress_gdn_state=True, layer_idx=0)
    assert sn_rht_np.kind == "gdn_rht128" and sn_f16_np.kind == "gdn_fp16"

    for sn_mx, min_expected_snr in (
        (
            DeltaSlotSnapshot(
                "gdn_rht128",
                cv,
                (mx.array(sn_rht_np.rec[0]), mx.array(sn_rht_np.rec[1])),
                codec_meta=sn_rht_np.codec_meta,
            ),
            45.0,
        ),
        (
            DeltaSlotSnapshot(
                "gdn_rht128",
                cv,
                (mx.array(sn_rht_np.rec[0]), mx.array(sn_rht_np.rec[1].view(np.float16))),
                codec_meta=sn_rht_np.codec_meta,
            ),
            45.0,
        ),
        (DeltaSlotSnapshot("gdn_fp16", cv, mx.array(sn_f16_np.rec)), 70.0),
        (DeltaSlotSnapshot("gdn_fp16", cv, mx.array(sn_f16_np.rec.view(np.float16))), 70.0),
    ):
        dst_mx = RollingDeltaSlotCache(1, 3, 64, hv, dv, dk, state_mode="fp32", layer_idx=2)
        dst_mx.restore_slot(0, sn_mx)
        mx.eval(dst_mx.rec_state)
        assert _snr_db(st, np.array(dst_mx.rec_state, dtype=np.float32)) >= min_expected_snr

    # 3. Non-empty legacy ("delta_b1", "fp32", conv_mx, rec_mx) restore & attach_shared_prefix (B=1 and B=3)
    from fast_qwen4.qsa import BatchQSAKVCache

    rec_mx = mx.array(st)
    mx.eval(rec_mx)
    legacy_payload = {"gdn": {0: ("delta_b1", "fp32", cv, rec_mx)}, "qsa": {}, "ple": {}}

    dst_b1 = Qwen4Cache(layers=[DeltaSlotCache("fp32", layer_idx=0)], ple_states={})
    restore_cache_prefix(dst_b1, 0, legacy_payload)
    mx.eval(dst_b1.layers[0].conv_state, dst_b1.layers[0].rec_state)
    assert np.array_equal(np.array(dst_b1.layers[0].rec_state, dtype=np.float32), st)
    assert np.array_equal(
        np.array(dst_b1.layers[0].conv_state.astype(mx.float32), dtype=np.float32),
        np.array(cv.astype(mx.float32), dtype=np.float32),
    )

    # attach_shared_prefix broadcasts legacy delta_b1 across B=3 slots (driven by BatchQSAKVCache.b_slots=3)
    dst_b3 = Qwen4Cache(
        layers=[
            DeltaSlotCache("fp32", layer_idx=0),
            BatchQSAKVCache(3, 16, n_kv_heads=1, head_dim=32, index_head_dim=16, compress_ratio=4, dtype=mx.bfloat16),
        ],
        ple_states={},
    )
    dst_b3.attach_shared_prefix(legacy_payload)
    mx.eval(dst_b3.layers[0].conv_state, dst_b3.layers[0].rec_state)
    assert dst_b3.layers[0].conv_state.shape == (3, 3, 64)
    assert dst_b3.layers[0].rec_state.shape == (3, hv, dv, dk)
    for s in range(3):
        assert np.array_equal(np.array(dst_b3.layers[0].rec_state[s : s + 1], dtype=np.float32), st)
