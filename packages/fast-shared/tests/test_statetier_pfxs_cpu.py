"""Pure-CPU tests for StateTier (`arXiv:2612.07603v2`) value-axis int8 resting `.pfxs` GDN compression (`fs-vfzc`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.prefix_disk import (
    BLOB_ALIGN,
    PAGE_ALIGN,
    STATETIER_BLOB_CODEC,
    PrefixDiskStore,
    _PREAMBLE_FMT,
    _PREAMBLE_SIZE,
    resolve_snapshot_codec,
)
from fast_shared.prefix_tree import PrefixTree, ROOT_KEY, chain_key


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _read_pfx_header_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    hdr_json_len = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])[3]
    return json.loads(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_json_len].decode("utf-8"))


def _collect_mx_nodes(node: object, out: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if node.get("__t") == "mx":
            out.append(node)
            return
        for v in node.values():
            _collect_mx_nodes(v, out)
    elif isinstance(node, list):
        for it in node:
            _collect_mx_nodes(it, out)


def _snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = ref64 - approx.astype(np.float64)
    sig = float(np.sum(ref64 * ref64))
    noise = float(np.sum(err64 * err64))
    if noise == 0.0:
        return float("inf")
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / noise)


def _assert_mx_bit_exact(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    if int(a.nbytes) == 0:
        return
    au = mx.contiguous(a).reshape(-1).view(mx.uint8)
    bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
    mx.eval(au, bu)
    assert bool(mx.array_equal(au, bu).item())


def test_statetier_value_axis_vs_key_axis_snr_and_layout_cpu(tmp_path: Path) -> None:
    """Verify MLX `[B, Hv, Dv, Dk]` quantizes per value channel (`ax=-2`, reducing `Dk`), NOT key axis."""
    rng = np.random.default_rng(2026)
    # Deliberately asymmetric Dv=64 != Dk=128 so per-value vs per-key scale counts are distinguishable!
    # Inject a realistic 2000x channel outlier on value channel v=0 across all keys k.
    def _make_gdn_outlier_state(seed_shift: float) -> mx.array:
        arr = rng.standard_normal((1, 8, 64, 128)).astype(np.float32) * 0.05 + seed_shift * 0.01
        arr[:, :, 0, :] *= 2000.0  # Outlier value channel v=0 (~100.0 magnitude vs 0.05 for v=1..63)
        return mx.array(arr, dtype=mx.float32)

    s0 = _make_gdn_outlier_state(0.0)  # Layer-0 -> MUST stay 100% lossless FP32
    s1 = _make_gdn_outlier_state(1.0)  # Layer-1 -> compressed along value axis (-2)
    s2 = _make_gdn_outlier_state(2.0)  # Layer-2 -> compressed along value axis (-2)
    s3_3d = mx.squeeze(_make_gdn_outlier_state(3.0), axis=0)  # 3D (Hv=8, Dv=64, Dk=128) -> also compressed!
    mx.eval(s0, s1, s2, s3_3d)

    store = PrefixDiskStore(
        tmp_path / "val_ax",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="statetier_vint8",
    )
    assert store.snapshot_codec == "statetier_vint8"
    assert store.effective_snapshot_codec == "statetier_vint8"

    toks = list(range(256))
    ckey = chain_key(ROOT_KEY, toks)
    snap = ((None, s0), (None, s1), (None, s2), (None, s3_3d))
    assert store.put_snapshot(
        chain_key=ckey,
        depth=4,
        chunk_tokens=256,
        tokens=toks,
        snapshot=snap,
        pin_session=True,
    )

    pfxs_path = tmp_path / "val_ax" / f"{ckey}.pfxs"
    hdr = _read_pfx_header_json(pfxs_path)
    nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr["snapshot_schema"], nodes)
    assert len(nodes) == 4

    # Layer-0 has NO codec tag; Layers 1, 2, 3 carry statetier_vint8_v1 with ax=-2 and s_n = Hv * Dv * 4!
    assert "c" not in nodes[0] and "codec" not in nodes[0]
    for node in nodes[1:]:
        assert node["c"] == STATETIER_BLOB_CODEC
        assert node["ax"] == -2
        assert int(node["n"]) == 8 * 64 * 128
        assert int(node["s_n"]) == 8 * 64 * 4  # Strictly Dv=64 scales per head (NOT Dk=128!)
        assert int(node["s_o"]) == ((int(node["o"]) + int(node["n"]) + BLOB_ALIGN - 1) // BLOB_ALIGN) * BLOB_ALIGN
        assert int(node["raw_n"]) == 8 * 64 * 128 * 4

    restored = store.get_snapshot(ckey, expected_depth=4, expected_tokens=toks)
    assert restored is not None
    _assert_mx_bit_exact(s0, restored[0][1])

    for orig_mx, dec_mx in ((s1, restored[1][1]), (s2, restored[2][1]), (s3_3d, restored[3][1])):
        assert dec_mx.dtype == mx.float32 and dec_mx.shape == orig_mx.shape
        orig_np = np.array(orig_mx, dtype=np.float32)
        dec_np = np.array(dec_mx, dtype=np.float32)

        # Non-outlier value channels v=1..63 MUST preserve full ~44 dB int8 SNR!
        val_non_outlier_snr = _snr_db(orig_np[..., 1:, :], dec_np[..., 1:, :])
        assert val_non_outlier_snr >= 42.0, f"Value-axis SNR too low: {val_non_outlier_snr:.2f} dB"

        # Contrast against key-axis quantization (reducing over Dv=-2): collapses non-outlier channels!
        k_amax = np.max(np.abs(orig_np), axis=-2, keepdims=True)
        k_scale = np.where(k_amax > 0.0, k_amax / 127.0, 1.0).astype(np.float32)
        k_dec = np.clip(np.round(orig_np / k_scale), -127.0, 127.0).astype(np.int8).astype(np.float32) * k_scale
        key_non_outlier_snr = _snr_db(orig_np[..., 1:, :], k_dec[..., 1:, :])
        assert key_non_outlier_snr < 5.0, f"Expected key-axis collapse, got {key_non_outlier_snr:.2f} dB"
        assert (val_non_outlier_snr - key_non_outlier_snr) > 35.0

    st = store.stats()
    assert st["snapshot_codec"] == "statetier_vint8"
    assert st["effective_snapshot_codec"] == "statetier_vint8"
    assert st["statetier_encoded_tensors"] == 3
    assert st["statetier_decoded_tensors"] == 3
    assert st["statetier_raw_bytes"] == 3 * 8 * 64 * 128 * 4
    assert st["statetier_compressed_bytes"] == 3 * (8 * 64 * 128 + 8 * 64 * 4)
    assert st["statetier_bytes_saved"] == st["statetier_raw_bytes"] - st["statetier_compressed_bytes"]


def test_statetier_layer0_conv_small_and_kv_chunks_untouched_cpu(tmp_path: Path) -> None:
    """Verify Layer-0, conv_state, 1D/2D/small/non-FP32 tensors, and KV chunks are never StateTier-compressed."""
    rng = np.random.default_rng(77)

    conv_bf16 = mx.array(rng.standard_normal((1, 3, 512)).astype(np.float32)).astype(mx.bfloat16)
    conv_fp32 = mx.array(rng.standard_normal((1, 3, 512)).astype(np.float32))  # shape[-2]=3 < 32
    t1d = mx.array(rng.standard_normal((256,)).astype(np.float32))
    t2d = mx.array(rng.standard_normal((128, 128)).astype(np.float32))
    small4d = mx.array(rng.standard_normal((1, 4, 16, 64)).astype(np.float32))  # shape[-2]=16 < 32
    bf16_4d = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32)).astype(mx.bfloat16)
    i8_4d = mx.array(rng.integers(-127, 128, size=(1, 4, 64, 64), dtype=np.int8))

    # 8 GDN layers (1, 16, 128, 128) FP32 (1 MiB each -> 8 MiB raw)
    gdn_layers = [mx.array(rng.standard_normal((1, 16, 128, 128)).astype(np.float32)) for _ in range(8)]
    # Large 4D FP32 inside KV chunks -> MUST NEVER be StateTier-compressed!
    chunk_fp32_a = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    chunk_fp32_b = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    mx.eval(conv_bf16, conv_fp32, t1d, t2d, small4d, bf16_4d, i8_4d, chunk_fp32_a, chunk_fp32_b, *gdn_layers)

    snapshot = {
        "aux": (conv_bf16, conv_fp32, t1d, t2d, small4d, bf16_4d, i8_4d),
        "gdn": tuple((conv_bf16, g) for g in gdn_layers),
    }

    store_raw = PrefixDiskStore(
        tmp_path / "raw_cmp",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="none",
    )
    store_st = PrefixDiskStore(
        tmp_path / "st_cmp",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="statetier_vint8",
    )

    toks4 = [list(range(i * 256, (i + 1) * 256)) for i in range(4)]
    ckey = ROOT_KEY
    for row in toks4:
        ckey = chain_key(ckey, row)

    # 1. Standalone .pfxs shrink ratio check (>= 2.7x on 8-layer + aux snapshot; >= 3.3x on 24-layer GDN snapshot)
    assert store_raw.put_snapshot(
        chain_key=ckey, depth=4, chunk_tokens=256, tokens=toks4[-1], snapshot=snapshot, pin_session=True
    )
    assert store_st.put_snapshot(
        chain_key=ckey, depth=4, chunk_tokens=256, tokens=toks4[-1], snapshot=snapshot, pin_session=True
    )
    raw_sz = (tmp_path / "raw_cmp" / f"{ckey}.pfxs").stat().st_size
    st_sz = (tmp_path / "st_cmp" / f"{ckey}.pfxs").stat().st_size
    assert raw_sz / st_sz >= 2.7, f"Expected substantial shrink on 8-layer + aux .pfxs, got {raw_sz / st_sz:.2f}x"

    # Realistic 24-layer GDN snapshot (Layer-0 lossless + 23 compressed layers + conv_state) -> >= 3.3x shrink!
    gdn_24 = tuple(
        (conv_bf16, mx.array(rng.standard_normal((1, 4, 128, 128)).astype(np.float32))) for _ in range(24)
    )
    mx.eval(*(g for _, g in gdn_24))
    ckey24 = chain_key(ROOT_KEY, list(range(2000, 2256)))
    assert store_raw.put_snapshot(
        chain_key=ckey24, depth=4, chunk_tokens=256, tokens=list(range(2000, 2256)), snapshot=gdn_24, pin_session=True
    )
    assert store_st.put_snapshot(
        chain_key=ckey24, depth=4, chunk_tokens=256, tokens=list(range(2000, 2256)), snapshot=gdn_24, pin_session=True
    )
    raw24_sz = (tmp_path / "raw_cmp" / f"{ckey24}.pfxs").stat().st_size
    st24_sz = (tmp_path / "st_cmp" / f"{ckey24}.pfxs").stat().st_size
    assert raw24_sz / st24_sz >= 3.3, f"Expected >= 3.3x shrink on 24-layer .pfxs, got {raw24_sz / st24_sz:.2f}x"

    dec_snap = store_st.get_snapshot(ckey, expected_depth=4, expected_tokens=toks4[-1])
    assert dec_snap is not None
    # Every auxiliary / small / non-FP32 tensor AND Layer-0 MUST be 0.0 ULP bit-exact!
    for orig, got in zip(snapshot["aux"], dec_snap["aux"]):
        _assert_mx_bit_exact(orig, got)
    for i, ((oc, og), (dc, dg)) in enumerate(zip(snapshot["gdn"], dec_snap["gdn"])):
        _assert_mx_bit_exact(oc, dc)
        if i == 0:
            _assert_mx_bit_exact(og, dg)
        else:
            assert dg.dtype == mx.float32 and dg.shape == og.shape
            assert _snr_db(np.array(og, dtype=np.float32), np.array(dg, dtype=np.float32)) >= 42.0
    assert store_st.statetier_encoded_tensors == 7 + 23  # 7 from 8-layer + 23 from 24-layer!
    assert store_st.statetier_decoded_tensors == 7

    # 2. Full .pfxd put(): KV chunks stay 100% raw FP32 (0.0 ULP), ONLY snapshot section compresses!
    chunks = [(chunk_fp32_a, chunk_fp32_b), (chunk_fp32_a,), (chunk_fp32_b,), (conv_bf16,)]
    assert store_st.put(
        chain_key=ckey,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks4[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks4,
        chunks=chunks,
        snapshot=snapshot,
        pin_session=True,
    )
    hdr_pfxd = _read_pfx_header_json(tmp_path / "st_cmp" / f"{ckey}.pfxd")
    chunk_nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr_pfxd["chunks_schema"], chunk_nodes)
    assert all("c" not in n for n in chunk_nodes)
    loaded = store_st.get(ckey, load_snapshot=True)
    assert loaded is not None
    _assert_mx_bit_exact(chunk_fp32_a, loaded.chunks[0][0])
    _assert_mx_bit_exact(chunk_fp32_b, loaded.chunks[0][1])
    _assert_mx_bit_exact(gdn_layers[0], loaded.snapshot["gdn"][0][1])


def test_statetier_edge_cases_zeros_subnormals_extremes_nonfinite_and_spanning_cpu(tmp_path: Path) -> None:
    """Verify zeros, subnormals, 1e38 extremes, NaN/Inf fallback, aliased L0/L1, and multi-window spanning."""
    rng = np.random.default_rng(909)
    # Layer 0 (lossless) & Layer 1 (aliased to exact same mx.array object!)
    shared_l0_l1 = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))

    # Layer 2: all-zero tensor
    zeros_t = mx.zeros((1, 4, 64, 64), dtype=mx.float32)

    # Layer 3: mixed rows — zero row, subnormal row (1e-44), tiny normal row (1e-30), huge row (1e38)
    edge_np = np.zeros((1, 4, 64, 64), dtype=np.float32)
    edge_np[:, :, 0, :] = 0.0
    edge_np[:, :, 1, :] = np.float32(1e-44)  # amax / 127 underflows to 0.0 in FP32!
    edge_np[:, :, 2, :] = rng.standard_normal((1, 4, 64)).astype(np.float32) * np.float32(1e-30)
    edge_np[:, :, 3, :] = rng.standard_normal((1, 4, 64)).astype(np.float32) * np.float32(1e37)
    edge_np[:, :, 4:, :] = rng.standard_normal((1, 4, 60, 64)).astype(np.float32) * np.float32(2.5)
    edge_t = mx.array(edge_np, dtype=mx.float32)

    # Layer 4: contains NaN and +/-Inf -> must auto-fallback to bit-exact raw FP32!
    nf_np = rng.standard_normal((1, 2, 64, 64)).astype(np.float32)
    nf_np[0, 0, 5, 7] = np.float32("nan")
    nf_np[0, 0, 6, 8] = np.float32("inf")
    nf_np[0, 1, 9, 10] = np.float32("-inf")
    nonfin_t = mx.array(nf_np, dtype=mx.float32)

    # Layer 5: large (1, 16, 128, 128) so compressed blob (~264 KiB) spans multiple 64 KiB read windows!
    span_t = mx.array(rng.standard_normal((1, 16, 128, 128)).astype(np.float32))
    mx.eval(shared_l0_l1, zeros_t, edge_t, nonfin_t, span_t)

    # Use tiny 64 KiB io_chunk_bytes to force multi-window double-buffered active_span decode!
    store = PrefixDiskStore(
        tmp_path / "edges",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=4 * PAGE_ALIGN,  # 64 KiB
        snapshot_codec="statetier_vint8",
    )
    toks = list(range(100, 356))
    ckey = chain_key(ROOT_KEY, toks)
    snap = (shared_l0_l1, shared_l0_l1, zeros_t, edge_t, nonfin_t, span_t)
    assert store.put_snapshot(
        chain_key=ckey, depth=4, chunk_tokens=256, tokens=toks, snapshot=snap, pin_session=True
    )

    hdr = _read_pfx_header_json(tmp_path / "edges" / f"{ckey}.pfxs")
    nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr["snapshot_schema"], nodes)
    assert "c" not in nodes[0]  # Layer 0 lossless
    assert nodes[1].get("c") == STATETIER_BLOB_CODEC  # Layer 1 (aliased) compressed independently
    assert nodes[2].get("c") == STATETIER_BLOB_CODEC  # zeros compressed cleanly
    assert nodes[3].get("c") == STATETIER_BLOB_CODEC  # edge magnitudes compressed cleanly
    assert "c" not in nodes[4]  # NaN/Inf auto-fell back to raw FP32!
    assert nodes[5].get("c") == STATETIER_BLOB_CODEC  # multi-window spanning tensor compressed!

    dec = store.get_snapshot(ckey, expected_depth=4, expected_tokens=toks)
    assert dec is not None
    # Layer 0 exact, Layer 1 high-SNR
    _assert_mx_bit_exact(shared_l0_l1, dec[0])
    assert _snr_db(np.array(shared_l0_l1, dtype=np.float32), np.array(dec[1], dtype=np.float32)) >= 42.0
    # Zeros exact
    dec_z = np.array(dec[2], dtype=np.float32)
    assert np.all(dec_z == 0.0) and np.all(np.isfinite(dec_z))
    # Edge magnitudes: zero NaN/Inf, tiny & huge rows accurate
    dec_e = np.array(dec[3], dtype=np.float32)
    assert np.all(np.isfinite(dec_e))
    assert np.all(dec_e[:, :, 0, :] == 0.0)
    assert float(np.max(np.abs(dec_e[:, :, 1, :] - edge_np[:, :, 1, :]))) <= 1e-43
    assert _snr_db(edge_np[:, :, 2, :], dec_e[:, :, 2, :]) >= 40.0
    assert _snr_db(edge_np[:, :, 3, :], dec_e[:, :, 3, :]) >= 40.0
    assert _snr_db(edge_np[:, :, 4:, :], dec_e[:, :, 4:, :]) >= 42.0
    # Non-finite fallback bit-exact!
    _assert_mx_bit_exact(nonfin_t, dec[4])
    # Multi-window spanning tensor accurate!
    assert _snr_db(np.array(span_t, dtype=np.float32), np.array(dec[5], dtype=np.float32)) >= 42.0


def test_statetier_backward_compat_and_crc_corruption_cpu(tmp_path: Path) -> None:
    """Verify 100% cross-codec backward compatibility and fail-closed CRC32 corruption rejection."""
    rng = np.random.default_rng(314)
    s0 = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    s1 = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    s2 = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))
    mx.eval(s0, s1, s2)
    snap = ((None, s0), (None, s1), (None, s2))

    k_raw = chain_key(ROOT_KEY, list(range(256)))
    k_st = chain_key(ROOT_KEY, list(range(1000, 1256)))
    shared_dir = tmp_path / "compat_dir"

    # 1. Write legacy raw .pfxs with snapshot_codec="none"
    store_none = PrefixDiskStore(
        shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="none"
    )
    assert store_none.put_snapshot(
        chain_key=k_raw, depth=4, chunk_tokens=256, tokens=list(range(256)), snapshot=snap, pin_session=True
    )
    hdr_raw = _read_pfx_header_json(shared_dir / f"{k_raw}.pfxs")
    raw_nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr_raw["snapshot_schema"], raw_nodes)
    assert all("c" not in n for n in raw_nodes)

    # 2. Fresh store with snapshot_codec="statetier_vint8" reads legacy raw .pfxs bit-exact AND writes compressed .pfxs!
    store_st = PrefixDiskStore(
        shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="statetier_vint8"
    )
    got_raw = store_st.get_snapshot(k_raw, expected_depth=4, expected_tokens=list(range(256)))
    assert got_raw is not None
    for a, b in zip(snap, got_raw):
        _assert_mx_bit_exact(a[1], b[1])
    assert store_st.statetier_decoded_tensors == 0

    assert store_st.put_snapshot(
        chain_key=k_st, depth=4, chunk_tokens=256, tokens=list(range(1000, 1256)), snapshot=snap, pin_session=True
    )
    assert store_st.statetier_encoded_tensors == 2

    # 3. Store with snapshot_codec="none" transparently reads StateTier-compressed .pfxs already on disk!
    store_none2 = PrefixDiskStore(
        shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="none"
    )
    got_st = store_none2.get_snapshot(k_st, expected_depth=4, expected_tokens=list(range(1000, 1256)))
    assert got_st is not None
    _assert_mx_bit_exact(s0, got_st[0][1])
    assert _snr_db(np.array(s1, dtype=np.float32), np.array(got_st[1][1], dtype=np.float32)) >= 42.0
    assert store_none2.statetier_decoded_tensors == 2

    # 4. Corrupt a byte inside the StateTier payload (CRC32 mismatch -> fail-closed unlink + miss)
    pfxs_st = shared_dir / f"{k_st}.pfxs"
    corrupt = bytearray(pfxs_st.read_bytes())
    corrupt[PAGE_ALIGN + 128] ^= 0x5A
    pfxs_st.write_bytes(bytes(corrupt))
    c0 = store_none2.disk_corruptions
    assert store_none2.get_snapshot(k_st, expected_depth=4) is None
    assert not pfxs_st.exists()
    assert store_none2.disk_corruptions == c0 + 1

    # 5. Default policy (`auto` -> `none` exact lossless) & invalid codec rejected fail-closed
    assert resolve_snapshot_codec("auto") == "none"
    assert resolve_snapshot_codec("none") == "none"
    assert resolve_snapshot_codec("statetier_vint8") == "statetier_vint8"
    store_auto = PrefixDiskStore(tmp_path / "auto_sc", snapshot_codec="auto")
    assert store_auto.snapshot_codec == "auto"
    assert store_auto.effective_snapshot_codec == "none"
    with pytest.raises(ValueError, match="snapshot_codec"):
        resolve_snapshot_codec("fp8_invalid")
    with pytest.raises(ValueError, match="snapshot_codec"):
        PrefixDiskStore(tmp_path / "bad_sc", snapshot_codec="int4_bogus")


def test_statetier_cli_engine_and_server_plumbing_cpu(tmp_path: Path) -> None:
    """Verify `prefix_disk_snapshot_codec` / `--prefix-disk-snapshot-codec` plumbing across Tree, CLIs, and Servers."""
    # 1. PrefixTree forwards disk_snapshot_codec property and statetier_* stats
    ds = PrefixDiskStore(
        tmp_path / "pt_ds",
        disk_byte_budget=32 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="statetier_vint8",
    )
    pt = PrefixTree(chunk_tokens=256, byte_budget=32 << 20, disk_store=ds)
    assert pt.disk_snapshot_codec == "statetier_vint8"
    pst = pt.stats()
    assert pst["statetier_encoded_tensors"] == 0
    assert pst["statetier_raw_bytes"] == 0
    assert pst["statetier_compressed_bytes"] == 0
    assert PrefixTree(chunk_tokens=256, byte_budget=1 << 20).disk_snapshot_codec is None

    # 2. fast-qwen3 CLI flags & _engine_kwargs
    from fast_qwen3 import cli as q3_cli

    p3 = q3_cli.build_parser()
    a3_def = p3.parse_args(["serve", "--prefix-disk-dir", str(tmp_path / "q3d")])
    assert a3_def.prefix_disk_snapshot_codec == "auto"
    assert q3_cli._engine_kwargs(a3_def)["prefix_disk_snapshot_codec"] == "auto"
    assert "snapshot_codec=" not in q3_cli._format_prefix_disk_status(a3_def)

    for mode in ("statetier_vint8", "none"):
        a3 = p3.parse_args(["serve", "--prefix-disk-dir", str(tmp_path / "q3d"), "--prefix-disk-snapshot-codec", mode])
        assert q3_cli._engine_kwargs(a3)["prefix_disk_snapshot_codec"] == mode
        assert f"snapshot_codec={mode}" in q3_cli._format_prefix_disk_status(a3)
    with pytest.raises(SystemExit):
        p3.parse_args(["serve", "--prefix-disk-snapshot-codec", "invalid_codec"])

    # 3. fast-qwen4 CLI flags & _engine_kwargs
    from fast_qwen4 import cli as q4_cli

    p4 = q4_cli.build_parser()
    a4_def = p4.parse_args(["serve", "--prefix-disk-dir", str(tmp_path / "q4d")])
    assert a4_def.prefix_disk_snapshot_codec == "auto"
    assert q4_cli._engine_kwargs(a4_def, profile="interactive")["prefix_disk_snapshot_codec"] == "auto"
    assert "snapshot_codec=" not in q4_cli._format_prefix_disk_status(a4_def)

    for mode in ("statetier_vint8", "none"):
        a4 = p4.parse_args(["serve", "--prefix-disk-dir", str(tmp_path / "q4d"), "--prefix-disk-snapshot-codec", mode])
        assert q4_cli._engine_kwargs(a4, profile="interactive")["prefix_disk_snapshot_codec"] == mode
        assert f"snapshot_codec={mode}" in q4_cli._format_prefix_disk_status(a4)
    with pytest.raises(SystemExit):
        p4.parse_args(["serve", "--prefix-disk-snapshot-codec", "invalid_codec"])

    # 4. fast-qwen4 DeltaSlotSnapshot (kind="gdn_raw") multi-layer round-trip compresses L1..L2, keeps L0 lossless
    from fast_qwen4.model import DeltaSlotSnapshot

    rng = np.random.default_rng(42)
    q4_snaps = {
        i: DeltaSlotSnapshot(
            kind="gdn_raw",
            conv=mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16),
            rec=mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32)),
        )
        for i in range(3)
    }
    for sn in q4_snaps.values():
        mx.eval(*sn.arrays())
    k_q4 = chain_key(ROOT_KEY, list(range(500, 756)))
    assert ds.put_snapshot(
        chain_key=k_q4, depth=4, chunk_tokens=256, tokens=list(range(500, 756)), snapshot={"gdn": q4_snaps}, pin_session=True
    )
    assert ds.statetier_encoded_tensors == 2
    dec_q4 = ds.get_snapshot(k_q4, expected_depth=4)
    assert dec_q4 is not None
    _assert_mx_bit_exact(q4_snaps[0].rec, dec_q4["gdn"][0].rec)
    for i in (0, 1, 2):
        _assert_mx_bit_exact(q4_snaps[i].conv, dec_q4["gdn"][i].conv)
        assert dec_q4["gdn"][i].kind == "gdn_raw"
        assert dec_q4["gdn"][i].rec.dtype == mx.float32
    for i in (1, 2):
        assert _snr_db(np.array(q4_snaps[i].rec, dtype=np.float32), np.array(dec_q4["gdn"][i].rec, dtype=np.float32)) >= 42.0

    # 5. attach_prefix_disk_store / RollingOpenAIChatAdapter threads prefix_disk_snapshot_codec cleanly
    from fast_shared.server import attach_prefix_disk_store

    class _DummyEngine:
        def __init__(self) -> None:
            self.prefix_tree = PrefixTree(chunk_tokens=256, byte_budget=8 << 20)
            self.prefix_disk_store = None

    dummy = _DummyEngine()
    created = attach_prefix_disk_store(
        dummy,
        tmp_path / "srv_disk",
        prefix_disk_budget_mb=32,
        prefix_disk_snapshot_codec="none",
    )
    assert len(created) == 1
    assert created[0].snapshot_codec == "none"
    assert dummy.prefix_tree.disk_snapshot_codec == "none"
    with pytest.raises(ValueError, match="snapshot_codec"):
        attach_prefix_disk_store(
            _DummyEngine(),
            tmp_path / "srv_disk_bad",
            prefix_disk_snapshot_codec="bad_val",
        )

    # 6. RollingOpenAIChatAdapter propagates prefix_disk_snapshot_codec cleanly
    from fast_shared.rolling_server import RollingOpenAIChatAdapter

    class _DummyRollingEngine(_DummyEngine):
        model_name = "dummy-rolling"

        def generate_chat_stream(self, messages: list[dict[str, Any]], **kwargs: Any):
            yield {"delta": "", "done": True}

    r_eng = _DummyRollingEngine()
    adapter = RollingOpenAIChatAdapter(
        r_eng,
        prefix_disk_dir=tmp_path / "roll_srv_disk",
        prefix_disk_budget_mb=32,
        prefix_disk_snapshot_codec="statetier_vint8",
    )
    assert r_eng.prefix_tree.disk_snapshot_codec == "statetier_vint8"
    assert r_eng.prefix_disk_store is not None
    assert r_eng.prefix_disk_store.effective_snapshot_codec == "statetier_vint8"
    adapter.close()
