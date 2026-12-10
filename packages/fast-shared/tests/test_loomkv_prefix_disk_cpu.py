"""Pure-CPU unit, cross-ISA parity, fuzz, and backward-compat tests for LoomKV BF16 codec & PrefixDiskStore (`fs-zhou`)."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import zlib

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.cpu_kernels import (
    LOOMKV_DEFAULT_CHUNK_ELEMS,
    LOOMKV_MODE_EXP8,
    LOOMKV_MODE_HIBYTE,
    get_cpu_loomkv_lib,
    loomkv_available,
    loomkv_bf16_decode_u16,
    loomkv_bf16_encode_u16,
)
from fast_shared.idle_evict import _sanitize_disk_stats
from fast_shared.prefix_disk import (
    LOOMKV_BLOB_CODEC,
    PAGE_ALIGN,
    PrefixDiskStore,
    _PREAMBLE_FMT,
    _PREAMBLE_SIZE,
)
from fast_shared.prefix_tree import ROOT_KEY, chain_key


def _make_realistic_bf16_kv(rng: np.random.Generator, shape: tuple[int, ...], *, std: float = 0.5) -> mx.array:
    n = int(np.prod(shape))
    f32 = (rng.standard_normal(n) * std).astype(np.float32)
    u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
    arr = mx.array(u16).view(mx.bfloat16).reshape(shape)
    mx.eval(arr)  # guard: allow-eval
    return arr


def _read_pfxd_header_json(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    (
        _magic,
        _ver,
        _flags,
        hdr_len,
        _coff,
        _clen,
        _soff,
        _slen,
        _ccrc,
        _scrc,
        _hcrc,
    ) = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])
    return json.loads(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len].decode("utf-8"))


def _assert_mx_bit_exact(a: mx.array, b: mx.array) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    if a.size == 0:
        return
    au = mx.contiguous(a).reshape(-1).view(mx.uint8)
    bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
    mx.eval(au, bu)  # guard: allow-eval
    assert bool(mx.array_equal(au, bu).item())


def test_loomkv_bit_exact_all_65536_patterns_and_tails_neon_vs_portable_cpu() -> None:
    assert loomkv_available() is True
    assert loomkv_available(cpu_backend="portable_cpp") is True

    _, lib_auto = get_cpu_loomkv_lib("auto")
    _, lib_port = get_cpu_loomkv_lib("portable_cpp")
    assert lib_auto is not None and lib_port is not None
    assert int(lib_port.fast_cpu_loomkv_isa_id()) == 0
    if platform.machine().lower() in ("arm64", "aarch64"):
        _, lib_neon = get_cpu_loomkv_lib("neon")
        assert lib_neon is not None and int(lib_neon.fast_cpu_loomkv_isa_id()) == 1
        backends = ("neon", "portable_cpp")
    else:
        backends = ("auto", "portable_cpp")

    # 1. Exhaustive all 65,536 BF16 bit patterns (+/-0, subnormals, +/-Inf, every NaN payload)
    all65k = np.arange(65536, dtype=np.uint16)
    for mode in (LOOMKV_MODE_HIBYTE, LOOMKV_MODE_EXP8):
        for hs in (1, 0):
            ref_enc = loomkv_bf16_encode_u16(all65k, mode=mode, hist_stride=hs, cpu_backend=backends[0])
            port_enc = loomkv_bf16_encode_u16(all65k, mode=mode, hist_stride=hs, cpu_backend="portable_cpp")
            assert np.array_equal(ref_enc, port_enc), f"Wire mismatch NEON vs scalar (mode={mode}, hs={hs})"
            for bk in backends:
                for nt in (1, 4):
                    dec = loomkv_bf16_decode_u16(ref_enc, expected_elems=all65k.size, max_threads=nt, cpu_backend=bk)
                    assert np.array_equal(dec, all65k)
                    # Auto-inspect header path + pre-allocated out= buffer (both uint16 and uint8 views)
                    out16 = np.empty_like(all65k)
                    dec2 = loomkv_bf16_decode_u16(memoryview(ref_enc), out=out16, max_threads=nt, cpu_backend=bk)
                    assert dec2 is out16 and np.array_equal(out16, all65k)
                    out8 = np.empty(all65k.nbytes, dtype=np.uint8)
                    _ = loomkv_bf16_decode_u16(bytes(ref_enc), out=out8, max_threads=nt, cpu_backend=bk)
                    assert np.array_equal(out8.view(np.uint16), all65k)

    # 2. Edge tail lengths (0..65537) + multi-chunk boundary + non-uint16 buffer inputs
    rng = np.random.default_rng(2026)
    tail_lengths = (0, 1, 2, 7, 15, 16, 63, 127, 128, 129, 255, 257, 1024, 4099, 32768, 32769, 65537)
    for n in tail_lengths:
        f32 = (rng.standard_normal(n) * 0.5).astype(np.float32)
        raw = (f32.view(np.uint32) >> 16).astype(np.uint16)
        enc_a = loomkv_bf16_encode_u16(raw, mode=LOOMKV_MODE_EXP8, cpu_backend=backends[0])
        enc_b = loomkv_bf16_encode_u16(raw.tobytes(), mode=LOOMKV_MODE_EXP8, cpu_backend="portable_cpp")
        assert np.array_equal(enc_a, enc_b), f"Wire mismatch for len={n}"
        for bk in backends:
            dec = loomkv_bf16_decode_u16(enc_a, cpu_backend=bk)
            assert dec.dtype == np.uint16 and dec.size == n and np.array_equal(dec, raw)

    # 3. Adversarial 100%-escape / uniform random uint16 stress (both single-thread & multi-thread)
    adv = rng.integers(0, 65536, size=(100_000,), dtype=np.uint16)
    enc_adv_a = loomkv_bf16_encode_u16(adv, mode=LOOMKV_MODE_EXP8, max_threads=4, cpu_backend=backends[0])
    enc_adv_b = loomkv_bf16_encode_u16(adv, mode=LOOMKV_MODE_EXP8, max_threads=1, cpu_backend="portable_cpp")
    assert np.array_equal(enc_adv_a, enc_adv_b)
    for bk in backends:
        dec_adv = loomkv_bf16_decode_u16(enc_adv_a, max_threads=4, cpu_backend=bk)
        assert np.array_equal(dec_adv, adv)


def test_loomkv_bounds_and_fuzz_fail_closed_cpu() -> None:
    rng = np.random.default_rng(77)
    f32 = (rng.standard_normal(70_000) * 0.5).astype(np.float32)
    raw = (f32.view(np.uint32) >> 16).astype(np.uint16)
    valid = loomkv_bf16_encode_u16(raw, mode=LOOMKV_MODE_EXP8, chunk_elems=LOOMKV_DEFAULT_CHUNK_ELEMS)
    valid_bytes = valid.tobytes()

    backends = ("neon", "portable_cpp") if platform.machine().lower() in ("arm64", "aarch64") else ("portable_cpp",)

    # Construct targeted malformed containers
    malformed_cases: list[tuple[str, bytes, int | None]] = [
        ("empty", b"", None),
        ("short_hdr", b"LMKV\x01\x01\x00", None),
        ("bad_magic", b"NOPE" + valid_bytes[4:], raw.size),
        ("bad_version", b"LMKV\x02" + valid_bytes[5:], raw.size),
        ("bad_mode", b"LMKV\x01\x09" + valid_bytes[6:], raw.size),
        ("nonzero_flags", b"LMKV\x01\x01\x01\x00" + valid_bytes[8:], raw.size),
        ("zero_chunk_elems", b"LMKV\x01\x01\x00\x00" + struct.pack("<II", 128, 0), 128),
        ("empty_with_trailing", b"LMKV\x01\x01\x00\x00" + struct.pack("<II", 0, 0) + b"\x00", 0),
        ("wrong_expected_elems", valid_bytes, raw.size - 1),
        ("truncated_dir", valid_bytes[:20], raw.size),
        ("truncated_payload", valid_bytes[:-1], raw.size),
        ("extra_trailing_byte", valid_bytes + b"\x00", raw.size),
    ]

    # Non-zero first offset
    b_nz = bytearray(valid_bytes)
    b_nz[16:20] = struct.pack("<I", 4)
    malformed_cases.append(("nonzero_off0", bytes(b_nz), raw.size))

    # Non-monotonic offsets
    b_nm = bytearray(valid_bytes)
    b_nm[24:28] = struct.pack("<I", 0)
    malformed_cases.append(("non_monotonic_offs", bytes(b_nm), raw.size))

    # Escape underflow attack: valid container framing, single 128-elem block, n_escapes=2, but all 48 code bytes = 0xFF (128 escapes!)
    chunk_underflow = bytearray()
    chunk_underflow += struct.pack("<II B 7s", 128, 2, LOOMKV_MODE_EXP8, b"\x00\x01\x02\x03\x04\x05\x06")
    chunk_underflow += bytes(128)  # lo_bytes
    chunk_underflow += bytes([0xFF] * 48)  # all 3-bit codes == 7 -> 128 escapes needed, only 2 present!
    chunk_underflow += bytes([0xAA, 0xBB])  # only 2 escapes!
    underflow_container = (
        b"LMKV"
        + struct.pack("<BBHII", 1, LOOMKV_MODE_EXP8, 0, 128, 128)
        + struct.pack("<II", 0, len(chunk_underflow))
        + bytes(chunk_underflow)
    )
    malformed_cases.append(("escape_underflow_attack", underflow_container, 128))

    # Escape unused-tail attack: 0 escape codes (all 0x00), but n_escapes=5
    chunk_over = bytearray()
    chunk_over += struct.pack("<II B 7s", 128, 5, LOOMKV_MODE_EXP8, b"\x00\x01\x02\x03\x04\x05\x06")
    chunk_over += bytes(128)  # lo_bytes
    chunk_over += bytes(48)  # all codes == 0 (0 escapes)
    chunk_over += bytes(5)  # 5 bogus escape bytes
    over_container = (
        b"LMKV"
        + struct.pack("<BBHII", 1, LOOMKV_MODE_EXP8, 0, 128, 128)
        + struct.pack("<II", 0, len(chunk_over))
        + bytes(chunk_over)
    )
    malformed_cases.append(("escape_unused_tail", over_container, 128))

    # Inflated n_escapes > lo_bytes
    chunk_huge_esc = bytearray()
    chunk_huge_esc += struct.pack("<II B 7s", 128, 200, LOOMKV_MODE_EXP8, b"\x00\x01\x02\x03\x04\x05\x06")
    chunk_huge_esc += bytes(128 + 48 + 200)
    huge_esc_container = (
        b"LMKV"
        + struct.pack("<BBHII", 1, LOOMKV_MODE_EXP8, 0, 128, 128)
        + struct.pack("<II", 0, len(chunk_huge_esc))
        + bytes(chunk_huge_esc)
    )
    malformed_cases.append(("n_escapes_gt_lo_bytes", huge_esc_container, 128))

    # Chunk mode mismatch vs container mode
    chunk_bad_mode = bytearray(chunk_over)
    chunk_bad_mode[8] = LOOMKV_MODE_HIBYTE
    bad_mode_container = (
        b"LMKV"
        + struct.pack("<BBHII", 1, LOOMKV_MODE_EXP8, 0, 128, 128)
        + struct.pack("<II", 0, len(chunk_bad_mode))
        + bytes(chunk_bad_mode)
    )
    malformed_cases.append(("chunk_mode_mismatch", bad_mode_container, 128))

    for bk in backends:
        for name, buf, exp in malformed_cases:
            with pytest.raises(ValueError, match="LoomKV"):
                loomkv_bf16_decode_u16(buf, expected_elems=exp, cpu_backend=bk)

        # Deterministic mutation fuzzing: must NEVER segfault or OOB
        base = bytearray(loomkv_bf16_encode_u16(raw[:2048], mode=LOOMKV_MODE_EXP8, chunk_elems=512).tobytes())
        for _ in range(100):
            mut = bytearray(base)
            op = int(rng.integers(0, 3))
            if op == 0:
                cut = int(rng.integers(0, len(mut)))
                mut = mut[:cut]
            elif op == 1:
                idx = int(rng.integers(0, len(mut)))
                mut[idx] ^= int(rng.integers(1, 256))
            else:
                # Corrupt 4 random bytes inside headers/codes
                for _k in range(4):
                    idx = int(rng.integers(0, len(mut)))
                    mut[idx] = int(rng.integers(0, 256))
            try:
                out = loomkv_bf16_decode_u16(bytes(mut), expected_elems=2048, cpu_backend=bk)
                assert out.shape == (2048,) and out.dtype == np.uint16
            except ValueError:
                pass


def test_prefix_disk_loomkv_mixed_dtype_compression_and_exactness_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    # Use 2 MiB io_chunk_bytes so 3 MiB compressed/raw blobs exercise BOTH non-spanning AND spanning LoomKV paths!
    store = PrefixDiskStore(
        tmp_path / "loom_mix",
        disk_byte_budget=128 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=2 << 20,
        bf16_codec="auto",
    )
    assert store.bf16_codec == "auto"

    # Compressible BF16 KV tensors >= 1 MiB (2 MiB, 3 MiB, 1.5 MiB) -> MUST compress <= 0.74x
    kv_big_a = _make_realistic_bf16_kv(rng, (1, 4, 256, 1024))  # 2 MiB
    kv_big_span = _make_realistic_bf16_kv(rng, (1, 6, 256, 1024))  # 3 MiB (> 2 MiB io_chunk -> spans window!)
    kv_big_c = _make_realistic_bf16_kv(rng, (1, 3, 256, 1024))  # 1.5 MiB
    # Small BF16 (< 1 MiB) -> MUST stay raw
    kv_small_bf16 = _make_realistic_bf16_kv(rng, (1, 2, 64, 256))  # 64 KiB
    # Empty BF16 placed AFTER compressed BF16 -> MUST stay raw with valid offset <= section_len
    kv_empty_bf16 = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
    # Large FP32 GDN state (2 MiB) -> MUST stay raw (strictly BF16-only!)
    gdn_fp32 = mx.array(rng.standard_normal((32, 128, 128)).astype(np.float32))
    # Large q4_quarot-like uint32 packed KV (2 MiB) -> MUST stay raw!
    q4_u32 = mx.array(rng.integers(0, 1 << 32, size=(1, 4, 256, 512), dtype=np.uint32))
    # Adversarial incompressible uniform random BF16 (1.5 MiB) -> MUST auto-stay raw (zero SSD inflation!)
    incomp_bf16 = mx.array(rng.integers(0, 65536, size=(1, 3, 256, 1024), dtype=np.uint16)).view(mx.bfloat16)
    mx.eval(gdn_fp32, q4_u32, incomp_bf16)  # guard: allow-eval

    # Snapshot with both FP32 GDN (raw) and large BF16 KV (compressed)
    snap_bf16 = _make_realistic_bf16_kv(rng, (1, 4, 256, 512))  # 1 MiB
    snapshot = {"gdn_state": gdn_fp32, "hot_kv": snap_bf16}

    chunks = [
        {"k": kv_big_a, "v": kv_big_span, "dup_k": kv_big_a},
        {"k": kv_big_c, "empty": kv_empty_bf16, "small": kv_small_bf16},
        {"gdn": gdn_fp32, "q4": q4_u32},
        {"incomp": incomp_bf16},
    ]
    toks = [list(range(i * 256, (i + 1) * 256)) for i in range(4)]
    ckey = ROOT_KEY
    for row in toks:
        ckey = chain_key(ckey, row)

    assert store.put(
        chain_key=ckey,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=chunks,
        snapshot=snapshot,
    )

    # Inspect schema JSON directly to confirm surgical BF16-only compression
    pfxd_path = tmp_path / "loom_mix" / f"{ckey}.pfxd"
    hdr = _read_pfxd_header_json(pfxd_path)

    def _collect_mx_nodes(node: object, out: list[dict[str, object]]) -> None:
        if isinstance(node, dict):
            if node.get("__t") == "mx":
                out.append(node)
                return
            for v in node.values():
                _collect_mx_nodes(v, out)
        elif isinstance(node, list):
            for it in node:
                _collect_mx_nodes(it, out)

    mx_chunk_nodes: list[dict[str, object]] = []
    _collect_mx_nodes(hdr["chunks_schema"], mx_chunk_nodes)
    mx_snap_nodes: list[dict[str, object]] = []
    _collect_mx_nodes(hdr["snapshot_schema"], mx_snap_nodes)

    compressed_chunk_nodes = [n for n in mx_chunk_nodes if n.get("codec") == LOOMKV_BLOB_CODEC]
    raw_chunk_nodes = [n for n in mx_chunk_nodes if "codec" not in n]
    # kv_big_a, kv_big_span, dup_k (kv_big_a), kv_big_c -> 4 compressed chunk tensors
    assert len(compressed_chunk_nodes) == 4
    for n in compressed_chunk_nodes:
        assert n["dt"] == "bfloat16"
        assert int(n["n"]) / int(n["raw_n"]) <= 0.74
    # empty, small, gdn_fp32, q4_u32, incomp_bf16 -> 5 raw chunk tensors
    assert len(raw_chunk_nodes) == 5
    # Snapshot: gdn_fp32 raw, snap_bf16 compressed
    assert sum(1 for n in mx_snap_nodes if n.get("codec") == LOOMKV_BLOB_CODEC) == 1
    assert sum(1 for n in mx_snap_nodes if "codec" not in n) == 1

    # Full 0.0 ULP bit-exact round-trip through PrefixDiskStore.get()
    loaded = store.get(ckey, load_snapshot=True)
    assert loaded is not None
    assert loaded.tokens == tuple(tuple(row) for row in toks)
    _assert_mx_bit_exact(kv_big_a, loaded.chunks[0]["k"])
    _assert_mx_bit_exact(kv_big_span, loaded.chunks[0]["v"])
    _assert_mx_bit_exact(kv_big_a, loaded.chunks[0]["dup_k"])
    _assert_mx_bit_exact(kv_big_c, loaded.chunks[1]["k"])
    _assert_mx_bit_exact(kv_empty_bf16, loaded.chunks[1]["empty"])
    _assert_mx_bit_exact(kv_small_bf16, loaded.chunks[1]["small"])
    _assert_mx_bit_exact(gdn_fp32, loaded.chunks[2]["gdn"])
    _assert_mx_bit_exact(q4_u32, loaded.chunks[2]["q4"])
    _assert_mx_bit_exact(incomp_bf16, loaded.chunks[3]["incomp"])
    _assert_mx_bit_exact(gdn_fp32, loaded.snapshot["gdn_state"])
    _assert_mx_bit_exact(snap_bf16, loaded.snapshot["hot_kv"])

    # Also verify standalone .pfxs put_snapshot / get_snapshot round-trip
    snap_key = chain_key(ROOT_KEY, list(range(9000, 9256)))
    assert store.put_snapshot(
        chain_key=snap_key,
        depth=4,
        chunk_tokens=256,
        tokens=list(range(9000, 9256)),
        snapshot=snapshot,
        pin_session=True,
    )
    snap_loaded = store.get_snapshot(snap_key, expected_depth=4)
    assert snap_loaded is not None
    _assert_mx_bit_exact(gdn_fp32, snap_loaded["gdn_state"])
    _assert_mx_bit_exact(snap_bf16, snap_loaded["hot_kv"])

    st = store.stats()
    assert st["bf16_codec"] == "auto"
    assert int(st["loomkv_encoded_tensors"]) == 6  # 4 chunk + 1 put snap + 1 put_snapshot snap
    assert int(st["loomkv_decoded_tensors"]) == 6  # 4 chunk + 1 get snap + 1 get_snapshot snap
    assert int(st["loomkv_bytes_saved"]) > 2_000_000
    assert int(st["loomkv_compressed_bytes"]) < int(st["loomkv_raw_bytes"])
    # Verify PII-free sanitizer continues to strip root_dir cleanly
    san = _sanitize_disk_stats(st)
    assert "root_dir" not in san


def test_prefix_disk_loomkv_backward_compat_and_opt_out_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(123)
    kv = _make_realistic_bf16_kv(rng, (1, 4, 256, 1024))  # 2 MiB
    toks = [list(range(i * 256, (i + 1) * 256)) for i in range(4)]
    k_legacy = ROOT_KEY
    for row in toks:
        k_legacy = chain_key(k_legacy, row)

    # 1. Write legacy uncompressed PFXD0001 with bf16_codec="none"
    store_none = PrefixDiskStore(
        tmp_path / "compat",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
    )
    assert store_none.put(
        chain_key=k_legacy,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=[kv, None, None, None],
    )
    legacy_path = tmp_path / "compat" / f"{k_legacy}.pfxd"
    legacy_hdr_text = json.dumps(_read_pfxd_header_json(legacy_path))
    assert "codec" not in legacy_hdr_text
    legacy_size = legacy_path.stat().st_size
    assert store_none.loomkv_encoded_tensors == 0

    # 2. Fresh store with bf16_codec="auto" reads legacy uncompressed file 100% bit-exact AND writes new LoomKV file
    store_auto = PrefixDiskStore(
        tmp_path / "compat",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="auto",
    )
    got_legacy = store_auto.get(k_legacy)
    assert got_legacy is not None
    _assert_mx_bit_exact(kv, got_legacy.chunks[0])
    assert store_auto.loomkv_decoded_tensors == 0

    toks2 = [list(range(5000 + i * 256, 5000 + (i + 1) * 256)) for i in range(4)]
    k_loom = ROOT_KEY
    for row in toks2:
        k_loom = chain_key(k_loom, row)
    assert store_auto.put(
        chain_key=k_loom,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks2[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks2,
        chunks=[kv, None, None, None],
    )
    loom_size = (tmp_path / "compat" / f"{k_loom}.pfxd").stat().st_size
    assert loom_size < int(legacy_size * 0.75)

    # 3. Store with bf16_codec="none" STILL transparently reads LoomKV-compressed files already on disk
    store_none2 = PrefixDiskStore(
        tmp_path / "compat",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
    )
    got_loom = store_none2.get(k_loom)
    assert got_loom is not None
    _assert_mx_bit_exact(kv, got_loom.chunks[0])
    assert store_none2.loomkv_decoded_tensors == 1

    # 4. Invalid codec fails closed
    with pytest.raises(ValueError, match="bf16_codec"):
        PrefixDiskStore(tmp_path / "bad_codec", bf16_codec="zstd_invalid")

    # 5. When C++ backend is disabled via env: "auto" falls back cleanly to raw; explicit "loomkv" fails closed
    monkeypatch.setenv("FAST_SILICON_CPU_BACKEND", "numpy")
    assert loomkv_available() is False
    with pytest.raises(RuntimeError, match="unavailable"):
        PrefixDiskStore(tmp_path / "no_cxx", bf16_codec="loomkv")
    store_fb = PrefixDiskStore(
        tmp_path / "fb_auto",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="auto",
    )
    assert store_fb.put(
        chain_key=k_legacy,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=[kv, None, None, None],
    )
    assert store_fb.loomkv_encoded_tensors == 0
    got_fb = store_fb.get(k_legacy)
    assert got_fb is not None
    _assert_mx_bit_exact(kv, got_fb.chunks[0])


def test_prefix_disk_loomkv_fail_closed_crc32_and_corrupt_payload_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    kv = _make_realistic_bf16_kv(rng, (1, 4, 256, 1024))  # 2 MiB
    store = PrefixDiskStore(
        tmp_path / "corrupt_loom",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="loomkv",
    )

    def _put(seed: int) -> tuple[str, Path]:
        toks = [[seed * 10000 + i * 256 + j for j in range(256)] for i in range(4)]
        ck = ROOT_KEY
        for row in toks:
            ck = chain_key(ck, row)
        assert store.put(
            chain_key=ck,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=chain_key(ROOT_KEY, toks[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=toks,
            chunks=[kv, None, None, None],
        )
        return ck, tmp_path / "corrupt_loom" / f"{ck}.pfxd"

    # 1. Raw bit-flip inside compressed payload -> CRC32 or LoomKV error -> unlink + clean miss
    k1, p1 = _put(1)
    b1 = bytearray(p1.read_bytes())
    b1[PAGE_ALIGN + 512] ^= 0x40
    p1.write_bytes(b1)
    assert store.get(k1) is None
    assert not p1.exists()
    assert store.disk_corruptions == 1 and store.loomkv_decoded_tensors == 0

    # 2. Corrupt LMKV magic WITH validly recomputed section + header CRC32 -> LoomKV decoder still fails closed & unlinks!
    k2, p2 = _put(2)
    b2 = bytearray(p2.read_bytes())
    (
        magic,
        ver,
        flags,
        hdr_len,
        coff,
        clen,
        soff,
        slen,
        _ccrc,
        scrc,
        _hcrc,
    ) = struct.unpack(_PREAMBLE_FMT, b2[:_PREAMBLE_SIZE])
    hdr_json = b2[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len]
    hdr_obj = json.loads(hdr_json.decode("utf-8"))
    # Locate the compressed BF16 blob offset inside chunks section
    blob_off = int(hdr_obj["chunks_schema"]["v"][1]["v"][0]["o"])
    assert b2[coff + blob_off : coff + blob_off + 4] == b"LMKV"
    b2[coff + blob_off : coff + blob_off + 4] = b"BAD!"
    new_ccrc = zlib.crc32(b2[coff : coff + clen]) & 0xFFFFFFFF
    pre_no_crc = struct.pack(
        "<8sIIIQQQQII", magic, ver, flags, hdr_len, coff, clen, soff, slen, new_ccrc, scrc
    )
    new_hcrc = zlib.crc32(pre_no_crc) & 0xFFFFFFFF
    new_hcrc = zlib.crc32(hdr_json, new_hcrc) & 0xFFFFFFFF
    b2[:_PREAMBLE_SIZE] = pre_no_crc + struct.pack("<I", new_hcrc)
    p2.write_bytes(b2)

    assert store.get(k2) is None
    assert not p2.exists()
    assert store.disk_corruptions == 2 and store.loomkv_decoded_tensors == 0


def test_loomkv_zero_eager_mlx_import_cpu() -> None:
    import fast_shared.prefix_disk as pd_mod

    src_dir = str(Path(pd_mod.__file__).resolve().parent.parent)
    # 1. Standalone -B -I -S import of prefix_disk has zero mlx/numpy/pickle imports
    code_iso = (
        "import sys, importlib.util\n"
        f"sp = importlib.util.spec_from_file_location('_iso_prefix_disk', {src_dir!r} + '/fast_shared/prefix_disk.py')\n"
        "m = importlib.util.module_from_spec(sp)\n"
        "sys.modules[sp.name] = m\n"
        "sp.loader.exec_module(m)\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert 'numpy' not in sys.modules and 'pickle' not in sys.modules\n"
        "print('ISO_OK')\n"
    )
    out1 = subprocess.check_output([sys.executable, "-B", "-I", "-S", "-c", code_iso], text=True).strip()
    assert out1 == "ISO_OK"

    # 2. Full cpu_kernels LoomKV encode/decode + fast_shared import works with MLX completely blocked!
    code_no_mlx = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None;\n"
        "import numpy as np, fast_shared;\n"
        "assert fast_shared.loomkv_available() is True;\n"
        "raw = np.arange(4096, dtype=np.uint16);\n"
        "enc = fast_shared.loomkv_bf16_encode_u16(raw);\n"
        "dec = fast_shared.loomkv_bf16_decode_u16(enc);\n"
        "assert np.array_equal(dec, raw);\n"
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None;\n"
        "print('NOMLX_OK')\n"
    )
    out2 = subprocess.check_output([sys.executable, "-c", code_no_mlx], text=True).strip()
    assert out2 == "NOMLX_OK"
