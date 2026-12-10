"""Unit tests for `fast_shared.prefix_disk` (`F_NOCACHE` 16 KiB-aligned L2 store) and `PrefixTree` spill/reload."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.prefix_disk import (
    PAGE_ALIGN,
    PrefixDiskStore,
    register_snapshot_dataclass,
)
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot


def _assert_bit_exact(a, b, ctx: str = "root") -> None:
    if a is None:
        assert b is None, f"{ctx}: expected None, got {b!r}"
        return
    if isinstance(a, bool):
        assert type(b) is bool and a == b, f"{ctx}: bool mismatch"
        return
    if isinstance(a, int):
        assert isinstance(b, int) and not isinstance(b, bool) and a == b, f"{ctx}: int mismatch"
        return
    if isinstance(a, float):
        assert isinstance(b, float) and struct.pack("<d", a) == struct.pack("<d", b), f"{ctx}: float bit mismatch"
        return
    if isinstance(a, (str, bytes, bytearray)):
        assert type(a) is type(b) and a == b, f"{ctx}: {type(a).__name__} mismatch"
        return
    if isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), f"{ctx}: seq mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_bit_exact(x, y, f"{ctx}[{i}]")
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), f"{ctx}: dict keys mismatch"
        for k in a:
            _assert_bit_exact(a[k], b[k], f"{ctx}[{k!r}]")
        return
    if isinstance(a, mx.array):
        assert isinstance(b, mx.array) and a.dtype == b.dtype and a.shape == b.shape, f"{ctx}: mx meta mismatch"
        if a.size > 0:
            au = mx.contiguous(a).reshape(-1).view(mx.uint8)
            bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
            mx.eval(au, bu)
            assert bool(mx.array_equal(au, bu).item()), f"{ctx}: mx bit mismatch"
        return
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, f"{ctx}: np meta mismatch"
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), f"{ctx}: np bit mismatch"
        return
    if type(a) is mx.Dtype or isinstance(a, np.dtype):
        assert a == b, f"{ctx}: dtype mismatch"
        return
    if type(a) is type(b) and hasattr(a, "__dataclass_fields__"):
        for fname in a.__dataclass_fields__:
            _assert_bit_exact(getattr(a, fname), getattr(b, fname), f"{ctx}.{fname}")
        return
    raise AssertionError(f"{ctx}: unhandled type {type(a)}")


def test_prefix_disk_no_pickle_and_stdlib_only_top_level_import_cpu() -> None:
    import fast_shared.prefix_disk as pd_mod
    import fast_shared.prefix_tree as pt_mod

    for mod in (pd_mod, pt_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "pickle" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "pickle" not in (node.module or "")

    src_dir = str(Path(pd_mod.__file__).resolve().parent.parent)
    code = (
        "import sys, importlib.util\n"
        f"for n in ('prefix_disk', 'prefix_tree'):\n"
        f"    sp = importlib.util.spec_from_file_location('_iso_' + n, {src_dir!r} + '/fast_shared/' + n + '.py')\n"
        "    m = importlib.util.module_from_spec(sp)\n"
        "    sys.modules[sp.name] = m\n"
        "    sp.loader.exec_module(m)\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert 'numpy' not in sys.modules and 'pickle' not in sys.modules\n"
        "print('OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-B", "-I", "-S", "-c", code], text=True).strip()
    assert out == "OK"


def test_prefix_disk_bit_exact_roundtrip_all_payloads_cpu(tmp_path: Path) -> None:
    store = PrefixDiskStore(tmp_path / "rt", disk_byte_budget=128 << 20, min_disk_tokens=1024, pin_session=True)
    rng = np.random.default_rng(2026)

    # All 65,536 bfloat16 bit patterns + all core MLX dtypes + edge shapes + dtype metadata + special floats
    bf16_all = mx.array(np.arange(65536, dtype=np.uint16)).view(mx.bfloat16).reshape(256, 256)
    f16_arr = mx.array(rng.standard_normal((8, 16)).astype(np.float16))
    f32_arr = mx.array(rng.standard_normal((8, 16)).astype(np.float32))
    u32_arr = mx.array(rng.integers(0, 1 << 32, size=(4, 8), dtype=np.uint32))
    u64_arr = mx.array(rng.integers(0, 1 << 62, size=(4, 4), dtype=np.uint64))
    i8_arr = mx.array(rng.integers(-128, 128, size=(8, 16), dtype=np.int8))
    i32_arr = mx.array(rng.integers(-5000, 5000, size=(4, 8), dtype=np.int32))
    bool_arr = mx.array([[True, False], [False, True]], dtype=mx.bool_)
    empty_bf16 = mx.zeros((1, 0, 128), dtype=mx.bfloat16)
    scalar_f32 = mx.array(2.7182817, dtype=mx.float32)
    noncontig_bf16 = bf16_all[1:17, 3:19]

    # QuantizedKVCache: kv_win_v1 (q4_quarot Sink8+Hot32) + q8
    q4_cache = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, n_sinks=8, n_hot=32, page_size=16)
    k_in = mx.array(rng.standard_normal((1, 2, 256, 128)).astype(np.float32)).astype(mx.bfloat16)
    v_in = mx.array(rng.standard_normal((1, 2, 256, 128)).astype(np.float32)).astype(mx.bfloat16)
    q4_cache.write(k_in, v_in)
    kv_win_payload = q4_cache.extract_window_payload(0, 256)

    q8_cache = QuantizedKVCache(bits=8, group_size=64, use_quarot=False, n_sinks=0, n_hot=0)
    q8_cache.write(k_in, v_in)
    q8_payload = (b"q8",) + q8_cache.slice_quantized(0, 256)

    # QSAIndexer32BSnapshot + optional cross-package QSASnapshot / DeltaSlotSnapshot / PLESnapshot
    idx32 = QSAIndexer32BSnapshot(
        mode="rb2_112_32b",
        compress_ratio=4,
        jensen_beta=0.0,
        axis_mode="pc1",
        cal_blocks=16,
        seed=7,
        n_blocks=64,
        calibrated=True,
        keys_u64=mx.array(rng.integers(0, 1 << 62, size=(1, 64, 4), dtype=np.uint64)),
        mu_mx=mx.array(rng.standard_normal((1, 128)).astype(np.float32)),
        r_mat_f16_mx=mx.array(rng.standard_normal((128, 128)).astype(np.float16)),
    )

    @dataclass(frozen=True)
    class _CustomSnap:
        tag: str
        arr: mx.array

    register_snapshot_dataclass("test_custom_snap_cpu", _CustomSnap)
    custom_snap = _CustomSnap(tag="ok", arr=mx.array([1.0, -2.5], dtype=mx.float32))

    extra_qwen4: dict[str, object] = {}
    try:
        from fast_qwen4.model import DeltaSlotSnapshot
        from fast_qwen4.ple import PLESnapshot
        from fast_qwen4.qsa import QSASnapshot

        extra_qwen4["qsa"] = QSASnapshot(
            k=(
                mx.array(rng.integers(0, 1 << 32, size=(1, 256, 2, 16), dtype=np.uint32)),
                mx.array(rng.standard_normal((1, 256, 2, 2)).astype(np.float32)).astype(mx.bfloat16),
                mx.array(rng.standard_normal((1, 256, 2, 2)).astype(np.float32)).astype(mx.bfloat16),
            ),
            v=(
                mx.array(rng.integers(0, 1 << 32, size=(1, 256, 2, 16), dtype=np.uint32)),
                mx.array(rng.standard_normal((1, 256, 2, 2)).astype(np.float32)).astype(mx.bfloat16),
                mx.array(rng.standard_normal((1, 256, 2, 2)).astype(np.float32)).astype(mx.bfloat16),
            ),
            index_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
            positions=mx.array(rng.integers(0, 512, size=(1, 256, 3), dtype=np.int32)),
            pooled_keys=mx.zeros((1, 0, 128), dtype=mx.bfloat16),
            kv_mode="q4_quarot",
            group_size=64,
            compress_ratio=4,
            indexer_32b=idx32,
        )
        extra_qwen4["delta"] = DeltaSlotSnapshot(
            kind="gdn_i8ef4",
            conv=mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32)).astype(mx.bfloat16),
            rec=(i8_arr, f16_arr, mx.zeros((8, 4), dtype=mx.uint16)),
        )
        extra_qwen4["ple"] = PLESnapshot(
            conv=mx.array(rng.standard_normal((1, 4, 32)).astype(np.float32)).astype(mx.bfloat16),
            prev_tokens=rng.integers(0, 1000, size=(1, 4), dtype=np.int32),
        )
    except ImportError:
        pass

    chunks = [
        {
            "dtypes": (bf16_all, f16_arr, f32_arr, u32_arr, u64_arr, i8_arr, i32_arr, bool_arr, empty_bf16, scalar_f32, noncontig_bf16),
            "meta": [mx.bfloat16, mx.float16, mx.float32, mx.uint32, np.dtype("float32"), np.dtype("int8")],
            "specials": (0.0, -0.0, float("nan"), float("inf"), float("-inf"), b"a\x00b", bytearray(b"\xff"), None, True, False),
        },
        kv_win_payload,
        q8_payload,
        {0: idx32, 1: custom_snap, 2: extra_qwen4},
    ]
    snapshot = {
        "gdn": ((mx.zeros((1, 3, 32), dtype=mx.bfloat16), f32_arr), (None, None)),
        "np_slice": rng.standard_normal((6, 6)).astype(np.float32)[1:5:2, 1:4],
    }

    toks = [list(range(i * 256, (i + 1) * 256)) for i in range(4)]
    k = ROOT_KEY
    for row in toks:
        k = chain_key(k, row)
    assert store.put(
        chain_key=k,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks,
        chunks=chunks,
        snapshot=snapshot,
    )
    p = tmp_path / "rt" / f"{k}.pfxd"
    assert p.is_file() and (p.stat().st_size % PAGE_ALIGN) == 0

    loaded = store.get(k, load_snapshot=True)
    assert loaded is not None
    assert loaded.tokens == tuple(tuple(row) for row in toks)
    _assert_bit_exact(tuple(chunks), loaded.chunks, "chunks")
    _assert_bit_exact(snapshot, loaded.snapshot, "snapshot")

    # Restoring kv_win_v1 into fresh QuantizedKVCache gives 0.0 ULP max_abs_diff
    q4_restored = QuantizedKVCache(bits=4, group_size=64, use_quarot=True, n_sinks=8, n_hot=32, page_size=16)
    q4_restored.append_window_payloads([loaded.chunks[1]])
    ko, vo = q4_cache.fetch_dequantized(out_dtype=mx.float32)
    kr, vr = q4_restored.fetch_dequantized(out_dtype=mx.float32)
    mx.eval(ko, vo, kr, vr)
    assert float(mx.max(mx.abs(ko - kr)).item()) == 0.0
    assert float(mx.max(mx.abs(vo - vr)).item()) == 0.0


def test_prefix_disk_fail_closed_crc32_and_truncation_cpu(tmp_path: Path) -> None:
    store = PrefixDiskStore(tmp_path / "corrupt", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True)
    chunks = [np.full((512,), float(i), dtype=np.float32) for i in range(4)]
    snap = np.full((256,), 9.0, dtype=np.float32)

    def _put(seed: int) -> tuple[str, Path]:
        toks = [[seed * 10000 + i * 256 + j for j in range(256)] for i in range(4)]
        k = ROOT_KEY
        for row in toks:
            k = chain_key(k, row)
        assert store.put(
            chain_key=k,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=chain_key(ROOT_KEY, toks[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=toks,
            chunks=chunks,
            snapshot=snap,
        )
        return k, tmp_path / "corrupt" / f"{k}.pfxd"

    # Preamble bit-flip
    k, p = _put(1)
    b = bytearray(p.read_bytes())
    b[8] ^= 0x01
    p.write_bytes(b)
    assert store.get(k) is None and not p.exists()

    # Header JSON bit-flip
    k, p = _put(2)
    b = bytearray(p.read_bytes())
    b[80] ^= 0x01
    p.write_bytes(b)
    assert store.get(k) is None and not p.exists()

    # Chunks payload bit-flip
    k, p = _put(3)
    b = bytearray(p.read_bytes())
    b[PAGE_ALIGN + 32] ^= 0x80
    p.write_bytes(b)
    assert store.get(k) is None and not p.exists()

    # Snapshot payload bit-flip
    k, p = _put(4)
    b = bytearray(p.read_bytes())
    b[-PAGE_ALIGN + 16] ^= 0x04
    p.write_bytes(b)
    assert store.get(k, load_snapshot=True) is None and not p.exists()

    # Truncated mid-file & 0-byte file
    k, p = _put(5)
    p.write_bytes(p.read_bytes()[: PAGE_ALIGN + 17])
    assert store.get(k) is None and not p.exists()

    k, p = _put(6)
    p.write_bytes(b"")
    assert store.get(k) is None and not p.exists()

    # Filename mismatch
    k, p = _put(7)
    other_k = chain_key(ROOT_KEY, [777] * 256)
    p2 = tmp_path / "corrupt" / f"{other_k}.pfxd"
    p.rename(p2)
    assert store.get(other_k) is None and not p2.exists()

    assert store.disk_corruptions == 7
    assert store.disk_misses == 7


def test_prefix_disk_guards_lru_and_tree_spill_reload_cpu(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_disk_tokens"):
        PrefixDiskStore(tmp_path / "bad_tok", min_disk_tokens=512)
    with pytest.raises(ValueError, match="admission_min_hits"):
        PrefixDiskStore(tmp_path / "bad_adm", admission_min_hits=1)

    disk = PrefixDiskStore(tmp_path / "l2", disk_byte_budget=2 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(chunk_tokens=256, byte_budget=24 * 1024, admission_min_hits=1, disk_store=disk)

    def _insert_sess(seed: int, n_chunks: int, *, pin: bool = False) -> list[int]:
        toks = [seed * 100000 + i for i in range(n_chunks * 256)]
        if pin:
            pt.pin_session(toks)
        parent = None
        for d in range(1, n_chunks + 1):
            arr = np.full((1024,), float(seed * 100 + d), dtype=np.float32)  # 4 KiB
            k = pt.insert(parent=parent, tokens=toks[(d - 1) * 256 : d * 256], depth=d, chunk=arr)
            assert k is not None
            parent = k
        snap = np.full((1024,), float(seed * 1000 + n_chunks), dtype=np.float32)
        assert pt.attach_snapshot(parent, snap) is True
        return toks

    # Short (< 1024 tok) and 1-shot unpinned sessions must NOT write SSD on eviction
    _insert_sess(1, 2, pin=True)
    _insert_sess(2, 4, pin=False)
    toks_pinned = _insert_sess(3, 4, pin=True)
    assert disk.written_bytes == 0

    # Evict pinned session 3 -> spills to SSD
    toks_4 = _insert_sess(4, 4, pin=False)
    assert disk.written_bytes > 0 and disk.entry_count == 1
    assert pt.bytes_held <= pt.byte_budget

    # Touch session 4 in RAM so hits == 2, then evict -> spills to SSD
    m4_ram = pt.match(toks_4)
    assert m4_ram.reused_tokens == 1024 and disk.disk_hits == 0
    pt.record(m4_ram, restored=True)
    _insert_sess(5, 4, pin=False)
    assert disk.entry_count == 2

    # Reload session 3 and session 4 transparently from SSD
    m3 = pt.match(toks_pinned)
    assert m3.reused_tokens == 1024
    assert np.array_equal(m3.snapshot, np.full((1024,), 3004.0, dtype=np.float32))
    assert disk.disk_hits == 1
    assert disk.read_bytes > 0

    # RAM shed/clear preserves disk entries
    pt.clear()
    assert pt.node_count == 0 and pt.bytes_held == 0
    m4_after_shed = pt.match(toks_4)
    assert m4_after_shed.reused_tokens == 1024
    assert np.array_equal(m4_after_shed.snapshot, np.full((1024,), 4004.0, dtype=np.float32))

    # Restart persistence with fresh store & tree
    disk2 = PrefixDiskStore(tmp_path / "l2", disk_byte_budget=2 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt2 = PrefixTree(chunk_tokens=256, byte_budget=24 * 1024, disk_store=disk2)
    m3_restart = pt2.match(toks_pinned)
    assert m3_restart.reused_tokens == 1024
    assert np.array_equal(m3_restart.snapshot, np.full((1024,), 3004.0, dtype=np.float32))


def test_prefix_tree_over_ram_budget_linked_segments_and_disk_lru_cpu(tmp_path: Path) -> None:
    # Single chain of 12 chunks (3072 tok, ~60 KiB) exceeds 24 KiB RAM budget -> spills ancestor segments cleanly
    disk = PrefixDiskStore(tmp_path / "over", disk_byte_budget=16 << 20, min_disk_tokens=1024, pin_session=True)
    pt = PrefixTree(chunk_tokens=256, byte_budget=24 * 1024, disk_store=disk)
    toks = [900000 + i for i in range(12 * 256)]
    parent = None
    for d in range(1, 13):
        arr = np.full((1024,), float(d), dtype=np.float32)
        k = pt.insert(parent=parent, tokens=toks[(d - 1) * 256 : d * 256], depth=d, chunk=arr)
        assert k is not None
        assert pt.bytes_held <= pt.byte_budget
        parent = k
        if d % 4 == 0:
            snap = np.full((1024,), float(d * 100), dtype=np.float32)
            assert pt.attach_snapshot(k, snap) is True
            assert pt.bytes_held <= pt.byte_budget

    m = pt.match(toks)
    assert m.reused_tokens == 3072 and len(m.chunks) == 12
    for d in range(1, 13):
        assert np.array_equal(m.chunks[d - 1], np.full((1024,), float(d), dtype=np.float32))
    assert np.array_equal(m.snapshot, np.full((1024,), 1200.0, dtype=np.float32))
    st = pt.stats()
    assert st["disk_entries"] >= 2 and st["written_bytes"] > 0 and st["read_bytes"] > 0

    # Corrupt ancestor disk segment -> fail-closed clean miss (never crashes or returns partial corrupt chain)
    seg_files = sorted((tmp_path / "over").glob("*.pfxd"))
    assert len(seg_files) >= 1
    bad = bytearray(seg_files[0].read_bytes())
    bad[PAGE_ALIGN + 8] ^= 0xFF
    seg_files[0].write_bytes(bad)
    m_corrupt = pt.match(toks)
    assert m_corrupt.is_empty
    assert not seg_files[0].exists()

    # Disk LRU eviction strictly bounds disk_bytes_held <= disk_byte_budget
    lru_dir = tmp_path / "lru"
    lru_store = PrefixDiskStore(lru_dir, disk_byte_budget=100 * 1024, min_disk_tokens=1024, pin_session=True)
    keys = []
    for s in range(5):
        t = [[s * 10000 + i * 256 + j for j in range(256)] for i in range(4)]
        k = ROOT_KEY
        for row in t:
            k = chain_key(k, row)
        assert lru_store.put(
            chain_key=k,
            parent_chain_key=ROOT_KEY,
            first_chunk_key=chain_key(ROOT_KEY, t[0]),
            start_depth=1,
            end_depth=4,
            chunk_tokens=256,
            tokens=t,
            chunks=[np.full((256,), float(s), dtype=np.float32) for _ in range(4)],
            snapshot=np.full((256,), float(s), dtype=np.float32),
        )
        keys.append(k)
        assert lru_store.disk_bytes_held <= lru_store.disk_byte_budget
    assert lru_store.disk_evictions >= 3
    assert lru_store.entry_count == 2
    assert not lru_store.contains(keys[0]) and lru_store.contains(keys[-1])
    freed = lru_store.clear()
    assert freed > 0 and lru_store.disk_bytes_held == 0 and len(list(lru_dir.glob("*.pfxd"))) == 0


def test_prefix_disk_demote_snapshot_to_disk_and_o1_reload_cpu(tmp_path: Path) -> None:
    """Verify HiState `demote_snapshot_to_disk` + `match(..., restore_deepest_snapshot_from_disk=True)` (`fs-h2bc`)."""
    disk = PrefixDiskStore(tmp_path / "histate", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True)
    pt = PrefixTree(chunk_tokens=256, byte_budget=64 << 20, admission_min_hits=1, disk_store=disk)
    rng = np.random.default_rng(2026)

    # Insert 12-chunk (3072-tok) chain; demote stride=2 snapshots (d=2,4,6,8,10) to SSD; keep only d=12 in RAM.
    toks = [40000 + i for i in range(12 * 256)]
    keys: list[str] = []
    snaps: dict[int, tuple[mx.array, ...]] = {}
    parent = None
    for d in range(1, 13):
        kv = mx.array(rng.standard_normal((1, 2, 256, 8)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(kv)
        k = pt.insert(parent=parent, tokens=toks[(d - 1) * 256 : d * 256], depth=d, chunk=kv)
        assert k is not None
        keys.append(k)
        parent = k
        if d % 2 == 0:
            snap = (
                mx.array(rng.standard_normal((1, 3, 32)).astype(np.float32)).astype(mx.bfloat16),
                mx.array(rng.standard_normal((1, 4, 16, 16)).astype(np.float32)),
            )
            mx.eval(*snap)
            snaps[d] = snap
            if d <= 6:
                ram_before = pt.bytes_held
                assert pt.attach_snapshot(k, snap) is True
                assert pt.bytes_held > ram_before
                assert pt.demote_snapshot_to_disk(k, session_tokens=12 * 256) is True
                assert pt.bytes_held == ram_before  # snapshot cleared from RAM; KV chunk stays hot!
            elif d < 12:
                ram_before = pt.bytes_held
                assert pt.demote_snapshot_to_disk(k, snapshot=snap, session_tokens=12 * 256) is True
                assert pt.bytes_held == ram_before
            else:
                assert pt.attach_snapshot(k, snap) is True

    assert pt.node_count == 12
    assert pt.snapshot_count == 1  # Only deepest d=12 in RAM
    assert disk.snapshot_entry_count == 5  # d=2,4,6,8,10 on SSD as .pfxs
    assert len(list((tmp_path / "histate").glob("*.pfxd"))) == 0  # Zero KV chunk disk writes!
    assert len(list((tmp_path / "histate").glob("*.pfxs"))) == 5
    assert pt.has_snapshot(keys[7]) is True  # d=8 snapshot-on-disk intact

    # Mid-context branch at d=8 (2048 tok): O(1) single-snapshot SSD reload (disk_hits += 1) & 0.0 ULP bit-exact!
    branch_8 = toks[: 8 * 256] + [888888 + i for i in range(512)]
    hits0 = disk.disk_hits
    m8 = pt.match(branch_8, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m8.reused_tokens == 8 * 256 and len(m8.chunks) == 8
    assert disk.disk_hits == hits0 + 1
    _assert_bit_exact(snaps[8], m8.snapshot, "demoted_snap_d8")

    # `restore_deepest_snapshot_from_disk=False` skips SSD snapshots (only d=12 is in RAM)
    m8_ram_only = pt.match(branch_8, needs_snapshot=True, restore_deepest_snapshot_from_disk=False)
    assert m8_ram_only.is_empty and m8_ram_only.replayed_tokens == 8 * 256

    # Deepest d=12 hits in RAM with zero SSD reads
    hits1 = disk.disk_hits
    m12 = pt.match(toks, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m12.reused_tokens == 12 * 256
    assert disk.disk_hits == hits1

    # Corrupt .pfxs at d=8 -> fail-closed unlink & clean fallback to intact d=6!
    p8 = tmp_path / "histate" / f"{keys[7]}.pfxs"
    raw = bytearray(p8.read_bytes())
    raw[-PAGE_ALIGN + 16] ^= 0x3C
    p8.write_bytes(raw)
    c0 = disk.disk_corruptions
    m_fb = pt.match(branch_8, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m_fb.reused_tokens == 6 * 256
    assert not p8.exists()
    assert disk.disk_corruptions == c0 + 1
    _assert_bit_exact(snaps[6], m_fb.snapshot, "fallback_snap_d6")

    # Restart persistence: fresh PrefixDiskStore scans existing `.pfxs` cleanly
    disk_re = PrefixDiskStore(tmp_path / "histate", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True)
    assert disk_re.snapshot_entry_count == 4
    reloaded_6 = disk_re.get_snapshot(keys[5], expected_depth=6)
    _assert_bit_exact(snaps[6], reloaded_6, "restarted_snap_d6")
    assert disk_re.clear() > 0 and len(list((tmp_path / "histate").glob("*.pfxs"))) == 0

    # Write-wear guard: unpinned 1st-sighting prompt rejects `demote_snapshot_to_disk` and keeps RAM snapshot intact
    disk_w = PrefixDiskStore(
        tmp_path / "wear_demote", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2, pin_session=False
    )
    pt_w = PrefixTree(chunk_tokens=256, byte_budget=64 << 20, admission_min_hits=1, disk_store=disk_w)
    utoks = [77000 + i for i in range(4 * 256)]
    pu = None
    for d in range(1, 5):
        pu = pt_w.insert(parent=pu, tokens=utoks[(d - 1) * 256 : d * 256], depth=d, chunk=b"k" * 1024)
    assert pt_w.attach_snapshot(pu, b"s" * 2048) is True
    assert pt_w.demote_snapshot_to_disk(pu) is False
    assert disk_w.written_bytes == 0 and pt_w.snapshot_count == 1


def test_prefix_tree_session_id_release_and_multisession_replay_cpu(tmp_path: Path) -> None:
    """Verify Part C `session_id` + `release_session()` preserves shared prefixes and cuts dead occupancy >= 30%."""
    # 1. Shared prefix + cross-tier demoted `.pfxs` preservation check
    disk_sh = PrefixDiskStore(tmp_path / "shared", disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True)
    pt_sh = PrefixTree(chunk_tokens=256, byte_budget=64 << 20, admission_min_hits=1, disk_store=disk_sh)
    shared = [100 + i for i in range(4 * 256)]
    s1_priv = [20000 + i for i in range(2 * 256)]
    s2_priv = [30000 + i for i in range(2 * 256)]

    p1 = None
    k4 = None
    for d in range(1, 7):
        seg = (shared + s1_priv)[(d - 1) * 256 : d * 256]
        p1 = pt_sh.insert(parent=p1, tokens=seg, depth=d, chunk=b"c" * 2048, session_id="s1")
        if d == 4:
            k4 = p1
            assert pt_sh.demote_snapshot_to_disk(k4, snapshot=b"S4" * 2048, session_tokens=6 * 256) is True
    assert pt_sh.attach_snapshot(p1, b"S6" * 2048, session_id="s1") is True

    m2 = pt_sh.match(shared + s2_priv, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m2.reused_tokens == 4 * 256 and m2.snapshot == b"S4" * 2048
    pt_sh.record(m2, restored=True, session_id="s2")
    p2 = m2.keys[-1]
    for d in range(5, 7):
        seg = (shared + s2_priv)[(d - 1) * 256 : d * 256]
        p2 = pt_sh.insert(parent=p2, tokens=seg, depth=d, chunk=b"d" * 2048, session_id="s2")
    assert pt_sh.attach_snapshot(p2, b"T6" * 2048, session_id="s2") is True

    # Release s1 with evict=True: s1 private leaves removed, shared d=1..4 + shared .pfxs intact for s2!
    pt_sh.release_session("s1", evict=True)
    assert pt_sh.node_count == 6
    assert disk_sh.peek_snapshot(k4) is not None
    m2_check = pt_sh.match(shared + [999] * 256, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m2_check.reused_tokens == 4 * 256 and m2_check.snapshot == b"S4" * 2048

    # Release s2 with evict=True: all RAM + SSD entries cleanly reclaimed
    pt_sh.release_session("s2", evict=True)
    assert pt_sh.node_count == 0 and pt_sh.bytes_held == 0
    assert disk_sh.entry_count == 0 and disk_sh.disk_bytes_held == 0

    # 2. Deterministic multi-session coding-agent trace replay under tight RAM + SSD budgets
    chunk_bytes = 64 * 1024
    snap_bytes = 256 * 1024
    ram_budget = 34 * chunk_bytes + 4 * snap_bytes
    ssd_budget = 6 * (288 * 1024)
    shared_prefixes = [[1_000_000 * (p + 1) + i for i in range(4 * 256)] for p in range(2)]
    events: list[tuple[str, int, int]] = []
    for wave in range(3):
        base_s = wave * 6
        active_s = [base_s + 0, base_s + 1, base_s + 2]
        short_s = [base_s + 3, base_s + 4, base_s + 5]
        for s in active_s:
            events.append(("turn", s, 1))
        for s in short_s:
            events.append(("turn", s, 1))
            events.append(("turn", s, 2))
            events.append(("complete", s, 0))
        for s in active_s:
            events.append(("turn", s, 2))
        for s in active_s:
            events.append(("turn", s, 3))
            events.append(("complete", s, 0))

    def _run_trace(use_release: bool) -> tuple[float, float, float]:
        d_store = PrefixDiskStore(
            tmp_path / ("rel" if use_release else "lru"),
            disk_byte_budget=ssd_budget,
            min_disk_tokens=1024,
            admission_min_hits=2,
            pin_session=True,
        )
        tree = PrefixTree(chunk_tokens=256, byte_budget=ram_budget, admission_min_hits=1, disk_store=d_store)
        completed: set[str] = set()
        key_owner: dict[str, str] = {}
        lookups = hits = 0
        dead_ram: list[float] = []
        dead_ssd: list[float] = []
        c_blob = b"\x11" * chunk_bytes
        s_blob = b"\x22" * snap_bytes
        for etype, s_idx, turn_no in events:
            sid = f"sess_{s_idx}"
            tag = sid if use_release else None
            if etype == "complete":
                completed.add(sid)
                if use_release:
                    tree.release_session(sid, evict=False)
            else:
                n_priv = 4 + 2 * turn_no
                toks = shared_prefixes[s_idx % 2] + [10_000_000 + s_idx * 100_000 + i for i in range(n_priv * 256)]
                prev_toks = (4 + 2 * (turn_no - 1)) * 256 if turn_no > 1 else 0
                m = tree.match(toks, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
                if turn_no > 1:
                    lookups += 1
                    if m.reused_tokens >= prev_toks:
                        hits += 1
                tree.record(m, restored=not m.is_empty, session_id=tag)
                pk = m.keys[-1] if m.keys else None
                total_c = len(toks) // 256
                for d in range(len(m.keys) + 1, total_c + 1):
                    nk = tree.insert(
                        parent=pk,
                        tokens=toks[(d - 1) * 256 : d * 256],
                        depth=d,
                        chunk=c_blob,
                        session_id=tag,
                    )
                    if nk is None:
                        break
                    if d > 4:
                        key_owner[nk] = sid
                    if d % 2 == 0 and d < total_c:
                        tree.demote_snapshot_to_disk(nk, snapshot=s_blob, session_tokens=len(toks))
                    elif d == total_c:
                        tree.attach_snapshot(nk, s_blob, session_id=tag)
                    pk = nk
            if completed:
                d_ram = sum(nd.total_bytes for k, nd in tree._nodes.items() if key_owner.get(k) in completed)
                dead_ram.append(d_ram / max(1, tree.bytes_held))
                d_ssd = sum(sm.file_bytes for k, sm in d_store._snapshots.items() if key_owner.get(k) in completed) + sum(
                    em.file_bytes for k, em in d_store._index.items() if key_owner.get(k) in completed
                )
                dead_ssd.append(d_ssd / max(1, d_store.disk_bytes_held))
        return hits / max(1, lookups), float(np.mean(dead_ram)), float(np.mean(dead_ssd))

    lru_hit, lru_dead_ram, lru_dead_ssd = _run_trace(False)
    rel_hit, rel_dead_ram, rel_dead_ssd = _run_trace(True)
    assert rel_hit > lru_hit + 0.20
    assert (lru_dead_ram - rel_dead_ram) / max(lru_dead_ram, 1e-9) >= 0.30
    assert (lru_dead_ssd - rel_dead_ssd) / max(lru_dead_ssd, 1e-9) >= 0.30
