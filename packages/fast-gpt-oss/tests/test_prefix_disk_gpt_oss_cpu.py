"""Pure-CPU tests for `fs-ezpa`: `FastGptOssEngine` `PrefixDiskStore` wiring & `fast-gpt-oss` CLI flags."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss import cli as gpt_oss_cli
from fast_gpt_oss.engine import FastGptOssEngine
from fast_shared.prefix_disk import FILE_EXT

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from test_fast_gpt_oss import _build_synthetic_mxfp4_model_dir  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_device():
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)


def _build_chunk_aligned_prefix(tok: Any, seed_phrase: str, exact_tokens: int = 1024) -> str:
    """Build a text prefix whose tokenization has exact length `exact_tokens` (leaving room for a <128-tok turn tail)."""
    unit = f"{seed_phrase} alpha beta gamma delta epsilon zeta eta theta "
    unit_ids = tok.encode(unit)
    assert len(unit_ids) > 0
    reps = (exact_tokens // len(unit_ids)) + 2
    raw_ids = (unit_ids * reps)[:exact_tokens]
    text = tok.decode(raw_ids)
    # Re-encode and trim/pad cleanly to keep total prompt chunks deterministic at `exact_tokens // 128`
    cur_ids = tok.encode(text)
    pad_tok = tok.encode(" alpha")[0]
    while len(cur_ids) < exact_tokens:
        cur_ids.append(pad_tok)
    if len(cur_ids) > exact_tokens:
        cur_ids = cur_ids[:exact_tokens]
    text = tok.decode(cur_ids)
    # Verify final text stays within [exact_tokens, exact_tokens + 64) so `p = f"{text} || q1"` has exactly `exact_tokens // 128` full chunks
    final_len = len(tok.encode(text))
    assert exact_tokens <= final_len < exact_tokens + 64
    return text


def test_gpt_oss_prefix_disk_disabled_default_zero_overhead_cpu(tmp_path: Path) -> None:
    """Default `prefix_disk_dir=None` (and `prefix_cache_mb=0`) creates zero disk state; invalid bounds fail closed."""
    mdir = _build_synthetic_mxfp4_model_dir(tmp_path / "mxfp4", tmp_path / "tok")
    eng_none = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb="auto",
        prefix_chunk_tokens=128,
    )
    try:
        assert eng_none.prefix_tree is not None
        assert eng_none.prefix_disk_store is None
        assert eng_none.prefix_tree.disk_store is None
        assert "prefix_disk" not in eng_none.prefix_tree_stats()
        res = eng_none.generate_batch(
            ["short prompt alpha beta"],
            max_tokens=4,
            reasoning_effort="skip",
            use_chat_template=False,
        )
        assert "prefix_disk" not in res.stats
    finally:
        eng_none.close()

    # prefix_cache_mb=0 disables both PrefixTree and PrefixDiskStore even if prefix_disk_dir is given
    off_dir = tmp_path / "disk_disabled"
    eng_off = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=0,
        prefix_disk_dir=off_dir,
    )
    try:
        assert eng_off.prefix_tree is None
        assert eng_off.prefix_disk_store is None
        assert not off_dir.exists()
        assert "prefix_disk" not in eng_off.prefix_tree_stats()
    finally:
        eng_off.close()

    # Fail-closed validation (Row 168 bounds)
    with pytest.raises(ValueError, match="prefix_disk_budget_mb"):
        FastGptOssEngine(
            home=tmp_path / "home",
            model_dir=mdir,
            vocab_out=276,
            warmup=False,
            prefix_disk_dir=tmp_path / "bad_budget",
            prefix_disk_budget_mb=-1,
        )
    with pytest.raises(ValueError, match="min_disk_tokens"):
        FastGptOssEngine(
            home=tmp_path / "home",
            model_dir=mdir,
            vocab_out=276,
            warmup=False,
            prefix_disk_dir=tmp_path / "bad_min_tok",
            prefix_disk_min_tokens=512,
        )
    with pytest.raises(ValueError, match="admission_min_hits"):
        FastGptOssEngine(
            home=tmp_path / "home",
            model_dir=mdir,
            vocab_out=276,
            warmup=False,
            prefix_disk_dir=tmp_path / "bad_hits",
            prefix_disk_admission_min_hits=1,
        )


def test_gpt_oss_prefix_disk_zero_ulp_kv_swa_roundtrip_and_restart_reload_cpu(
    tmp_path: Path,
) -> None:
    """Verify 0.0 ULP KV+SWA tensor round-trip, close() auto-flush, and fresh-engine restart reload (B=1 & batched)."""
    mdir = _build_synthetic_mxfp4_model_dir(tmp_path / "mxfp4", tmp_path / "tok")
    disk_dir = tmp_path / "gpt_oss_disk"

    ref_eng = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=0,
    )
    eng1 = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=64,
        prefix_chunk_tokens=128,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    try:
        assert eng1.prefix_tree is not None and eng1.prefix_disk_store is not None
        assert eng1.prefix_tree.disk_store is eng1.prefix_disk_store

        shared_prefix = _build_chunk_aligned_prefix(eng1.tokenizer, "contract clause", exact_tokens=1024)
        p_t1 = f"{shared_prefix} || q1"
        p_t2 = f"{shared_prefix} || q2"
        p_t3 = f"{shared_prefix} || q3"

        r_t1 = eng1.generate(p_t1, max_tokens=10, reasoning_effort="skip", use_chat_template=False)
        r_ref_t1 = ref_eng.generate(p_t1, max_tokens=10, reasoning_effort="skip", use_chat_template=False)
        assert r_t1.token_ids == r_ref_t1.token_ids

        # Capture in-RAM KV chunks + SWA snapshot before flushing to disk to verify exact 0.0 ULP reload
        ids_t2 = eng1.encode_prompts([p_t2], use_chat_template=False)[0]
        ram_match = eng1.prefix_tree.match(ids_t2, limit=1024, needs_snapshot=True)
        assert not ram_match.is_empty and ram_match.reused_tokens == 1024
        assert ram_match.snapshot is not None
        ram_chunks_np = [
            [(np.asarray(k), np.asarray(v)) for k, v in ch] for ch in ram_match.chunks
        ]
        ram_snap_np = [(np.asarray(k), np.asarray(v)) for k, v in ram_match.snapshot]

        # close() automatically flushes eligible prefix chains to L2 SSD before clearing RAM!
        eng1.close()
        assert eng1.prefix_disk_store.written_bytes > 0
        assert eng1.prefix_disk_store.entry_count >= 1
        assert eng1.prefix_tree.bytes_held == 0

        # Fresh engine instance sharing `disk_dir` reloads transparently from SSD at 0.0 ULP!
        eng2 = FastGptOssEngine(
            home=tmp_path / "home",
            model_dir=mdir,
            vocab_out=276,
            warmup=False,
            prefix_cache_mb=64,
            prefix_chunk_tokens=128,
            prefix_disk_dir=disk_dir,
            prefix_disk_budget_mb=128,
            prefix_disk_min_tokens=1024,
            prefix_disk_admission_min_hits=2,
            prefix_disk_pin_sessions=True,
        )
        try:
            assert eng2.prefix_tree is not None and eng2.prefix_disk_store is not None
            assert eng2.prefix_tree.node_count == 0
            assert eng2.prefix_disk_store.entry_count >= 1

            disk_match = eng2.prefix_tree.match(ids_t2, limit=1024, needs_snapshot=True)
            assert not disk_match.is_empty and disk_match.reused_tokens == 1024
            assert disk_match.snapshot is not None
            assert eng2.prefix_disk_store.disk_hits >= 1
            assert eng2.prefix_disk_store.read_bytes > 0

            # 0.0 ULP bit-exact tensor equality on every full-attention KV chunk & SWA snapshot
            assert len(disk_match.chunks) == len(ram_chunks_np)
            for ch_disk, ch_ram in zip(disk_match.chunks, ram_chunks_np):
                assert len(ch_disk) == len(ch_ram)
                for (kd, vd), (kr, vr) in zip(ch_disk, ch_ram):
                    assert np.array_equal(np.asarray(kd), kr)
                    assert np.array_equal(np.asarray(vd), vr)
            assert len(disk_match.snapshot) == len(ram_snap_np)
            for (kd, vd), (kr, vr) in zip(disk_match.snapshot, ram_snap_np):
                assert np.array_equal(np.asarray(kd), kr)
                assert np.array_equal(np.asarray(vd), vr)

            # Live B=1 greedy parity on SSD reload
            r_t2 = eng2.generate(p_t2, max_tokens=10, reasoning_effort="skip", use_chat_template=False)
            r_ref_t2 = ref_eng.generate(p_t2, max_tokens=10, reasoning_effort="skip", use_chat_template=False)
            assert r_t2.token_ids == r_ref_t2.token_ids

            # Live batched wave parity + stats["prefix_disk"] exposure
            w_res = eng2.generate_batch(
                [p_t2, p_t3],
                max_tokens=10,
                reasoning_effort="skip",
                use_chat_template=False,
                mode="batched",
                batch_size=2,
            )
            w_ref = ref_eng.generate_batch(
                [p_t2, p_t3],
                max_tokens=10,
                reasoning_effort="skip",
                use_chat_template=False,
                mode="batched",
                batch_size=2,
            )
            assert w_res.items[0].token_ids == w_ref.items[0].token_ids
            assert w_res.items[1].token_ids == w_ref.items[1].token_ids
            assert "prefix_disk" in w_res.stats
            assert w_res.stats["prefix_disk"]["disk_hits"] >= 2
            assert "prefix_disk" in eng2.prefix_tree_stats()
        finally:
            eng2.close()
    finally:
        ref_eng.close()


def test_gpt_oss_prefix_disk_unpinned_turn1_zero_write_and_pin_session_cpu(
    tmp_path: Path,
) -> None:
    """Row 168 write-wear guard: unpinned Turn-1 writes 0 B; Turn-2 or explicit pin_prefix_session() admits."""
    mdir = _build_synthetic_mxfp4_model_dir(tmp_path / "mxfp4", tmp_path / "tok")

    # Case 1: unpinned with admission_min_hits=2 under numeric prefix_cache_mb (tree writes Turn 1, disk blocks Turn 1)
    eng = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=64,
        prefix_chunk_tokens=128,
        prefix_disk_dir=tmp_path / "unpinned_disk",
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
    )
    try:
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        shared = _build_chunk_aligned_prefix(eng.tokenizer, "wear guard", exact_tokens=1024)
        _ = eng.generate(f"{shared} || turn 1", max_tokens=4, reasoning_effort="skip", use_chat_template=False)
        assert eng.prefix_tree.flush_to_disk() == 0
        assert eng.prefix_disk_store.written_bytes == 0
        assert eng.prefix_disk_store.disk_admission_rejects >= 1

        # Turn 2 hits RAM (observes sighting #2 on disk_store) -> now flush_to_disk admits!
        _ = eng.generate(f"{shared} || turn 2", max_tokens=4, reasoning_effort="skip", use_chat_template=False)
        assert eng.prefix_tree.flush_to_disk() == 1
        assert eng.prefix_disk_store.written_bytes > 0
    finally:
        eng.close()

    # Case 2: under prefix_cache_mb="auto" (tree admission_min_hits=2), explicit pin_prefix_session enables Turn-1 spill
    eng_auto = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb="auto",
        prefix_chunk_tokens=128,
        prefix_disk_dir=tmp_path / "auto_pinned_disk",
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
    )
    try:
        assert eng_auto.prefix_tree is not None and eng_auto.prefix_disk_store is not None
        shared_a = _build_chunk_aligned_prefix(eng_auto.tokenizer, "auto unpinned", exact_tokens=1024)
        _ = eng_auto.generate(f"{shared_a} || t1", max_tokens=4, reasoning_effort="skip", use_chat_template=False)
        assert eng_auto.prefix_tree.flush_to_disk() == 0
        assert eng_auto.prefix_disk_store.written_bytes == 0

        shared_b = _build_chunk_aligned_prefix(eng_auto.tokenizer, "auto explicit pin", exact_tokens=1024)
        ids_b = eng_auto.encode_prompts([f"{shared_b} || t1"], use_chat_template=False)[0]
        assert eng_auto.pin_prefix_session(ids_b, pinned=True) is True
        _ = eng_auto.generate(f"{shared_b} || t1", max_tokens=4, reasoning_effort="skip", use_chat_template=False)
        assert eng_auto.prefix_tree.flush_to_disk() == 1
        assert eng_auto.prefix_disk_store.written_bytes > 0
    finally:
        eng_auto.close()


def test_gpt_oss_prefix_disk_fail_closed_crc32_corruption_and_clear_disk_cpu(
    tmp_path: Path,
) -> None:
    """Corrupting a `.pfxd` file fails closed (unlinks file, increments `disk_corruptions`, clean cold parity)."""
    mdir = _build_synthetic_mxfp4_model_dir(tmp_path / "mxfp4", tmp_path / "tok")
    disk_dir = tmp_path / "corrupt_disk"
    ref_eng = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=0,
    )
    eng = FastGptOssEngine(
        home=tmp_path / "home",
        model_dir=mdir,
        vocab_out=276,
        warmup=False,
        prefix_cache_mb=64,
        prefix_chunk_tokens=128,
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    try:
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        shared = _build_chunk_aligned_prefix(eng.tokenizer, "crc guard", exact_tokens=1024)
        p1 = f"{shared} || q1"
        p2 = f"{shared} || q2"
        _ = eng.generate(p1, max_tokens=6, reasoning_effort="skip", use_chat_template=False)
        assert eng.prefix_tree.flush_to_disk() == 1
        eng.prefix_tree.clear()

        pfxd_files = list(disk_dir.glob(f"*{FILE_EXT}"))
        assert len(pfxd_files) == 1
        corrupt_target = pfxd_files[0]
        raw = bytearray(corrupt_target.read_bytes())
        # Corrupt inside the CRC32-protected JSON header (offset 72, right after 64 B preamble)
        raw[72] ^= 0xFF
        corrupt_target.write_bytes(bytes(raw))

        r_after = eng.generate(p2, max_tokens=8, reasoning_effort="skip", use_chat_template=False)
        r_ref = ref_eng.generate(p2, max_tokens=8, reasoning_effort="skip", use_chat_template=False)
        assert r_after.token_ids == r_ref.token_ids
        assert eng.prefix_disk_store.disk_corruptions >= 1
        assert not corrupt_target.exists()

        # Re-flush & test clear_prefix_cache(clear_disk=True)
        assert eng.prefix_tree.flush_to_disk() == 1
        assert eng.prefix_disk_store.entry_count == 1
        eng.clear_prefix_cache(clear_disk=True)
        assert eng.prefix_tree.node_count == 0
        assert eng.prefix_disk_store.entry_count == 0
    finally:
        eng.close()
        ref_eng.close()


def test_gpt_oss_cli_prefix_disk_flags_and_serve_startup_log_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Part A: verify `fast-gpt-oss` CLI `--prefix-disk-*` defaults, explicit propagation, validation, and serve logs."""
    parser = gpt_oss_cli.build_parser()
    disk_dir = tmp_path / "cli_disk"

    # 1. Default omitted across generate/extract/parquet/serve -> zero prefix_disk kwargs
    for argv in (
        ["generate", "hello"],
        ["extract", "in.jsonl", "out.jsonl"],
        ["parquet", "in.parquet", "out.parquet"],
        ["serve"],
    ):
        args = parser.parse_args(argv)
        assert args.prefix_disk_dir is None
        kw = gpt_oss_cli._engine_kwargs(args)
        assert "prefix_disk_dir" not in kw

    # 2. Explicit flags propagate cleanly across all subcommands & into _make_engine
    for argv in (
        [
            "generate",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "3",
            "--prefix-disk-pin-sessions",
            "hello",
        ],
        [
            "extract",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "3",
            "--prefix-disk-pin-sessions",
            "in.jsonl",
            "out.jsonl",
        ],
        [
            "parquet",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "3",
            "--prefix-disk-pin-sessions",
            "in.parquet",
            "out.parquet",
        ],
        [
            "serve",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "3",
            "--prefix-disk-pin-sessions",
        ],
    ):
        args = parser.parse_args(argv)
        kw = gpt_oss_cli._engine_kwargs(args)
        assert kw["prefix_disk_dir"] == str(disk_dir)
        assert kw["prefix_disk_budget_mb"] == 512
        assert kw["prefix_disk_min_tokens"] == 1024
        assert kw["prefix_disk_admission_min_hits"] == 3
        assert kw["prefix_disk_pin_sessions"] is True

    # 3. Invalid Row 168 bounds rejected at CLI parse time
    for bad_argv in (
        ["serve", "--prefix-disk-budget-mb", "-1"],
        ["serve", "--prefix-disk-min-tokens", "512"],
        ["serve", "--prefix-disk-admission-min-hits", "1"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_argv)

    # 4. _cmd_serve forwards kwargs to FastGptOssEngine and logs PII-free prefix_disk status
    captured_init: list[dict[str, Any]] = []

    class _FakeEngine:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.append(kwargs)
            self.model = SimpleNamespace(vocab_n=276)
            self.default_mode = "auto"
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _FakeServer:
        def __init__(self, eng: Any, **kwargs: Any) -> None:
            self.host = kwargs.get("host", "127.0.0.1")
            self.port = kwargs.get("port", 8080)
            self.adapter = SimpleNamespace(model_name="openai/gpt-oss-20b")

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def stop(self) -> None:
            pass

    monkeypatch.setattr(gpt_oss_cli, "FastGptOssEngine", _FakeEngine)
    monkeypatch.setattr(gpt_oss_cli, "FastGptOssServer", _FakeServer)

    assert gpt_oss_cli._cmd_serve(parser.parse_args(["serve", "--no-warmup"])) == 0
    out_off = capsys.readouterr().out
    assert "prefix_disk=off" in out_off
    assert "prefix_disk_dir" not in captured_init[-1]

    assert (
        gpt_oss_cli._cmd_serve(
            parser.parse_args(
                [
                    "serve",
                    "--no-warmup",
                    "--prefix-disk-dir",
                    str(disk_dir),
                    "--prefix-disk-budget-mb",
                    "768",
                    "--prefix-disk-min-tokens",
                    "1024",
                    "--prefix-disk-pin-sessions",
                ]
            )
        )
        == 0
    )
    out_on = capsys.readouterr().out
    assert "prefix_disk=on(budget_mb=768,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out_on
    assert str(disk_dir) not in out_on
    assert captured_init[-1]["prefix_disk_dir"] == str(disk_dir)
    assert captured_init[-1]["prefix_disk_budget_mb"] == 768
    assert captured_init[-1]["prefix_disk_min_tokens"] == 1024
    assert captured_init[-1]["prefix_disk_pin_sessions"] is True
