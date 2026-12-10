"""Pure-CPU tests for `fs-ezpa`: `FastQwen4Engine` `PrefixDiskStore` wiring & `fast-qwen4` CLI flags."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest

from fast_qwen4 import FastQwen4Engine, Qwen4Tokenizer
from fast_qwen4 import cli as q4_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.prefix_disk import FILE_EXT

from test_fast_qwen4_rolling_cpu import _build_toy_model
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


def test_fast_qwen4_engine_prefix_disk_default_none_zero_overhead_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Default `prefix_disk_dir=None` (and `prefix_cache_mb=0`) creates zero disk state; invalid bounds fail closed."""
    tok = Qwen4Tokenizer(toy_dir)

    def _fresh_model(tag: str) -> Any:
        d = tmp_path / tag
        d.mkdir(parents=True, exist_ok=True)
        return _build_toy_model(
            d,
            tok,
            layer_types=["linear_attention", "full_attention"],
            seed=91,
            with_ple=True,
        )

    with FastQwen4Engine(
        model=_fresh_model("m_none"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
    ) as eng:
        assert eng.prefix_disk_store is None
        assert "prefix_disk" not in eng.prefix_tree_stats()
        res = eng.generate_batch([[3, 4, 5, 6]], max_tokens=4, use_chat_template=False, loop_abort=False)
        assert "prefix_disk" not in res.stats

    off_dir = tmp_path / "q4_disabled_dir"
    with FastQwen4Engine(
        model=_fresh_model("m_off"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_cache_mb=0,
        prefix_disk_dir=off_dir,
    ) as eng_off:
        assert eng_off.prefix_disk_store is None
        assert not off_dir.exists()
        assert "prefix_disk" not in eng_off.prefix_tree_stats()

    m_val = _fresh_model("m_val")
    try:
        with pytest.raises(ValueError, match="prefix_disk_budget_mb"):
            FastQwen4Engine(
                model=m_val,
                tokenizer=tok,
                prefix_disk_dir=tmp_path / "bad_b",
                prefix_disk_budget_mb=-1,
            )
        with pytest.raises(ValueError, match="min_disk_tokens"):
            FastQwen4Engine(
                model=m_val,
                tokenizer=tok,
                prefix_disk_dir=tmp_path / "bad_t",
                prefix_disk_min_tokens=512,
            )
        with pytest.raises(ValueError, match="admission_min_hits"):
            FastQwen4Engine(
                model=m_val,
                tokenizer=tok,
                prefix_disk_dir=tmp_path / "bad_h",
                prefix_disk_admission_min_hits=1,
            )
    finally:
        m_val.close()


def test_fast_qwen4_engine_prefix_disk_unpinned_turn1_zero_write_and_pin_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Row 168 wear guard on `FastQwen4Engine`: unpinned Turn-1 writes 0 B; Turn-2 or pin_prefix_session writes."""
    tok = Qwen4Tokenizer(toy_dir)
    prefix_1024 = [((i * 11 + 5) % (tok.mapped_vocab_size - 4)) + 2 for i in range(1024)]
    turn1 = prefix_1024 + [3, 4, 5, 6]
    turn2 = prefix_1024 + [7, 8, 9, 10]

    def _fresh_model(tag: str) -> Any:
        d = tmp_path / tag
        d.mkdir(parents=True, exist_ok=True)
        return _build_toy_model(
            d,
            tok,
            layer_types=["linear_attention", "full_attention"],
            seed=97,
            with_ple=True,
        )

    # 1. Unpinned (admission_min_hits=2): Turn 1 writes 0 B to SSD; Turn 2 admits & spills
    with FastQwen4Engine(
        model=_fresh_model("m_unpinned"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_disk_dir=tmp_path / "q4_unpinned",
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
    ) as eng:
        assert eng.prefix_disk_store is not None
        _ = eng.generate_batch([turn1], max_tokens=4, use_chat_template=False, loop_abort=False)
        assert eng.flush_prefix_disk() == 0
        assert eng.prefix_disk_store.written_bytes == 0

        _ = eng.generate_batch([turn2], max_tokens=4, use_chat_template=False, loop_abort=False)
        eng.flush_prefix_disk()
        assert eng.prefix_disk_store.written_bytes > 0

    # 2. Explicit pin_prefix_session() before first generate_batch enables 1st-turn SSD spill!
    with FastQwen4Engine(
        model=_fresh_model("m_pinned"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_disk_dir=tmp_path / "q4_explicit_pin",
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=False,
    ) as eng_pin:
        assert eng_pin.prefix_disk_store is not None
        assert eng_pin.pin_prefix_session(turn1, pinned=True) is True
        _ = eng_pin.generate_batch([turn1], max_tokens=4, use_chat_template=False, loop_abort=False)
        eng_pin.flush_prefix_disk()
        assert eng_pin.prefix_disk_store.written_bytes > 0


def test_fast_qwen4_engine_prefix_disk_zero_ulp_restart_reload_and_crc32_corruption_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Verify restart reload across fresh `FastQwen4Engine` instances, 0 token drift, and fail-closed CRC32 unlink."""
    tok = Qwen4Tokenizer(toy_dir)
    prefix_1024 = [((i * 17 + 3) % (tok.mapped_vocab_size - 4)) + 2 for i in range(1024)]
    turn1 = prefix_1024 + [3, 4, 5, 6]
    turn2 = prefix_1024 + [7, 8, 9, 10]
    turn3 = prefix_1024 + [11, 12, 13, 14]
    disk_dir = tmp_path / "q4_restart_disk"

    def _fresh_model(tag: str) -> Any:
        d = tmp_path / tag
        d.mkdir(parents=True, exist_ok=True)
        return _build_toy_model(
            d,
            tok,
            layer_types=["linear_attention", "full_attention"],
            seed=103,
            with_ple=True,
        )

    # Cold reference without prefix cache
    with FastQwen4Engine(
        model=_fresh_model("m_ref"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_cache_mb=0,
    ) as ref_eng:
        cold_t2 = ref_eng.generate_batch(
            [turn2], max_tokens=8, use_chat_template=False, loop_abort=False
        )
        cold_t3 = ref_eng.generate_batch(
            [turn3], max_tokens=8, use_chat_template=False, loop_abort=False
        )

    # Engine 1 populates & auto-flushes to SSD on close()
    eng1 = FastQwen4Engine(
        model=_fresh_model("m_eng1"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    assert eng1.prefix_disk_store is not None
    r1 = eng1.generate_batch([turn1], max_tokens=4, use_chat_template=False, loop_abort=False)
    assert r1.stats["prefix_published"] >= 1
    assert "prefix_disk" in r1.stats
    eng1.close()
    assert eng1.prefix_disk_store.written_bytes > 0
    assert eng1.prefix_disk_store.entry_count >= 1

    # Fresh Engine 2 reloads transparently from SSD with 0 token drift!
    with FastQwen4Engine(
        model=_fresh_model("m_eng2"),
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="int8_ef4",
        prefix_disk_dir=disk_dir,
        prefix_disk_budget_mb=64,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    ) as eng2:
        assert eng2.prefix_disk_store is not None
        assert eng2.prefix_disk_store.entry_count >= 1
        r2 = eng2.generate_batch([turn2], max_tokens=8, use_chat_template=False, loop_abort=False)
        assert r2.stats["prefix_hits"] == 1
        assert r2.stats["prefix_reused_tokens"] == 1024
        assert r2.stats["prefix_disk"]["disk_hits"] >= 1
        assert r2.stats["prefix_disk"]["read_bytes"] > 0
        assert r2.items[0].token_ids == cold_t2.items[0].token_ids
        assert "prefix_disk" in eng2.prefix_tree_stats()

        # Corrupt the `.pfxd` segment file inside the CRC32-protected header (offset 72) and clear RAM -> fail-closed unlink!
        eng2.clear_prefix_cache(clear_disk=False)
        pfxd_files = list(disk_dir.glob(f"*{FILE_EXT}"))
        assert len(pfxd_files) >= 1
        for fpath in pfxd_files:
            raw = bytearray(fpath.read_bytes())
            raw[72] ^= 0xFF
            fpath.write_bytes(bytes(raw))

        r3 = eng2.generate_batch([turn3], max_tokens=8, use_chat_template=False, loop_abort=False)
        assert r3.items[0].token_ids == cold_t3.items[0].token_ids
        assert eng2.prefix_disk_store.disk_corruptions >= 1
        assert all(not fpath.exists() for fpath in pfxd_files)


def test_fast_qwen4_cli_prefix_disk_flags_idle_evict_and_serve_log_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Part A: verify `fast-qwen4` CLI `--prefix-disk-*` defaults, explicit propagation, idle-evict, and serve logs."""
    parser = q4_cli.build_parser()
    disk_dir = tmp_path / "q4_cli_disk"

    # 1. Default omitted across generate/chat/extract-parquet/extract-jsonl/serve
    for argv, prof in (
        (["generate", "hello"], "interactive"),
        (["chat", "hello"], "interactive"),
        (["extract-parquet", "--input", "in.parquet", "--output", "out.parquet"], "batch"),
        (["extract-jsonl", "--input", "in.jsonl", "--output", "out.jsonl"], "batch"),
        (["serve"], "interactive"),
    ):
        args = parser.parse_args(argv)
        assert args.prefix_disk_dir is None
        kw = q4_cli._engine_kwargs(args, profile=prof)
        assert "prefix_disk_dir" not in kw

    # 2. Explicit flags propagate cleanly into _engine_kwargs
    for argv, prof in (
        (
            [
                "generate",
                "--prefix-disk-dir",
                str(disk_dir),
                "--prefix-disk-budget-mb",
                "1024",
                "--prefix-disk-min-tokens",
                "1024",
                "--prefix-disk-admission-min-hits",
                "3",
                "--prefix-disk-pin-sessions",
                "hello",
            ],
            "interactive",
        ),
        (
            [
                "extract-parquet",
                "--prefix-disk-dir",
                str(disk_dir),
                "--prefix-disk-budget-mb",
                "1024",
                "--prefix-disk-min-tokens",
                "1024",
                "--prefix-disk-admission-min-hits",
                "3",
                "--prefix-disk-pin-sessions",
                "--input",
                "in.parquet",
                "--output",
                "out.parquet",
            ],
            "batch",
        ),
        (
            [
                "extract-jsonl",
                "--prefix-disk-dir",
                str(disk_dir),
                "--prefix-disk-budget-mb",
                "1024",
                "--prefix-disk-min-tokens",
                "1024",
                "--prefix-disk-admission-min-hits",
                "3",
                "--prefix-disk-pin-sessions",
                "--input",
                "in.jsonl",
                "--output",
                "out.jsonl",
            ],
            "batch",
        ),
        (
            [
                "serve",
                "--prefix-disk-dir",
                str(disk_dir),
                "--prefix-disk-budget-mb",
                "1024",
                "--prefix-disk-min-tokens",
                "1024",
                "--prefix-disk-admission-min-hits",
                "3",
                "--prefix-disk-pin-sessions",
            ],
            "interactive",
        ),
    ):
        args = parser.parse_args(argv)
        kw = q4_cli._engine_kwargs(args, profile=prof)
        assert kw["prefix_disk_dir"] == str(disk_dir)
        assert kw["prefix_disk_budget_mb"] == 1024
        assert kw["prefix_disk_min_tokens"] == 1024
        assert kw["prefix_disk_admission_min_hits"] == 3
        assert kw["prefix_disk_pin_sessions"] is True

    # 3. Invalid Row 168 bounds rejected by parser
    for bad_argv in (
        ["serve", "--prefix-disk-budget-mb", "-1"],
        ["serve", "--prefix-disk-min-tokens", "512"],
        ["serve", "--prefix-disk-admission-min-hits", "1"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_argv)

    # 4. serve --idle-unload-sec propagates prefix_disk_dir + all 5 factory_kwargs into SubprocessIdleEngineManager
    import fast_qwen4.server as srv_mod

    seen_engines: list[Any] = []

    class _SpyServer:
        def __init__(self, eng: Any, **kwargs: Any) -> None:
            seen_engines.append(eng)
            self.host = kwargs.get("host", "127.0.0.1")
            self.port = kwargs.get("port", 8080)
            self.adapter = SimpleNamespace(model_name="fast-qwen4")

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    monkeypatch.setattr(srv_mod, "FastQwen4Server", _SpyServer)

    args_idle_off = parser.parse_args(["serve", "--idle-unload-sec", "30"])
    assert q4_cli._cmd_serve(args_idle_off, parser) == 0
    out_off = capsys.readouterr().out
    assert "prefix_disk=off" in out_off
    mgr_off = seen_engines[-1]
    assert isinstance(mgr_off, SubprocessIdleEngineManager)
    assert mgr_off._prefix_disk_dir is None
    assert "prefix_disk_dir" not in mgr_off._factory_kwargs

    args_idle_on = parser.parse_args(
        [
            "serve",
            "--idle-unload-sec",
            "30",
            "--prefix-disk-dir",
            str(disk_dir),
            "--prefix-disk-budget-mb",
            "512",
            "--prefix-disk-min-tokens",
            "1024",
            "--prefix-disk-admission-min-hits",
            "3",
            "--prefix-disk-pin-sessions",
        ]
    )
    assert q4_cli._cmd_serve(args_idle_on, parser) == 0
    out_on = capsys.readouterr().out
    assert "prefix_disk=on(budget_mb=512,min_tokens=1024,admission_min_hits=3,pin_sessions=True)" in out_on
    assert str(disk_dir) not in out_on
    mgr_on = seen_engines[-1]
    assert isinstance(mgr_on, SubprocessIdleEngineManager)
    assert mgr_on._prefix_disk_dir == str(disk_dir)
    assert mgr_on._prefix_disk_budget_mb == 512
    assert mgr_on._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert mgr_on._factory_kwargs["prefix_disk_budget_mb"] == 512
    assert mgr_on._factory_kwargs["prefix_disk_min_tokens"] == 1024
    assert mgr_on._factory_kwargs["prefix_disk_admission_min_hits"] == 3
    assert mgr_on._factory_kwargs["prefix_disk_pin_sessions"] is True
