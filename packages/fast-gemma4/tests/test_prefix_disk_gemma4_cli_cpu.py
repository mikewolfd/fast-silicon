"""Pure-CPU tests for `fs-ezpa` Part A: `fast-gemma4` CLI `--prefix-disk-*` wiring & `serve` propagation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fast_gemma4 import cli as gemma4_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager


def test_gemma4_cli_prefix_disk_defaults_and_explicit_kwargs_cpu(tmp_path: Path) -> None:
    """Verify `--prefix-disk-*` defaults (None/omitted) and explicit propagation across generate/extract/parquet/serve."""
    parser = gemma4_cli.build_parser()
    disk_dir = tmp_path / "gemma4_cli_disk"

    for argv in (
        ["generate", "hello"],
        ["extract", "in.jsonl", "out.jsonl"],
        ["parquet", "in.parquet", "out.parquet"],
        ["serve"],
        ["serve", "--rolling-sse"],
    ):
        args = parser.parse_args(argv)
        assert args.prefix_disk_dir is None
        kw = gemma4_cli._engine_kwargs(args)
        assert "prefix_disk_dir" not in kw
        assert "prefix_disk_budget_mb" not in kw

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
            "--rolling-sse",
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
        kw = gemma4_cli._engine_kwargs(args)
        assert kw["prefix_disk_dir"] == str(disk_dir)
        assert kw["prefix_disk_budget_mb"] == 512
        assert kw["prefix_disk_min_tokens"] == 1024
        assert kw["prefix_disk_admission_min_hits"] == 3
        assert kw["prefix_disk_pin_sessions"] is True

    # Row 168 bounds enforced fail-closed at parse time
    for bad_argv in (
        ["serve", "--prefix-disk-budget-mb", "-1"],
        ["serve", "--prefix-disk-min-tokens", "512"],
        ["serve", "--prefix-disk-admission-min-hits", "1"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_argv)


def test_gemma4_cli_serve_idle_evict_and_startup_log_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `gemma4 serve` propagates `--prefix-disk-*` into `SubprocessIdleEngineManager` and logs PII-free status."""
    parser = gemma4_cli.build_parser()
    disk_dir = tmp_path / "gemma4_serve_disk"
    seen_engines: list[Any] = []

    class _SpyServer:
        def __init__(self, eng: Any) -> None:
            self.engine = eng
            self.host = "127.0.0.1"
            self.port = 8080
            self.adapter = SimpleNamespace(model_name="google/gemma-4-E2B-it")
            self.stopped = False

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def stop(self) -> None:
            self.stopped = True

    def _fake_build(args: Any, eng: Any, *, is_subprocess_idle: bool = False) -> _SpyServer:
        _ = (args, is_subprocess_idle)
        seen_engines.append(eng)
        return _SpyServer(eng)

    monkeypatch.setattr(gemma4_cli, "_build_serve_server", _fake_build)

    # 1. Default idle-evict without --prefix-disk-dir
    assert gemma4_cli._cmd_serve(parser.parse_args(["serve", "--rolling-sse", "--idle-unload-sec", "45"])) == 0
    out_off = capsys.readouterr().out
    assert "rolling_sse=True" in out_off
    assert "prefix_disk=off" in out_off
    mgr_off = seen_engines[-1]
    assert isinstance(mgr_off, SubprocessIdleEngineManager)
    assert mgr_off._prefix_disk_dir is None
    assert "prefix_disk_dir" not in mgr_off._factory_kwargs

    # 2. Explicit --prefix-disk-dir + --idle-unload-sec + --rolling-sse
    assert (
        gemma4_cli._cmd_serve(
            parser.parse_args(
                [
                    "serve",
                    "--rolling-sse",
                    "--idle-unload-sec",
                    "45",
                    "--prefix-disk-dir",
                    str(disk_dir),
                    "--prefix-disk-budget-mb",
                    "768",
                    "--prefix-disk-min-tokens",
                    "1024",
                    "--prefix-disk-admission-min-hits",
                    "2",
                    "--prefix-disk-pin-sessions",
                ]
            )
        )
        == 0
    )
    out_on = capsys.readouterr().out
    assert "rolling_sse=True" in out_on
    assert "prefix_disk=on(budget_mb=768,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out_on
    assert str(disk_dir) not in out_on
    mgr_on = seen_engines[-1]
    assert isinstance(mgr_on, SubprocessIdleEngineManager)
    assert mgr_on._prefix_disk_dir == str(disk_dir)
    assert mgr_on._prefix_disk_budget_mb == 768
    assert mgr_on._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert mgr_on._factory_kwargs["prefix_disk_budget_mb"] == 768
    assert mgr_on._factory_kwargs["prefix_disk_min_tokens"] == 1024
    assert mgr_on._factory_kwargs["prefix_disk_admission_min_hits"] == 2
    assert mgr_on._factory_kwargs["prefix_disk_pin_sessions"] is True
