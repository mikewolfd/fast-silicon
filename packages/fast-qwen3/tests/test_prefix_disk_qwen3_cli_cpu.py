"""Pure-CPU tests for `fs-ezpa` Part A: `fast-qwen3` CLI `--prefix-disk-*` wiring & `serve` propagation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fast_qwen3 import cli as q3_cli
from fast_shared.idle_evict import SubprocessIdleEngineManager


def test_qwen3_cli_prefix_disk_defaults_and_explicit_kwargs_cpu(tmp_path: Path) -> None:
    """Verify `--prefix-disk-*` defaults (None/omitted) and explicit propagation across generate/extract/parquet/serve."""
    parser = q3_cli.build_parser()
    disk_dir = tmp_path / "qwen3_cli_disk"

    for argv in (
        ["generate", "hello"],
        ["extract", "--input", "in.jsonl", "--output", "out.jsonl"],
        ["parquet", "--input", "in.parquet", "--output", "out.parquet"],
        ["serve"],
    ):
        args = parser.parse_args(argv)
        assert args.prefix_disk_dir is None
        kw = q3_cli._engine_kwargs(args)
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
            "--input",
            "in.jsonl",
            "--output",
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
            "--input",
            "in.parquet",
            "--output",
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
        kw = q3_cli._engine_kwargs(args)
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


def test_qwen3_cli_serve_idle_evict_and_startup_log_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-qwen3 serve` propagates `--prefix-disk-*` into `SubprocessIdleEngineManager` and logs PII-free status."""
    parser = q3_cli.build_parser()
    disk_dir = tmp_path / "qwen3_serve_disk"
    seen_engines: list[Any] = []

    class _SpyServer:
        def __init__(self, eng: Any, **kwargs: Any) -> None:
            seen_engines.append(eng)
            self.host = kwargs.get("host", "127.0.0.1")
            self.port = kwargs.get("port", 8080)
            self.adapter = SimpleNamespace(model_name="mlx-community/Qwen3.5-4B-OptiQ-4bit")

        def __enter__(self) -> "_SpyServer":
            return self

        def __exit__(self, *exc: Any) -> None:
            pass

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(q3_cli, "FastQwen3Server", _SpyServer)

    assert q3_cli._cmd_serve(parser.parse_args(["serve", "--idle-unload-sec", "60"])) == 0
    out_off = capsys.readouterr().out
    assert "prefix_disk=off" in out_off
    mgr_off = seen_engines[-1]
    assert isinstance(mgr_off, SubprocessIdleEngineManager)
    assert mgr_off._prefix_disk_dir is None
    assert "prefix_disk_dir" not in mgr_off._factory_kwargs

    assert (
        q3_cli._cmd_serve(
            parser.parse_args(
                [
                    "serve",
                    "--idle-unload-sec",
                    "60",
                    "--prefix-disk-dir",
                    str(disk_dir),
                    "--prefix-disk-budget-mb",
                    "1024",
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
    assert "prefix_disk=on(budget_mb=1024,min_tokens=1024,admission_min_hits=2,pin_sessions=True)" in out_on
    assert str(disk_dir) not in out_on
    mgr_on = seen_engines[-1]
    assert isinstance(mgr_on, SubprocessIdleEngineManager)
    assert mgr_on._prefix_disk_dir == str(disk_dir)
    assert mgr_on._prefix_disk_budget_mb == 1024
    assert mgr_on._factory_kwargs["prefix_disk_dir"] == str(disk_dir)
    assert mgr_on._factory_kwargs["prefix_disk_budget_mb"] == 1024
    assert mgr_on._factory_kwargs["prefix_disk_min_tokens"] == 1024
    assert mgr_on._factory_kwargs["prefix_disk_admission_min_hits"] == 2
    assert mgr_on._factory_kwargs["prefix_disk_pin_sessions"] is True
