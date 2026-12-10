"""CPU unit tests for the `fast-qwen4` CLI (`generate|chat|extract-parquet|extract-jsonl|serve|bench`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from fast_qwen4 import cli as cli_module
from fast_qwen4.pipeline import ParquetExtractSummary


def _make_fake_item(text: str = "ok", **extra: Any) -> SimpleNamespace:
    base = {
        "text": text,
        "reasoning": None,
        "parsed": None,
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "thinking_tokens": 0,
        "answer_tokens": 3,
        "protocol_tokens": 0,
        "valid_json": False,
        "valid_schema": False,
        "finish_reason": "stop",
        "tool_calls": None,
    }
    base.update(extra)
    return SimpleNamespace(**base)


class _SpyEngine:
    instances: list["_SpyEngine"] = []
    fail_on: str | None = None

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.model_name = "spy-qwen4"
        self.model = SimpleNamespace(mtp=object() if kwargs.get("load_mtp") is True else None)
        self.generate_calls: list[tuple[Any, dict[str, Any]]] = []
        self.chat_calls: list[tuple[Any, dict[str, Any]]] = []
        self.batch_calls: list[tuple[Any, dict[str, Any]]] = []
        self.closed = False
        _SpyEngine.instances.append(self)

    def generate(self, prompt: Any, **kwargs: Any) -> SimpleNamespace:
        self.generate_calls.append((prompt, kwargs))
        if _SpyEngine.fail_on == "generate":
            raise RuntimeError("boom-generate")
        return _make_fake_item(f"gen:{prompt}")

    def chat(self, messages: Any, **kwargs: Any) -> SimpleNamespace:
        self.chat_calls.append((messages, kwargs))
        if _SpyEngine.fail_on == "chat":
            raise RuntimeError("boom-chat")
        return _make_fake_item("chat:ok", reasoning="thought")

    def generate_batch(self, prompts: Any, **kwargs: Any) -> SimpleNamespace:
        self.batch_calls.append((list(prompts), kwargs))
        if _SpyEngine.fail_on == "bench":
            raise RuntimeError("boom-bench")
        items = [_make_fake_item(f"b:{i}", valid_json=True, valid_schema=True) for i in range(len(prompts))]
        return SimpleNamespace(
            items=items,
            stats={"docs": len(prompts), "decode_tok_s": 123.4},
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def spy_stack(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import fast_qwen4.engine as eng_mod
    import fast_qwen4.pipeline as pipe_mod
    import fast_qwen4.server as srv_mod

    _SpyEngine.instances = []
    _SpyEngine.fail_on = None
    monkeypatch.setattr(eng_mod, "FastQwen4Engine", _SpyEngine)

    record: dict[str, Any] = {
        "parquet_calls": [],
        "jsonl_calls": [],
        "server_instances": [],
        "fail_on": None,
    }

    def fake_extract_parquet(engine: Any, input_path: Any, output_path: Any, **kwargs: Any) -> ParquetExtractSummary:
        record["parquet_calls"].append((engine, input_path, output_path, kwargs))
        if record["fail_on"] == "extract-parquet":
            raise RuntimeError("boom-parquet")
        return ParquetExtractSummary(
            input_files=[Path(input_path)],
            output_path=Path(output_path),
            docs_processed=4,
            valid_json=4,
            valid_schema=4,
            prompt_tokens=40,
            completion_tokens=20,
            elapsed_sec=0.5,
            docs_per_sec=8.0,
            decode_tok_s=40.0,
        )

    def fake_extract_jsonl(engine: Any, input_path: Any, output_path: Any, **kwargs: Any) -> dict[str, Any]:
        record["jsonl_calls"].append((engine, input_path, output_path, kwargs))
        if record["fail_on"] == "extract-jsonl":
            raise RuntimeError("boom-jsonl")
        return {"docs": 3, "valid_json": 3, "valid_schema": 3, "output_path": str(output_path)}

    class _SpyServer:
        def __init__(self, engine: Any, **kwargs: Any) -> None:
            self.engine = engine
            self.init_kwargs = kwargs
            self.host = kwargs.get("host", "127.0.0.1")
            self.port = kwargs.get("port", 8080)
            self.adapter = SimpleNamespace(model_name=kwargs.get("model_name") or engine.model_name)
            self.serve_forever_calls = 0
            self.enter_calls = 0
            self.closed = False
            record["server_instances"].append(self)

        def __enter__(self) -> "_SpyServer":
            self.enter_calls += 1
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

        def serve_forever(self) -> None:
            self.serve_forever_calls += 1
            if record["fail_on"] == "serve":
                raise RuntimeError("boom-serve")

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(pipe_mod, "extract_parquet", fake_extract_parquet)
    monkeypatch.setattr(pipe_mod, "extract_jsonl", fake_extract_jsonl)
    monkeypatch.setattr(srv_mod, "FastQwen4Server", _SpyServer)
    return record


def test_cli_help_and_tokenizer_imports_do_not_load_mlx_or_transformers() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(repo_root / "packages/fast-qwen4/src"),
            str(repo_root / "packages/fast-shared/src"),
        ]
    )

    code = (
        "import sys\n"
        "import fast_qwen4.cli as c\n"
        "from fast_qwen4 import Qwen4Tokenizer\n"
        "help_text = c.build_parser().format_help()\n"
        "for sub in ('generate', 'chat', 'extract-parquet', 'extract-jsonl', 'serve', 'bench'):\n"
        "    assert sub in help_text, f'missing {sub}'\n"
        "assert 'mlx' not in sys.modules, f'mlx imported: {[k for k in sys.modules if k.startswith(\"mlx\")]}'\n"
        "assert 'transformers' not in sys.modules, 'transformers imported'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip() == "OK"

    help_proc = subprocess.run(
        [sys.executable, "-m", "fast_qwen4.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    for sub in ("generate", "chat", "extract-parquet", "extract-jsonl", "serve", "bench"):
        assert sub in help_proc.stdout


def test_cli_bare_path_inspection_backwards_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], spy_stack: dict[str, Any]
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tiktoken.model").write_text("", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"placeholder")
    ple_file = tmp_path / "ple.safetensors"
    ple_file.write_bytes(b"placeholder")

    rc = cli_module.main(["--model", str(model_dir), "--ple-path", str(ple_file)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "model_dir": str(model_dir.resolve()),
        "ple_path": str(ple_file.resolve()),
    }
    assert _SpyEngine.instances == []


@pytest.mark.parametrize(
    ("command", "extra_args", "expected_profile"),
    [
        ("generate", ["hello world"], "interactive"),
        ("chat", ["hello chat"], "interactive"),
        ("extract-parquet", ["--input", "in.parquet", "--output", "out.parquet"], "batch"),
        ("extract-jsonl", ["--input", "in.jsonl", "--output", "out.jsonl"], "batch"),
        ("serve", [], "interactive"),
        ("bench", [], "interactive"),
        ("bench", ["--batch-size", "4"], "batch"),
    ],
)
def test_cli_six_subcommands_default_engine_and_cleanup(
    command: str,
    extra_args: list[str],
    expected_profile: str,
    spy_stack: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_module.main([command, *extra_args])
    assert rc == 0
    assert len(_SpyEngine.instances) == 1
    eng = _SpyEngine.instances[0]
    assert eng.closed is True
    assert eng.init_kwargs == {
        "model_dir": None,
        "local_files_only": True,
        "vocab_out": "full",
        "ple_path": None,
        "ple_mmap": "auto",
        "profile": expected_profile,
        "load_mtp": "auto",
        "gdn_state_mode": "fp32",
    }

    stdout = capsys.readouterr().out
    if command == "generate":
        assert len(eng.generate_calls) == 1
        assert eng.chat_calls == []
        prompt, kw = eng.generate_calls[0]
        assert prompt == "hello world"
        assert kw["max_tokens"] == 512
        assert kw["temperature"] == 0.0
        assert kw["speculative"] is None
        assert stdout.strip() == "gen:hello world"
    elif command == "chat":
        assert len(eng.chat_calls) == 1
        msgs, kw = eng.chat_calls[0]
        assert msgs == [{"role": "user", "content": "hello chat"}]
        assert kw["enable_thinking"] is False
        assert kw["reasoning_effort"] == "off"
        assert kw["thinking_budget_tokens"] is None
        assert kw["answer_max_tokens"] == 512
        assert kw["max_tokens"] == 512
    elif command == "extract-parquet":
        assert len(spy_stack["parquet_calls"]) == 1
        _e, inp, outp, kw = spy_stack["parquet_calls"][0]
        assert (inp, outp) == ("in.parquet", "out.parquet")
        assert kw["gpu_batch_size"] == 8
        assert "batch_rows" not in kw
        assert kw["shard_rows"] == 4096
        assert kw["max_tokens"] == 512
        assert kw["system_prompt"] == "Extract structured JSON."
        assert kw["resume"] is False
        assert kw["drop_text_col"] is False
        assert kw["speculative"] is None
    elif command == "extract-jsonl":
        assert len(spy_stack["jsonl_calls"]) == 1
        _e, inp, outp, kw = spy_stack["jsonl_calls"][0]
        assert (inp, outp) == ("in.jsonl", "out.jsonl")
        assert kw["text_key"] == "text"
        assert kw["batch_size"] == 8
        assert kw["max_tokens"] == 512
        assert kw["system_prompt"] == "Extract structured JSON."
        assert kw["speculative"] is None
    elif command == "serve":
        assert len(spy_stack["server_instances"]) == 1
        srv = spy_stack["server_instances"][0]
        assert srv.init_kwargs == {
            "host": "127.0.0.1",
            "port": 8080,
            "model_name": None,
            "max_batch_size": 8,
            "coalesce_ms": 0.0,
        }
        # Must run single server loop (no `with srv:` + `serve_forever()` double-serve).
        assert srv.enter_calls == 0
        assert srv.serve_forever_calls == 1
        assert srv.closed is True
    elif command == "bench":
        assert len(eng.batch_calls) == 1
        prompts, kw = eng.batch_calls[0]
        expected_b = 4 if "--batch-size" in extra_args else 1
        assert len(prompts) == expected_b
        assert kw["batch_size"] == expected_b
        assert kw["max_tokens"] == 64
        payload = json.loads(stdout)
        assert payload["batch_size"] == expected_b
        assert payload["effective_settings"]["profile"] == expected_profile
        assert payload["effective_settings"]["requested_gdn_state_mode"] == "auto"
        assert payload["effective_settings"]["effective_gdn_state_mode"] == "fp32"
        assert payload["effective_settings"]["requested_mtp"] == "auto"


def test_cli_explicit_flags_and_thinking_forwarding(
    tmp_path: Path, spy_stack: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    msgs_path = tmp_path / "messages.json"
    msgs_path.write_text(json.dumps(messages), encoding="utf-8")

    # 1. generate with positive thinking budget routes through chat() and selects high effort.
    rc = cli_module.main(
        [
            "generate",
            "solve 2+2",
            "--model",
            "oQ4e",
            "--download",
            "--vocab-profile",
            "ascii_128k",
            "--ple-path",
            "/tmp/fake.ple",
            "--ple-mmap",
            "on",
            "--mtp",
            "on",
            "--gdn-state-mode",
            "int8_ef4",
            "--thinking-budget-tokens",
            "64",
            "--answer-max-tokens",
            "128",
            "--json-schema",
            str(schema_path),
            "--json",
        ]
    )
    assert rc == 0
    eng = _SpyEngine.instances[-1]
    assert eng.init_kwargs == {
        "model_dir": "oQ4e",
        "local_files_only": False,
        "vocab_out": "ascii_128k",
        "ple_path": "/tmp/fake.ple",
        "ple_mmap": "on",
        "profile": "interactive",
        "load_mtp": True,
        "gdn_state_mode": "int8_ef4",
    }
    assert eng.generate_calls == []
    assert len(eng.chat_calls) == 1
    msgs_sent, kw = eng.chat_calls[0]
    assert msgs_sent == [{"role": "user", "content": "solve 2+2"}]
    assert kw["enable_thinking"] is True
    assert kw["reasoning_effort"] == "high"
    assert kw["thinking_budget_tokens"] == 64
    assert kw["answer_max_tokens"] == 128
    assert kw["max_tokens"] == 128
    assert kw["json_schema"] == schema
    assert kw["speculative"] is True
    out = json.loads(capsys.readouterr().out)
    assert out["text"] == "chat:ok" and out["reasoning"] == "thought"

    # 2. chat --messages + non-off effort without budget defaults thinking cap to 512.
    rc = cli_module.main(
        [
            "chat",
            "--messages",
            str(msgs_path),
            "--reasoning-effort",
            "low",
            "--mtp",
            "off",
            "--gdn-state-mode",
            "int8_blk32",
            "--ple-mmap",
            "off",
        ]
    )
    assert rc == 0
    eng2 = _SpyEngine.instances[-1]
    assert eng2.init_kwargs["load_mtp"] is False
    assert eng2.init_kwargs["gdn_state_mode"] == "int8_blk32"
    assert eng2.init_kwargs["ple_mmap"] == "off"
    assert "ple_nocache" not in eng2.init_kwargs

    # Verify explicit --ple-nocache and --gdn-chunkwise-wy forwarding when non-default.
    rc_nc = cli_module.main(["generate", "hi", "--ple-nocache", "on", "--gdn-chunkwise-wy", "on"])
    assert rc_nc == 0
    assert _SpyEngine.instances[-1].init_kwargs["ple_nocache"] == "on"
    assert _SpyEngine.instances[-1].init_kwargs["gdn_chunkwise_wy"] == "on"
    msgs_sent2, kw2 = eng2.chat_calls[0]
    assert msgs_sent2 == messages
    assert kw2["enable_thinking"] is True
    assert kw2["reasoning_effort"] == "low"
    assert kw2["thinking_budget_tokens"] == 512
    assert kw2["answer_max_tokens"] == 512
    assert kw2["speculative"] is False
    capsys.readouterr()

    # 3. extract-parquet forwards gpu_batch_size, keep_cols, thinking budgets, schema, resume.
    rc = cli_module.main(
        [
            "extract-parquet",
            "--input",
            "a.parquet",
            "--output",
            "b.parquet",
            "--batch-size",
            "6",
            "--shard-rows",
            "1024",
            "--keep-cols",
            "id, source",
            "--drop-text-col",
            "--resume",
            "--json-schema",
            str(schema_path),
            "--reasoning-effort",
            "xhigh",
            "--thinking-budget-tokens",
            "96",
            "--answer-max-tokens",
            "200",
        ]
    )
    assert rc == 0
    _e, _i, _o, pq_kw = spy_stack["parquet_calls"][-1]
    assert pq_kw["gpu_batch_size"] == 6
    assert pq_kw["shard_rows"] == 1024
    assert pq_kw["keep_cols"] == ["id", "source"]
    assert pq_kw["drop_text_col"] is True
    assert pq_kw["resume"] is True
    assert pq_kw["json_schema"] == schema
    assert pq_kw["enable_thinking"] is True
    assert pq_kw["reasoning_effort"] == "xhigh"
    assert pq_kw["thinking_budget_tokens"] == 96
    assert pq_kw["answer_max_tokens"] == 200
    assert pq_kw["max_tokens"] == 200
    capsys.readouterr()

    # 4. serve forwards host/port/batch-size/coalesce-ms/model-name.
    rc = cli_module.main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--batch-size",
            "4",
            "--coalesce-ms",
            "12.5",
            "--model-name",
            "custom-q4",
            "--vocab-profile",
            "latin_141k",
        ]
    )
    assert rc == 0
    srv = spy_stack["server_instances"][-1]
    assert srv.init_kwargs == {
        "host": "0.0.0.0",
        "port": 9090,
        "model_name": "custom-q4",
        "max_batch_size": 4,
        "coalesce_ms": 12.5,
    }
    assert _SpyEngine.instances[-1].init_kwargs["vocab_out"] == "latin_141k"


def test_cli_invalid_inputs_fail_before_engine_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spy_stack: dict[str, Any]
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2]", encoding="utf-8")
    empty_msgs = tmp_path / "empty_msgs.json"
    empty_msgs.write_text("[]", encoding="utf-8")
    bad_role_msgs = tmp_path / "bad_role.json"
    bad_role_msgs.write_text(json.dumps([{"role": "alien", "content": "hi"}]), encoding="utf-8")
    good_msgs = tmp_path / "good_msgs.json"
    good_msgs.write_text(json.dumps([{"role": "user", "content": "hi"}]), encoding="utf-8")

    cases: list[list[str]] = [
        # Invalid enums
        ["generate", "hi", "--ple-mmap", "bogus"],
        ["generate", "hi", "--vocab-profile", "tiny"],
        ["generate", "hi", "--mtp", "maybe"],
        ["generate", "hi", "--gdn-state-mode", "fp16"],
        ["generate", "hi", "--reasoning-effort", "ultra"],
        # Nonpositive / negative numeric limits
        ["extract-parquet", "--input", "a", "--output", "b", "--batch-size", "0"],
        ["extract-jsonl", "--input", "a", "--output", "b", "--batch-size", "-3"],
        ["extract-parquet", "--input", "a", "--output", "b", "--shard-rows", "0"],
        ["serve", "--batch-size", "0"],
        ["serve", "--coalesce-ms", "-0.5"],
        ["serve", "--port", "70000"],
        ["bench", "--batch-size", "0"],
        ["generate", "hi", "--answer-max-tokens", "0"],
        ["generate", "hi", "--thinking-budget-tokens", "-1"],
        ["generate", "hi", "--temperature", "-0.1"],
        ["generate", "hi", "--top-p", "0.0"],
        # Malformed or missing files
        ["generate", "hi", "--json-schema", str(tmp_path / "missing.json")],
        ["generate", "hi", "--json-schema", str(bad_json)],
        ["generate", "hi", "--json-schema", str(list_json)],
        ["chat", "--messages", str(tmp_path / "missing_msgs.json")],
        ["chat", "--messages", str(bad_json)],
        ["chat", "--messages", str(empty_msgs)],
        ["chat", "--messages", str(bad_role_msgs)],
        # Incompatible flags
        ["generate", "hi", "--ple-mmap", "off", "--ple-path", "/tmp/some.ple"],
        ["generate", "hi", "--reasoning-effort", "off", "--thinking-budget-tokens", "16"],
        ["chat"],
        ["chat", "both prompt", "--messages", str(good_msgs)],
    ]

    for argv in cases:
        with pytest.raises(SystemExit) as excinfo:
            cli_module.main(argv)
        assert excinfo.value.code == 2, f"Expected exit 2 for {argv}"
        assert _SpyEngine.instances == [], f"Engine constructed on invalid argv: {argv}"

    # Also verify --ple-mmap off fails when FAST_QWEN4_PLE_PATH is set in environment.
    monkeypatch.setenv("FAST_QWEN4_PLE_PATH", "/tmp/env.ple")
    with pytest.raises(SystemExit) as excinfo:
        cli_module.main(["generate", "hi", "--ple-mmap", "off"])
    assert excinfo.value.code == 2
    assert _SpyEngine.instances == []


@pytest.mark.parametrize(
    ("command", "argv"),
    [
        ("generate", ["generate", "hi"]),
        ("chat", ["chat", "hi"]),
        ("extract-parquet", ["extract-parquet", "--input", "a.pq", "--output", "b.pq"]),
        ("extract-jsonl", ["extract-jsonl", "--input", "a.jl", "--output", "b.jl"]),
        ("serve", ["serve"]),
        ("bench", ["bench"]),
    ],
)
def test_cli_closes_resources_on_dispatch_failure(
    command: str, argv: list[str], spy_stack: dict[str, Any]
) -> None:
    if command in ("generate", "chat", "bench"):
        _SpyEngine.fail_on = command
    else:
        spy_stack["fail_on"] = command

    with pytest.raises(RuntimeError, match="boom-"):
        cli_module.main(argv)

    assert len(_SpyEngine.instances) == 1
    assert _SpyEngine.instances[0].closed is True
    if command == "serve":
        assert len(spy_stack["server_instances"]) == 1
        assert spy_stack["server_instances"][0].closed is True
