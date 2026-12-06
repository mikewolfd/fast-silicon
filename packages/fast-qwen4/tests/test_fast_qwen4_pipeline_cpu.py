"""CPU unit tests for `fast_qwen4.pipeline` (`extract_parquet`, `extract_jsonl`) and `FastQwen4Engine.generate_batch`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    GenerationBatchResult,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    extract_jsonl,
    extract_parquet,
)
from fast_qwen4._head import HeadRows
from fast_qwen4.grammar import Qwen4GrammarHelper
from fast_shared.grammar import validate_json_against_schema

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(19)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


SCHEMA_PERSON = {
    "type": "object",
    "properties": {"kind": {"const": "person"}, "age": {"type": "integer"}},
    "required": ["kind", "age"],
    "additionalProperties": False,
}

SCHEMA_INVOICE = {
    "type": "object",
    "properties": {"kind": {"const": "invoice"}, "paid": {"type": "boolean"}},
    "required": ["kind", "paid"],
    "additionalProperties": False,
}


class _OutcomeMockEngine:
    """Mock Qwen4 engine exercising `generate_batch` (and poisoning `run_rolling`)."""

    def __init__(self, responses: dict[tuple[str, str], tuple[str, str, int, int]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def run_rolling(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("fast_qwen4.pipeline must route via generate_batch, not sibling run_rolling")

    def generate_batch(
        self,
        prompts: list[str],
        *,
        json_schema: dict[str, Any] | None = None,
        per_doc_grammars: list[dict[str, Any] | None] | None = None,
        **kwargs: Any,
    ) -> GenerationBatchResult:
        self.calls.append(
            {
                "prompts": list(prompts),
                "json_schema": json_schema,
                "per_doc_grammars": list(per_doc_grammars) if per_doc_grammars is not None else None,
                "kwargs": dict(kwargs),
            }
        )
        items = []
        valid_json_n = 0
        valid_schema_n = 0
        for idx, prompt in enumerate(prompts):
            schema = per_doc_grammars[idx] if per_doc_grammars is not None else json_schema
            schema_tag = (
                "person"
                if isinstance(schema, dict) and "age" in schema.get("properties", {})
                else "invoice"
            )
            raw_text, finish_reason, p_tok, c_tok = self.responses[(prompt, schema_tag)]
            parsed = None
            valid_json = False
            valid_schema = False
            try:
                parsed = json.loads(raw_text)
                valid_json = True
                if schema is not None:
                    try:
                        validate_json_against_schema(parsed, schema)
                        valid_schema = True
                    except Exception:
                        valid_schema = False
                else:
                    valid_schema = True
            except Exception:
                pass
            valid_json_n += int(valid_json)
            valid_schema_n += int(valid_schema)
            items.append(
                SimpleNamespace(
                    text=raw_text,
                    parsed=parsed,
                    valid_json=valid_json,
                    valid_schema=valid_schema,
                    finish_reason=finish_reason,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
            )
        return GenerationBatchResult(
            items=items,
            stats={
                "docs": len(items),
                "valid_json_count": valid_json_n,
                "valid_schema_count": valid_schema_n,
                "prompt_tokens": sum(it.prompt_tokens for it in items),
                "completion_tokens": sum(it.completion_tokens for it in items),
                "decode_sec": 0.05,
            },
        )


def test_pipeline_parquet_and_jsonl_roundtrip_mixed_schemas_and_failures(
    tmp_path: Path,
) -> None:
    # Out-of-order prompt lengths + identical text reused across two schemas (rows 0 and 3).
    rows = [
        {"doc_id": "d-long-valid", "meta": "m0", "kind": "person", "body": "shared text " + ("x" * 120)},
        {"doc_id": "d-short-syntax", "meta": "m1", "kind": "person", "body": "short bad"},
        {"doc_id": "d-med-badschema", "meta": "m2", "kind": "invoice", "body": "medium text " + ("y" * 40)},
        {"doc_id": "d-long-invoice", "meta": "m3", "kind": "invoice", "body": "shared text " + ("x" * 120)},
    ]
    responses = {
        (rows[0]["body"], "person"): (json.dumps({"kind": "person", "age": 42}), "stop", 30, 8),
        (rows[1]["body"], "person"): ("{broken json", "length", 5, 16),
        (rows[2]["body"], "invoice"): (json.dumps({"kind": "invoice", "paid": "not-a-bool"}), "stop", 14, 9),
        (rows[3]["body"], "invoice"): (json.dumps({"kind": "invoice", "paid": True}), "stop", 30, 7),
    }

    in_pq = tmp_path / "docs.parquet"
    out_pq = tmp_path / "out.parquet"
    pq.write_table(pa.Table.from_pylist(rows), in_pq)

    eng_pq = _OutcomeMockEngine(responses)
    summary = extract_parquet(
        eng_pq,
        in_pq,
        out_pq,
        system_prompt="Extract JSON.",
        text_col="body",
        schema_col="kind",
        per_doc_grammars={"person": SCHEMA_PERSON, "invoice": SCHEMA_INVOICE},
        batch_rows=4,
        gpu_batch_size=2,
        max_tokens=32,
        reasoning_effort="high",
        thinking_budget_tokens=64,
        answer_max_tokens=32,
    )

    assert summary.docs_processed == 4
    assert summary.valid_json == 3
    assert summary.valid_schema == 2
    assert summary.prompt_tokens == 30 + 5 + 14 + 30
    assert summary.completion_tokens == 8 + 16 + 9 + 7

    # Verify batch_rows=4 reads all 4 rows in one Parquet window while gpu_batch_size=2
    # caps `batch_size` passed into `generate_batch`, alongside forwarded thinking budgets.
    assert len(eng_pq.calls) == 1
    assert len(eng_pq.calls[0]["prompts"]) == 4
    call = eng_pq.calls[0]
    assert call["kwargs"]["batch_size"] == 2
    assert call["kwargs"]["reasoning_effort"] == "high"
    assert call["kwargs"]["thinking_budget_tokens"] == 64
    assert call["kwargs"]["answer_max_tokens"] == 32
    assert call["kwargs"]["whitespace_flexible"] is None

    out_tbl = pq.read_table(out_pq)
    out_rows = out_tbl.to_pylist()
    assert [r["doc_id"] for r in out_rows] == [r["doc_id"] for r in rows]
    assert [r["meta"] for r in out_rows] == ["m0", "m1", "m2", "m3"]
    assert json.loads(out_rows[0]["response_text"]) == {"kind": "person", "age": 42}
    assert out_rows[1]["response_text"] == "{broken json"
    assert json.loads(out_rows[2]["response_text"]) == {"kind": "invoice", "paid": "not-a-bool"}
    assert json.loads(out_rows[3]["response_text"]) == {"kind": "invoice", "paid": True}
    assert [r["valid_json"] for r in out_rows] == [True, False, True, True]
    assert [r["valid_schema"] for r in out_rows] == [True, False, False, True]
    assert [r["finish_reason"] for r in out_rows] == ["stop", "length", "stop", "stop"]
    assert [r["prompt_tokens"] for r in out_rows] == [30, 5, 14, 30]
    assert [r["completion_tokens"] for r in out_rows] == [8, 16, 9, 7]

    # Now JSONL round-trip with callable per_doc_grammars.
    in_jl = tmp_path / "docs.jsonl"
    out_jl = tmp_path / "out.jsonl"
    in_jl.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    eng_jl = _OutcomeMockEngine(responses)
    jl_stats = extract_jsonl(
        eng_jl,
        in_jl,
        out_jl,
        system_prompt="Extract JSON.",
        text_key="body",
        per_doc_grammars=lambda rec: SCHEMA_PERSON if rec["kind"] == "person" else SCHEMA_INVOICE,
        batch_size=4,
        max_tokens=32,
        reasoning_effort="low",
        thinking_budget_tokens=48,
        answer_max_tokens=32,
    )
    assert jl_stats["docs"] == 4
    assert jl_stats["valid_json_count"] == 3
    assert jl_stats["valid_schema_count"] == 2
    assert eng_jl.calls[0]["kwargs"]["batch_size"] == 4
    assert eng_jl.calls[0]["kwargs"]["reasoning_effort"] == "low"
    assert eng_jl.calls[0]["kwargs"]["thinking_budget_tokens"] == 48
    assert eng_jl.calls[0]["kwargs"]["answer_max_tokens"] == 32

    recs = [json.loads(line) for line in out_jl.read_text(encoding="utf-8").splitlines()]
    assert [r["doc_id"] for r in recs] == [r["doc_id"] for r in rows]
    assert recs[0]["parsed"] == {"kind": "person", "age": 42}
    assert recs[0]["output_text"] == json.dumps({"kind": "person", "age": 42})
    assert recs[1]["parsed"] is None and recs[1]["valid_json"] is False
    assert recs[2]["valid_json"] is True and recs[2]["valid_schema"] is False
    assert recs[3]["parsed"] == {"kind": "invoice", "paid": True}
    assert [r["finish_reason"] for r in recs] == ["stop", "length", "stop", "stop"]


def test_pipeline_parquet_sharded_resume_no_duplicate_ids(tmp_path: Path) -> None:
    rows = [{"id": f"id-{i}", "text": f"document payload number {i} " + ("z" * (i * 5))} for i in range(6)]
    in_pq = tmp_path / "six.parquet"
    out_dir = tmp_path / "sharded_out"
    pq.write_table(pa.Table.from_pylist(rows), in_pq)

    schema = {"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]}

    class _AbortSecondShardEngine:
        def __init__(self, abort_after_calls: int | None) -> None:
            self.abort_after_calls = abort_after_calls
            self.calls = 0

        def generate_batch(self, prompts: list[str], **kwargs: Any) -> GenerationBatchResult:
            self.calls += 1
            if self.abort_after_calls is not None and self.calls > self.abort_after_calls:
                raise RuntimeError("simulated mid-run crash")
            items = []
            for p in prompts:
                idx = p.split("number ", 1)[1].split(" ", 1)[0]
                payload = {"n": idx}
                items.append(
                    SimpleNamespace(
                        text=json.dumps(payload),
                        parsed=payload,
                        valid_json=True,
                        valid_schema=True,
                        finish_reason="stop",
                        prompt_tokens=6,
                        completion_tokens=4,
                    )
                )
            return GenerationBatchResult(items=items, stats={"docs": len(items), "decode_sec": 0.01})

    # First run writes shard 0 (2 rows) and crashes on shard 1.
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        extract_parquet(
            _AbortSecondShardEngine(abort_after_calls=1),
            in_pq,
            out_dir,
            system_prompt="sys",
            json_schema=schema,
            batch_rows=2,
            gpu_batch_size=2,
            shard_rows=2,
            resume=True,
        )

    assert len(list(out_dir.glob("part-*.parquet"))) == 1

    # Resumed run processes remaining 4 rows only and produces all 6 IDs with zero duplicates.
    resume_eng = _AbortSecondShardEngine(abort_after_calls=None)
    summary = extract_parquet(
        resume_eng,
        in_pq,
        out_dir,
        system_prompt="sys",
        json_schema=schema,
        batch_rows=2,
        gpu_batch_size=2,
        shard_rows=2,
        resume=True,
    )
    # Resumed run skips the 2 completed rows, executes only the remaining 4 rows,
    # and writes 3 non-overlapping shards covering all 6 IDs with zero duplicates.
    assert summary.docs_processed == 4
    assert resume_eng.calls == 2

    shards = sorted(out_dir.glob("part-*.parquet"))
    assert len(shards) == 3
    all_rows = []
    for shard in shards:
        all_rows.extend(pq.read_table(shard).to_pylist())
    assert len(all_rows) == 6
    assert [r["id"] for r in all_rows] == [f"id-{i}" for i in range(6)]
    assert [json.loads(r["response_text"]) for r in all_rows] == [{"n": str(i)} for i in range(6)]


class _PerSlotScriptedModel(Qwen4LanguageModel):
    """Tiny 0-layer model driving deterministic per-slot token scripts through `FastQwen4RollingEngine`."""

    def __init__(self, vocab: int, scripts: dict[int, list[int]]) -> None:
        cfg = Qwen4Config(
            hidden_size=vocab,
            vocab_size=vocab,
            num_hidden_layers=0,
            layer_types=[],
            hc_count=1,
            hc_lowrank=vocab,
            ple_layer_ids=[],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            indexer_head_dim=8,
            indexer_n_heads=2,
            indexer_budget=8,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            eos_token_id=0,
            bos_token_id=0,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
        )
        super().__init__(cfg)
        self.active_vocab_size = vocab
        self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
        self.hyper_connection_mixer = lambda streams, **kw: streams
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.cursors: dict[int, int] = {k: 0 for k in scripts}

    def forward_streams(
        self,
        inputs: mx.array,
        cache: Any = None,
        *,
        slot_ids: Any = None,
        valid_lengths: Any = None,
        active_mask: Any = None,
        **kwargs: Any,
    ) -> mx.array:
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        if slot_ids is None:
            slots = list(range(b))
        elif isinstance(slot_ids, mx.array):
            slots = [int(v) for v in slot_ids.tolist()]
        else:
            slots = [int(v) for v in slot_ids]
        lens = [t] * b if valid_lengths is None else [int(v) for v in valid_lengths]
        if active_mask is not None:
            lens = [val if flag else 0 for val, flag in zip(lens, active_mask)]

        rows = []
        for s, width in zip(slots, lens):
            if width <= 0:
                vec = mx.full((self.active_vocab_size,), -30.0, dtype=mx.bfloat16)
            else:
                seq = self.scripts.get(s, [0])
                pos = self.cursors.get(s, 0)
                tok = seq[min(pos, len(seq) - 1)]
                self.cursors[s] = pos + 1
                vec = mx.full((self.active_vocab_size,), -30.0, dtype=mx.bfloat16)
                vec[tok] = 30.0
            rows.append(mx.broadcast_to(vec[None, :], (t, self.active_vocab_size)))
        return mx.stack(rows, axis=0)

    def forward_hidden(
        self,
        inputs: mx.array,
        cache: Any = None,
        **kwargs: Any,
    ) -> mx.array:
        return self.forward_streams(inputs, cache, **kwargs)


def test_pipeline_valid_json_closes_exactly_at_token_cap_seam(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    schema = {
        "type": "object",
        "properties": {"x": {"enum": [1, 2]}},
        "required": ["x"],
        "additionalProperties": False,
    }
    helper = Qwen4GrammarHelper(tok, schema)
    target = tok.encode('{"x": 1}')
    assert target[: len(helper.upfront_ff)] == helper.upfront_ff
    exact_cap = len(target)
    rem = target[len(helper.upfront_ff) :]

    # Script emits exact JSON tokens and hits cap BEFORE EOS.
    model = _PerSlotScriptedModel(tok.mapped_vocab_size, {0: rem})
    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        batch_res = eng.generate_batch(
            ["prompt"],
            json_schema=schema,
            max_tokens=exact_cap,
            batch_size=1,
            speculative=False,
        )
        assert len(batch_res.items) == 1
        item = batch_res.items[0]
        assert item.text == '{"x": 1}'
        assert item.parsed == {"x": 1}
        assert item.valid_json is True
        assert item.valid_schema is True
        assert item.completion_tokens == exact_cap
        # Engine promotes accepting-at-cap constrained JSON to "stop".
        assert item.finish_reason == "stop"

        # Reset cursor and run through shared extract_parquet + extract_jsonl.
        in_pq = tmp_path / "cap.parquet"
        out_pq = tmp_path / "cap_out.parquet"
        pq.write_table(pa.table({"id": [1], "text": ["prompt"]}), in_pq)
        model.cursors[0] = 0
        pq_summary = extract_parquet(
            eng,
            in_pq,
            out_pq,
            system_prompt="sys",
            json_schema=schema,
            gpu_batch_size=1,
            max_tokens=exact_cap,
            speculative=False,
        )
        assert pq_summary.valid_json == 1 and pq_summary.valid_schema == 1
        pq_row = pq.read_table(out_pq).to_pylist()[0]
        assert json.loads(pq_row["response_text"]) == {"x": 1}
        assert pq_row["valid_json"] is True
        assert pq_row["valid_schema"] is True
        # Shared `_normalize_batch_finish_reasons` rewrites completion_tokens >= max_tokens
        # to "length" without invalidating `valid_json` / `valid_schema`.
        assert pq_row["finish_reason"] == "length"

        in_jl = tmp_path / "cap.jsonl"
        out_jl = tmp_path / "cap_out.jsonl"
        in_jl.write_text(json.dumps({"id": 1, "text": "prompt"}) + "\n", encoding="utf-8")
        model.cursors[0] = 0
        jl_stats = extract_jsonl(
            eng,
            in_jl,
            out_jl,
            system_prompt="sys",
            json_schema=schema,
            batch_size=1,
            max_tokens=exact_cap,
            speculative=False,
        )
        assert jl_stats["valid_json_count"] == 1 and jl_stats["valid_schema_count"] == 1
        jl_row = json.loads(out_jl.read_text(encoding="utf-8").strip())
        assert jl_row["parsed"] == {"x": 1}
        assert jl_row["valid_json"] is True
        assert jl_row["valid_schema"] is True
        assert jl_row["finish_reason"] == "length"


def test_real_engine_generate_batch_per_doc_schemas_thinking_and_b2_mtp_guard(
    toy_dir: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    schema_x = {
        "type": "object",
        "properties": {"x": {"enum": [1, 2]}},
        "required": ["x"],
        "additionalProperties": False,
    }
    schema_y = {
        "type": "object",
        "properties": {"y": {"enum": [3, 4]}},
        "required": ["y"],
        "additionalProperties": False,
    }
    hx = Qwen4GrammarHelper(tok, schema_x)
    hy = Qwen4GrammarHelper(tok, schema_y)
    tx = tok.encode('{"x": 1}')
    ty = tok.encode('{"y": 3}')
    rem_x = tx[len(hx.upfront_ff) :] + [tok.eos_token_id]
    rem_y = ty[len(hy.upfront_ff) :] + [tok.eos_token_id]

    # 1. Mixed per-doc schemas + B >= 2 with speculative=True MUST NEVER invoke MTP!
    model = _PerSlotScriptedModel(tok.mapped_vocab_size, {0: rem_x, 1: rem_y})
    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        def _forbid_mtp(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("MTP must never be invoked when B >= 2")

        monkeypatch.setattr(eng, "ensure_mtp_loaded", _forbid_mtp)
        monkeypatch.setattr(eng, "_resolve_mtp_draft_k", _forbid_mtp)
        res = eng.generate_batch(
            ["p0", "p1"],
            per_doc_grammars=[schema_x, schema_y],
            max_tokens=24,
            batch_size=2,
            speculative=True,
        )
        assert isinstance(res, GenerationBatchResult)
        assert [it.parsed for it in res.items] == [{"x": 1}, {"y": 3}]
        assert all(it.valid_json and it.valid_schema for it in res.items)
        assert res.stats["docs"] == 2
        assert res.stats["valid_schema_count"] == 2

    # 2. Two-pass thinking in generate_batch separates thinking/answer/protocol tokens and applies schema only to Pass 2.
    think_seq = tok.encode("ab", allow_special=True)  # 2 thinking tokens, hits budget=2 -> inserts </think>
    model2 = _PerSlotScriptedModel(
        tok.mapped_vocab_size,
        {0: think_seq + rem_x},
    )
    with FastQwen4Engine(model=model2, tokenizer=tok) as eng2:
        res2 = eng2.generate_batch(
            ["solve"],
            json_schema=schema_x,
            reasoning_effort="high",
            thinking_budget_tokens=2,
            answer_max_tokens=24,
            batch_size=1,
            speculative=False,
        )
        it = res2.items[0]
        assert it.reasoning == "ab"
        assert it.text == '{"x": 1}'
        assert it.parsed == {"x": 1}
        assert it.valid_json is True and it.valid_schema is True
        assert it.thinking_tokens == 2
        assert it.answer_tokens == len(tx)
        assert it.protocol_tokens == 1
        assert it.completion_tokens == 2 + len(tx)
