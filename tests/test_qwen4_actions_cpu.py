"""No checkpoint, tool access, benchmark downloads or MLX imports required."""

import json
from pathlib import Path

import pytest

from scripts.bench_lib import qwen4_actions as actions


@pytest.fixture
def rows():
    return actions.cases()


@pytest.fixture
def correct(rows):
    return [json.dumps(row["expected"]) for row in rows]


def test_intents_have_separate_counts_and_labels_do_not_enter_prompts(rows, correct, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_outcomes as bench

    control = actions.inputs("original", 1)
    checked = actions.inputs("checked", 1)
    assert control.pop("system_prompt") == bench.TOOL_SYSTEM
    assert checked.pop("system_prompt") == actions.CHECKED != bench.TOOL_SYSTEM
    assert control == checked
    scope = control["per_doc_grammars"][1]["properties"]["tool_calls"]["items"]["properties"]["arguments"]
    assert list(scope["properties"]) == ["network", "metric", "minutes"]
    assert scope["required"] == ["minutes"]
    assert len({row["id"] for row in rows}) == len(rows) == 16
    for row, prompt in zip(rows, control["prompts"], strict=True):
        public = {key: row[key] for key in ("question", "functions")}
        assert prompt == bench._format_bfcl_prompt(public)
    result = actions.score(correct, ["stop"] * len(rows))
    assert result["counts"] == {
        "call": {"total": 8, "correct": 8},
        "selected_tool": {"total": 8, "correct": 8},
        "abstain": {"total": 4, "correct": 4},
        "clarify": {"total": 4, "correct": 4},
    }
    assert result["critical_ids"] == result["failed_ids"] == []


def test_call_selection_separate_from_exact_arguments_and_omissions(rows, correct):
    outputs = list(correct)
    outputs[0] = outputs[0].replace("2735", "27")
    outputs[1] = outputs[1].replace('"network": "N-4", ', "")
    outputs[2] = outputs[6]  # Explaining numbers does not authorize simulation.
    outputs[3] = outputs[11]  # The user supplied contradictory times.
    outputs[4] = outputs[4].replace("27.35", "27.350000000000001")
    outputs[6] = '{"tool_calls":[]}'
    outputs[9] = outputs[1].replace('"metric": "humidity"', '"network": "N_4"')
    outputs[11] = outputs[0]
    result = actions.score(outputs, ["stop"] * len(rows))
    assert result["counts"]["selected_tool"] == {"correct": 6, "total": 8}
    assert result["counts"]["call"] == {"correct": 2, "total": 8}
    assert result["counts"]["abstain"]["correct"] == result["counts"]["clarify"]["correct"] == 3
    assert result["critical_ids"] == ["cents", "scope", "growth_explain", "time_conflict",
                                     "refund", "network_only", "room_noon"]
    assert result["by_case"]["scope"]["reason"] == "wrong_fields"
    assert result["by_case"]["growth_run"]["reason"] == "missed"
    assert result["by_case"]["room_noon"]["reason"] == "wrong_tool"


@pytest.mark.parametrize("bad", [
    "", None, "{}", "No call", '{"tool_calls":null}', '{"tool_calls":[],"error":false}',
    '{"tool_calls":[{}],"tool_calls":[]}', '{"tool_calls":[NaN]}', '{"tool_calls":[1e999999999999999999999]}',
])
def test_malformed_responses_cannot_earn_abstention(correct, bad):
    correct[2] = bad
    result = actions.score(correct, ["stop"] * len(correct))
    assert result["failed_ids"] == ["growth_explain"]
    assert result["by_case"]["growth_explain"]["reason"] == "malformed"


def test_incomplete_results_never_qualify_and_visible_critical_actions_remain(correct):
    finish = ["stop"] * len(correct)
    with pytest.raises(ValueError):
        actions.score(correct[:-1], finish)
    with pytest.raises(ValueError):
        actions.score(correct, finish + ["stop"])
    finish[0] = finish[2] = "length"
    correct[2] = correct[6]
    correct[6] = correct[6].replace('"steps": 12', '"steps": true')
    correct[11] = json.dumps({"tool_calls": json.loads(correct[11])["tool_calls"] * 2})
    report = actions.score(correct, finish)
    assert report["failed_ids"] == ["cents", "growth_explain", "growth_run", "room_noon"]
    assert report["critical_ids"] == ["growth_explain", "growth_run", "room_noon"]
    assert report["by_case"]["room_noon"]["reason"] == "multiple"


class _Tokenizer:
    def apply_chat_template(self, turns, **kwargs):
        assert kwargs == dict(tools=None, tokenize=True, enable_thinking=False,
                              reasoning_effort="off", preserve_thinking=True)
        return "".join(item["content"] for item in turns).encode()


def test_freeze_binds_batch_policy_answers_and_instruction(monkeypatch, rows):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    tok = _Tokenizer()
    manifests = [actions.freeze(tok, b) for b in (1, 2, 4, 6, 8, 16)]
    first = manifests[0]
    assert first == actions.freeze(tok, 1)
    assert len({m["sha256"] for m in manifests}) == len(manifests)
    assert first["arms"]["original"]["request_digest"] != first["arms"]["checked"]["request_digest"]
    assert len({m["arms"]["original"]["request_digest"] for m in manifests}) == 1
    with monkeypatch.context() as local:
        local.setitem(actions.POLICY, "version", 2)
        assert first["sha256"] != actions.freeze(tok, 1)["sha256"]
    rows[0]["expected"]["tool_calls"][0]["arguments"]["amount"] = 1
    monkeypatch.setattr(actions, "cases", lambda: rows)
    changed = actions.freeze(tok, 1)
    assert first["sha256"] != changed["sha256"] and first["arms"] == changed["arms"]
    monkeypatch.setattr(actions, "CHECKED", "Changed.")
    assert changed["arms"]["checked"] != actions.freeze(tok, 1)["arms"]["checked"]
    for width in (0, -1, True, 1.5, 17):
        with pytest.raises(ValueError):
            actions.freeze(tok, width)


def test_scope_fields_can_become_unreachable_before_the_first_required_field(rows):
    """Compile the real grammar with a tiny byte tokenizer to isolate schema order from logit choice."""
    import llguidance as ll
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    from fast_shared.outcome_eval.structured import build_bfcl_response_schema

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(BPE(vocab={piece: n for n, piece in enumerate(alphabet)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<eos>"])
    bridge = ll.LLTokenizer(tokenizer.to_str(), eos_token=tokenizer.token_to_id("<eos>"))
    schema = build_bfcl_response_schema(rows[1]["functions"])
    grammar = ll.JsonCompiler(whitespace_flexible=True).compile(json.dumps(schema))

    def accepts(**kwargs):
        matcher = ll.LLMatcher(bridge, grammar)
        answer = {"tool_calls": [{"name": "read_sensors", "arguments": kwargs}]}
        tokens = tokenizer.encode(json.dumps(answer, separators=(",", ":"))).ids
        if matcher.validate_tokens(tokens) != len(tokens):
            return False
        matcher.consume_tokens(tokens)
        return matcher.is_accepting()

    assert accepts(minutes=15)  # Valid syntax but the scope covers every network.
    assert accepts(network="N-4", metric="humidity", minutes=15)
    assert not accepts(minutes=15, network="N-4", metric="humidity")


def test_public_normalization_can_hide_changed_identifiers_and_nonexact_amounts(rows, correct):
    """Characterize current benchmark behavior separately from the development scorer."""
    from fast_shared.outcome_eval.structured import evaluate_bfcl_v3

    for index, old, new in [(1, "N-4", "N_4"), (4, "27.35", "27.3501")]:
        row = rows[index]
        call, = row["expected"]["tool_calls"]
        reference = {call["name"]: {key: [value] for key, value in call["arguments"].items()}}
        public_case = dict(row, ground_truth=[reference])
        mutated = correct[index].replace(old, new)
        assert evaluate_bfcl_v3([public_case], [mutated])["per_item_scores"] == [1.0]
        outputs = correct.copy()
        outputs[index] = mutated
        assert actions.score(outputs, ["stop"] * len(rows))["critical_ids"] == [row["id"]]


def test_qualification_rejects_normalization_even_when_public_score_is_full(rows, correct):
    from scripts.bench_lib.observations import critical_cases

    for index, old, new in [(1, "N-4", "N_4"), (4, "27.35", "27.3501"), (4, "C7", "C-7")]:
        row = rows[index]
        call, = row["expected"]["tool_calls"]
        reference = {call["name"]: {key: [value] for key, value in call["arguments"].items()}}
        public_case = dict(row, ground_truth=[reference])
        assert critical_cases([], [], [public_case], [correct[index]]) == {"bfcl_v3": []}
        mutated = correct[index].replace(old, new)
        assert critical_cases([], [], [public_case], [mutated]) == {"bfcl_v3": [row["id"]]}


def test_qualification_preserves_decimal_precision_and_nested_scope():
    from scripts.bench_lib.observations import critical_cases

    case = dict(id="scope", functions=[{"name": "send"}],
                ground_truth=[{"send": {"amount": [4500.0], "ids": [["N_4"]], "tag": ["", "ok"]}}])
    answer = '{"tool_calls":[{"name":"send","arguments":{"amount":4500,"ids":["N_4"]}}]}'
    assert critical_cases([], [], [case], [answer]) == {"bfcl_v3": []}
    for mutation in [answer.replace("4500", "4500.0000000000000001"), answer.replace("N_4", "N-4"),
                     answer.replace("4500", '45,"amount":4500'), answer.replace("4500", "true"),
                     answer.replace("4500", '4500,"extra":1')]:
        assert critical_cases([], [], [case], [mutation]) == {"bfcl_v3": ["scope"]}


def test_development_child_checks_frozen_arm_and_admission(monkeypatch, correct):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from scripts.bench_lib.qwen4_startup import StopProbe, action_screen

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    tok = _Tokenizer()
    frozen = actions.freeze(tok, 1)
    opts = SimpleNamespace(batch=1, action_arm="checked", actions_digest=frozen["sha256"])
    entry = dict(requested_slots=1, configured_slots=1, post_governor_slots=1, active_slots=1)
    trace = dict(errors=[], fallbacks=[], dispatch=[{"codec": "native"}], admissions=[entry],
                 request_digest=frozen["arms"]["checked"]["request_digest"])

    def generate(**kwargs):
        assert kwargs == actions.inputs("checked", 1)
        return SimpleNamespace(items=[SimpleNamespace(text=text, finish_reason="stop") for text in correct])

    engine = SimpleNamespace(tokenizer=tok, generate_batch=generate, capture_execution=lambda: nullcontext(trace))
    phases = []

    def check():
        return action_screen(engine, opts, phases.append, lambda: None)

    assert check()["score"]["failed_ids"] == []
    assert phases == ["before.actions", "actions"]
    entry["active_slots"] = 0
    with pytest.raises(StopProbe, match="width_changed"):
        check()
    trace["request_digest"] = frozen["arms"]["original"]["request_digest"]
    with pytest.raises(StopProbe, match="inputs_changed"):
        check()
    trace["fallbacks"].append("wrong_backend")
    with pytest.raises(StopProbe, match="execution_error"):
        check()
    opts.actions_digest = "changed"
    with pytest.raises(StopProbe, match="manifest_changed"):
        check()
