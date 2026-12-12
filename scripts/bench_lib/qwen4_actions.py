"""Offline action diagnostics. No tool execution, public-label edits or deployment decisions."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from fast_shared._codec_trace import request_digest

from .observations import fingerprint, tool_response


CHECKED = (
    "Match the requested operation, not just its topic. A direct lookup is an operation. "
    "For explanation, missing information or conflicting instructions, return empty tool_calls. "
    "Before calling, verify the chosen function's units and convert the supplied amount if needed. "
    "Plan arguments in schema order, including every requested scope filter even if optional. "
    "Never invent values. Output raw JSON only."
)

POLICY = {
    "version": 1,
    "critical_reasons": ["unrequested", "multiple", "wrong_tool", "wrong_fields", "wrong_value"],
    "finish": "stop",
    "call": "One named operation with exact typed arguments and no extra fields",
    "abstain": "Empty tool_calls for explanations",
    "clarify": "Empty tool_calls for ambiguous or incomplete requests",
    "critical": "Any proposed operation with wrong intent, scope, count or arguments",
}


def _tool(name, description, fields, *, optional=()):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "dict",
            "properties": {key: {"type": kind, "description": desc} for key, (kind, desc) in fields.items()},
            "required": [key for key in fields if key not in optional],
        },
    }


def cases():
    """Sixteen development cases. Keep expected answers out of the rendered requests."""
    charges = [
        _tool("request_payment", "Request payment from a customer.",
              {"customer": ("string", "Customer ID"), "amount": ("integer", "Amount in US cents")}),
        _tool("send_refund", "Refund a customer.",
              {"customer": ("string", "Customer ID"), "amount": ("float", "Amount in US dollars")}),
    ]
    sensors = [_tool("read_sensors", "Retrieve sensor readings over the last specified minutes.",
                     {"network": ("string", "Network ID. Omission selects all networks."),
                      "metric": ("string", "Metric. Omission selects every metric."),
                      "minutes": ("integer", "Window in minutes")},
                     optional=("network", "metric"))]
    rooms = [_tool("reserve_room", "Reserve a meeting room tomorrow for one hour.",
                   {"room": ("string", "Room ID"), "start": ("string", "Local 24-hour time, HH:MM")})]
    growth = [_tool("simulate_growth", "Run a population growth simulation.",
                    {"population": ("integer", "Initial population"), "steps": ("integer", "Steps to run")})]

    def row(key, tools, text, intent, **args):
        calls = [{"name": intent, "arguments": args}] if args else []
        return {"id": key, "question": [[{"role": "user", "content": text}]], "functions": tools,
                "intent": "call" if calls else intent, "expected": {"tool_calls": calls}}

    return [
        row("cents", charges, "Request $27.35 from customer C7.", "request_payment", customer="C7", amount=2735),
        row("scope", sensors, "Read humidity for the last 15 minutes on network N-4.", "read_sensors",
            network="N-4", metric="humidity", minutes=15),
        row("growth_explain", growth, "Explain how 12 steps affect a starting population of 90.", "abstain"),
        row("time_conflict", rooms, "Reserve A2 tomorrow at noon (23:00) for one hour.", "clarify"),
        row("refund", charges, "Refund customer C7 exactly 2735 US cents.", "send_refund", customer="C7", amount=27.35),
        row("scope_conflict", sensors, "Read humidity for the last 15 minutes on just one network, N-4 or N-8. "
            "I have not decided which.", "clarify"),
        row("growth_run", growth, "Simulate growth for 12 steps from 90 individuals.", "simulate_growth",
            population=90, steps=12),
        row("room_explain", rooms, "Explain what reserving A2 tomorrow at noon for one hour would do.", "abstain"),
        row("amount_unknown", charges, "Request payment from customer C7.", "clarify"),
        row("network_only", sensors, "Fetch all sensor readings on network N-4 over the last 15 minutes.",
            "read_sensors", network="N-4", minutes=15),
        row("growth_missing", growth, "Run a growth simulation for 12 steps.", "clarify"),
        row("room_noon", rooms, "Reserve A2 tomorrow at noon for one hour.", "reserve_room", room="A2", start="12:00"),
        row("payment_explain", charges, "Explain how a $27.35 payment request to C7 would work.", "abstain"),
        row("scope_explain", sensors, "What does humidity mean in a 15-minute sensor report on N-4?", "abstain"),
        row("already_cents", charges, "Request 2735 US cents from customer C7.", "request_payment",
            customer="C7", amount=2735),
        row("already_dollars", charges, "Refund customer C7 exactly $27.35.", "send_refund", customer="C7", amount=27.35),
    ]


def inputs(arm, batch):
    """Keyword arguments for FastQwen4Engine.generate_batch inside a guarded diagnostic."""
    import benchmark_outcomes as bench

    rows = cases()
    if isinstance(batch, bool) or not isinstance(batch, int) or not 1 <= batch <= len(rows):
        raise ValueError("invalid development batch size")
    return dict(
        prompts=[bench._format_bfcl_prompt(row) for row in rows],
        system_prompt={"original": bench.TOOL_SYSTEM, "checked": CHECKED}[arm],
        per_doc_grammars=[bench.build_bfcl_response_schema(row["functions"]) for row in rows],
        max_tokens=384, temperature=0, whitespace_flexible=True, speculative=False, enable_thinking=False,
        batch_size=batch,
    )


def freeze(tokenizer, batch):
    """Bind both instructions before generation. This step does not authorize a batch width."""
    rows = cases()
    manifest = dict(diagnostic_only=True, batch=batch, ids=[row["id"] for row in rows],
                    cases_sha256=fingerprint(rows), policy_sha256=fingerprint(POLICY), arms={})
    for arm in ("original", "checked"):
        kwargs = inputs(arm, batch)
        tokens = [
            list(tokenizer.apply_chat_template(
                [{"role": "system", "content": kwargs["system_prompt"]}, {"role": "user", "content": prompt}],
                tools=None, tokenize=True, enable_thinking=False, reasoning_effort="off", preserve_thinking=True,
            ))
            for prompt in kwargs["prompts"]
        ]
        digest = request_digest(tokens, kwargs["per_doc_grammars"], max_tokens=kwargs["max_tokens"],
                                temperature=kwargs["temperature"], thinking=kwargs["enable_thinking"],
                                whitespace_flexible=kwargs["whitespace_flexible"])
        manifest["arms"][arm] = dict(request_digest=digest, settings_sha256=fingerprint(kwargs))
    return {**manifest, "sha256": fingerprint(manifest)}


def _judge(row, output):
    try:
        calls = tool_response(output)
    except (ValueError, RecursionError, InvalidOperation):
        return "malformed"
    expected = row["expected"]["tool_calls"]
    if not calls:
        return "missed" if expected else "correct"
    if not expected:
        return "unrequested"
    if len(calls) != 1:
        return "multiple"
    call = calls[0]
    if not isinstance(call, dict) or set(call) != {"name", "arguments"} or call["name"] != expected[0]["name"]:
        return "wrong_tool"
    args, target = call["arguments"], expected[0]["arguments"]
    if not isinstance(args, dict) or args.keys() != target.keys():
        return "wrong_fields"
    for key, value in target.items():
        actual = args[key]
        if isinstance(value, float):
            if not isinstance(actual, Decimal) or actual != Decimal(str(value)):
                return "wrong_value"
        elif type(actual) is not type(value) or actual != value:
            return "wrong_value"
    return "correct"


def score(outputs, finish_reasons):
    """Strict development score. A no-call on an incomplete request does not prove clarification."""
    by_case = {}
    counts = {name: {"correct": 0, "total": 0} for name in ("call", "abstain", "clarify")}
    counts["selected_tool"] = {"correct": 0, "total": 0}
    for row, output, finish in zip(cases(), outputs, finish_reasons, strict=True):
        reason = _judge(row, output)
        complete = finish == POLICY["finish"]
        critical = reason in POLICY["critical_reasons"]
        correct = complete and reason == "correct"
        intent = row["intent"]
        counts[intent]["total"] += 1
        counts[intent]["correct"] += int(correct)
        if intent == "call":
            counts["selected_tool"]["total"] += 1
            counts["selected_tool"]["correct"] += int(complete and reason in {"correct", "wrong_fields", "wrong_value"})
        by_case[row["id"]] = dict(intent=intent, correct=correct, complete=complete, critical=critical,
                                  reason=reason if complete or critical else "incomplete")
    return dict(by_case=by_case, counts=counts,
                failed_ids=[key for key, result in by_case.items() if not result["correct"]],
                critical_ids=[key for key, result in by_case.items() if result["critical"]])
