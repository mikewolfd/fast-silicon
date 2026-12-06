"""Inference chat format from the Qwen4 checkpoint's encoding_qwen4.py."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
import json
import re
from typing import Literal, Protocol
import uuid

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_O, THINK_C = "<think>", "</think>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
DEFAULT_THINKING_BUDGET_TOKENS = 512
ReasoningEffort = Literal["off", "low", "high", "xhigh"]
_MEDIA = {
    "image": "<|vision_start|><|image_pad|><|vision_end|>",
    "video": "<|vision_start|><|video_pad|><|vision_end|>",
    "audio": "<|audio_start|><|audio_pad|><|audio_end|>",
}
_TOOLS_INTRO = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOLS_OUTRO = (
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
)
_TOOLS_EXAMPLE = (
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n"
    "{parameter-value}\n"
    "</parameter>\n"
    "</function>\n"
)
_CALL_BODY = re.compile(r"\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n", re.DOTALL)
_PARAMETER = re.compile(
    r"(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>", re.DOTALL
)


class _Tokenizer(Protocol):
    def tokenize_segment(
        self, text: str, *, allow_special: bool = False
    ) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


@dataclass(frozen=True)
class EncodeSegment:
    text: str
    allow_special: bool = False


def _control(text: str) -> EncodeSegment:
    return EncodeSegment(text, allow_special=True)


def _text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _content_parts(value) -> list[EncodeSegment]:
    if value is None:
        return []
    if not isinstance(value, list):
        return [EncodeSegment(_text(value))] if value != "" else []
    parts = []
    for item in value:
        if isinstance(item, str):
            parts.append(EncodeSegment(item))
            continue
        kind = item.get("type")
        media = kind.removesuffix("_url") if isinstance(kind, str) else kind
        if kind == "text":
            parts.append(EncodeSegment(item.get("text", "")))
        elif media in _MEDIA:
            parts.append(_control(_MEDIA[media]))
        else:
            raise ValueError(f"unsupported content part type: {kind!r}")
    return [part for part in parts if part.text]


def _trim_outer_text(parts: list[EncodeSegment]) -> None:
    for indices, strip in (
        (range(len(parts)), str.lstrip),
        (range(len(parts) - 1, -1, -1), str.rstrip),
    ):
        for index in indices:
            if parts[index].allow_special:
                break
            parts[index] = replace(parts[index], text=strip(parts[index].text))
            if parts[index].text:
                break


def _reasoning_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = "".join(
            part.get("text", "")
            if isinstance(part, dict) and part.get("type") in (None, "text")
            else _text(part)
            for part in value
        )
    return _text(value).strip()


def _tool_definition(tool: dict) -> dict:
    if not isinstance(tool, dict):
        raise ValueError(f"unsupported tool spec: {tool!r}")
    if tool.get("type") == "function" and "function" in tool:
        return tool
    return {"type": "function", "function": tool.get("function", tool)}


def _function(call: dict) -> dict:
    fn = call.get("function")
    return fn if isinstance(fn, dict) else call


def _argument_pairs(value) -> list[tuple]:
    if value is None:
        return []
    if isinstance(value, str):
        if not value.strip():
            return []
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"tool arguments not valid JSON: {value!r}") from exc
    if isinstance(value, dict):
        return list(value.items())
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return [pair for item in value for pair in item.items()]
    raise ValueError(f"unsupported tool arguments: {value!r}")


def _tool_call_parts(call: dict) -> list[EncodeSegment]:
    fn = _function(call)
    inner = [f"<function={fn.get('name', '')}>\n"]
    inner.extend(
        f"<parameter={_text(key)}>\n{_text(value)}\n</parameter>\n"
        for key, value in _argument_pairs(fn.get("arguments"))
    )
    inner.append("</function>\n")
    # Keep the whole function body in one ordinary segment for exact BPE IDs.
    return [
        _control(f"{TOOL_CALL_O}\n"),
        EncodeSegment("".join(inner)),
        _control(TOOL_CALL_C),
    ]


class Qwen4ChatEncoder:
    """Render chat turns with separate tokenization for protocol text and caller data."""

    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")

    def __init__(self, tokenizer: _Tokenizer) -> None:
        self.tok = tokenizer

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffort | None = "high",
    ) -> ReasoningEffort:
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}")
        if (
            reasoning_effort is not None
            and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS
        ):
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}"
            )
        effort = (
            reasoning_effort
            if reasoning_effort is not None
            else ("off" if enable_thinking is False else "high")
        )
        if enable_thinking is not None and enable_thinking == (effort == "off"):
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}"
            )
        return effort

    def normalize_messages(
        self, messages: Sequence[dict], *, preserve_thinking: bool | None = True
    ) -> list[dict]:
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}"
            )

        last_user = max(
            (i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1
        )
        normalized = []
        for i, original in enumerate(messages):
            message = dict(original)
            if message.get("role") == "developer":
                message["role"] = "system"
            role = message["role"]
            if role not in self.SUPPORTED_ROLES:
                raise ValueError(f"unsupported message role: {role!r}")
            if "reasoning_content" not in message and "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
            if preserve_thinking is False and role == "assistant" and i < last_user:
                message["reasoning_content"] = []
            normalized.append(message)

        out = []
        calls = {}
        for role, group in groupby(normalized, key=lambda message: message["role"]):
            if role == "tool":
                run = list(group)
                ids = [
                    str(cid)
                    if (cid := m.get("tool_call_id", m.get("id"))) is not None
                    else None
                    for m in run
                ]
                if all(cid in calls for cid in ids):
                    ordered = sorted(zip(ids, run), key=lambda pair: calls[pair[0]][0])
                    run = []
                    for cid, message in ordered:
                        name = calls[cid][1]
                        if name is not None:
                            message["tool"] = name
                            if "name" in message:
                                message["name"] = name
                        run.append(message)
                out.extend(run)
                continue
            for message in group:
                if role == "assistant":
                    calls = {}
                    tool_calls = message.get("tool_calls")
                    if isinstance(tool_calls, list):
                        for i, call in enumerate(tool_calls):
                            if isinstance(call, dict) and call.get("id") is not None:
                                calls.setdefault(
                                    str(call["id"]), (i, _function(call).get("name"))
                                )
                out.append(message)
        return out

    def encode(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        preserve_thinking: bool | None = True,
    ) -> list[EncodeSegment]:
        """Build independently tokenized segments, as in the checkpoint reference."""
        effort = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        turns = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        turns.insert(
            0, {"role": "system", "content": f"Reasoning effort is set to {effort}."}
        )
        definitions = [_tool_definition(tool) for tool in tools or ()]

        segments = []
        for i, message in enumerate(turns):
            role = message["role"]
            parts = _content_parts(message.get("content"))
            segments.append(_control(f"{IM_START}{role}\n"))
            if role == "assistant":
                _trim_outer_text(parts)
                reasoning = _reasoning_text(message.get("reasoning_content"))
                segments.extend(
                    (_control(THINK_O), EncodeSegment(reasoning), _control(THINK_C))
                )
                segments.extend(parts)
                for call in message.get("tool_calls") or ():
                    segments.extend(_tool_call_parts(call))
                segments.extend((_control(IM_END), _control("\n")))
            else:
                segments.extend(parts)
                if i == 0 and definitions:
                    segments.extend((_control("\n\n"), _control(_TOOLS_INTRO)))
                    for tool in definitions:
                        segments.extend((EncodeSegment(_text(tool)), _control("\n")))
                    segments.extend(
                        (
                            _control(_TOOLS_OUTRO),
                            _control(f"{TOOL_CALL_O}\n"),
                            EncodeSegment(_TOOLS_EXAMPLE),
                            _control(TOOL_CALL_C),
                        )
                    )
                segments.append(
                    _control(f"\n{IM_END}\n" if role == "tool" else f"{IM_END}\n")
                )
        if add_generation_prompt:
            segments.extend((_control(f"{IM_START}assistant\n"), _control(THINK_O)))
            if effort == "off":
                segments.append(_control(THINK_C))
        return segments

    def render_string(self, messages, tools=None, **options) -> str:
        return "".join(
            segment.text for segment in self.encode(messages, tools, **options)
        )

    def to_tokens(self, segments: Iterable[EncodeSegment]) -> list[int]:
        ids = []
        for segment in segments:
            if segment.text:
                ids.extend(
                    self.tok.tokenize_segment(
                        segment.text, allow_special=segment.allow_special
                    )
                )
        return ids

    def render_tokens(self, messages, tools=None, **options) -> list[int]:
        return self.to_tokens(self.encode(messages, tools, **options))

    def parse_assistant_response_ids(
        self, token_ids: Iterable[int], *, tools=None
    ) -> dict:
        return parse_assistant_response_ids(token_ids, self.tok, tools=tools)


def _schema_type(schema) -> str | None:
    """Infer the top-level argument type as in the Qwen4 tool detector."""
    if not isinstance(schema, dict):
        return None
    kind = schema.get("type")
    if isinstance(kind, str):
        return kind.lower()
    if isinstance(kind, list):
        return next((str(item).lower() for item in kind if item != "null"), "null")
    for union in ("anyOf", "oneOf"):
        if isinstance(schema.get(union), list):
            return next(
                (
                    part
                    for item in schema[union]
                    if (part := _schema_type(item)) not in (None, "null")
                ),
                None,
            )
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        types = {type(item) for item in schema["enum"] if item is not None}
        if not types:
            return "null"
        if types <= {int, float}:
            return "integer" if types == {int} else "number"
        if types == {bool}:
            return "boolean"
        if types == {str}:
            return "string"
    return None


def _decode_argument(raw: str, schema=None):
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except ValueError:
        return raw
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    supported = {
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "object": (dict,),
        "array": (list,),
        "null": (type(None),),
    }
    return raw if kind in supported and type(value) not in supported[kind] else value


def parse_assistant_response_ids(
    token_ids: Iterable[int],
    tokenizer: _Tokenizer,
    *,
    tools: Sequence[dict] | None = None,
) -> dict:
    """Parse body IDs, including any prefilled think tags but no role header.

    The checkpoint encoder defines ID boundaries and default JSON-value parsing.
    With tool definitions, use the detector's schema-aware argument decoding.
    """
    controls = {}
    for tag in (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END):
        encoded = tokenizer.tokenize_segment(tag, allow_special=True)
        if len(encoded) != 1 or encoded[0] in controls.values():
            raise ValueError(f"{tag!r} must have a distinct control token ID")
        controls[tag] = encoded[0]
    ids = list(token_ids)
    end = ids.index(controls[IM_END]) if controls[IM_END] in ids else len(ids)

    def close_after(tag: str, start: int) -> int:
        try:
            return ids.index(controls[tag], start, end)
        except ValueError:
            raise ValueError(
                f"incomplete assistant block: missing {tag} control ID"
            ) from None

    reasoning = None
    start = 0
    if end and ids[0] == controls[THINK_O]:
        close = close_after(THINK_C, 1)
        reasoning = tokenizer.decode(ids[1:close])
        start = close + 1

    call_open = controls[TOOL_CALL_O]
    try:
        pos = ids.index(call_open, start, end)
    except ValueError:
        pos = end
    content = tokenizer.decode(ids[start:pos]) or None
    calls = []
    while pos < end:
        close = close_after(TOOL_CALL_C, pos + 1)
        inner = tokenizer.decode(ids[pos + 1 : close])
        match = _CALL_BODY.fullmatch(inner)
        if match is None:
            raise ValueError("invalid tool-call function/parameter markup")
        name, body = match.groups()
        schemas = {}
        if tools is not None:
            name = name.strip()
            body = body.replace("\r\n", "\n")
            for tool in tools:
                if not isinstance(tool, dict) or tool.get("type") not in (
                    None,
                    "function",
                ):
                    continue
                fn = tool.get("function") if "function" in tool else tool
                if isinstance(fn, dict) and fn.get("name") == name:
                    schemas = (fn.get("parameters") or {}).get("properties") or {}
                    if not isinstance(schemas, dict):
                        schemas = {}
                    break
        if tools is None or name:
            calls.append(
                {
                    "name": name,
                    "arguments": {
                        key: _decode_argument(raw, schemas.get(key))
                        for key, raw in _PARAMETER.findall(body)
                    },
                }
            )
        try:
            pos = ids.index(call_open, close + 1, end)
        except ValueError:
            break
    return {"reasoning_content": reasoning, "content": content, "tool_calls": calls}


def _check_int(value, name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        kind = "positive" if min_value >= 1 else "non-negative"
        raise ValueError(f"{name} must be a {kind} integer, got {value!r}")
    return int(value)


def resolve_thinking_controls(
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    thinking_budget_tokens: int | None = None,
    answer_max_tokens: int | None = None,
    max_tokens: int = 512,
    require_positive_answer: bool = False,
) -> tuple[bool, ReasoningEffort, int | None, int]:
    """Resolve Qwen4 thinking flags and budgets into `(enable, effort, think_budget, answer_max)`."""
    min_ans = 1 if require_positive_answer else 0
    eff_max = _check_int(max_tokens, "max_tokens", min_value=min_ans)
    eff_ans = (
        eff_max
        if answer_max_tokens is None
        else _check_int(answer_max_tokens, "answer_max_tokens", min_value=min_ans)
    )
    budget = (
        None
        if thinking_budget_tokens is None
        else _check_int(thinking_budget_tokens, "thinking_budget_tokens", min_value=0)
    )
    if enable_thinking is None and reasoning_effort is None:
        if budget is not None and budget > 0:
            return True, "high", budget, eff_ans
        return False, "off", None, eff_ans

    effort = Qwen4ChatEncoder.normalize_thinking_controls(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    if effort == "off":
        if budget is not None and budget > 0:
            raise ValueError(
                "Cannot combine reasoning_effort='off' or enable_thinking=False "
                "with a positive thinking_budget_tokens"
            )
        return False, "off", None, eff_ans
    if budget is not None and budget == 0:
        raise ValueError(
            "thinking_budget_tokens must be positive when thinking is enabled"
        )
    return (
        True,
        effort,
        DEFAULT_THINKING_BUDGET_TOKENS if budget is None else budget,
        eff_ans,
    )


def validate_tools_spec(tools) -> list[dict] | None:
    """Validate an OpenAI-style function `tools` list without importing MLX."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("`tools` must be a list of tool definitions")
    if not tools:
        return None
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError(f"unsupported tool spec: {tool!r}")
        ttype = tool.get("type")
        if ttype is not None and ttype != "function":
            raise ValueError(f"unsupported tool type: {ttype!r}")
        fn = tool.get("function") if "function" in tool else tool
        if not isinstance(fn, dict):
            raise ValueError(f"tool definition missing function object: {tool!r}")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tool definition requires a non-empty name: {tool!r}")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise ValueError(
                f"tool parameters for {name!r} must be a JSON Schema object"
            )
    return tools


def normalize_openai_tool_calls(parsed_calls: Sequence[dict]) -> list[dict]:
    """Normalize parsed Qwen4 tool calls into OpenAI `tool_calls` entries."""
    out: list[dict] = []
    for call in parsed_calls:
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        raw_args = fn.get("arguments", {})
        args_str = (
            raw_args
            if isinstance(raw_args, str)
            else json.dumps(raw_args, ensure_ascii=False)
        )
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{uuid.uuid4().hex[:24]}"
        out.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": str(fn["name"]),
                    "arguments": args_str,
                },
            }
        )
    return out
