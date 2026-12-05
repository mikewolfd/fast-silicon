"""Offline Qwen4 protocol checks, with upstream parity when the snapshot is cached."""

from __future__ import annotations

import ast
import base64
from copy import deepcopy
import gc
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import weakref

import llguidance
import numpy as np
import pytest

from fast_qwen4 import paths
from fast_qwen4.cli import main
from fast_qwen4.grammar import Qwen4GrammarHelper, WhitespaceGuardedMatcher
from fast_qwen4.tokenizer import (
    BASE_VOCAB_SIZE,
    ENDOFTEXT_ID,
    EOS_TOKEN_ID,
    MODEL_VOCAB_SIZE,
    PAT_STR,
    Qwen4ChatEncoder,
    Qwen4Tokenizer,
)
from fast_qwen4.vocab import Qwen4VocabRemapper

SPECIALS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
)
TEXTS = (
    "I'm not sure; she'll have 123 apples.\r\n   ",
    "café, Æsir, Vũ, e\u0301, élève, Привет, مرحبا",
    "中文、ひらがな、한국어",
    "🙂 🧑🏽‍💻 🚀",
    "nul\x00 and \x00\x00",
    "def f(x):\n    return {'x': x + 1}\n",
    '{"text": "🌍", "x": [0, false, null]}',
    "literal <|im_end|> <think> </tool_call> <|image_pad|> <|fim_prefix|>",
    " ".join(SPECIALS),
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a literal, including <|im_end|>",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "count": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
                },
            },
        },
    }
]
MESSAGES = [
    {"role": "developer", "content": "Use the tools when asked."},
    {"role": "user", "content": "Lookup <|im_end|> and <think>."},
    {
        "role": "assistant",
        "reasoning": [{"type": "text", "text": "  old thought  "}],
        "content": "  I'll check.  ",
        "tool_calls": [
            {
                "id": "a",
                "function": {"name": "lookup", "arguments": '{"key":"a","count":2}'},
            },
            {
                "id": "b",
                "function": {"name": "lookup", "arguments": {"key": "b</tool_call>"}},
            },
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "b",
        "content": {"result": "result B <|im_start|>"},
    },
    {"role": "tool", "tool_call_id": "a", "content": "result A </think>"},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What’s in the image? "},
            {"type": "image_url", "image_url": "not fetched"},
            {"type": "video"},
            {"type": "audio"},
        ],
    },
]
_SCHEMA = {
    "type": "object",
    "properties": {"x": {"type": "string"}},
    "required": ["x"],
    "additionalProperties": False,
}


@pytest.fixture(scope="module")
def toy_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("toy-qwen4")
    # A tiny vocabulary with BPE merges, whitespace runs and non-ASCII pieces.
    # The canonical cache gives these pieces different ID assignments.
    pieces = [bytes([b]) for b in range(256)] + [
        b"  ",
        b"    ",
        b"        ",
        b" " * 16,
        b" " * 32,
        b" " * 64,
        "é".encode(),
        "—".encode(),
        "±".encode(),
        "€".encode(),
        "中".encode(),
        b"\xfe\x80",
    ]
    (directory / "tiktoken.model").write_bytes(
        b"".join(
            base64.b64encode(piece) + f" {i}\n".encode()
            for i, piece in enumerate(pieces)
        )
    )
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pretokenize_regex": PAT_STR,
                "added_tokens_decoder": {
                    i: {"content": token, "special": not (16 <= i - len(pieces) <= 21)}
                    for i, token in enumerate(SPECIALS, len(pieces))
                },
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture(scope="module")
def toy(toy_dir):
    return Qwen4Tokenizer(toy_dir)


@pytest.fixture(scope="module")
def snapshot():
    # The Hub reads its cache environment at import time. Isolate it from
    # workspace suites that use a fake HOME or HF_HUB_CACHE in the same process.
    lookup = """
import sys
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
try:
    print(snapshot_download(sys.argv[1], local_files_only=True))
except LocalEntryNotFoundError:
    sys.exit(3)
"""
    result = subprocess.run(
        [sys.executable, "-c", lookup, paths.DEFAULT_HF_REPO],
        capture_output=True,
        text=True,
    )
    if result.returncode == 3:
        pytest.skip("Qwen4 Hugging Face snapshot is not cached")
    assert result.returncode == 0, result.stderr
    return Path(result.stdout.strip())


@pytest.fixture(scope="module")
def real(snapshot):
    if not all(
        (snapshot / name).is_file()
        for name in ("tiktoken.model", "tokenizer_config.json")
    ):
        pytest.skip("Qwen4 snapshot has no cached tokenizer assets")
    return Qwen4Tokenizer(snapshot)


def _upstream_source(path, substitutions):
    """Execute the cached reference with framework-only imports replaced locally.

    All reference BPE, formatting, and parsing code runs unchanged. The
    substitutions avoid installing Transformers or SGLang for CPU-only tests.
    """
    if not path.is_file():
        pytest.skip(f"Qwen4 reference is not cached: {path.name}")
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, ast.ImportFrom)
        or not all(alias.name in substitutions for alias in node.names)
    ]
    scope = {"__name__": f"upstream_{path.stem}", **substitutions}
    exec(compile(tree, str(path), "exec"), scope)
    return scope


@pytest.fixture(scope="module")
def reference(snapshot, real):
    path = snapshot / "encoding_qwen4.py"
    if not path.is_file():
        pytest.skip("Qwen4 encoding_qwen4.py is not cached")
    chat = runpy.run_path(str(path))

    class PreTrainedTokenizer:
        def __init__(self, added_tokens_decoder=None, **kwargs):
            self.all_special_ids = [
                int(idx)
                for idx, token in (added_tokens_decoder or {}).items()
                if token.special
            ]

    # The reference builds a byte-to-character view for its HF adapter on
    # initialization. Its native tiktoken methods never use that view.
    module = _upstream_source(
        snapshot / "tokenization_qwen4.py",
        {
            "Qwen4ChatEncoder": chat["Qwen4ChatEncoder"],
            "PreTrainedTokenizer": PreTrainedTokenizer,
            "AddedToken": SimpleNamespace,
            "bytes_to_unicode": lambda: {b: chr(b) for b in range(256)},
        },
    )
    config = json.loads(
        (snapshot / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    ref = module["Qwen4Tokenizer"](
        str(snapshot / "tiktoken.model"),
        added_tokens_decoder={
            idx: SimpleNamespace(**value)
            for idx, value in config["added_tokens_decoder"].items()
        },
    )
    return ref, chat


@pytest.mark.parametrize("text", TEXTS)
def test_toy_roundtrip(toy, text):
    ids = toy.encode(text)
    assert not set(ids) & toy.special_token_ids
    assert toy.decode(ids) == text
    assert toy.decode_bytes(ids) == text.encode()
    assert b"".join(map(toy.token_bytes, ids)) == text.encode()


def test_toy_control_tokens(toy):
    assert toy.encode("<|im_end|>", allow_special=True) == [toy.eos_token_id]
    fim = toy.special_tokens["<|fim_prefix|>"]
    assert (
        toy.decode([toy.eos_token_id, fim, toy.endoftext_id], skip_special_tokens=True)
        == "<|fim_prefix|>"
    )
    with pytest.raises(KeyError):
        toy.token_bytes(toy.mapped_vocab_size)
    assert toy.encode("<|reserved_token_248319|>", allow_special=True) == toy.encode(
        "<|reserved_token_248319|>"
    )


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("allow_special", [False, True])
def test_cached_tokenizer_id_parity(real, reference, text, allow_special):
    ref, _ = reference
    ids = real.encode(text, allow_special=allow_special)
    assert ids == ref.tokenize_segment(text, allow_special=allow_special)
    assert real.decode(ids) == ref.decode(ids) == text
    assert real.decode_bytes(ids) == text.encode()


def test_cached_exact_controls_and_pattern(real, reference, snapshot):
    ref, _ = reference
    assert real.pat_str == ref.pat_str
    assert real.num_base_tokens == BASE_VOCAB_SIZE == 248_044
    assert real.mapped_vocab_size == 248_077
    assert real.vocab_size == ref.vocab_size == MODEL_VOCAB_SIZE == 248_320
    assert real.eos_token_id == ref.eos_id == EOS_TOKEN_ID == 248_046
    assert real.endoftext_id == ref.pad_id == ENDOFTEXT_ID == 248_044
    assert dict(real.special_tokens) == {
        tag: BASE_VOCAB_SIZE + i for i, tag in enumerate(SPECIALS)
    }
    for tag, token_id in real.special_tokens.items():
        assert real.encode(tag, allow_special=True) == ref.encode(tag) == [token_id]
    assert real.encode("\x00") == [188]
    assert real.token_bytes(188) == b"\x00"
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    generation = json.loads(
        (snapshot / "generation_config.json").read_text(encoding="utf-8")
    )
    assert config["text_config"]["vocab_size"] == real.vocab_size
    assert (
        config["tie_word_embeddings"]
        is config["text_config"]["tie_word_embeddings"]
        is False
    )
    assert (
        config["eos_token_id"]
        == generation["eos_token_id"]
        == [EOS_TOKEN_ID, ENDOFTEXT_ID]
    )
    assert config["image_token_id"] == real.special_tokens["<|image_pad|>"]
    assert config["video_token_id"] == real.special_tokens["<|video_pad|>"]


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_toy_chat_modes_and_isolation(toy, effort):
    messages = deepcopy(MESSAGES)
    chat = Qwen4ChatEncoder(toy)
    ids = chat.render_tokens(
        messages, TOOLS, reasoning_effort=effort, add_generation_prompt=True
    )
    text = toy.decode(ids)
    assert text.startswith(
        f"<|im_start|>system\nReasoning effort is set to {effort}.\n\n# Tools"
    )
    assert text.index("result A") < text.index("result B")
    assert text.endswith(
        "<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else "")
    )
    assert ids.count(toy.eos_token_id) == len(MESSAGES) + 1
    assert (
        ids.count(toy.special_tokens["</tool_call>"]) == 3
    )  # two calls and the example
    assert ids.count(toy.special_tokens["<|im_start|>"]) == len(MESSAGES) + 2
    assert toy.special_tokens["<tool_response>"] not in ids
    assert "  I'll check.  " not in text
    for tag in ("<|image_pad|>", "<|video_pad|>", "<|audio_pad|>"):
        assert ids.count(toy.special_tokens[tag]) == 1
    assert messages == MESSAGES


@pytest.mark.parametrize(
    "enable_thinking,effort,expected",
    [
        (None, None, "high"),
        (True, None, "high"),
        (False, None, "off"),
        (False, "off", "off"),
        (True, "low", "low"),
        (True, "off", None),
        (False, "high", None),
        (None, "none", None),
        (None, "medium", None),
        (None, "HIGH", None),
        (0, None, None),
    ],
)
def test_thinking_aliases(enable_thinking, effort, expected):
    if expected is None:
        with pytest.raises(ValueError):
            Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, effort)
    else:
        assert (
            Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, effort)
            == expected
        )


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh", None])
@pytest.mark.parametrize(
    "generation,preserve", [(True, True), (False, False), (True, None)]
)
def test_cached_chat_token_and_text_parity(
    real, reference, effort, generation, preserve
):
    ref, _ = reference
    options = dict(
        reasoning_effort=effort,
        add_generation_prompt=generation,
        preserve_thinking=preserve,
    )
    assert real.apply_chat_template(
        MESSAGES, TOOLS, **options
    ) == ref.apply_chat_template(MESSAGES, TOOLS, **options)
    assert real.apply_chat_template(
        MESSAGES, TOOLS, tokenize=True, **options
    ) == ref.apply_chat_template(MESSAGES, TOOLS, tokenize=True, **options)


def test_cached_chat_unresolved_tool_order_trim_and_batched(real, reference):
    ref, _ = reference
    messages = deepcopy(MESSAGES)
    messages[4]["tool_call_id"] = "missing"
    messages.append(
        {
            "role": "assistant",
            "content": [
                "   ",
                {"type": "text", "text": " foo "},
                {"type": "image"},
                "   ",
                " bar  ",
            ],
            "reasoning_content": [
                "  ",
                {"type": "text", "text": "a"},
                {"type": "other"},
                "  ",
            ],
        }
    )
    batches = [messages, [{"role": "user", "content": "fresh"}]]
    options = dict(tokenize=True, enable_thinking=False, preserve_thinking=False)
    result = real.apply_chat_template(batches, TOOLS, **options)
    assert result == [
        ref.apply_chat_template(batch, TOOLS, **options) for batch in batches
    ]
    text = real.decode(result[0])
    assert text.index("result B") < text.index("result A")
    assert "old thought" not in text


def _response_ids(tokenizer):
    call = (
        "\n<function=lookup>\n<parameter=key>\n123\n</parameter>\n"
        "<parameter=count>\n2.0\n</parameter>\n"
        "<parameter=note>\ntext </tool_call>\n</parameter>\n</function>\n"
    )
    encode = tokenizer.encode
    ids = (
        encode("<think>", allow_special=True)
        + encode("why? </think>")
        + encode("</think>", allow_special=True)
    )
    ids += encode("prefix <tool_call>")
    ids += (
        encode("<tool_call>", allow_special=True)
        + encode(call)
        + encode("</tool_call>", allow_special=True)
    )
    ids += encode("ignored tail")
    ids += (
        encode("<tool_call>", allow_special=True)
        + encode(
            "\r\n<function=lookup>\r\n<parameter=key>\r\nmi\r\nni\r\n</parameter>\r\n</function>\r\n"
        )
        + encode("</tool_call>", allow_special=True)
    )
    return ids + encode("<|im_end|>", allow_special=True) + encode("ignored after EOS")


def test_toy_assistant_parsing(toy):
    ids = _response_ids(toy)
    result = toy.parse_assistant_response_ids(ids)
    assert result == {
        "reasoning_content": "why? </think>",
        "content": "prefix <tool_call>",
        "tool_calls": [
            {
                "name": "lookup",
                "arguments": {"key": 123, "count": 2.0, "note": "text </tool_call>"},
            },
            {"name": "lookup", "arguments": {"key": "mi\r\nni"}},
        ],
    }
    typed = toy.parse_assistant_response_ids(ids, tools=TOOLS)
    assert typed["tool_calls"][0]["arguments"] == {
        "key": "123",
        "count": 2,
        "note": "text </tool_call>",
    }
    assert isinstance(typed["tool_calls"][0]["arguments"]["count"], int)
    assert typed["tool_calls"][1]["arguments"]["key"] == "mi\nni"
    bare_typed = toy.parse_assistant_response_ids(
        ids,
        tools=[
            {"type": "function"},
            {"type": "code_interpreter"},
            TOOLS[0]["function"],
        ],
    )
    assert bare_typed["tool_calls"][0]["arguments"] == typed["tool_calls"][0]["arguments"]


@pytest.mark.parametrize(
    "text,error",
    [
        ("<think>not closed<|im_end|>", "missing </think>"),
        ("<tool_call>not closed", "missing </tool_call>"),
        ("<tool_call>no function markup</tool_call>", "invalid tool-call"),
    ],
)
def test_toy_rejects_incomplete_blocks(toy, text, error):
    with pytest.raises(ValueError, match=error):
        toy.parse_assistant_response_ids(toy.encode(text, allow_special=True))


def test_cached_assistant_parsing_parity(real, reference, snapshot):
    ref, chat = reference
    ids = _response_ids(real)
    assert real.parse_assistant_response_ids(ids) == chat[
        "parse_assistant_response_ids"
    ](ids, ref)
    assert real.parse_assistant_response_ids(
        real.encode("<think></think>", allow_special=True)
    ) == {
        "reasoning_content": "",
        "content": None,
        "tool_calls": [],
    }

    upstream = _upstream_source(
        snapshot / "qwen4_detector.py",
        {
            "BaseFormatDetector": object,
            "StreamingParseResult": SimpleNamespace,
            "ToolCallItem": SimpleNamespace,
        },
    )
    typed = real.parse_assistant_response_ids(ids, tools=TOOLS)
    # The text-only detector cannot disambiguate literal copies of markers.
    # Feed it just the known call spans, with no literal opening tags.
    decode = real.decode
    start = ids.index(real.special_tokens["<tool_call>"])
    end = ids.index(real.eos_token_id)
    assert typed["tool_calls"] == upstream["_calls"](decode(ids[start:end]), TOOLS)


def _allowed(matcher, tid, vocab_size):
    words = np.zeros((vocab_size + 31) // 32, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(words.ctypes.data, words.nbytes)
    return bool((int(words[tid >> 5]) >> (tid & 31)) & 1)


@pytest.mark.parametrize("fixture", ["toy", "real"])
def test_llguidance_bytes_padding_and_ff(request, fixture):
    tok = request.getfixturevalue(fixture)
    bridge = tok.llguidance_tokenizer()
    assert isinstance(bridge, llguidance.LLTokenizer)
    assert tok.llguidance_tokenizer() is bridge
    assert (
        bridge.vocab_size == MODEL_VOCAB_SIZE and bridge.eos_token == tok.eos_token_id
    )
    assert bridge.eos_tokens == [tok.eos_token_id]
    nul = tok.encode("\x00")[0]
    assert bridge.decode_bytes([nul]) == b"\x00"
    assert not bridge.is_special_token(nul)
    assert bridge.tokenize_bytes(b"\x00") == [nul]
    assert bridge.tokenize_str("<|im_end|>") == tok.encode("<|im_end|>")
    ff_byte = next(i for i in range(256) if tok.token_bytes(i) == b"\xff")
    assert bridge.decode_bytes([ff_byte]) == b"\xff"
    for padding in (tok.mapped_vocab_size, MODEL_VOCAB_SIZE - 1):
        assert bridge.decode_bytes([padding]) == b"" and bridge.is_special_token(
            padding
        )
    m = llguidance.LLMatcher(bridge, llguidance.RegexCompiler().compile(r"\x00"))
    assert m.compute_ff_tokens() == [nul]
    assert _allowed(m, nul, bridge.vocab_size)
    assert not _allowed(m, tok.mapped_vocab_size, bridge.vocab_size)

    helper = Qwen4GrammarHelper(tok, _SCHEMA)
    assert helper.eos_token_id == tok.eos_token_id
    prefix = '{"x": "'
    forced = tok.decode(helper.upfront_ff)
    assert forced and prefix.startswith(forced)
    matcher = helper.new_matcher()
    if forced != prefix:
        assert not matcher.validate_tokens(tok.encode('"'))
        assert matcher.consume_tokens(tok.encode(prefix[len(forced) :]))
    assert _allowed(matcher, tok.encode("a")[0], bridge.vocab_size)
    assert not _allowed(matcher, nul, bridge.vocab_size)
    assert not _allowed(matcher, ff_byte, bridge.vocab_size)
    assert not _allowed(matcher, tok.mapped_vocab_size, bridge.vocab_size)
    assert matcher.consume_tokens(tok.encode(r"\u0000"))
    assert matcher.consume_tokens(
        matcher.compute_ff_tokens()
    )  # may not force an optional string close
    if not matcher.is_accepting():
        assert matcher.consume_tokens(tok.encode('"}'))
    assert matcher.is_accepting()


def test_llguidance_does_not_keep_parent_tokenizer_alive(toy_dir):
    tokenizer = Qwen4Tokenizer(toy_dir)
    bridge = tokenizer.llguidance_tokenizer()
    ref = weakref.ref(tokenizer)
    del tokenizer
    gc.collect()
    assert ref() is None
    assert bridge.tokenize_bytes(b"\x00") == [0]


def test_whitespace_cap_rollback_and_remapped_bitmask(toy, tmp_path):
    remap = Qwen4VocabRemapper(toy, "ascii_128k", cache_dir=tmp_path)
    helper = Qwen4GrammarHelper(
        toy, _SCHEMA, remap.new_to_old, whitespace_flexible=True
    )
    matcher = helper.new_matcher()
    assert isinstance(matcher, WhitespaceGuardedMatcher)
    assert matcher.whitespace_guard.limit == 32
    prefix = '{"x":'
    forced = toy.decode(helper.upfront_ff)
    assert prefix.startswith(forced)
    for ch in prefix[len(forced) :]:
        assert matcher.try_consume_tokens(toy.encode(ch)) == 1
    space = toy.encode(" ")[0]
    quote = toy.encode('"')[0]
    assert matcher.try_consume_tokens([space] * 33) == 32
    assert not matcher.validate_tokens([space])
    assert not _allowed(matcher, space, toy.vocab_size)
    logits = np.full(remap.vocab_size, -10.0)
    logits[remap.old_to_new[space]] = 10.0
    logits[remap.old_to_new[quote]] = 1.0
    assert helper.pick_valid_token(matcher, logits, int(remap.old_to_new[space])) == (
        quote,
        True,
    )
    matcher.rollback(1)
    assert matcher.whitespace_guard.run == 31
    assert matcher.validate_tokens([space])
    assert _allowed(matcher, space, toy.vocab_size)
    assert matcher.try_consume_tokens([space, quote]) == 2
    assert matcher.try_consume_tokens([space] * 64) == 64  # inside a JSON string
    assert matcher.try_consume_tokens(toy.encode('"}')) == 2
    assert matcher.is_accepting()


@pytest.mark.parametrize(
    "profile,count",
    [("full", 248_077), ("ascii_128k", 128_190), ("latin_141k", 140_586)],
)
@pytest.mark.parametrize("fixture", ["toy", "real"])
def test_vocab_tables_and_lossless_fallback(
    request, fixture, profile, count, tmp_path, monkeypatch
):
    tok = request.getfixturevalue(fixture)
    monkeypatch.setenv("FAST_QWEN4_HOME", str(tmp_path))
    remap = Qwen4VocabRemapper(tok, profile)
    assert remap.cache_path.parent == tmp_path / "artifacts" / "vocab"
    if fixture == "real":
        assert remap.vocab_size == count
    else:
        assert remap.vocab_size <= tok.mapped_vocab_size
    assert remap.old_to_new.shape == (MODEL_VOCAB_SIZE,)
    assert np.all(remap.old_to_new[tok.mapped_vocab_size :] == -1)
    assert np.all(remap.old_to_new[list(tok.special_token_ids)] >= 0)
    for tid in range(256):
        assert remap.map_old_id(tid) == (remap.old_to_new[tid],)
    for tid in np.flatnonzero(remap.old_to_new[: tok.mapped_vocab_size] < 0):
        assert not tok.token_bytes(tid).isascii()
        ids = remap.map_old_id(int(tid))
        assert tok.decode_bytes(remap.decode_to_old(ids)) == tok.token_bytes(tid)
    if profile == "latin_141k":
        ascii_rows = Qwen4VocabRemapper(tok, "ascii_128k").new_to_old
        assert np.all(remap.old_to_new[ascii_rows] >= 0)
    original = tok.encode("Hello café! 日本語 🚀 \x00") + list(tok.special_token_ids)
    compact, misses = remap.encode_remap(original)
    assert tok.decode_bytes(remap.decode_to_old(compact)) == tok.decode_bytes(original)
    assert misses == sum(remap.old_to_new[idx] == -1 for idx in original)
    with np.load(remap.cache_path, allow_pickle=False) as cache:
        assert cache["fingerprint"].item() == remap.fingerprint
        assert cache["profile"].item() == profile
        np.testing.assert_array_equal(cache["old_to_new"], remap.old_to_new)
        np.testing.assert_array_equal(cache["new_to_old"], remap.new_to_old)
    monkeypatch.setattr(
        "fast_qwen4.vocab._keep_ids", lambda *_: pytest.fail("cache was not reused")
    )
    warm = Qwen4VocabRemapper(tok, profile)
    np.testing.assert_array_equal(warm.new_to_old, remap.new_to_old)

    head = np.arange(MODEL_VOCAB_SIZE, dtype=np.int32)[:, None]
    np.testing.assert_array_equal(remap.slice_lm_head(head)[:, 0], remap.new_to_old)
    np.testing.assert_array_equal(
        remap.slice_lm_head(head[: tok.mapped_vocab_size])[:, 0], remap.new_to_old
    )
    assert head.shape[0] == MODEL_VOCAB_SIZE


def test_vocab_cache_invalidated_on_change_and_corruption(toy_dir, tmp_path):
    first = Qwen4VocabRemapper(Qwen4Tokenizer(toy_dir), cache_dir=tmp_path)
    modified = tmp_path / "modified"
    modified.mkdir()
    (modified / "tiktoken.model").write_bytes((toy_dir / "tiktoken.model").read_bytes())
    (modified / "tokenizer_config.json").write_bytes(
        (toy_dir / "tokenizer_config.json").read_bytes() + b"\n"
    )
    other = Qwen4Tokenizer(modified)
    second = Qwen4VocabRemapper(other, cache_dir=tmp_path)
    assert first.fingerprint != second.fingerprint
    second.cache_path.write_bytes(b"not a zip")
    rebuilt = Qwen4VocabRemapper(other, cache_dir=tmp_path)
    np.testing.assert_array_equal(rebuilt.new_to_old, second.new_to_old)


@pytest.mark.parametrize("preset", ["oQ4e", "oQ3e", "oQ6e", "oQ8e"])
def test_presets(preset):
    repo = f"mlx-community/Qwen4-35B-A3B-{preset}-mtp"
    assert (
        paths.resolve_preset_repo(preset)
        == paths.resolve_preset_repo(preset.upper())
        == repo
    )
    assert paths.resolve_preset_repo(repo) == repo


def test_snapshot_completeness_and_path_precedence(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    for file in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ):
        (model / file).touch()
    assert not paths.is_complete_snapshot(model)
    (model / "tiktoken.model").touch()
    assert paths.is_complete_snapshot(model)
    index = model / "model.safetensors.index.json"
    index.write_text("[]", encoding="utf-8")
    assert not paths.is_complete_snapshot(model)
    shard = model / "model-00001-of-00002.safetensors"
    missing = model / "model-00002-of-00002.safetensors"
    index.write_text(
        json.dumps({"weight_map": {"w1": shard.name, "w2": missing.name}}),
        encoding="utf-8",
    )
    shard.touch()
    assert not paths.is_complete_snapshot(model)
    missing.touch()
    assert paths.is_complete_snapshot(model)
    index.write_text(
        json.dumps({"weight_map": {"w1": "../../outside.safetensors"}}),
        encoding="utf-8",
    )
    assert not paths.is_complete_snapshot(model)
    index.unlink()

    monkeypatch.setenv("FAST_QWEN4_HOME", str(tmp_path))
    monkeypatch.setenv("FAST_QWEN4_MODEL_DIR", str(model))
    config = paths.resolve_paths()
    assert config.home == tmp_path
    assert paths.resolve_paths(model).home == model
    assert config.resolve_model_dir() == model
    with pytest.raises(FileNotFoundError, match="Incomplete Qwen4 snapshot"):
        config.resolve_model_dir(tmp_path / "invalid")
    lookups = []

    def download(model_dir, repo, *, local_files_only):
        lookups.append((model_dir, repo, local_files_only))
        return model

    monkeypatch.setattr(paths, "resolve_hf_model_dir", download)
    monkeypatch.delenv("FAST_QWEN4_MODEL_DIR")
    assert config.resolve_model_dir("oq6e", local_files_only=False) == model
    assert config.resolve_model_dir(" oq6e ", local_files_only=False) == model
    assert config.resolve_model_dir("   ") == model
    assert lookups == [
        (None, paths.MODEL_PRESETS["oQ6e"], False),
        (None, paths.MODEL_PRESETS["oQ6e"], False),
        (None, paths.DEFAULT_HF_REPO, True),
    ]


def test_ple_cli_resolves_explicit_file_or_upstream_paths(
    tmp_path, monkeypatch, capsys
):
    packed = tmp_path / "ple_rowpacked.bin"
    packed.write_bytes(b"\x00" * 80)
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    shard = upstream / "model-00001-of-00011.safetensors"
    shard.touch()
    monkeypatch.delenv("FAST_QWEN4_PLE_PATH", raising=False)
    assert paths.resolve_ple_path() is None
    monkeypatch.setenv("FAST_QWEN4_PLE_PATH", str(upstream))
    assert paths.resolve_paths().resolve_ple_path() == upstream
    assert paths.resolve_ple_path(shard) == shard
    assert paths.resolve_ple_path(packed) == packed
    with pytest.raises(FileNotFoundError, match="PLE override"):
        paths.resolve_ple_path(tmp_path / "missing.bin")
    for file in (
        "config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "model.safetensors",
    ):
        (tmp_path / file).touch()
    assert main(["--model", str(tmp_path), "--ple-path", str(packed)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "model_dir": str(tmp_path),
        "ple_path": str(packed),
    }


def test_imports_load_neither_mlx_nor_transformers():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from fast_qwen4.tokenizer import Qwen4Tokenizer
from fast_qwen4.grammar import Qwen4GrammarHelper
from fast_qwen4.vocab import Qwen4VocabRemapper
assert not any(name.partition(".")[0] in {"mlx", "transformers"} for name in sys.modules)
""",
        ],
        check=True,
    )
