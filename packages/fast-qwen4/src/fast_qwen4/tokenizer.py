"""Qwen4 byte-pair tokenizer with no Hugging Face Transformers dependency."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from functools import cached_property
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import tiktoken

from .chat import Qwen4ChatEncoder, parse_assistant_response_ids

if TYPE_CHECKING:
    from llguidance import LLTokenizer

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
BASE_VOCAB_SIZE = 248_044
MODEL_VOCAB_SIZE = 248_320
EOS_TOKEN_ID = 248_046
ENDOFTEXT_ID = 248_044


class _RawGrammarVocabulary:
    def __init__(self, tokenizer: Qwen4Tokenizer) -> None:
        self.eos_token_id = tokenizer.eos_token_id
        self.bos_token_id = tokenizer.bos_token_id
        self.tokens = [
            tokenizer.token_bytes(idx) for idx in range(tokenizer.mapped_vocab_size)
        ]
        self.special_token_ids = list(tokenizer.special_token_ids)
        for idx, piece in enumerate(self.tokens):
            # llguidance treats an initial 0xff as a special marker.
            # Preserve those invalid UTF-8 bytes in the decode table,
            # but keep them out of text masks. NUL needs no escaping.
            if piece.startswith(b"\xff"):
                self.tokens[idx] = b"\xff" + piece
                self.special_token_ids.append(idx)
        self.tokens.extend([b""] * (tokenizer.vocab_size - len(self.tokens)))
        self.special_token_ids.extend(
            range(tokenizer.mapped_vocab_size, tokenizer.vocab_size)
        )
        # Keep only the BPE encoder in the callback, not the parent tokenizer
        # that caches the native LLTokenizer and would create a reference cycle.
        self._encode = tokenizer._encoding.encode_ordinary

    def __call__(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Expected decoded text")
        return self._encode(text)


class Qwen4Tokenizer:
    """Encode Qwen4 text and expose raw bytes for each mapped model ID.

    The 243 trailing model rows are padding, not tokens. The reference
    tokenizer names them for its Transformers adapter. This adapter does not
    accept or emit them.
    """

    pat_str = PAT_STR

    def __init__(self, model_dir: str | Path) -> None:
        path = Path(model_dir)
        model = (path / "tiktoken.model").read_bytes()
        config_bytes = (path / "tokenizer_config.json").read_bytes()
        config = json.loads(config_bytes)
        digest = hashlib.sha256(model)
        digest.update(b"\x00")
        digest.update(config_bytes)
        self.fingerprint = digest.hexdigest()

        # The Hugging Face tiktoken.model is a local base64-piece/rank table.
        ranks = {}
        for line in model.splitlines():
            if line:
                piece, rank = line.split()
                ranks[base64.b64decode(piece, validate=True)] = int(rank)
        self.num_base_tokens = len(ranks)
        added = {
            int(idx): token for idx, token in config["added_tokens_decoder"].items()
        }
        specials = {token["content"]: idx for idx, token in added.items()}
        self.special_tokens = MappingProxyType(specials)
        self.special_token_ids = frozenset(added)
        # Fill-in-the-middle and repository markers are added tokens, but the
        # config does not mark them for skip_special_tokens.
        self._skip_ids = frozenset(
            idx for idx, token in added.items() if token["special"]
        )
        self.eos_token_id = specials["<|im_end|>"]
        self.endoftext_id = specials["<|endoftext|>"]
        self.pad_token_id = self.endoftext_id
        self.bos_token_id = specials.get(config.get("bos_token"))
        self.mapped_vocab_size = self.num_base_tokens + len(added)
        self.vocab_size = MODEL_VOCAB_SIZE

        if (
            set(ranks.values()) != set(range(self.num_base_tokens))
            or len(specials) != len(added)
            or set(added) != set(range(self.num_base_tokens, self.mapped_vocab_size))
            or self.mapped_vocab_size > self.vocab_size
            or not all(bytes([b]) in ranks for b in range(256))
        ):
            raise ValueError(
                "Expected contiguous Qwen4 token IDs and all 256 single-byte pieces"
            )
        if self.num_base_tokens == BASE_VOCAB_SIZE and (
            self.mapped_vocab_size != 248_077
            or (self.eos_token_id, self.endoftext_id) != (EOS_TOKEN_ID, ENDOFTEXT_ID)
        ):
            raise ValueError("Unexpected Qwen4 tokenizer size or stop token IDs")
        if config.get("pretokenize_regex", PAT_STR) != PAT_STR:
            raise ValueError(
                "Qwen4 tokenizer pretokenize_regex differs from the supported reference"
            )

        self._encoding = tiktoken.Encoding(
            name="qwen4",
            pat_str=PAT_STR,
            mergeable_ranks=ranks,
            special_tokens=specials,
            explicit_n_vocab=self.mapped_vocab_size,
        )

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Recognize control tokens only when explicitly enabled."""
        if allow_special:
            return self._encoding.encode(text, allowed_special="all")
        return self._encoding.encode(text, disallowed_special=())

    tokenize_segment = encode

    def decode(
        self, ids: int | Iterable[int], *, skip_special_tokens: bool = False
    ) -> str:
        values = [ids] if isinstance(ids, int) else ids
        if skip_special_tokens:
            values = (idx for idx in values if idx not in self._skip_ids)
        return self.decode_bytes(values).decode("utf-8", errors="replace")

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return self._encoding.decode_bytes(list(ids))

    def token_bytes(self, token_id: int) -> bytes:
        """Return the exact bytes for one mapped token, or raise KeyError for padding."""
        return self._encoding.decode_single_token_bytes(int(token_id))

    @cached_property
    def _llguidance(self) -> LLTokenizer:
        from llguidance import LLTokenizer, TokenizerWrapper

        return LLTokenizer(TokenizerWrapper(_RawGrammarVocabulary(self)))

    def llguidance_tokenizer(self) -> LLTokenizer:
        """Return the cached grammar tokenizer in the original, padded ID space."""
        return self._llguidance

    def apply_chat_template(
        self,
        messages,
        tools=None,
        *,
        tokenize=False,
        add_generation_prompt=True,
        **options,
    ):
        """Format one chat, or a batch of chats, using Qwen4's segment boundaries."""
        chat = Qwen4ChatEncoder(self)
        render = chat.render_tokens if tokenize else chat.render_string
        options["add_generation_prompt"] = add_generation_prompt
        if messages and isinstance(messages[0], (list, tuple)):
            return [
                render(chat_messages, tools, **options) for chat_messages in messages
            ]
        return render(messages, tools, **options)

    def parse_assistant_response_ids(
        self, token_ids: Iterable[int], *, tools=None
    ) -> dict:
        return parse_assistant_response_ids(token_ids, self, tools=tools)
