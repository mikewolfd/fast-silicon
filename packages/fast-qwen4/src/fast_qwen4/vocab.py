"""Lossless byte fallback and row selection for the untied Qwen4 output head."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .paths import resolve_paths
from .tokenizer import Qwen4Tokenizer

PROFILE_SIZES = {"full": 248_077, "ascii_128k": 128_190, "latin_141k": 140_586}
_PROFILE_VERSION = b"qwen4-vocab-v1"
_SYMBOLS = (
    (0x2000, 0x206F),
    (0x2200, 0x22FF),
)  # General Punctuation, Mathematical Operators
_LATIN = ((0x80, 0x024F),) + _SYMBOLS
_LATIN_EXTRA = _LATIN + (
    (0x0300, 0x036F),
    (0x1E00, 0x1EFF),
)  # Combining marks, Latin Extended Additional


def _in_ranges(points: tuple[int, ...], ranges: tuple[tuple[int, int], ...]) -> bool:
    return all(any(low <= point <= high for low, high in ranges) for point in points)


def _keep_ids(tokenizer: Qwen4Tokenizer, profile: str) -> np.ndarray:
    if profile == "full":
        return np.arange(tokenizer.mapped_vocab_size, dtype=np.int32)

    keep = set(tokenizer.special_token_ids)
    symbols, latin, latin_extra = [], [], []
    for idx in range(tokenizer.num_base_tokens):
        piece = tokenizer.token_bytes(idx)
        if len(piece) == 1 or piece.isascii():
            keep.add(idx)
            continue
        try:
            points = tuple(ord(ch) for ch in piece.decode("utf-8") if not ch.isascii())
        except UnicodeDecodeError:
            continue
        if _in_ranges(points, _SYMBOLS):
            symbols.append(idx)
        elif profile == "latin_141k":
            if _in_ranges(points, _LATIN):
                latin.append(idx)
            elif _in_ranges(points, _LATIN_EXTRA):
                latin_extra.append(idx)

    # The observed ASCII core is 127,947 mapped IDs. Use the remaining budget
    # for the highest-ranked punctuation and math merges, not 243 padding rows.
    keep.update(islice(symbols, max(0, PROFILE_SIZES["ascii_128k"] - len(keep))))
    if profile == "latin_141k":
        # Keep Latin-1, Extended A/B, and the rest of the symbol block first.
        # Use the remaining budget on additional Latin and combining marks.
        keep.update(chain(symbols, latin))
        keep.update(islice(latin_extra, max(0, PROFILE_SIZES[profile] - len(keep))))
    return np.array(sorted(keep), dtype=np.int32)


class Qwen4VocabRemapper:
    """Map compact output IDs to original IDs without changing input embeddings.

    Use `new_to_old` for output row selection and generated token IDs. The
    inverse `old_to_new` maps pruned and padding rows to -1. A valid cold/full
    output can always be mapped to retained one-byte pieces when needed.
    """

    def __init__(
        self,
        tokenizer: Qwen4Tokenizer,
        profile: str = "full",
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        if profile not in PROFILE_SIZES:
            raise ValueError(f"Unknown Qwen4 vocabulary profile {profile!r}")
        self.tokenizer = tokenizer
        self.profile = profile
        self.full_vocab_size = tokenizer.vocab_size
        self.fingerprint = sha256(
            _PROFILE_VERSION
            + tokenizer.fingerprint.encode("ascii")
            + profile.encode("ascii")
        ).hexdigest()
        root = (
            resolve_paths().vocab_dir
            if cache_dir is None
            else Path(cache_dir).expanduser()
        )
        self.cache_path = root / f"qwen4-{profile}.npz"
        self._byte_ids = self._single_byte_ids()
        arrays = self._read_cache()
        if arrays is None:
            forward = _keep_ids(tokenizer, profile)
            inverse = np.full(self.full_vocab_size, -1, dtype=np.int32)
            inverse[forward] = np.arange(len(forward), dtype=np.int32)
            self._save_cache(forward, inverse)
        else:
            forward, inverse = arrays
        forward.setflags(write=False)
        inverse.setflags(write=False)
        self.new_to_old, self.old_to_new = forward, inverse

    def _single_byte_ids(self) -> np.ndarray:
        byte_ids = np.empty(256, dtype=np.int32)
        # The 256 byte tokens are the first 256 ranks in the reference. Also
        # allow local fixtures with single-byte pieces in a different order.
        remaining = 256
        for idx in range(self.tokenizer.num_base_tokens):
            piece = self.tokenizer.token_bytes(idx)
            if len(piece) == 1:
                byte_ids[piece[0]] = idx
                remaining -= 1
                if not remaining:
                    return byte_ids
        raise ValueError("Qwen4 vocabulary is missing single-byte fallback tokens")

    def _read_cache(self) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                if (
                    data["profile"].item() != self.profile
                    or data["fingerprint"].item() != self.fingerprint
                ):
                    return None
                forward, inverse = data["new_to_old"], data["old_to_new"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return None
        if (
            forward.ndim != 1
            or not forward.size
            or forward.dtype != np.int32
            or inverse.dtype != np.int32
            or inverse.shape != (self.full_vocab_size,)
            or forward[0] < 0
            or forward[-1] >= self.tokenizer.mapped_vocab_size
            or np.any(forward[1:] <= forward[:-1])
            or not np.array_equal(
                inverse[forward], np.arange(len(forward), dtype=np.int32)
            )
            or np.count_nonzero(inverse != -1) != len(forward)
            or np.any(inverse[self._byte_ids] < 0)
            or np.any(
                inverse[
                    self.tokenizer.num_base_tokens : self.tokenizer.mapped_vocab_size
                ]
                < 0
            )
            or (
                self.profile == "full"
                and forward.size != self.tokenizer.mapped_vocab_size
            )
        ):
            return None
        return forward, inverse

    def _save_cache(self, forward: np.ndarray, inverse: np.ndarray) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=self.cache_path.parent, suffix=".npz", delete=False
        ) as tmp:
            temp_path = Path(tmp.name)
        try:
            np.savez_compressed(
                temp_path,
                new_to_old=forward,
                old_to_new=inverse,
                profile=self.profile,
                fingerprint=self.fingerprint,
            )
            temp_path.replace(self.cache_path)
        finally:
            temp_path.unlink(missing_ok=True)

    @property
    def vocab_size(self) -> int:
        return int(self.new_to_old.size)

    def map_old_id(self, token_id: int) -> tuple[int, ...]:
        """Map one model ID to compact IDs with exactly the same bytes."""
        if not 0 <= token_id < self.tokenizer.mapped_vocab_size:
            raise KeyError(token_id)
        index = int(self.old_to_new[token_id])
        if index >= 0:
            return (index,)
        return tuple(
            int(self.old_to_new[self._byte_ids[byte]])
            for byte in self.tokenizer.token_bytes(token_id)
        )

    def encode_remap(self, old_ids: Iterable[int]) -> tuple[list[int], int]:
        """Convert original IDs to compact IDs and count byte fallbacks."""
        compact = []
        misses = 0
        for idx in old_ids:
            ids = self.map_old_id(idx)
            misses += len(ids) != 1
            compact.extend(ids)
        return compact, misses

    def decode_to_old(self, new_ids: Iterable[int]) -> list[int]:
        """Convert sampled output IDs to the original input/tokenizer ID space."""
        result = []
        for idx in new_ids:
            if not 0 <= idx < self.vocab_size:
                raise IndexError(idx)
            result.append(int(self.new_to_old[idx]))
        return result

    def slice_lm_head(self, rows):
        """Select output-head weight, scale, or bias rows. Do not slice input embeddings."""
        if rows.shape[0] not in (
            self.full_vocab_size,
            self.tokenizer.mapped_vocab_size,
        ):
            raise ValueError("Expected original Qwen4 output rows")
        if isinstance(rows, np.ndarray):
            return rows[self.new_to_old]
        import mlx.core as mx

        return mx.take(rows, mx.array(self.new_to_old), axis=0)
