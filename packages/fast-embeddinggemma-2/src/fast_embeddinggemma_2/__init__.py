"""Hardware-limit Apple Silicon (Metal GPU + 16-core ANE + opt-in CPU SME) EmbeddingGemma-2 engine."""

from ._qr_subspace import (
    CanonicalQRSubspace,
    compute_canonical_qr_basis,
    load_canonical_qr_subspace,
)
from .engine import (
    MAX_EMBED_DIM,
    MRL_DIMENSIONS,
    VALID_EMB2_VECTOR_SPACES,
    Emb2VectorSpace,
    FastEmbeddingGemma2,
)
from .paths import RepoPaths, resolve_home, resolve_paths
from .server import FastEmbeddingGemma2Server
from .tokenizer import DOCUMENT_PREFIX, QUERY_PREFIX, FastEmbeddingGemma2Tokenizer

__all__ = [
    "CanonicalQRSubspace",
    "DOCUMENT_PREFIX",
    "Emb2VectorSpace",
    "FastEmbeddingGemma2",
    "FastEmbeddingGemma2Server",
    "FastEmbeddingGemma2Tokenizer",
    "MAX_EMBED_DIM",
    "MRL_DIMENSIONS",
    "QUERY_PREFIX",
    "RepoPaths",
    "VALID_EMB2_VECTOR_SPACES",
    "compute_canonical_qr_basis",
    "load_canonical_qr_subspace",
    "resolve_home",
    "resolve_paths",
]
