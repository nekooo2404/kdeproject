from __future__ import annotations

"""Feature extraction facade: tokenization, n-grams, weak labels, context vectors."""

from utils import (
    extract_unigrams_and_bigrams,
    filter_terms,
    optional_named_entities,
    text_to_context_vector,
    tokenize,
)

__all__ = [
    "extract_unigrams_and_bigrams",
    "filter_terms",
    "optional_named_entities",
    "text_to_context_vector",
    "tokenize",
]
