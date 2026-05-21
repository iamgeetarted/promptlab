"""TF-IDF cosine similarity for semantic prompt search — pure numpy, no ML deps."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_tfidf(docs: list[list[str]], vocab: list[str]) -> np.ndarray:
    """Return (n_docs, vocab_size) TF-IDF matrix."""
    vocab_idx = {w: i for i, w in enumerate(vocab)}
    n = len(docs)
    # doc frequency
    df = np.zeros(len(vocab), dtype=np.float32)
    for tokens in docs:
        for w in set(tokens):
            if w in vocab_idx:
                df[vocab_idx[w]] += 1
    idf = np.log((n + 1) / (df + 1)) + 1.0
    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, tokens in enumerate(docs):
        tf = Counter(tokens)
        total = len(tokens) or 1
        for w, cnt in tf.items():
            if w in vocab_idx:
                mat[i, vocab_idx[w]] = (cnt / total) * idf[vocab_idx[w]]
    # L2 normalize
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def semantic_search(
    query: str,
    items: list[dict[str, Any]],
    text_key: str = "prompt",
    top_k: int = 10,
) -> list[tuple[dict[str, Any], float]]:
    """Return top_k items most similar to query, with cosine scores."""
    if not items:
        return []

    texts = [item.get(text_key, "") for item in items]
    all_texts = texts + [query]
    tokenized = [_tokenize(t) for t in all_texts]

    # Build vocabulary from all docs + query
    vocab_set: set[str] = set()
    for tokens in tokenized:
        vocab_set.update(tokens)
    vocab = sorted(vocab_set)
    if not vocab:
        return []

    mat = _build_tfidf(tokenized, vocab)
    item_vecs = mat[:-1]
    query_vec = mat[-1]

    scores = (item_vecs @ query_vec).tolist()
    ranked = sorted(zip(items, scores), key=lambda x: -x[1])
    return [(item, score) for item, score in ranked[:top_k] if score > 0]
