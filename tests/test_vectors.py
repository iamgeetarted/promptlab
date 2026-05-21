"""Tests for promptlab.vectors module."""
import pytest
import numpy as np
from promptlab.vectors import semantic_search, _tokenize, _build_tfidf


def test_tokenize():
    tokens = _tokenize("Hello, World! This is a TEST.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "test" in tokens


def test_semantic_search_basic():
    items = [
        {"name": "a", "prompt": "Write a Python function to sort a list"},
        {"name": "b", "prompt": "Explain quantum entanglement in simple terms"},
        {"name": "c", "prompt": "Sort an array using bubble sort in Python"},
    ]
    results = semantic_search("python sorting algorithm", items, text_key="prompt", top_k=3)
    assert len(results) >= 1
    # The Python sorting prompts should score higher than quantum
    top_name = results[0][0]["name"]
    assert top_name in ("a", "c"), f"Expected a Python prompt to be top, got {top_name}"


def test_semantic_search_empty():
    results = semantic_search("anything", [], top_k=5)
    assert results == []


def test_semantic_search_top_k():
    items = [{"name": str(i), "prompt": f"prompt number {i}"} for i in range(10)]
    results = semantic_search("prompt", items, top_k=3)
    assert len(results) <= 3


def test_build_tfidf_shape():
    docs = [["hello", "world"], ["foo", "bar", "hello"]]
    vocab = ["hello", "world", "foo", "bar"]
    mat = _build_tfidf(docs, vocab)
    assert mat.shape == (2, 4)
    # Rows should be L2-normalized (norm close to 1.0 for non-zero rows)
    norms = np.linalg.norm(mat, axis=1)
    for norm in norms:
        assert abs(norm - 1.0) < 1e-5 or norm == 0.0
