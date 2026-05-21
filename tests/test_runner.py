"""Tests for promptlab runner utilities."""
import pytest

from promptlab.cli import _expand_vars, _parse_vars


def test_expand_vars_basic():
    result = _expand_vars("Hello {{name}}, you are {{age}} years old.", {"name": "Alice", "age": "30"})
    assert result == "Hello Alice, you are 30 years old."


def test_expand_vars_missing_stays():
    result = _expand_vars("Hello {{name}}", {})
    assert "{{name}}" in result


def test_expand_vars_no_placeholders():
    result = _expand_vars("Static prompt.", {"name": "Alice"})
    assert result == "Static prompt."


def test_parse_vars_basic():
    result = _parse_vars(["name=Alice", "age=30"])
    assert result == {"name": "Alice", "age": "30"}


def test_parse_vars_value_with_equals():
    result = _parse_vars(["url=http://example.com?a=b"])
    assert result["url"] == "http://example.com?a=b"


def test_parse_vars_empty():
    assert _parse_vars([]) == {}
    assert _parse_vars(None) == {}
