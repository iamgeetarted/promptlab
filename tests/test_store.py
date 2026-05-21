"""Tests for promptlab.store module."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from promptlab.store import (
    add_template, get_template, delete_template, load_templates,
    append_run, load_history,
)


@pytest.fixture(autouse=True)
def tmp_data_dir(tmp_path, monkeypatch):
    """Redirect ~/.promptlab to a temp dir for each test."""
    import promptlab.store as store_mod
    monkeypatch.setattr(store_mod, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(store_mod, "_TEMPLATES_FILE", tmp_path / "templates.json")
    monkeypatch.setattr(store_mod, "_HISTORY_FILE", tmp_path / "history.json")
    yield tmp_path


def test_add_and_get_template():
    tmpl = add_template("hello", "Say hello to {{name}}", tags=["greeting"])
    assert tmpl["name"] == "hello"
    assert "{{name}}" in tmpl["prompt"]
    assert "greeting" in tmpl["tags"]

    loaded = get_template("hello")
    assert loaded is not None
    assert loaded["prompt"] == "Say hello to {{name}}"


def test_update_template():
    add_template("greet", "Hello {{name}}")
    add_template("greet", "Hi {{name}}, how are you?")
    tmpl = get_template("greet")
    assert tmpl is not None
    assert "Hi {{name}}" in tmpl["prompt"]
    assert len(load_templates()) == 1  # no duplicates


def test_delete_template():
    add_template("to-delete", "some prompt")
    assert get_template("to-delete") is not None
    assert delete_template("to-delete") is True
    assert get_template("to-delete") is None


def test_delete_nonexistent():
    assert delete_template("does-not-exist") is False


def test_append_run():
    add_template("mytemplate", "My prompt")
    run = append_run("mytemplate", "My prompt", {}, "claude-haiku-4-5-20251001", "Some output", 123)
    assert run["template"] == "mytemplate"
    assert run["output"] == "Some output"
    assert run["elapsed_ms"] == 123

    history = load_history()
    assert len(history) == 1
    assert history[0]["id"] == run["id"]


def test_run_increments_count():
    add_template("counted", "Count me")
    append_run("counted", "Count me", {}, "model", "output", 50)
    tmpl = get_template("counted")
    assert tmpl is not None
    assert tmpl.get("run_count", 0) == 1
