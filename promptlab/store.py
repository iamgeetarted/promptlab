"""Persistent storage for prompt templates and run history."""

from __future__ import annotations

import json
import time
import hashlib
from pathlib import Path
from typing import Any

_DATA_DIR = Path.home() / ".promptlab"
_TEMPLATES_FILE = _DATA_DIR / "templates.json"
_HISTORY_FILE = _DATA_DIR / "history.json"


def _ensure() -> None:
    _DATA_DIR.mkdir(exist_ok=True)
    if not _TEMPLATES_FILE.exists():
        _TEMPLATES_FILE.write_text("[]")
    if not _HISTORY_FILE.exists():
        _HISTORY_FILE.write_text("[]")


def load_templates() -> list[dict[str, Any]]:
    _ensure()
    return json.loads(_TEMPLATES_FILE.read_text())


def save_templates(templates: list[dict[str, Any]]) -> None:
    _DATA_DIR.mkdir(exist_ok=True)
    _TEMPLATES_FILE.write_text(json.dumps(templates, indent=2))


def add_template(name: str, prompt: str, tags: list[str] | None = None) -> dict[str, Any]:
    """Save a named prompt template. Returns the stored record."""
    templates = load_templates()
    existing = next((t for t in templates if t["name"] == name), None)
    entry: dict[str, Any] = {
        "name": name,
        "prompt": prompt,
        "tags": tags or [],
        "created_at": int(time.time()),
        "updated_at": int(time.time()),
        "run_count": 0,
    }
    if existing:
        entry["created_at"] = existing["created_at"]
        entry["run_count"] = existing.get("run_count", 0)
        templates = [t for t in templates if t["name"] != name]
    templates.append(entry)
    save_templates(templates)
    return entry


def get_template(name: str) -> dict[str, Any] | None:
    return next((t for t in load_templates() if t["name"] == name), None)


def delete_template(name: str) -> bool:
    templates = load_templates()
    new = [t for t in templates if t["name"] != name]
    if len(new) == len(templates):
        return False
    save_templates(new)
    return True


def load_history() -> list[dict[str, Any]]:
    _ensure()
    return json.loads(_HISTORY_FILE.read_text())


def append_run(
    template_name: str,
    prompt: str,
    variables: dict[str, str],
    model: str,
    output: str,
    elapsed_ms: int,
) -> dict[str, Any]:
    """Record a completed prompt run in history."""
    history = load_history()
    run: dict[str, Any] = {
        "id": hashlib.sha256(f"{template_name}{time.time()}".encode()).hexdigest()[:12],
        "template": template_name,
        "prompt": prompt,
        "variables": variables,
        "model": model,
        "output": output,
        "elapsed_ms": elapsed_ms,
        "timestamp": int(time.time()),
    }
    history.append(run)
    # Keep last 500 runs
    if len(history) > 500:
        history = history[-500:]
    _DATA_DIR.mkdir(exist_ok=True)
    _HISTORY_FILE.write_text(json.dumps(history, indent=2))

    # Increment run count on template
    templates = load_templates()
    for t in templates:
        if t["name"] == template_name:
            t["run_count"] = t.get("run_count", 0) + 1
            t["last_run"] = int(time.time())
    save_templates(templates)

    return run
