"""Rich UI components for promptlab."""

from __future__ import annotations

from typing import Any

from rich.box import ROUNDED
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def make_template_table(templates: list[dict[str, Any]]) -> Table:
    """Render prompt templates as a Rich table."""
    from datetime import datetime

    t = Table(box=ROUNDED, show_header=True, header_style="bold cyan", border_style="dim")
    t.add_column("Name", style="cyan", no_wrap=True)
    t.add_column("Tags", style="yellow")
    t.add_column("Runs", justify="right", style="white", width=5)
    t.add_column("Updated", style="dim", width=16)
    t.add_column("Preview", style="dim")
    for tmpl in templates:
        tags = ", ".join(tmpl.get("tags") or []) or "—"
        updated = datetime.fromtimestamp(tmpl.get("updated_at", 0)).strftime("%Y-%m-%d %H:%M")
        preview = tmpl["prompt"][:60].replace("\n", " ")
        if len(tmpl["prompt"]) > 60:
            preview += "…"
        t.add_row(tmpl["name"], tags, str(tmpl.get("run_count", 0)), updated, preview)
    return t


def make_history_table(runs: list[dict[str, Any]], max_output: int = 80) -> Table:
    """Render run history as a Rich table."""
    from datetime import datetime

    t = Table(box=ROUNDED, show_header=True, header_style="bold cyan", border_style="dim")
    t.add_column("ID", style="dim", width=12)
    t.add_column("Template", style="cyan")
    t.add_column("Model", style="dim", width=18)
    t.add_column("ms", justify="right", style="white", width=6)
    t.add_column("When", style="dim", width=16)
    t.add_column("Output", style="white")
    for run in reversed(runs[-30:]):
        when = datetime.fromtimestamp(run.get("timestamp", 0)).strftime("%Y-%m-%d %H:%M")
        output = run.get("output", "")[:max_output].replace("\n", " ")
        if len(run.get("output", "")) > max_output:
            output += "…"
        t.add_row(
            run["id"], run.get("template", "—"), run.get("model", "—"),
            str(run.get("elapsed_ms", 0)), when, output,
        )
    return t


def make_compare_panel(results: dict[str, dict], width_each: int = 60) -> Table:
    """Render concurrent variant results side by side."""
    t = Table(box=ROUNDED, show_header=True, header_style="bold cyan", border_style="dim", expand=True)
    for label, result in results.items():
        status = result.get("status", "?")
        elapsed = result.get("elapsed_ms", 0)
        col_header = f"[cyan]{label}[/cyan]  [dim]{status} {elapsed}ms[/dim]"
        t.add_column(col_header)
    outputs = [result.get("text", "") for result in results.values()]
    max_len = max((len(o) for o in outputs), default=0)
    t.add_row(*outputs)
    return t
