"""Command-line interface for promptlab."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table, box as rbox
from rich.text import Text

from . import __version__
from .store import (
    add_template, get_template, delete_template, load_templates,
    load_history, append_run,
)
from .vectors import semantic_search
from .display import make_template_table, make_history_table, make_compare_panel

console = Console()


# ── helpers ───────────────────────────────────────────────────────────────────

def _expand_vars(template: str, variables: dict[str, str]) -> str:
    """Replace {{VAR}} placeholders with values."""
    result = template
    for k, v in variables.items():
        result = result.replace(f"{{{{{k}}}}}", v)
    return result


def _parse_vars(var_list: list[str] | None) -> dict[str, str]:
    """Parse KEY=VALUE strings into a dict."""
    out: dict[str, str] = {}
    for item in (var_list or []):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _require_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        console.print("[red]ANTHROPIC_API_KEY is not set.[/red]")
        sys.exit(1)
    return key


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_add(args: argparse.Namespace) -> None:
    """Save a named prompt template."""
    if args.file:
        prompt = Path(args.file).read_text()
    elif args.prompt:
        prompt = " ".join(args.prompt)
    else:
        console.print("[dim]Enter prompt (Ctrl-D to finish):[/dim]")
        lines = []
        try:
            while True:
                lines.append(input())
        except EOFError:
            pass
        prompt = "\n".join(lines)

    if not prompt.strip():
        console.print("[red]Prompt is empty.[/red]")
        sys.exit(1)

    tags = args.tags.split(",") if args.tags else []
    tmpl = add_template(args.name, prompt.strip(), tags=tags)
    console.print(f"[green]✓ Template saved:[/green] [cyan]{tmpl['name']}[/cyan]")
    preview = tmpl["prompt"][:120].replace("\n", " ")
    console.print(f"  [dim]{preview}{'…' if len(tmpl['prompt']) > 120 else ''}[/dim]")


def cmd_list(args: argparse.Namespace) -> None:
    """List all saved templates."""
    templates = load_templates()
    if not templates:
        console.print("[dim]No templates yet. Add one with: promptlab add NAME 'your prompt'[/dim]")
        return
    table = make_template_table(templates)
    console.print(Panel(table, title=f"Templates ({len(templates)})", border_style="cyan", box=rbox.ROUNDED))


def cmd_show(args: argparse.Namespace) -> None:
    """Show the full text of a template."""
    tmpl = get_template(args.name)
    if not tmpl:
        console.print(f"[red]Template '{args.name}' not found.[/red]")
        sys.exit(1)
    console.print(Panel(
        tmpl["prompt"],
        title=f"[cyan]{tmpl['name']}[/cyan]",
        border_style="cyan",
        box=rbox.ROUNDED,
    ))
    if tmpl.get("tags"):
        console.print(f"  [dim]Tags:[/dim] [yellow]{', '.join(tmpl['tags'])}[/yellow]")
    console.print(f"  [dim]Runs: {tmpl.get('run_count', 0)}[/dim]")


def cmd_delete(args: argparse.Namespace) -> None:
    """Delete a template by name."""
    if delete_template(args.name):
        console.print(f"[green]✓ Deleted template:[/green] [cyan]{args.name}[/cyan]")
    else:
        console.print(f"[red]Template '{args.name}' not found.[/red]")
        sys.exit(1)


def cmd_run(args: argparse.Namespace) -> None:
    """Run a template against Claude with streaming output."""
    _require_api_key()

    tmpl = get_template(args.name)
    if not tmpl:
        console.print(f"[red]Template '{args.name}' not found.[/red]")
        sys.exit(1)

    variables = _parse_vars(args.var or [])
    prompt = _expand_vars(tmpl["prompt"], variables)
    model = args.model or "claude-haiku-4-5-20251001"
    max_tokens = args.max_tokens

    console.print(f"\n[bold cyan]Running:[/bold cyan] [cyan]{args.name}[/cyan]  [dim]{model}[/dim]\n")
    if variables:
        console.print(f"  [dim]Variables: {variables}[/dim]\n")

    from .runner import stream_prompt

    collected: list[str] = []
    t0 = time.monotonic()

    async def _run() -> None:
        async for chunk in stream_prompt(prompt, model=model, max_tokens=max_tokens):
            print(chunk, end="", flush=True)
            collected.append(chunk)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    print()
    console.print(f"\n[dim]Done in {elapsed_ms}ms[/dim]")

    output = "".join(collected)
    if not args.no_save:
        append_run(args.name, prompt, variables, model, output, elapsed_ms)

    if args.format == "json":
        print(json.dumps({"template": args.name, "output": output, "elapsed_ms": elapsed_ms}, indent=2))


def cmd_compare(args: argparse.Namespace) -> None:
    """Run multiple named templates concurrently and compare outputs side by side."""
    _require_api_key()

    names = args.names
    if len(names) < 2:
        console.print("[red]Provide at least 2 template names to compare.[/red]")
        sys.exit(1)

    templates = {n: get_template(n) for n in names}
    missing = [n for n, t in templates.items() if t is None]
    if missing:
        console.print(f"[red]Templates not found: {', '.join(missing)}[/red]")
        sys.exit(1)

    variables = _parse_vars(args.var or [])
    model = args.model or "claude-haiku-4-5-20251001"
    max_tokens = args.max_tokens

    variants = [
        (name, _expand_vars(templates[name]["prompt"], variables))  # type: ignore[index]
        for name in names
    ]

    console.print(f"\n[bold cyan]Comparing {len(names)} variants concurrently:[/bold cyan]  [dim]{model}[/dim]")
    for name, prompt in variants:
        console.print(f"  [cyan]{name}[/cyan]: {prompt[:80]}{'…' if len(prompt) > 80 else ''}")
    console.print()

    from .runner import run_variant

    results: dict[str, dict[str, Any]] = {n: {"status": "pending", "text": "", "elapsed_ms": 0} for n in names}

    def _build_live() -> Panel:
        t = Table(box=rbox.ROUNDED, show_header=True, header_style="bold cyan", border_style="dim", expand=True)
        for name in names:
            res = results[name]
            status_color = {"pending": "dim", "running": "yellow", "done": "green", "error": "red"}.get(res["status"], "dim")
            header = f"[cyan]{name}[/cyan]  [{status_color}]{res['status']}[/{status_color}]"
            if res["elapsed_ms"]:
                header += f"  [dim]{res['elapsed_ms']}ms[/dim]"
            t.add_column(header)
        t.add_row(*[results[n].get("text", "") or "[dim]…[/dim]" for n in names])
        return Panel(t, title="[bold cyan]Variant Comparison[/bold cyan]", border_style="cyan", box=rbox.ROUNDED)

    async def _run_with_live() -> None:
        async def _run_all() -> None:
            async with asyncio.TaskGroup() as tg:
                for label, prompt in variants:
                    tg.create_task(run_variant(label, prompt, model, max_tokens, results))

        task = asyncio.create_task(_run_all())

        with Live(_build_live(), refresh_per_second=4, console=console) as live:
            while not task.done():
                await asyncio.sleep(0.25)
                live.update(_build_live())
            await task
            live.update(_build_live())

    try:
        asyncio.run(_run_with_live())
    except KeyboardInterrupt:
        pass

    console.print()
    for name in names:
        res = results[name]
        if not args.no_save and res.get("status") == "done":
            append_run(name, _expand_vars(templates[name]["prompt"], variables),  # type: ignore[index]
                       variables, model, res["text"], res["elapsed_ms"])


def cmd_history(args: argparse.Namespace) -> None:
    """Show recent run history."""
    history = load_history()
    if not history:
        console.print("[dim]No runs yet. Try: promptlab run TEMPLATE_NAME[/dim]")
        return
    if args.template:
        history = [r for r in history if r.get("template") == args.template]
    table = make_history_table(history)
    console.print(Panel(table, title=f"Run History ({len(history)} total)", border_style="cyan", box=rbox.ROUNDED))


def cmd_search(args: argparse.Namespace) -> None:
    """Semantic search over prompt templates using TF-IDF cosine similarity."""
    query = " ".join(args.query)
    templates = load_templates()
    if not templates:
        console.print("[dim]No templates to search.[/dim]")
        return

    results = semantic_search(query, templates, text_key="prompt", top_k=args.top)
    if not results:
        console.print(f"[dim]No results for: {query}[/dim]")
        return

    t = Table(box=rbox.ROUNDED, show_header=True, header_style="bold cyan", border_style="dim")
    t.add_column("Score", justify="right", style="cyan", width=7)
    t.add_column("Name", style="cyan")
    t.add_column("Tags", style="yellow")
    t.add_column("Preview", style="dim")
    for tmpl, score in results:
        preview = tmpl["prompt"][:70].replace("\n", " ")
        t.add_row(
            f"{score:.3f}",
            tmpl["name"],
            ", ".join(tmpl.get("tags") or []) or "—",
            preview,
        )
    console.print(Panel(t, title=f'Semantic search: "{query}"', border_style="cyan", box=rbox.ROUNDED))


def cmd_export(args: argparse.Namespace) -> None:
    """Export templates to JSON or Markdown."""
    templates = load_templates()
    fmt = args.format

    if fmt == "json":
        content = json.dumps(templates, indent=2)
    else:
        lines = ["# promptlab templates\n"]
        for t in templates:
            lines.append(f"## {t['name']}\n")
            if t.get("tags"):
                lines.append(f"**Tags:** {', '.join(t['tags'])}\n")
            lines.append(f"```\n{t['prompt']}\n```\n")
        content = "\n".join(lines)

    if args.output:
        Path(args.output).write_text(content)
        console.print(f"[green]✓ Exported {len(templates)} templates to {args.output}[/green]")
    else:
        print(content)


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="promptlab",
        description="Prompt engineering workbench — store, run, and compare LLM prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  promptlab add greet 'Say hello to {{name}} in 3 sentences'
  promptlab run greet --var name=Alice
  promptlab add formal 'Write a formal introduction for {{name}}'
  promptlab compare greet formal --var name=Alice
  promptlab search "greeting introduction"
  promptlab history
  promptlab export --format markdown -o templates.md
""",
    )
    parser.add_argument("--version", action="version", version=f"promptlab {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # add
    p_add = sub.add_parser("add", help="Save a named prompt template")
    p_add.add_argument("name", help="Template name")
    p_add.add_argument("prompt", nargs="*", help="Prompt text (or use --file)")
    p_add.add_argument("--file", "-f", metavar="PATH", help="Load prompt from a file")
    p_add.add_argument("--tags", metavar="TAG,TAG", help="Comma-separated tags")
    p_add.set_defaults(func=cmd_add)

    # list
    p_list = sub.add_parser("list", help="List all saved templates")
    p_list.set_defaults(func=cmd_list)

    # show
    p_show = sub.add_parser("show", help="Show the full text of a template")
    p_show.add_argument("name", help="Template name")
    p_show.set_defaults(func=cmd_show)

    # delete
    p_del = sub.add_parser("delete", help="Delete a template")
    p_del.add_argument("name", help="Template name to delete")
    p_del.set_defaults(func=cmd_delete)

    # run
    p_run = sub.add_parser("run", help="Run a template against Claude (streaming)")
    p_run.add_argument("name", help="Template name")
    p_run.add_argument("--var", action="append", metavar="KEY=VALUE",
                       help="Variable substitution (repeatable)")
    p_run.add_argument("--model", "-m", metavar="MODEL",
                       help="Claude model ID (default: claude-haiku-4-5-20251001)")
    p_run.add_argument("--max-tokens", type=int, default=1024, metavar="N")
    p_run.add_argument("--no-save", action="store_true", help="Do not save this run to history")
    p_run.add_argument("--format", choices=["text", "json"], default="text",
                       help="Output format for the response")
    p_run.set_defaults(func=cmd_run)

    # compare
    p_cmp = sub.add_parser("compare", help="Run multiple templates concurrently and compare outputs")
    p_cmp.add_argument("names", nargs="+", metavar="TEMPLATE",
                       help="Template names to compare (at least 2)")
    p_cmp.add_argument("--var", action="append", metavar="KEY=VALUE",
                       help="Variable substitution (applied to all variants)")
    p_cmp.add_argument("--model", "-m", metavar="MODEL",
                       help="Claude model ID (default: claude-haiku-4-5-20251001)")
    p_cmp.add_argument("--max-tokens", type=int, default=512, metavar="N")
    p_cmp.add_argument("--no-save", action="store_true", help="Do not save runs to history")
    p_cmp.set_defaults(func=cmd_compare)

    # history
    p_hist = sub.add_parser("history", help="Show recent run history")
    p_hist.add_argument("--template", "-t", metavar="NAME", help="Filter to a specific template")
    p_hist.set_defaults(func=cmd_history)

    # search
    p_search = sub.add_parser("search", help="Semantic search over saved templates")
    p_search.add_argument("query", nargs="+", help="Search query")
    p_search.add_argument("--top", type=int, default=10, metavar="N",
                          help="Number of results (default: 10)")
    p_search.set_defaults(func=cmd_search)

    # export
    p_export = sub.add_parser("export", help="Export templates to JSON or Markdown")
    p_export.add_argument("--format", "-f", choices=["json", "markdown"], default="json")
    p_export.add_argument("--output", "-o", metavar="PATH", help="Output file (default: stdout)")
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


def entry_point() -> None:
    main()
