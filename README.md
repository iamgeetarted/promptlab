# promptlab

> A prompt engineering workbench for the terminal — store, run, and compare LLM prompt templates with live streaming output and semantic search over your history.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![PyPI](https://img.shields.io/badge/pypi-promptlab-orange)

---

## Features

**promptlab** packs four production-grade techniques into a tight CLI:

1. **Full async architecture** — `asyncio.TaskGroup` runs every prompt variant concurrently, so comparing three templates takes no longer than running one.
2. **Anthropic streaming API** — responses stream token-by-token via `claude-haiku-4-5-20251001`, giving you instant feedback with no waiting for full completion.
3. **Semantic vector search** — pure-numpy TF-IDF cosine similarity lets you find relevant templates from your library by meaning, not just exact name. No heavyweight ML dependencies.
4. **Live Rich UI** — `Rich.Live` renders a side-by-side panel that updates in real time as each variant streams in, so you can watch all outputs race simultaneously.

---

## Install

```bash
pip install promptlab
```

Or install from source:

```bash
git clone https://github.com/iamgeetarted/promptlab.git
cd promptlab
pip install -e ".[dev]"
```

Set your Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Usage

### `add` — Save a prompt template

```bash
# Inline text
promptlab add greet 'Say hello to {{name}} in exactly 3 warm sentences.'

# With tags
promptlab add summarize 'Summarize the following text in one paragraph: {{text}}' --tags writing,summary

# From a file
promptlab add analyze --file my_analysis_prompt.txt --tags analysis,code

# Interactive (paste multi-line, Ctrl-D to finish)
promptlab add complex-chain
```

### `list` — Browse all saved templates

```bash
promptlab list
```

### `show` — Inspect a template in full

```bash
promptlab show greet
```

### `run` — Stream a response from Claude

```bash
# Basic run
promptlab run greet --var name=Alice

# Different model, more tokens
promptlab run summarize --var text="$(cat article.txt)" --model claude-opus-4-5 --max-tokens 2048

# Output as JSON (useful for scripting)
promptlab run greet --var name=Bob --format json

# Run without saving to history
promptlab run greet --var name=Test --no-save
```

### `compare` — Run multiple variants concurrently, side by side

```bash
# Add a second greeting style first
promptlab add formal 'Write a formal, professional introduction for {{name}}.'

# Compare both — streams simultaneously in a live Rich panel
promptlab compare greet formal --var name=Alice

# Compare three variants at once
promptlab compare greet formal casual --var name=Bob --max-tokens 256
```

### `search` — Semantic search over your template library

```bash
# Find templates related to a topic
promptlab search "greeting introduction"

# Narrow results
promptlab search "code review python" --top 5

# Find summarization templates
promptlab search "summarize condense shorten text"
```

### `history` — Review past runs

```bash
# All recent runs
promptlab history

# Filter to a specific template
promptlab history --template greet
```

### `export` — Export templates to JSON or Markdown

```bash
# JSON (default), to stdout
promptlab export

# Markdown file
promptlab export --format markdown --output templates.md

# JSON to a file for backup / sharing
promptlab export --format json --output backup.json
```

---

## Sample Output

### `promptlab list`

```
╭─ Templates (3) ──────────────────────────────────────────────────────────────────────────────╮
│ ╭──────────────┬──────────────────┬───────┬──────────────────┬──────────────────────────────╮ │
│ │ Name         │ Tags             │  Runs │ Updated          │ Preview                      │ │
│ ├──────────────┼──────────────────┼───────┼──────────────────┼──────────────────────────────┤ │
│ │ greet        │ greeting         │     7 │ 2026-05-21 09:14 │ Say hello to {{name}} in ex… │ │
│ │ formal       │ greeting,writing │     3 │ 2026-05-21 09:15 │ Write a formal, professional │ │
│ │ summarize    │ writing,summary  │    12 │ 2026-05-21 08:50 │ Summarize the following text │ │
│ ╰──────────────┴──────────────────┴───────┴──────────────────┴──────────────────────────────╯ │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `promptlab compare greet formal --var name=Alice`

```
╭─ Variant Comparison ─────────────────────────────────────────────────────────────────────────╮
│ ╭──────────────────────────────────────────┬───────────────────────────────────────────────╮ │
│ │ greet  green done  821ms                 │ formal  green done  934ms                     │ │
│ ├──────────────────────────────────────────┼───────────────────────────────────────────────┤ │
│ │ Hey Alice! It's so great to connect with │ Dear Alice, I am pleased to have this         │ │
│ │ you today. I hope your day is going      │ opportunity to introduce myself. I look        │ │
│ │ wonderfully well. Looking forward to     │ forward to our professional collaboration      │ │
│ │ chatting more!                           │ and the mutual exchange of ideas.              │ │
│ ╰──────────────────────────────────────────┴───────────────────────────────────────────────╯ │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `promptlab search "greeting introduction"`

```
╭─ Semantic search: "greeting introduction" ───────────────────────────────────────────────────╮
│ ╭─────────┬────────────┬──────────────────┬──────────────────────────────────────────────╮   │
│ │   Score │ Name       │ Tags             │ Preview                                      │   │
│ ├─────────┼────────────┼──────────────────┼──────────────────────────────────────────────┤   │
│ │   0.721 │ greet      │ greeting         │ Say hello to {{name}} in exactly 3 warm…     │   │
│ │   0.658 │ formal     │ greeting,writing │ Write a formal, professional introduction…   │   │
│ │   0.103 │ summarize  │ writing,summary  │ Summarize the following text in one para…    │   │
│ ╰─────────┴────────────┴──────────────────┴──────────────────────────────────────────────╯   │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

### `promptlab history`

```
╭─ Run History (7 total) ──────────────────────────────────────────────────────────────────────╮
│ ╭──────────────┬────────────┬────────────────────┬──────┬──────────────────┬───────────────╮ │
│ │ ID           │ Template   │ Model              │   ms │ When             │ Output        │ │
│ ├──────────────┼────────────┼────────────────────┼──────┼──────────────────┼───────────────┤ │
│ │ a3f9c1e2b4d7 │ greet      │ claude-haiku-4-5   │  821 │ 2026-05-21 09:14 │ Hey Alice! …  │ │
│ │ 8b2e5d1c9f3a │ formal     │ claude-haiku-4-5   │  934 │ 2026-05-21 09:14 │ Dear Alice, … │ │
│ │ 1d7a4c6e2b8f │ summarize  │ claude-haiku-4-5   │ 1243 │ 2026-05-21 08:50 │ The article … │ │
│ ╰──────────────┴────────────┴────────────────────┴──────┴──────────────────┴───────────────╯ │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

---

## How It Works

### Async TaskGroup (concurrent variants)

The `compare` command uses Python 3.11's `asyncio.TaskGroup` to launch all variants simultaneously. Each variant gets its own task; they race to completion independently. The Live UI polls `results` every 250 ms and redraws:

```python
async with asyncio.TaskGroup() as tg:
    for label, prompt in variants:
        tg.create_task(run_variant(label, prompt, model, max_tokens, results))
```

### Streaming with the Anthropic SDK

The Anthropic Python SDK exposes a synchronous streaming context manager (`client.messages.stream`). To play nicely with asyncio, `runner.py` bridges the two worlds via a `ThreadPoolExecutor` + an `asyncio.Queue`: the sync thread pushes text chunks onto the queue; the async consumer yields them upstream:

```python
with client.messages.stream(**kwargs) as stream:
    for text in stream.text_stream:
        loop.call_soon_threadsafe(queue.put_nowait, text)
```

### TF-IDF Cosine Similarity (semantic search)

`vectors.py` builds a TF-IDF matrix over all saved prompt texts plus the query, then computes dot products against the query vector (already L2-normalized) to get cosine scores — no scikit-learn, no sentence-transformers, just numpy:

```
score(query, doc) = query_vec · doc_vec   (both L2-normalized)
```

IDF is computed as `log((N+1)/(df+1)) + 1` (scikit-learn smooth variant), which prevents division-by-zero and dampens extremely common terms.

### Rich Live Display

`cli.py` uses `Rich.Live` to hold a single renderable that is rebuilt on every refresh tick. The inner table is reconstructed from the live `results` dict, which the streaming tasks update concurrently in the event loop:

```python
with Live(_build_live(), refresh_per_second=4, console=console) as live:
    while not task.done():
        await asyncio.sleep(0.25)
        live.update(_build_live())
```

---

## Data storage

Templates and history are stored as JSON under `~/.promptlab/`:

```
~/.promptlab/
  templates.json   # all saved prompt templates
  history.json     # last 500 runs (auto-pruned)
```

---

## License

MIT — see [LICENSE](LICENSE).
