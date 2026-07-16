#!/usr/bin/env python3
"""Generate self-contained index.html for KD pipeline documentation."""

from __future__ import annotations

import html
import re
from pathlib import Path
from textwrap import dedent
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
SRC = ROOT / "src"
OUT = ROOT / "index.html"

FILES = [
    ("README.md", "Project Overview", ROOT / "README.md"),
    ("main.py", "CLI Entry Point", ROOT / "main.py"),
    ("src/args.py", "Typed Config & CLI Args", SRC / "args.py"),
    ("src/constants.py", "Enums & Constants", SRC / "constants.py"),
    ("src/pipeline.py", "Top-Level Orchestration", SRC / "pipeline.py"),
    ("src/teacher.py", "Teacher Model Loading", SRC / "teacher.py"),
    ("src/student.py", "Student Model Construction", SRC / "student.py"),
    ("src/losses.py", "Loss Functions", SRC / "losses.py"),
    ("src/trainer.py", "KD Trainer", SRC / "trainer.py"),
    ("src/evaluate.py", "Evaluation Metrics", SRC / "evaluate.py"),
]

# ---------------------------------------------------------------------------
# Syntax highlighting helpers
# ---------------------------------------------------------------------------
KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
}


def _escape(text: str) -> str:
    return html.escape(text)


def highlight_python(code: str) -> str:
    """Basic regex-based Python syntax highlighter."""
    # We'll do a line-oriented pass that respects triple-quoted strings.
    lines = code.splitlines(keepends=True)
    in_triple = False
    triple_char = ""
    result: list[str] = []

    for raw_line in lines:
        if in_triple:
            # We are inside a triple-quoted string.
            end_idx = raw_line.find(triple_char)
            if end_idx == -1:
                result.append(f'<span class="s">{_escape(raw_line)}</span>')
                continue
            prefix = raw_line[: end_idx + len(triple_char)]
            suffix = raw_line[end_idx + len(triple_char) :]
            result.append(f'<span class="s">{_escape(prefix)}</span>')
            in_triple = False
            # Process the rest of the line normally below.
            raw_line = suffix

        # Find triple-quoted string start on this line.
        triple_start = -1
        for marker in ('"""', "'''"):
            idx = raw_line.find(marker)
            if idx != -1 and (triple_start == -1 or idx < triple_start):
                triple_start = idx
                triple_char = marker

        if triple_start != -1:
            before = raw_line[:triple_start]
            rest = raw_line[triple_start:]
            end_idx = rest.find(triple_char, len(triple_char))
            if end_idx == -1:
                # Triple-quoted string spans multiple lines.
                result.append(_process_line(before) + f'<span class="s">{_escape(rest)}</span>')
                in_triple = True
            else:
                string_part = rest[: end_idx + len(triple_char)]
                after = rest[end_idx + len(triple_char) :]
                result.append(
                    _process_line(before)
                    + f'<span class="s">{_escape(string_part)}</span>'
                    + _process_line(after)
                )
        else:
            result.append(_process_line(raw_line))

    return "".join(result)


def _process_line(line: str) -> str:
    """Highlight a single line (no triple-quoted strings)."""
    escaped = _escape(line)

    # Comments (must not be inside a string, but strings already handled above)
    def comment_repl(m: re.Match) -> str:
        return f'<span class="c">{m.group(1)}</span>'

    escaped = re.sub(r"(#.*)$", comment_repl, escaped, flags=re.MULTILINE)

    # Single/double-quoted strings on one line (not triple)
    # We use a simple approach that matches most common cases.
    def string_repl(m: re.Match) -> str:
        quote = m.group(1)
        content = m.group(2)
        return f'<span class="s">{quote}{content}{quote}</span>'

    # Match single or double quoted strings, skipping already-wrapped comments.
    # This is tricky with HTML tags already present. We'll do a token-based approach
    # for strings: temporarily replace comment spans with placeholders.
    placeholder = "\x00COMMENT\x00"
    comments: list[str] = []

    def save_comment(m: re.Match) -> str:
        comments.append(m.group(0))
        return placeholder

    temp = re.sub(r'<span class="c">.*?</span>', save_comment, escaped)

    # Now match strings (simple approach: content between matching quotes)
    temp = re.sub(
        r"'[^']*'|\"[^\"]*\"",
        lambda m: f'<span class="s">{_escape(m.group(0))}</span>',
        temp,
    )

    # Restore comments
    for cmt in comments:
        temp = temp.replace(placeholder, cmt, 1)

    escaped = temp

    # Decorators
    escaped = re.sub(r"^(\s*)(@\w+)", r'\1<span class="d">\2</span>', escaped, flags=re.MULTILINE)

    # Keywords, class names, function names, numbers
    # We tokenise on word boundaries but avoid replacing inside HTML tags.
    def token_repl(m: re.Match) -> str:
        token = m.group(1)
        if token in KEYWORDS:
            return f'<span class="k">{token}</span>'
        if token.isdigit() or (token.count(".") == 1 and token.replace(".", "").isdigit()):
            return f'<span class="n">{token}</span>'
        return token

    # Generic word tokens
    escaped = re.sub(r'\b(\w+)\b', token_repl, escaped)

    # Fix: re-highlight class names after 'class' keyword and function names after 'def'
    escaped = re.sub(
        r'(<span class="k">class</span>\s+)(<span class="k">)?(\w+)(</span>)?',
        lambda m: f'{m.group(1)}<span class="cl">{m.group(3)}</span>',
        escaped,
    )
    escaped = re.sub(
        r'(<span class="k">def</span>\s+)(<span class="k">)?(\w+)(</span>)?',
        lambda m: f'{m.group(1)}<span class="f">{m.group(3)}</span>',
        escaped,
    )

    return escaped


def highlight_md(code: str) -> str:
    """Very basic Markdown highlighter (headings, code blocks, bold)."""
    escaped = _escape(code)
    # Headings
    escaped = re.sub(
        r'^(#{1,6}\s+)(.*?)$',
        lambda m: f'<span class="md-h">{m.group(1)}</span>{m.group(2)}',
        escaped,
        flags=re.MULTILINE,
    )
    # Code blocks / inline code (backticks)
    escaped = re.sub(
        r'`([^`]+)`',
        lambda m: f'<span class="md-code">`{m.group(1)}`</span>',
        escaped,
    )
    return escaped


# ---------------------------------------------------------------------------
# Build HTML
# ---------------------------------------------------------------------------
CSS = dedent(r"""
    :root {
      --bg: #0d1117;
      --fg: #c9d1d9;
      --muted: #8b949e;
      --accent: #58a6ff;
      --accent2: #3fb950;
      --border: #30363d;
      --card: #161b22;
      --nav-h: 56px;
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--fg);
      line-height: 1.6;
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }

    /* Nav */
    nav {
      position: sticky;
      top: 0;
      z-index: 1000;
      background: rgba(13,17,23,0.95);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }
    .nav-inner {
      max-width: 1200px;
      margin: 0 auto;
      padding: 0 1rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      height: var(--nav-h);
    }
    .nav-title { font-weight: 700; font-size: 1.1rem; }
    .nav-links { display: flex; gap: 0.5rem; flex-wrap: wrap; }
    .nav-links a {
      font-size: 0.78rem;
      padding: 0.25rem 0.5rem;
      border-radius: 4px;
      color: var(--muted);
    }
    .nav-links a:hover { background: var(--border); color: var(--fg); text-decoration: none; }

    /* Hero */
    header {
      max-width: 1200px;
      margin: 0 auto;
      padding: 3rem 1rem 2rem;
    }
    h1 { margin: 0 0 0.5rem; font-size: 2rem; }
    .subtitle { color: var(--muted); margin-bottom: 2rem; }

    /* Dependency graph */
    .graph-wrap {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.5rem;
      overflow-x: auto;
    }
    .graph-wrap h2 { margin-top: 0; font-size: 1.1rem; }
    .graph { display: flex; flex-direction: column; gap: 1.25rem; align-items: flex-start; }
    .graph-row { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
    .g-box {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.4rem 0.7rem;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 0.82rem;
      white-space: nowrap;
    }
    .g-box.root { border-color: var(--accent); }
    .g-arrow { color: var(--muted); font-size: 0.9rem; }
    .g-indent { display: inline-block; width: 2rem; }
    .g-group {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex-wrap: wrap;
    }

    /* Sections */
    main { max-width: 1200px; margin: 0 auto; padding: 0 1rem 4rem; }
    section { margin-bottom: 2.5rem; }
    .sec-header {
      display: flex;
      align-items: baseline;
      gap: 0.75rem;
      margin-bottom: 0.75rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.5rem;
    }
    .sec-header h2 { margin: 0; font-size: 1.25rem; }
    .sec-header .file-path { color: var(--muted); font-family: monospace; font-size: 0.9rem; }

    /* Summary card */
    .summary {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.25rem;
      margin-bottom: 1rem;
    }
    .summary h3 { margin: 0 0 0.5rem; font-size: 1rem; color: var(--accent2); }
    .summary p { margin: 0.25rem 0; }
    .summary .meta { color: var(--muted); font-size: 0.9rem; }
    .summary code {
      background: rgba(110,118,129,0.2);
      padding: 0.1rem 0.3rem;
      border-radius: 4px;
      font-size: 0.85rem;
    }

    /* Collapsible */
    details {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    summary {
      cursor: pointer;
      padding: 0.75rem 1rem;
      font-weight: 600;
      background: rgba(88,166,255,0.08);
      user-select: none;
    }
    summary:hover { background: rgba(88,166,255,0.15); }
    .code-block {
      margin: 0;
      padding: 1rem 1.25rem;
      overflow-x: auto;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 0.82rem;
      line-height: 1.55;
      white-space: pre;
      color: var(--fg);
    }

    /* Syntax colours */
    .c { color: #6a9955; }            /* comment */
    .s { color: #ce9178; }            /* string */
    .k { color: #569cd6; }            /* keyword */
    .f { color: #dcdcaa; }            /* function name */
    .cl { color: #4ec9b0; }           /* class name */
    .d { color: #c586c0; }            /* decorator */
    .n { color: #b5cea8; }            /* number */
    .md-h { color: #569cd6; font-weight: 700; }
    .md-code { color: #ce9178; background: rgba(206,145,120,0.1); padding: 0 2px; border-radius: 3px; }

    /* Footer */
    footer {
      border-top: 1px solid var(--border);
      padding: 2rem 1rem;
      text-align: center;
      color: var(--muted);
      font-size: 0.85rem;
    }

    /* Responsive */
    @media (max-width: 640px) {
      .nav-links { display: none; }
      h1 { font-size: 1.5rem; }
      .code-block { font-size: 0.75rem; padding: 0.75rem; }
    }
""").strip()


def build_dep_graph() -> str:
    return dedent("""\
    <div class="graph-wrap">
      <h2>Dependency Graph</h2>
      <div class="graph">
        <div class="graph-row">
          <span class="g-box root">main.py</span>
          <span class="g-arrow">→</span>
          <span class="g-box">args.py</span>
          <span class="g-arrow">→</span>
          <span class="g-box">pipeline.py</span>
        </div>
        <div class="graph-row">
          <span class="g-indent"></span>
          <span class="g-box">pipeline.py</span>
          <span class="g-arrow">→</span>
          <span class="g-group">
            <span class="g-box">teacher.py</span>
            <span class="g-box">student.py</span>
            <span class="g-box">datasets/</span>
            <span class="g-box">trainer.py</span>
          </span>
        </div>
        <div class="graph-row">
          <span class="g-indent"></span>
          <span class="g-box">trainer.py</span>
          <span class="g-arrow">→</span>
          <span class="g-box">losses.py</span>
        </div>
        <div style="height:0.5rem"></div>
        <div class="graph-row">
          <span class="g-box root">evaluate.py</span>
          <span class="g-arrow">→</span>
          <span class="g-group">
            <span class="g-box">teacher.py</span>
            <span class="g-box">student.py</span>
            <span class="g-box">datasets/</span>
            <span class="g-box">evaluate.py (metrics)</span>
          </span>
        </div>
      </div>
    </div>
    """)


def build_summary(file_path: str, display: str, content: str) -> str:
    """Build a summary card for a file based on its path."""
    summaries = {
        "README.md": (
            "Provides a high-level overview of the KD pipeline and lists required environment variables "
            "(<code>CINEMA_DATA_DIR</code>, <code>HF_TOKEN</code>).",
            "None (documentation)",
            "None",
            "Environment configuration reference",
        ),
        "main.py": (
            "Entry point script. Parses CLI arguments and dispatches to the distillation pipeline runner.",
            "<code>main()</code>",
            "<code>RunConfig</code> from <code>args.py</code>",
            "Calls <code>pipeline.run()</code>",
        ),
        "src/args.py": (
            "Defines the typed <code>RunConfig</code> dataclass and parses all CLI flags (dataset, model preset, "
            "training hyper-parameters, loss weights, and output directory).",
            "<code>RunConfig</code>, <code>parse_args()</code>",
            "<code>Datasets</code>, <code>Task</code>, <code>View</code>",
            "Consumes all CLI arguments for the pipeline",
        ),
        "src/constants.py": (
            "Enumerations for datasets, views, tasks, and the HuggingFace repository path. "
            "Also maps segmentation datasets to their supported views.",
            "<code>Datasets</code>, <code>View</code>, <code>Task</code>",
            "None",
            "Used across teacher, student, and dataloader modules",
        ),
        "src/pipeline.py": (
            "Orchestrates the full distillation workflow: loads a frozen teacher, builds a scaled-down student, "
            "constructs train/validation DataLoaders, and launches the KD trainer.",
            "<code>run()</code>",
            "<code>RunConfig</code>",
            "teacher, student, datasets, trainer modules",
        ),
        "src/teacher.py": (
            "Downloads fine-tuned teacher ConvUNetR checkpoints from HuggingFace, validates dataset/view/task "
            "compatibility, and returns a frozen model in eval mode.",
            "<code>load_teacher()</code>",
            "<code>ConvUNetR</code>",
            "HuggingFace Hub (mathpluscode/CineMA)",
        ),
        "src/student.py": (
            "Constructs a smaller ConvUNetR student by scaling the teacher's channel widths and ViT encoder depth. "
            "Supports <code>tiny</code> and <code>small</code> presets.",
            "<code>build_student()</code>",
            "<code>ConvUNetR</code>, <code>DictConfig</code>",
            "Teacher config (from HF) to derive spatial parameters",
        ),
        "src/losses.py": (
            "Implements the hybrid KD loss: feature MSE loss, response KL-divergence loss (with temperature), "
            "and task segmentation loss (Dice + CrossEntropy).",
            "<code>DiceLoss</code>, <code>KDLoss</code>",
            "<code>nn.Module</code>, <code>Tensor</code>",
            "Used by <code>HybridDistillationTrainer</code>",
        ),
        "src/trainer.py": (
            "The core training engine. Registers forward hooks to capture intermediate ViT outputs, runs the "
            "train/validation loops, and saves checkpoints for the best model.",
            "<code>HybridDistillationTrainer</code>",
            "<code>KDLoss</code>, <code>RunConfig</code>",
            "Iterates over DataLoaders, optimises student + loss projector",
        ),
        "src/evaluate.py": (
            "Computes per-class and macro-averaged F1 and AUROC for segmentation models. Also prints a formatted "
            "comparison table between teacher and student.",
            "<code>evaluate_model()</code>, <code>print_comparison()</code>",
            "<code>nn.Module</code>, <code>DataLoader</code>",
            "Used by <code>evaluate.py</code> CLI script",
        ),
    }
    desc, key_items, inputs, outputs = summaries.get(file_path, ("", "", "", ""))
    return dedent(f"""\
    <div class="summary">
      <h3>Summary</h3>
      <p>{desc}</p>
      <p class="meta"><strong>Key items:</strong> {key_items}</p>
      <p class="meta"><strong>Primary inputs:</strong> {inputs}</p>
      <p class="meta"><strong>Primary outputs / side-effects:</strong> {outputs}</p>
    </div>
    """)


def build_section(file_path: str, display: str, abs_path: Path) -> str:
    content = abs_path.read_text(encoding="utf-8")
    slug = file_path.replace("/", "-").replace(".", "-")
    is_md = file_path.endswith(".md")
    highlighted = highlight_md(content) if is_md else highlight_python(content)
    summary_html = build_summary(file_path, display, content)

    return dedent(f"""\
    <section id="{slug}">
      <div class="sec-header">
        <h2>{display}</h2>
        <span class="file-path">{file_path}</span>
      </div>
      {summary_html.strip()}
      <details>
        <summary>Show Full Source</summary>
        <pre class="code-block">{highlighted}</pre>
      </details>
    </section>
    """)


def build_html() -> str:
    sections = "\n".join(build_section(fp, disp, ap) for fp, disp, ap in FILES)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    return dedent(f"""\
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Knowledge Distillation Pipeline Documentation</title>
    <style>
    {CSS}
    </style>
    </head>
    <body>
    <nav>
      <div class="nav-inner">
        <div class="nav-title">KD Pipeline Docs</div>
        <div class="nav-links">
          {" ".join(f'<a href="#{fp.replace("/", "-").replace(".", "-")}">{disp}</a>' for fp, disp, _ in FILES)}
        </div>
      </div>
    </nav>

    <header>
      <h1>Knowledge Distillation Pipeline</h1>
      <p class="subtitle">
        Self-contained documentation for the CineMA knowledge-distillation training &amp; evaluation pipeline.
      </p>
      {build_dep_graph().strip()}
    </header>

    <main>
    {sections.strip()}
    </main>

    <footer>
      Generated {timestamp} &middot; build/knowledge-distillation/
    </footer>
    </body>
    </html>
    """)


if __name__ == "__main__":
    OUT.write_text(build_html(), encoding="utf-8")
    print(f"Written {OUT.resolve()}")
