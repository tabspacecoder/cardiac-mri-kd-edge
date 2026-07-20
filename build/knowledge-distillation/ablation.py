"""Loss-term ablation runner.

Trains the student under eight configurations and evaluates each, producing a
single CSV / Excel workbook so you can compare the contribution of each loss term:

  1. baseline  — no distillation (task loss only, same as --no-distill)
  2. full       — all five KD terms
  3. no_skip    — remove skip-connection distillation
  4. no_block   — remove per-block transformer distillation
  5. no_attn    — remove attention-map distillation
  6. no_resp    — remove response (logit) distillation
  7. no_task    — remove task (Dice + CE) loss  ← sanity-check only
  8. resp_only  — response distillation + task (common KD baseline)

Each run saves its student checkpoint and metric CSV under
``<output-dir>/<run-name>/``.  After all runs finish, a summary workbook is
written to ``<output-dir>/ablation_summary.xlsx``.

Usage:
    uv run python ablation.py --dataset acdc --preset tiny --epochs 30 --output-dir ./ablation
"""

from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
from pathlib import Path

import pandas as pd
from cinema.log import get_logger

logger = get_logger(__name__)

# Each tuple: (name, extra_args_for_main.py, extra_args_for_evaluate.py)
_ABLATIONS: list[tuple[str, list[str]]] = [
    ("baseline",  ["--no-distill"]),
    ("full",      []),
    ("no_skip",   ["--alpha-skip", "0"]),
    ("no_block",  ["--alpha-block", "0"]),
    ("no_attn",   ["--alpha-attn", "0"]),
    ("no_resp",   ["--alpha-resp", "0"]),
    ("no_task",   ["--alpha-task", "0"]),
    ("resp_only", ["--alpha-skip", "0", "--alpha-block", "0", "--alpha-attn", "0"]),
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run KD loss-term ablations and collect results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="acdc", help="Dataset name")
    parser.add_argument("--view", default="sax", help="View name")
    parser.add_argument("--seed", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--preset", default="tiny", choices=["tiny", "small"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--run-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./ablation"),
        help="Root directory; each run gets a sub-directory",
    )
    parser.add_argument(
        "--no-hd95",
        action="store_true",
        help="Skip HD95 during evaluation (faster)",
    )
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Subset of run names to execute (default: all). "
             f"Choices: {[n for n, _ in _ABLATIONS]}",
    )
    return parser.parse_args()


def _run_cmd(cmd: list[str], label: str) -> int:
    logger.info(f"[{label}] running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error(f"[{label}] FAILED with exit code {result.returncode}")
    return result.returncode


def main() -> None:
    """Execute all ablations, evaluate each, and write a summary workbook."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Filter to requested runs only
    ablations = _ABLATIONS
    if args.runs:
        ablations = [(n, e) for n, e in _ABLATIONS if n in args.runs]
        if not ablations:
            logger.error(f"No matching run names in {args.runs}. Available: {[n for n, _ in _ABLATIONS]}")
            sys.exit(1)

    common_train = [
        "--dataset", args.dataset,
        "--views", args.view,
        "--seed", str(args.seed),
        "--preset", args.preset,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--run-seed", str(args.run_seed),
        "--workers", str(args.workers),
    ]
    common_eval = [
        "--dataset", args.dataset,
        "--view", args.view,
        "--seed", str(args.seed),
        "--preset", args.preset,
        "--no-ef",  # EF requires careful split handling; keep ablations fast
    ]
    if args.no_hd95:
        common_eval.append("--no-hd95")

    python = sys.executable

    for name, extra in ablations:
        run_dir = args.output_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"{'=' * 60}")
        logger.info(f"  Ablation: {name}")
        logger.info(f"{'=' * 60}")

        # Train
        train_cmd = (
            [python, "main.py"]
            + common_train
            + extra
            + ["--output-dir", str(run_dir)]
        )
        rc = _run_cmd(train_cmd, name)
        if rc != 0:
            logger.warning(f"Training failed for '{name}' — skipping evaluation")
            continue

        # Evaluate
        ckpt = run_dir / "best_model.pt"
        if not ckpt.exists():
            logger.warning(f"No checkpoint at {ckpt} — skipping evaluation")
            continue

        eval_cmd = (
            [python, "evaluate.py"]
            + common_eval
            + ["--checkpoint", str(ckpt), "--output-dir", str(run_dir)]
        )
        _run_cmd(eval_cmd, f"{name}/eval")

    # ── Aggregate results ───────────────────────────────────────────────────
    summary_rows: list[dict] = []
    with pd.ExcelWriter(args.output_dir / "ablation_summary.xlsx", engine="openpyxl") as writer:
        for name, _ in _ABLATIONS:
            csv_path = args.output_dir / name / "results" / "eval_summary.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            df.to_excel(writer, sheet_name=name[:31], index=False)

            macro = df[df["class"] == "macro"].set_index("metric")
            row: dict = {"run": name}
            for metric in ["dice", "hd95"]:
                if metric in macro.index:
                    row[f"student_{metric}"] = macro.loc[metric, "student"]
                    row[f"delta_{metric}"] = macro.loc[metric, "delta"]
            summary_rows.append(row)

        if summary_rows:
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name="summary", index=False)

    logger.info(f"Ablation summary → {args.output_dir / 'ablation_summary.xlsx'}")


if __name__ == "__main__":
    main()
