"""Merge per-run result CSVs into a single Excel workbook.

Expects the layout produced by run_experiments.sh:
    experiments/run_01/eval_mnms/results/eval_summary.csv
    experiments/run_01/eval_mnms/results/timing_summary.csv
    experiments/run_01/eval_acdc/results/eval_summary.csv
    ...

Each run+dataset pair gets its own metrics sheet (e.g. run_01_mnms) and
timing sheet (run_01_mnms_timing), plus two summary sheets:

  ``summary``        — macro Dice and HD95 for every run/dataset
  ``timing_summary`` — mean latency and speedup for every run/dataset

Usage:
    uv run python merge_results.py
    uv run python merge_results.py --experiments-dir ./output/experiments --output results.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Merge run CSVs into one Excel workbook")
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("./output/experiments"),
        help="Directory containing run_XX subdirectories",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./output/all_results.xlsx"),
        help="Output Excel file path",
    )
    parser.add_argument(
        "--run-glob",
        type=str,
        default="run_*",
        help="Glob pattern (relative to --experiments-dir) selecting which "
             "run_* directories to merge. Pass a single run's directory name "
             "(e.g. run_acdc_tiny_seed0) to build a per-experiment workbook "
             "instead of merging every run.",
    )
    return parser.parse_args()


def _run_dataset_from_path(csv_path: Path, experiments_dir: Path) -> tuple[str, str]:
    """Extract run and dataset labels from a CSV path.

    Args:
        csv_path: Path to a results CSV file.
        experiments_dir: Root experiments directory.

    Returns:
        Tuple of (run_label, dataset_label).
    """
    rel = csv_path.relative_to(experiments_dir)
    parts = rel.parts  # run_01 / eval_mnms / results / *.csv
    if len(parts) == 4 and parts[1].startswith("eval_"):
        return parts[0], parts[1][len("eval_"):]
    return parts[0], ""


def main() -> None:
    """Collect all per-run CSVs and merge into one Excel workbook."""
    args = parse_args()

    eval_csvs = sorted(args.experiments_dir.glob(f"{args.run_glob}/eval_*/results/eval_summary.csv"))
    if not eval_csvs:
        eval_csvs = sorted(args.experiments_dir.glob(f"{args.run_glob}/results/eval_summary.csv"))

    timing_csvs = sorted(args.experiments_dir.glob(f"{args.run_glob}/eval_*/results/timing_summary.csv"))
    if not timing_csvs:
        timing_csvs = sorted(args.experiments_dir.glob(f"{args.run_glob}/results/timing_summary.csv"))

    if not eval_csvs and not timing_csvs:
        print(f"No CSVs found under {args.experiments_dir}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)

    metric_summary_rows: list[dict] = []
    timing_summary_rows: list[dict] = []

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        # ── Per-run metric sheets ────────────────────────────────────────────
        for csv_path in eval_csvs:
            run, dataset = _run_dataset_from_path(csv_path, args.experiments_dir)
            sheet_name = f"{run}_{dataset}"[:31] if dataset else run[:31]

            df = pd.read_csv(csv_path)
            df.to_excel(writer, sheet_name=sheet_name, index=False)

            macro = df[df["class"] == "macro"].set_index("metric")
            row: dict = {"run": run, "dataset": dataset}
            for metric in ["dice", "hd95"]:
                if metric in macro.index:
                    row[f"teacher_{metric}"] = macro.loc[metric, "teacher"]
                    row[f"student_{metric}"] = macro.loc[metric, "student"]
                    row[f"delta_{metric}"] = macro.loc[metric, "delta"]
            metric_summary_rows.append(row)

        # ── Per-run timing sheets ────────────────────────────────────────────
        for csv_path in timing_csvs:
            run, dataset = _run_dataset_from_path(csv_path, args.experiments_dir)
            sheet_name = f"{run}_{dataset}_timing"[:31] if dataset else f"{run}_timing"[:31]

            df = pd.read_csv(csv_path)
            df.to_excel(writer, sheet_name=sheet_name, index=False)

            mean_row = df[df["metric"] == "Mean latency (ms)"]
            row_t: dict = {"run": run, "dataset": dataset}
            if not mean_row.empty:
                row_t["teacher_mean_ms"] = mean_row.iloc[0]["teacher_ms"]
                row_t["student_mean_ms"] = mean_row.iloc[0]["student_ms"]
                row_t["speedup"] = mean_row.iloc[0]["speedup"]
            timing_summary_rows.append(row_t)

        # ── Summary sheets ───────────────────────────────────────────────────
        if metric_summary_rows:
            pd.DataFrame(metric_summary_rows).to_excel(writer, sheet_name="summary", index=False)

        if timing_summary_rows:
            pd.DataFrame(timing_summary_rows).to_excel(
                writer, sheet_name="timing_summary", index=False
            )

    n_metric = len(eval_csvs)
    n_timing = len(timing_csvs)
    print(
        f"Saved {n_metric} metric sheet(s), {n_timing} timing sheet(s) + summaries → {args.output}"
    )


if __name__ == "__main__":
    main()
