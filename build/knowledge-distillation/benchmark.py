"""Benchmarking harness: latency, RAM, FLOPs, parameters, and model size.

Measures both teacher and student and writes a summary CSV so numbers can
flow directly into a results table.  Run on the target hardware (dev machine
or Raspberry Pi) — the CSV columns are hardware-agnostic.

Usage:
    uv run python benchmark.py --dataset acdc --preset tiny --checkpoint ./output/best_model.pt
    uv run python benchmark.py --dataset acdc --preset tiny --n-runs 100 --output-dir ./bench
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from cinema.log import get_logger
from torch import nn

from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
from src.student import build_student
from src.student_unet import build_unet_student
from src.teacher import load_teacher

logger = get_logger(__name__)

_MB = 1024 * 1024


def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _model_disk_size_mb(model: nn.Module) -> float:
    """Save state_dict to a temp file and return its size in MB."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    try:
        torch.save(model.state_dict(), tmp)
        return os.path.getsize(tmp) / _MB
    finally:
        os.unlink(tmp)


def _count_flops(
    model: nn.Module,
    dummy_input: torch.Tensor,
    view: str,
) -> float:
    """Estimate FLOPs (MACs × 2) using thop, wrapping the dict-input model.

    Returns:
        Total MACs as a float (divide by 1e9 for GMACs).
    """
    try:
        from thop import profile as thop_profile  # type: ignore[import]
    except ImportError:
        logger.warning("thop not installed — FLOPs will be reported as nan")
        return float("nan")

    class _Wrapper(nn.Module):
        def __init__(self, m: nn.Module, v: str) -> None:
            super().__init__()
            self.m = m
            self.v = v

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.m({self.v: x})[self.v]

    wrapped = _Wrapper(model, view)
    with torch.no_grad():
        macs, _ = thop_profile(wrapped, inputs=(dummy_input,), verbose=False)
    return float(macs)


def _benchmark_latency(
    model: nn.Module,
    dummy_input: torch.Tensor,
    view: str,
    device: torch.device,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Measure per-forward-pass latency statistics.

    Args:
        model: Model accepting ``image_dict``.
        dummy_input: Single-sample tensor on ``device``.
        view: View key for the input dict.
        device: Target device.
        n_warmup: Burn-in runs (excluded from timing).
        n_runs: Timed runs.

    Returns:
        Dict with keys ``mean_ms``, ``p95_ms``, ``std_ms``, ``min_ms``, ``max_ms``.
    """
    model.eval()
    image_dict = {view: dummy_input}
    is_cuda = device.type == "cuda"

    with torch.no_grad():
        for _ in range(n_warmup):
            model(image_dict)
    if is_cuda:
        torch.cuda.synchronize()

    times: list[float] = []
    with torch.no_grad():
        for _ in range(n_runs):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(image_dict)
            if is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def _measure_peak_ram(
    model: nn.Module,
    dummy_input: torch.Tensor,
    view: str,
    device: torch.device,
) -> dict[str, float]:
    """Measure peak CPU RSS and (if CUDA) peak GPU memory during one forward pass.

    Args:
        model: Model to profile.
        dummy_input: Single-sample tensor.
        view: View key for the input dict.
        device: Compute device.

    Returns:
        Dict with keys ``peak_cpu_ram_mb`` and ``peak_gpu_ram_mb``.
    """
    process = psutil.Process(os.getpid())
    image_dict = {view: dummy_input}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ram_before = process.memory_info().rss
    with torch.no_grad():
        model(image_dict)
    ram_after = process.memory_info().rss

    peak_cpu_mb = max(0.0, (ram_after - ram_before) / _MB)
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(device) / _MB if device.type == "cuda" else float("nan")
    )
    return {"peak_cpu_ram_mb": peak_cpu_mb, "peak_gpu_ram_mb": peak_gpu_mb}


def benchmark_model(
    model: nn.Module,
    dummy_input: torch.Tensor,
    view: str,
    device: torch.device,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Run the full benchmark suite for one model.

    Args:
        model: Model to benchmark.
        dummy_input: Single-sample input tensor (on device).
        view: View key for the input dict.
        device: Compute device.
        n_warmup: Warm-up iterations.
        n_runs: Timed iterations.

    Returns:
        Dict with all benchmark metrics.
    """
    # Move dummy to CPU for FLOPs (thop doesn't require CUDA)
    dummy_cpu = dummy_input.cpu()
    model_cpu = model.cpu()

    n_params = _count_parameters(model_cpu)
    size_mb = _model_disk_size_mb(model_cpu)
    macs = _count_flops(model_cpu, dummy_cpu, view)

    model.to(device)
    dummy_input = dummy_input.to(device)

    latency = _benchmark_latency(model, dummy_input, view, device, n_warmup, n_runs)
    ram = _measure_peak_ram(model, dummy_input, view, device)

    return {
        "n_params": float(n_params),
        "size_mb": size_mb,
        "gmacs": macs / 1e9,
        **latency,
        **ram,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark teacher vs student latency, RAM, FLOPs, and disk size",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=Datasets, default=Datasets.ACDC, choices=list(Datasets))
    parser.add_argument("--view", type=View, default=View.SAX, choices=list(View))
    parser.add_argument("--seed", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--preset", type=str, default="tiny", choices=["tiny", "small"])
    parser.add_argument(
        "--architecture",
        type=str,
        default="convunetr",
        choices=["convunetr", "unet"],
        help="Student architecture to benchmark: 'convunetr' (hybrid ViT-bottleneck "
             "student, src.student) or 'unet' (pure-CNN Setup V4 baseline, "
             "src.student_unet).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to student checkpoint (.pt). If omitted, benchmarks random-weight student.",
    )
    parser.add_argument("--n-warmup", type=int, default=10, help="Warm-up iterations")
    parser.add_argument("--n-runs", type=int, default=100, help="Timed iterations")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, writes benchmark_summary.csv to <output-dir>/results/",
    )
    return parser.parse_args()


def main() -> None:
    """Load teacher and student, benchmark both, print and optionally export results."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    views = [args.view]

    logger.info("Loading teacher …")
    teacher = load_teacher(args.dataset, args.view, task=Task.SEGMENTATION, seed=args.seed)

    logger.info(f"Building student (architecture={args.architecture}, preset={args.preset}) …")
    if args.architecture == "unet":
        student, student_config = build_unet_student(
            dataset=args.dataset,
            views=views,
            preset=args.preset,
            task=Task.SEGMENTATION,
        )
    else:
        student, student_config = build_student(
            dataset=args.dataset,
            views=views,
            preset=args.preset,
            task=Task.SEGMENTATION,
        )

    if args.checkpoint is not None:
        logger.info(f"Loading student weights from {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        student.load_state_dict(ckpt["student_state_dict"])
    else:
        logger.warning("No checkpoint — benchmarking random-weight student")

    primary_data_cfg = student_config.data.sax if args.view == View.SAX else student_config.data.lax
    patch_size = tuple(primary_data_cfg.patch_size)
    in_chans = int(primary_data_cfg.in_chans)
    view_str = str(args.view)

    # Single-sample dummy input (batch=1)
    dummy = torch.zeros(1, in_chans, *patch_size)

    logger.info("Benchmarking teacher …")
    teacher_stats = benchmark_model(teacher, dummy.clone(), view_str, device, args.n_warmup, args.n_runs)

    logger.info("Benchmarking student …")
    student_stats = benchmark_model(student, dummy.clone(), view_str, device, args.n_warmup, args.n_runs)

    _print_table(teacher_stats, student_stats)

    if args.output_dir is not None:
        _export(teacher_stats, student_stats, args.output_dir, str(device))


def _print_table(teacher: dict[str, float], student: dict[str, float]) -> None:
    col_w = 14

    def fmt(v: float) -> str:
        if np.isnan(v):
            return "  nan"
        if v >= 1e6:
            return f"{v:>14,.0f}"
        return f"{v:>14.3f}"

    labels = {
        "n_params": "Parameters",
        "size_mb": "Disk size (MB)",
        "gmacs": "GMACs",
        "mean_ms": "Mean latency (ms)",
        "p95_ms": "P95 latency (ms)",
        "std_ms": "Std (ms)",
        "peak_cpu_ram_mb": "Peak CPU RAM (MB)",
        "peak_gpu_ram_mb": "Peak GPU RAM (MB)",
    }
    header = f"{'Metric':<26} {'Teacher':>{col_w}} {'Student':>{col_w}} {'Ratio':>{col_w}}"
    sep = "=" * len(header)
    print(f"\n{sep}\n{header}\n{'-' * len(header)}")
    for key, label in labels.items():
        t, s = teacher[key], student[key]
        ratio = t / s if s > 0 and not np.isnan(s) else float("nan")
        r_str = f"{ratio:.2f}×" if not np.isnan(ratio) else "  nan"
        print(f"{label:<26} {fmt(t):>{col_w}} {fmt(s):>{col_w}} {r_str:>{col_w}}")
    print(f"{sep}\n")


def _export(
    teacher: dict[str, float],
    student: dict[str, float],
    output_dir: Path,
    device: str,
) -> None:
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for key, val_t in teacher.items():
        val_s = student[key]
        ratio = val_t / val_s if val_s > 0 and not np.isnan(val_s) else float("nan")
        rows.append({"metric": key, "teacher": val_t, "student": val_s, "ratio": ratio})

    df = pd.DataFrame(rows)
    df["device"] = device

    csv_path = results_dir / "benchmark_summary.csv"
    df.to_csv(csv_path, index=False)

    xlsx_path = results_dir / "benchmark_summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="benchmark", index=False)

    logger.info(f"Benchmark results saved to {results_dir}")


if __name__ == "__main__":
    main()
