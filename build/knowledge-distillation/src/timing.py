"""Inference timing utilities for teacher and student models."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cinema.log import get_logger

logger = get_logger(__name__)

_METRIC_LABELS: dict[str, str] = {
    "mean_ms": "Mean latency (ms)",
    "std_ms": "Std deviation (ms)",
    "median_ms": "Median latency (ms)",
    "p95_ms": "P95 latency (ms)",
    "min_ms": "Min latency (ms)",
    "max_ms": "Max latency (ms)",
    "n_samples": "N samples",
    "total_ms": "Total time (ms)",
}


def time_inference(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    view: str,
    n_warmup: int = 5,
) -> dict[str, float]:
    """Measure per-sample inference latency over the validation set.

    Runs a warm-up phase to stabilise GPU clocks, then records wall-clock
    time for each batch (with ``torch.cuda.synchronize`` barriers on CUDA).
    Reports per-sample latency in milliseconds.

    Args:
        model: Model to evaluate (must accept ``image_dict`` and return a dict).
        val_loader: Validation DataLoader yielding ``(image_dict, label_dict)``.
        device: Device to run inference on.
        view: Primary view key — used for the progress-bar label only.
        n_warmup: Number of warm-up batches before timing begins.

    Returns:
        Dictionary with keys ``mean_ms``, ``std_ms``, ``median_ms``,
        ``p95_ms``, ``min_ms``, ``max_ms``, ``n_samples``, ``total_ms``.
    """
    model.eval()
    is_cuda = device.type == "cuda"

    warmup_iter = iter(val_loader)
    for _ in range(n_warmup):
        try:
            image_dict, _ = next(warmup_iter)
        except StopIteration:
            break
        image_dict = {k: v.to(device) for k, v in image_dict.items()}
        with torch.no_grad():
            model(image_dict)
    if is_cuda:
        torch.cuda.synchronize()

    sample_times_ms: list[float] = []

    with torch.no_grad():
        for image_dict, _ in tqdm(val_loader, desc=f"Timing ({view})", leave=False):
            batch_size = next(iter(image_dict.values())).shape[0]
            image_dict = {k: v.to(device) for k, v in image_dict.items()}

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            model(image_dict)

            if is_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            per_sample_ms = elapsed_ms / batch_size
            sample_times_ms.extend([per_sample_ms] * batch_size)

    arr = np.array(sample_times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "n_samples": float(len(arr)),
        "total_ms": float(np.sum(arr)),
    }


def profile_inference(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    view: str,
    n_warmup: int = 5,
    n_profile_batches: int = 10,
    export_trace: Path | str | None = None,
) -> pd.DataFrame:
    """Profile per-op latency using torch.profiler.

    Runs a warm-up phase then profiles ``n_profile_batches`` batches with
    ``torch.profiler``.  Returns a DataFrame sorted by slowest op first.

    Args:
        model: Model to profile (must accept ``image_dict``).
        val_loader: Validation DataLoader yielding ``(image_dict, label_dict)``.
        device: Device to run inference on.
        view: Primary view key — used for the progress-bar label only.
        n_warmup: Number of warm-up batches before profiling begins.
        n_profile_batches: Number of batches to profile (keep low; profiling adds overhead).
        export_trace: If set, writes a Chrome trace file to this path
            (open with ``chrome://tracing`` for a flame graph).

    Returns:
        DataFrame with columns ``op``, ``cpu_ms``, ``cuda_ms``, ``calls``,
        ``flops``, sorted descending by CUDA time (or CPU time if not on CUDA).
    """
    model.eval()
    is_cuda = device.type == "cuda"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    warmup_iter = iter(val_loader)
    for _ in range(n_warmup):
        try:
            image_dict, _ = next(warmup_iter)
        except StopIteration:
            break
        image_dict = {k: v.to(device) for k, v in image_dict.items()}
        with torch.no_grad():
            model(image_dict)
    if is_cuda:
        torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        with_flops=True,
    ) as prof:
        with torch.no_grad():
            for i, (image_dict, _) in enumerate(
                tqdm(val_loader, desc=f"Profiling ({view})", leave=False)
            ):
                if i >= n_profile_batches:
                    break
                image_dict = {k: v.to(device) for k, v in image_dict.items()}
                model(image_dict)
                prof.step()

    if export_trace is not None:
        prof.export_chrome_trace(str(export_trace))
        logger.info(f"Chrome trace saved to {export_trace}")

    sort_key = "cuda_time_total" if is_cuda else "cpu_time_total"
    avgs = prof.key_averages()
    rows = [
        {
            "op": e.key,
            "cpu_ms": e.cpu_time_total / 1000,
            "cuda_ms": e.cuda_time_total / 1000 if is_cuda else 0.0,
            "calls": e.count,
            "flops": e.flops,
        }
        for e in sorted(avgs, key=lambda e: getattr(e, sort_key), reverse=True)
    ]
    return pd.DataFrame(rows)


def print_timing_comparison(
    teacher_timing: dict[str, float],
    student_timing: dict[str, float],
) -> None:
    """Print a formatted inference-timing comparison table.

    Args:
        teacher_timing: Timing dict from :func:`time_inference` for teacher.
        student_timing: Timing dict from :func:`time_inference` for student.
    """
    col_w = 16

    def fmt(v: float) -> str:
        return f"{v:.3f}"

    header = (
        f"{'Metric':<26} {'Teacher (ms)':>{col_w}} {'Student (ms)':>{col_w}} {'Speedup':>{col_w}}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    timing_keys = ["mean_ms", "std_ms", "median_ms", "p95_ms", "min_ms", "max_ms"]
    labels = ["Mean latency", "Std deviation", "Median latency", "P95 latency", "Min latency", "Max latency"]
    for key, label in zip(timing_keys, labels):
        t_val = teacher_timing[key]
        s_val = student_timing[key]
        speedup = t_val / s_val if s_val > 0 else float("nan")
        print(
            f"{label:<26} {fmt(t_val):>{col_w}} {fmt(s_val):>{col_w}} {fmt(speedup):>{col_w}}x"
        )

    print("-" * len(header))
    mean_speedup = teacher_timing["mean_ms"] / student_timing["mean_ms"]
    n_t = int(teacher_timing["n_samples"])
    n_s = int(student_timing["n_samples"])
    print(f"{'Mean speedup':<26} {' ':>{col_w}} {' ':>{col_w}} {fmt(mean_speedup):>{col_w}}x")
    print(f"{'N samples':<26} {n_t:>{col_w}d} {n_s:>{col_w}d}")
    print("=" * len(header) + "\n")


def export_timing_results(
    teacher_timing: dict[str, float],
    student_timing: dict[str, float],
    output_dir: Path | str,
    device: str = "cpu",
) -> None:
    """Export inference timing results to CSV and Excel.

    Produces ``<output_dir>/results/timing_summary.csv`` and
    ``timing_summary.xlsx``.  Each row is one timing metric; columns are
    ``metric``, ``teacher_ms``, ``student_ms``, ``speedup``.

    Args:
        teacher_timing: Timing dict from :func:`time_inference` for teacher.
        student_timing: Timing dict from :func:`time_inference` for student.
        output_dir: Root output directory; a ``results/`` sub-dir is created.
        device: Device string appended as metadata to the Excel sheet.
    """
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for key, label in _METRIC_LABELS.items():
        t_val = teacher_timing.get(key, float("nan"))
        s_val = student_timing.get(key, float("nan"))
        if key not in ("n_samples", "total_ms") and s_val > 0:
            speedup = t_val / s_val
        else:
            speedup = float("nan")
        rows.append({
            "metric": label,
            "teacher_ms": t_val,
            "student_ms": s_val,
            "speedup": speedup,
        })

    df = pd.DataFrame(rows)

    csv_path = results_dir / "timing_summary.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Timing CSV saved to {csv_path}")

    xlsx_path = results_dir / "timing_summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="timing", index=False)
        meta = pd.DataFrame([{"key": "device", "value": device}])
        meta.to_excel(writer, sheet_name="metadata", index=False)
    logger.info(f"Timing Excel saved to {xlsx_path}")
