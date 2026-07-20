"""Export student model to TorchScript and ONNX, with INT8 quantization.

Generates:
  student.torchscript.pt   — TorchScript traced model
  student.onnx             — ONNX FP32 model
  student_int8_dyn.onnx    — ONNX dynamic INT8 (weights quantised at load time)
  student_int8_static.onnx — ONNX static INT8 (activations calibrated on val set)
  export_report.csv        — file sizes, latency, and speedup before/after quant

The export wraps the dict-input ConvUNetR in a thin nn.Module so that
TorchScript and ONNX exporters (which expect tensor I/O) work transparently.
The wrapper is discarded after export — the student weights are unchanged.

Usage:
    uv run python export.py --dataset acdc --preset tiny \\
        --checkpoint ./output/best_model.pt --output-dir ./exported
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from cinema.log import get_logger

from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
from src.student import build_student
from src.teacher import load_teacher

logger = get_logger(__name__)

_MB = 1024 * 1024
_N_WARMUP = 5
_N_RUNS = 50


class _ExportWrapper(nn.Module):
    """Wraps a dict-input/output ConvUNetR for TorchScript and ONNX export.

    Args:
        model: ConvUNetR student.
        view: Primary view key (e.g. ``"sax"``).
    """

    def __init__(self, model: nn.Module, view: str) -> None:
        super().__init__()
        self.model = model
        self.view = view

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the wrapped model.

        Args:
            x: Input tensor ``(B, C, *spatial)``.

        Returns:
            Logits tensor ``(B, out_chans, *spatial)``.
        """
        return self.model({self.view: x})[self.view]


def _time_ort(session: object, input_name: str, dummy_np: object) -> dict[str, float]:
    """Time an ONNX Runtime session over ``_N_RUNS`` runs after warm-up.

    Args:
        session: ``ort.InferenceSession`` instance.
        input_name: Name of the input node.
        dummy_np: NumPy array to feed as input.

    Returns:
        Dict with ``mean_ms`` and ``p95_ms``.
    """
    for _ in range(_N_WARMUP):
        session.run(None, {input_name: dummy_np})
    times = []
    for _ in range(_N_RUNS):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_np})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {"mean_ms": float(np.mean(arr)), "p95_ms": float(np.percentile(arr, 95))}


def export_torchscript(wrapper: nn.Module, dummy: torch.Tensor, out_path: Path) -> None:
    """Trace and save a TorchScript model.

    Args:
        wrapper: :class:`_ExportWrapper` instance (eval mode, CPU).
        dummy: Example input tensor for tracing.
        out_path: Destination ``.pt`` file.
    """
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy,))
    traced.save(str(out_path))
    size_mb = out_path.stat().st_size / _MB
    logger.info(f"TorchScript saved → {out_path} ({size_mb:.1f} MB)")


def export_onnx(wrapper: nn.Module, dummy: torch.Tensor, out_path: Path) -> None:
    """Export model to ONNX with dynamic batch axis.

    Args:
        wrapper: :class:`_ExportWrapper` instance (eval mode, CPU).
        dummy: Example input tensor for tracing.
        out_path: Destination ``.onnx`` file.
    """
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    size_mb = out_path.stat().st_size / _MB
    logger.info(f"ONNX FP32 saved → {out_path} ({size_mb:.1f} MB)")


def quantize_dynamic(onnx_path: Path, out_path: Path) -> None:
    """Apply ONNX Runtime dynamic INT8 weight quantization.

    Weights are quantised to INT8 at model-load time; activations remain FP32.
    No calibration data is required.

    Args:
        onnx_path: Source FP32 ``.onnx`` file.
        out_path: Destination INT8 ``.onnx`` file.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import]

    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8)
    size_mb = out_path.stat().st_size / _MB
    logger.info(f"ONNX dynamic INT8 saved → {out_path} ({size_mb:.1f} MB)")


def quantize_static(
    onnx_path: Path,
    out_path: Path,
    val_loader: object,
    view: str,
    n_cal: int = 50,
) -> None:
    """Apply ONNX Runtime static INT8 quantization with calibration.

    Both weights and activations are quantised.  Range statistics are
    collected from ``n_cal`` validation samples.

    Args:
        onnx_path: Source FP32 ``.onnx`` file.
        out_path: Destination static INT8 ``.onnx`` file.
        val_loader: Validation DataLoader for calibration.
        view: View key to extract tensors from image_dict.
        n_cal: Number of calibration batches.
    """
    from onnxruntime.quantization import (  # type: ignore[import]
        CalibrationDataReader,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.preprocess import quant_pre_process  # type: ignore[import]

    # Static quantization requires inserting quant pre-process nodes first.
    prep_path = out_path.parent / (out_path.stem + "_prep.onnx")
    quant_pre_process(str(onnx_path), str(prep_path), skip_optimization=False)

    class _Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._data = []
            it = iter(val_loader)
            for _ in range(n_cal):
                try:
                    img_dict, _ = next(it)
                    self._data.append({"input": img_dict[view].numpy()})
                except StopIteration:
                    break
            self._idx = 0

        def get_next(self) -> dict | None:
            if self._idx >= len(self._data):
                return None
            result = self._data[self._idx]
            self._idx += 1
            return result

    quantize_static(
        str(prep_path),
        str(out_path),
        calibration_data_reader=_Reader(),
        weight_type=QuantType.QInt8,
    )
    prep_path.unlink(missing_ok=True)
    size_mb = out_path.stat().st_size / _MB
    logger.info(f"ONNX static INT8 saved → {out_path} ({size_mb:.1f} MB)")


def _export_report(rows: list[dict], output_dir: Path) -> None:
    df = pd.DataFrame(rows)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "export_report.csv"
    df.to_csv(csv_path, index=False)
    xlsx_path = results_dir / "export_report.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="export", index=False)
    logger.info(f"Export report saved to {results_dir}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Export student to TorchScript/ONNX and apply INT8 quantization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=Datasets, default=Datasets.ACDC, choices=list(Datasets))
    parser.add_argument("--view", type=View, default=View.SAX, choices=list(View))
    parser.add_argument("--seed", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--preset", type=str, default="tiny", choices=["tiny", "small"])
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Path to student checkpoint (.pt)"
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Skip static INT8 quantization (faster, but omits activation calibration)",
    )
    parser.add_argument(
        "--n-cal", type=int, default=50, help="Calibration batches for static quantization"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./exported"),
        help="Directory to save exported models and report",
    )
    return parser.parse_args()


def main() -> None:
    """Build student, export to multiple formats, and write a comparison report."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    views = [args.view]
    view_str = str(args.view)

    logger.info(f"Building student (preset={args.preset}) …")
    student, student_config = build_student(
        dataset=args.dataset,
        views=views,
        preset=args.preset,
        task=Task.SEGMENTATION,
    )

    logger.info(f"Loading student weights from {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    student.load_state_dict(ckpt["student_state_dict"])
    student.eval()

    primary_data_cfg = student_config.data.sax if args.view == View.SAX else student_config.data.lax
    patch_size = tuple(primary_data_cfg.patch_size)
    in_chans = int(primary_data_cfg.in_chans)

    dummy = torch.zeros(1, in_chans, *patch_size)
    wrapper = _ExportWrapper(student, view_str)

    # ── TorchScript ─────────────────────────────────────────────────────────
    ts_path = args.output_dir / "student.torchscript.pt"
    export_torchscript(wrapper, dummy, ts_path)

    # ── ONNX FP32 ───────────────────────────────────────────────────────────
    onnx_path = args.output_dir / "student.onnx"
    export_onnx(wrapper, dummy, onnx_path)

    # ── ONNX dynamic INT8 ───────────────────────────────────────────────────
    dyn_path = args.output_dir / "student_int8_dyn.onnx"
    quantize_dynamic(onnx_path, dyn_path)

    # ── ONNX static INT8 ────────────────────────────────────────────────────
    static_path = args.output_dir / "student_int8_static.onnx"
    if not args.no_static:
        logger.info("Building val DataLoader for calibration …")
        _, val_loader, _ = build_dataloader(
            dataset=[args.dataset],
            views=views,
            data_dir=args.data_dir,
            patch_size=patch_size,
            task=Task.SEGMENTATION,
            batch_size=1,
            workers=args.workers,
            force_download=False,
        )
        quantize_static(onnx_path, static_path, val_loader, view_str, n_cal=args.n_cal)

    # ── Benchmark all formats with ONNX Runtime ──────────────────────────────
    try:
        import onnxruntime as ort  # type: ignore[import]
    except ImportError:
        logger.warning("onnxruntime not available — skipping latency benchmark")
        return

    dummy_np = dummy.numpy()
    rows: list[dict] = []

    def _bench(label: str, path: Path) -> None:
        if not path.exists():
            return
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        stats = _time_ort(sess, input_name, dummy_np)
        size_mb = path.stat().st_size / _MB
        rows.append({"format": label, "size_mb": size_mb, **stats})

    _bench("ONNX FP32", onnx_path)
    _bench("ONNX INT8 dynamic", dyn_path)
    if not args.no_static:
        _bench("ONNX INT8 static", static_path)

    if rows:
        fp32_mean = rows[0]["mean_ms"]
        for row in rows:
            row["speedup_vs_fp32"] = fp32_mean / row["mean_ms"]

        print("\n" + "=" * 72)
        print(f"{'Format':<24} {'Size (MB)':>10} {'Mean (ms)':>10} {'P95 (ms)':>10} {'Speedup':>10}")
        print("-" * 72)
        for r in rows:
            print(
                f"{r['format']:<24} {r['size_mb']:>10.1f} {r['mean_ms']:>10.2f} "
                f"{r['p95_ms']:>10.2f} {r['speedup_vs_fp32']:>10.2f}×"
            )
        print("=" * 72 + "\n")

        _export_report(rows, args.output_dir)


if __name__ == "__main__":
    main()
