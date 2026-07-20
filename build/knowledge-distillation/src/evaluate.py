"""Evaluation metrics for cardiac segmentation: Dice, HD95, and EF MAE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.utils import one_hot
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cinema.log import get_logger

logger = get_logger(__name__)

CLASS_NAMES = ["Background", "LV", "MYO", "RV"]
_LV_CLASS = 1  # left-ventricular cavity, used for EF computation


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    view: str,
    num_classes: int = 4,
    compute_hd95: bool = True,
    compute_ef: bool = True,
) -> dict[str, float | list[float]]:
    """Evaluate a segmentation model with Dice, HD95, and optionally EF MAE.

    Dice and HD95 are computed per class (background excluded from the macro
    average) using MONAI metrics.  EF MAE assumes the val loader iterates ED
    then ES frames consecutively per patient (no shuffle), which holds for
    all dataset classes in this codebase.

    Args:
        model: Model accepting ``image_dict`` and returning ``logit_dict``.
        val_loader: Validation DataLoader yielding ``(image_dict, label_dict)``.
            Must use ``batch_size=1`` for EF computation to be correct.
        device: Compute device.
        view: Primary view key used to extract logits and labels (e.g. ``"sax"``).
        num_classes: Number of segmentation classes including background.
        compute_hd95: If False, skip HD95 (slow for large 3-D volumes).
        compute_ef: If False, skip ejection-fraction MAE.

    Returns:
        Dictionary with keys:
            - ``dice_per_class``: per-class Dice (background is ``nan``).
            - ``dice_macro``: mean Dice over non-background classes.
            - ``hd95_per_class``: per-class HD95 in voxels (background is ``nan``).
            - ``hd95_macro``: mean HD95 over non-background classes.
            - ``ef_mae``: EF MAE in percentage points, or ``nan`` if skipped.
    """
    if class_names is None:
        class_names = (
            CLASS_NAMES[:num_classes]
            if num_classes <= len(CLASS_NAMES)
            else [str(i) for i in range(num_classes)]
        )

    model.eval()

    dice_metric = DiceMetric(
        include_background=False, reduction="mean_batch", get_not_nans=False
    )
    hd95_metric = HausdorffDistanceMetric(
        include_background=False, percentile=95, reduction="mean_batch", get_not_nans=False
    ) if compute_hd95 else None

    lv_pred: list[float] = []
    lv_gt: list[float] = []

    # Per-class score/label lists for AUROC — stored as separate 1-D float32
    # arrays to avoid accumulating a single (N, C) matrix across all batches
    auroc_scores: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    auroc_labels: list[list[np.ndarray]] = [[] for _ in range(num_classes)]

    with torch.no_grad():
        for image_dict, label_dict in tqdm(val_loader, desc=f"Evaluating ({view})", leave=False):
            image_dict = {k: v.to(device) for k, v in image_dict.items()}
            targets = label_dict[view].to(device)

            logits: Tensor = model(image_dict)[view]

            model_classes = logits.shape[1]
            if model_classes != num_classes:
                raise ValueError(
                    f"Model output has {model_classes} classes but num_classes={num_classes}. "
                    "Pass the correct num_classes to evaluate_model()."
                )

            if targets.dim() == logits.dim():
                targets = targets.squeeze(1)  # (B, *spatial)

            preds = torch.argmax(logits, dim=1)  # (B, *spatial)

            # one_hot expects (B, 1, *spatial) long tensors
            preds_oh = one_hot(preds.unsqueeze(1), num_classes=num_classes)
            targets_oh = one_hot(targets.unsqueeze(1).long(), num_classes=num_classes)

            dice_metric(y_pred=preds_oh, y=targets_oh)
            if hd95_metric is not None:
                hd95_metric(y_pred=preds_oh, y=targets_oh)

            if compute_ef:
                for b in range(preds.shape[0]):
                    lv_pred.append(float((preds[b] == _LV_CLASS).sum().item()))
                    lv_gt.append(float((targets[b] == _LV_CLASS).sum().item()))

    # Dice: aggregate() → (C-1,) with background excluded
    dice_vals = dice_metric.aggregate().tolist()
    dice_metric.reset()
    dice_per_class = [float("nan")] + dice_vals  # restore background slot
    valid_dice = [v for v in dice_vals if not np.isnan(v)]
    dice_macro = float(np.mean(valid_dice)) if valid_dice else float("nan")

    # HD95
    if hd95_metric is not None:
        hd95_vals = hd95_metric.aggregate().tolist()
        hd95_metric.reset()
        hd95_per_class = [float("nan")] + hd95_vals
        valid_hd = [v for v in hd95_vals if not np.isnan(v)]
        hd95_macro = float(np.mean(valid_hd)) if valid_hd else float("nan")
    else:
        hd95_per_class = [float("nan")] * num_classes
        hd95_macro = float("nan")

    ef_mae = _compute_ef_mae(lv_pred, lv_gt) if compute_ef and len(lv_pred) >= 2 else float("nan")

    return {
        "dice_per_class": dice_per_class,
        "dice_macro": dice_macro,
        "hd95_per_class": hd95_per_class,
        "hd95_macro": hd95_macro,
        "ef_mae": ef_mae,
    }


def _compute_ef_mae(pred_vols: list[float], gt_vols: list[float]) -> float:
    """Compute EF MAE by pairing consecutive samples as (ED, ES).

    EF = (EDV − ESV) / EDV × 100.  Pairs where EDV == 0 are skipped.

    Args:
        pred_vols: Predicted LV voxel counts, one per val sample.
        gt_vols: Ground-truth LV voxel counts, one per val sample.

    Returns:
        Mean absolute error in EF percentage points.
    """
    maes: list[float] = []
    for i in range(0, len(pred_vols) - 1, 2):
        p_ed, p_es = pred_vols[i], pred_vols[i + 1]
        g_ed, g_es = gt_vols[i], gt_vols[i + 1]
        if g_ed > 0:
            ef_gt = (g_ed - g_es) / g_ed * 100.0
            ef_pred = (p_ed - p_es) / max(p_ed, 1.0) * 100.0
            maes.append(abs(ef_pred - ef_gt))
    return float(np.mean(maes)) if maes else float("nan")


def print_comparison(
    teacher_metrics: dict[str, float | list[float]],
    student_metrics: dict[str, float | list[float]],
    num_classes: int = 4,
) -> dict[str, dict[str, float | list[float]]]:
    """Print a formatted comparison table of teacher vs student metrics.

    Args:
        teacher_metrics: Metrics dict from :func:`evaluate_model` for teacher.
        student_metrics: Metrics dict from :func:`evaluate_model` for student.
        num_classes: Number of segmentation classes.

    Returns:
        Dictionary with ``"teacher"`` and ``"student"`` metric dicts.
    """
    class_names: list[str] = student_metrics.get("class_names", CLASS_NAMES[:num_classes])
    num_classes = len(class_names)
    col_w = 12

    def fmt(v: float) -> str:
        return f"{v:.4f}" if not np.isnan(v) else "  nan "

    header = f"{'Metric':<24} {'Teacher':>{col_w}} {'Student':>{col_w}} {'Delta':>{col_w}}"
    sep = "=" * len(header)
    print(f"\n{sep}\n{header}\n{'-' * len(header)}")

    def _print_rows(
        per_class_key: str,
        macro_key: str,
        label: str,
    ) -> None:
        t_cls = teacher_metrics[per_class_key]
        s_cls = student_metrics[per_class_key]
        for i in range(num_classes):
            name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)
            t, s = t_cls[i], s_cls[i]
            delta = s - t if not (np.isnan(s) or np.isnan(t)) else float("nan")
            print(f"{f'{label} {name}':<24} {fmt(t):>{col_w}} {fmt(s):>{col_w}} {fmt(delta):>{col_w}}")
        t_mac = teacher_metrics[macro_key]
        s_mac = student_metrics[macro_key]
        delta_mac = s_mac - t_mac if not (np.isnan(s_mac) or np.isnan(t_mac)) else float("nan")
        print(f"{f'{label} Macro':<24} {fmt(t_mac):>{col_w}} {fmt(s_mac):>{col_w}} {fmt(delta_mac):>{col_w}}")

    _print_rows("dice_per_class", "dice_macro", "Dice")
    print(f"{'-' * len(header)}")
    _print_rows("hd95_per_class", "hd95_macro", "HD95")

    print(f"{'-' * len(header)}")
    ef_t = teacher_metrics.get("ef_mae", float("nan"))
    ef_s = student_metrics.get("ef_mae", float("nan"))
    ef_delta = ef_s - ef_t if not (np.isnan(ef_s) or np.isnan(ef_t)) else float("nan")
    print(f"{'EF MAE (%)':<24} {fmt(ef_t):>{col_w}} {fmt(ef_s):>{col_w}} {fmt(ef_delta):>{col_w}}")
    print(f"{sep}\n")


def export_results(
    teacher_metrics: dict[str, float | list[float]],
    student_metrics: dict[str, float | list[float]],
    output_dir: Path,
    num_classes: int = 4,
) -> None:
    """Export evaluation results to CSV, Excel, and JSON.

    CSV columns: ``class``, ``metric``, ``teacher``, ``student``, ``delta``.
    Metrics written: ``dice``, ``hd95``, ``ef_mae``.

    Args:
        teacher_metrics: Metrics dict from :func:`evaluate_model` for teacher.
        student_metrics: Metrics dict from :func:`evaluate_model` for student.
        output_dir: Root output directory; results go into a ``results/`` sub-dir.
        num_classes: Number of segmentation classes.
    """
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    def _add_per_class(t_vals: list, s_vals: list, metric: str) -> None:
        for i in range(num_classes):
            name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i)
            t, s = t_vals[i], s_vals[i]
            delta = s - t if not (np.isnan(s) or np.isnan(t)) else float("nan")
            rows.append({"class": name, "metric": metric, "teacher": t, "student": s, "delta": delta})

    def _add_macro(t_mac: float, s_mac: float, metric: str) -> None:
        delta = s_mac - t_mac if not (np.isnan(s_mac) or np.isnan(t_mac)) else float("nan")
        rows.append({"class": "macro", "metric": metric, "teacher": t_mac, "student": s_mac, "delta": delta})

    _add_per_class(teacher_metrics["dice_per_class"], student_metrics["dice_per_class"], "dice")
    _add_macro(teacher_metrics["dice_macro"], student_metrics["dice_macro"], "dice")

    _add_per_class(teacher_metrics["hd95_per_class"], student_metrics["hd95_per_class"], "hd95")
    _add_macro(teacher_metrics["hd95_macro"], student_metrics["hd95_macro"], "hd95")

    ef_t = teacher_metrics.get("ef_mae", float("nan"))
    ef_s = student_metrics.get("ef_mae", float("nan"))
    ef_delta = ef_s - ef_t if not (np.isnan(ef_s) or np.isnan(ef_t)) else float("nan")
    rows.append({"class": "all", "metric": "ef_mae", "teacher": ef_t, "student": ef_s, "delta": ef_delta})

    df = pd.DataFrame(rows)

    csv_path = results_dir / "eval_summary.csv"
    df.to_csv(csv_path, index=False)

    xlsx_path = results_dir / "eval_summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="metrics", index=False)

    json_path = results_dir / "eval_metrics.json"
    with json_path.open("w") as fh:
        json.dump({"teacher": teacher_metrics, "student": student_metrics}, fh, indent=2)

    logger.info(f"Results saved to {results_dir}")
