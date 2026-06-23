"""Evaluation metrics for segmentation models: Dice (F1) and AUROC."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cinema.log import get_logger

logger = get_logger(__name__)

CLASS_NAMES = ["Background", "LV", "MYO", "RV"]


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute binary AUROC via the trapezoidal rule.

    Args:
        scores: Predicted probability scores, shape (N,).
        labels: Binary ground-truth labels, shape (N,).

    Returns:
        AUROC value in [0, 1], or nan if only one class present.
    """
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores)[::-1]
    labels_sorted = labels[order]

    tpr = np.concatenate([[0.0], np.cumsum(labels_sorted) / n_pos])
    fpr = np.concatenate([[0.0], np.cumsum(1 - labels_sorted) / n_neg])
    return float(np.trapezoid(tpr, fpr))


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    view: str,
    num_classes: int = 4,
    class_names: list[str] | None = None,
) -> dict[str, float | list[float]]:
    """Evaluate a segmentation model on the validation set.

    Computes per-class and macro-averaged Dice (F1) score and AUROC.

    Args:
        model: Model to evaluate (must accept image_dict and return logit_dict).
        val_loader: Validation DataLoader yielding (image_dict, label_dict).
        device: Device to run inference on.
        view: Primary view key used to extract logits/labels (e.g. "sax").
        num_classes: Number of segmentation classes.
        class_names: Class name labels for reporting. Defaults to CLASS_NAMES.

    Returns:
        Dictionary with keys:
            - "f1_per_class": list of Dice/F1 per class
            - "f1_macro": macro-averaged Dice (excludes nan)
            - "auroc_per_class": list of AUROC per class
            - "auroc_macro": macro-averaged AUROC (excludes nan)
            - "class_names": list of class name strings used
    """
    if class_names is None:
        class_names = (
            CLASS_NAMES[:num_classes]
            if num_classes <= len(CLASS_NAMES)
            else [str(i) for i in range(num_classes)]
        )

    model.eval()

    # Per-class TP/FP/FN for Dice/F1
    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)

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
                targets = targets.squeeze(1)

            probs = F.softmax(logits, dim=1)   # (B, C, *spatial)
            preds = torch.argmax(probs, dim=1) # (B, *spatial)

            # Single CPU transfer per batch; reused for both F1 and AUROC
            preds_np = preds.cpu().numpy().reshape(-1)
            labels_np = targets.cpu().numpy().reshape(-1).astype(np.int32)

            for c_idx in range(num_classes):
                pred_c = preds_np == c_idx
                true_c = labels_np == c_idx
                tp[c_idx] += (pred_c & true_c).sum()
                fp[c_idx] += (pred_c & ~true_c).sum()
                fn[c_idx] += (~pred_c & true_c).sum()

            b, c = probs.shape[:2]
            # float32 throughout — float16 loses ranking precision for AUROC
            probs_flat = (
                probs.reshape(b, c, -1).permute(0, 2, 1).reshape(-1, c)
                .cpu().numpy().astype(np.float32)
            )
            for c_idx in range(num_classes):
                auroc_scores[c_idx].append(probs_flat[:, c_idx])
                auroc_labels[c_idx].append((labels_np == c_idx).astype(np.float32))

    # Dice / F1 per class
    f1_per_class: list[float] = []
    for c_idx in range(num_classes):
        denom = 2 * tp[c_idx] + fp[c_idx] + fn[c_idx]
        f1_per_class.append(float(2 * tp[c_idx] / denom) if denom > 0 else float("nan"))

    valid_f1 = [v for v in f1_per_class if not np.isnan(v)]
    f1_macro = float(np.mean(valid_f1)) if valid_f1 else float("nan")

    # AUROC per class (one-vs-rest)
    auroc_per_class: list[float] = []
    for c_idx in range(num_classes):
        scores = np.concatenate(auroc_scores[c_idx])
        labels = np.concatenate(auroc_labels[c_idx])
        auroc_per_class.append(_binary_auroc(scores, labels))

    valid_auroc = [v for v in auroc_per_class if not np.isnan(v)]
    auroc_macro = float(np.mean(valid_auroc)) if valid_auroc else float("nan")

    return {
        "f1_per_class": f1_per_class,
        "f1_macro": f1_macro,
        "auroc_per_class": auroc_per_class,
        "auroc_macro": auroc_macro,
        "class_names": class_names,
    }


def export_results(
    teacher_metrics: dict[str, float | list[float]],
    student_metrics: dict[str, float | list[float]],
    output_dir: Path | str,
) -> None:
    """Export evaluation results to ``{output_dir}/results/``.

    Writes two files:
        - ``eval_summary.csv``  — human-readable per-class comparison table
        - ``eval_metrics.json`` — full machine-readable metrics for downstream use

    Args:
        teacher_metrics: Metrics dict from :func:`evaluate_model` for teacher.
        student_metrics: Metrics dict from :func:`evaluate_model` for student.
        output_dir: Base output directory; a ``results/`` subfolder is created.
    """
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    class_names: list[str] = student_metrics.get("class_names", CLASS_NAMES)
    num_classes = len(class_names)

    f1_t = teacher_metrics["f1_per_class"]
    f1_s = student_metrics["f1_per_class"]
    auc_t = teacher_metrics["auroc_per_class"]
    auc_s = student_metrics["auroc_per_class"]

    rows: list[dict] = []
    for i, name in enumerate(class_names):
        f1_delta = (
            f1_s[i] - f1_t[i]
            if not (np.isnan(f1_s[i]) or np.isnan(f1_t[i]))
            else float("nan")
        )
        auc_delta = (
            auc_s[i] - auc_t[i]
            if not (np.isnan(auc_s[i]) or np.isnan(auc_t[i]))
            else float("nan")
        )
        rows.append({
            "class": name,
            "metric": "dice_f1",
            "teacher": round(f1_t[i], 4),
            "student": round(f1_s[i], 4),
            "delta": round(f1_delta, 4),
        })
        rows.append({
            "class": name,
            "metric": "auroc",
            "teacher": round(auc_t[i], 4),
            "student": round(auc_s[i], 4),
            "delta": round(auc_delta, 4),
        })

    f1_t_mac = teacher_metrics["f1_macro"]
    f1_s_mac = student_metrics["f1_macro"]
    f1_mac_delta = (
        f1_s_mac - f1_t_mac
        if not (np.isnan(f1_s_mac) or np.isnan(f1_t_mac))
        else float("nan")
    )
    rows.append({
        "class": "macro",
        "metric": "dice_f1",
        "teacher": round(f1_t_mac, 4),
        "student": round(f1_s_mac, 4),
        "delta": round(f1_mac_delta, 4),
    })

    auc_t_mac = teacher_metrics["auroc_macro"]
    auc_s_mac = student_metrics["auroc_macro"]
    auc_mac_delta = (
        auc_s_mac - auc_t_mac
        if not (np.isnan(auc_s_mac) or np.isnan(auc_t_mac))
        else float("nan")
    )
    rows.append({
        "class": "macro",
        "metric": "auroc",
        "teacher": round(auc_t_mac, 4),
        "student": round(auc_s_mac, 4),
        "delta": round(auc_mac_delta, 4),
    })

    csv_path = results_dir / "eval_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Evaluation summary saved to %s", csv_path)

    json_path = results_dir / "eval_metrics.json"
    json_path.write_text(json.dumps(
        {"teacher": teacher_metrics, "student": student_metrics},
        indent=2,
    ))
    logger.info("Evaluation metrics saved to %s", json_path)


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

    header = f"{'Metric':<22} {'Teacher':>{col_w}} {'Student':>{col_w}} {'Delta':>{col_w}}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    f1_t = teacher_metrics["f1_per_class"]
    f1_s = student_metrics["f1_per_class"]
    for i in range(num_classes):
        name = f"F1  {class_names[i] if i < len(class_names) else i}"
        delta = f1_s[i] - f1_t[i] if not (np.isnan(f1_s[i]) or np.isnan(f1_t[i])) else float("nan")
        print(f"{name:<22} {fmt(f1_t[i]):>{col_w}} {fmt(f1_s[i]):>{col_w}} {fmt(delta):>{col_w}}")

    f1_t_mac = teacher_metrics["f1_macro"]
    f1_s_mac = student_metrics["f1_macro"]
    delta_mac = f1_s_mac - f1_t_mac if not (np.isnan(f1_s_mac) or np.isnan(f1_t_mac)) else float("nan")
    print(f"{'F1  Macro':<22} {fmt(f1_t_mac):>{col_w}} {fmt(f1_s_mac):>{col_w}} {fmt(delta_mac):>{col_w}}")

    print("-" * len(header))

    auc_t = teacher_metrics["auroc_per_class"]
    auc_s = student_metrics["auroc_per_class"]
    for i in range(num_classes):
        name = f"AUROC {class_names[i] if i < len(class_names) else i}"
        delta = auc_s[i] - auc_t[i] if not (np.isnan(auc_s[i]) or np.isnan(auc_t[i])) else float("nan")
        print(f"{name:<22} {fmt(auc_t[i]):>{col_w}} {fmt(auc_s[i]):>{col_w}} {fmt(delta):>{col_w}}")

    auc_t_mac = teacher_metrics["auroc_macro"]
    auc_s_mac = student_metrics["auroc_macro"]
    delta_auc_mac = auc_s_mac - auc_t_mac if not (np.isnan(auc_s_mac) or np.isnan(auc_t_mac)) else float("nan")
    print(f"{'AUROC Macro':<22} {fmt(auc_t_mac):>{col_w}} {fmt(auc_s_mac):>{col_w}} {fmt(delta_auc_mac):>{col_w}}")

    print("=" * len(header) + "\n")

    return {"teacher": teacher_metrics, "student": student_metrics}
