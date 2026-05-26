"""Evaluation metrics for segmentation models: F1 and AUROC."""

from __future__ import annotations

import numpy as np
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
) -> dict[str, float | list[float]]:
    """Evaluate a segmentation model on the validation set.

    Computes per-class and macro-averaged F1 score and AUROC.

    Args:
        model: Model to evaluate (must accept image_dict and return logit_dict).
        val_loader: Validation DataLoader yielding (image_dict, label_dict).
        device: Device to run inference on.
        view: Primary view key used to extract logits/labels (e.g. "sax").
        num_classes: Number of segmentation classes.

    Returns:
        Dictionary with keys:
            - "f1_per_class": list of F1 per class
            - "f1_macro": macro-averaged F1 (excludes nan)
            - "auroc_per_class": list of AUROC per class
            - "auroc_macro": macro-averaged AUROC (excludes nan)
    """
    model.eval()

    # Accumulators (CPU, float16 for memory efficiency)
    all_probs: list[np.ndarray] = []   # (N, C) per batch, concatenated
    all_labels: list[np.ndarray] = []  # (N,)   per batch, concatenated

    # Per-class TP/FP/FN for F1
    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)

    with torch.no_grad():
        for image_dict, label_dict in tqdm(val_loader, desc=f"Evaluating ({view})", leave=False):
            image_dict = {k: v.to(device) for k, v in image_dict.items()}
            targets = label_dict[view].to(device)

            logits = model(image_dict)[view]

            # Squeeze singleton channel dim if present
            if targets.dim() == logits.dim():
                targets = targets.squeeze(1)

            probs = F.softmax(logits, dim=1)  # (B, C, *spatial)
            preds = torch.argmax(probs, dim=1)  # (B, *spatial)

            # Flatten spatial dims: (B, C, *spatial) → (N, C)
            b, c = probs.shape[:2]
            probs_flat = probs.reshape(b, c, -1).permute(0, 2, 1).reshape(-1, c)
            labels_flat = targets.reshape(-1)

            all_probs.append(probs_flat.cpu().to(torch.float16).numpy())
            all_labels.append(labels_flat.cpu().numpy().astype(np.int32))

            # Accumulate TP/FP/FN
            preds_np = preds.cpu().numpy().reshape(-1)
            labels_np = labels_flat.cpu().numpy().reshape(-1)
            for c_idx in range(num_classes):
                pred_c = preds_np == c_idx
                true_c = labels_np == c_idx
                tp[c_idx] += (pred_c & true_c).sum()
                fp[c_idx] += (pred_c & ~true_c).sum()
                fn[c_idx] += (~pred_c & true_c).sum()

    # F1 per class
    f1_per_class: list[float] = []
    for c_idx in range(num_classes):
        denom = 2 * tp[c_idx] + fp[c_idx] + fn[c_idx]
        f1 = (2 * tp[c_idx] / denom).item() if denom > 0 else float("nan")
        f1_per_class.append(f1)

    valid_f1 = [v for v in f1_per_class if not np.isnan(v)]
    f1_macro = float(np.mean(valid_f1)) if valid_f1 else float("nan")

    # AUROC per class (one-vs-rest)
    all_probs_np = np.concatenate(all_probs, axis=0).astype(np.float32)  # (N, C)
    all_labels_np = np.concatenate(all_labels, axis=0)                    # (N,)

    auroc_per_class: list[float] = []
    for c_idx in range(num_classes):
        scores = all_probs_np[:, c_idx]
        binary_labels = (all_labels_np == c_idx).astype(np.float32)
        auroc_per_class.append(_binary_auroc(scores, binary_labels))

    valid_auroc = [v for v in auroc_per_class if not np.isnan(v)]
    auroc_macro = float(np.mean(valid_auroc)) if valid_auroc else float("nan")

    return {
        "f1_per_class": f1_per_class,
        "f1_macro": f1_macro,
        "auroc_per_class": auroc_per_class,
        "auroc_macro": auroc_macro,
    }


def print_comparison(
    teacher_metrics: dict[str, float | list[float]],
    student_metrics: dict[str, float | list[float]],
    num_classes: int = 4,
) -> None:
    """Print a formatted comparison table of teacher vs student metrics.

    Args:
        teacher_metrics: Metrics dict from :func:`evaluate_model` for teacher.
        student_metrics: Metrics dict from :func:`evaluate_model` for student.
        num_classes: Number of segmentation classes.
    """
    col_w = 12

    def fmt(v: float) -> str:
        return f"{v:.4f}" if not np.isnan(v) else "  nan "

    header = f"{'Metric':<22} {'Teacher':>{col_w}} {'Student':>{col_w}} {'Delta':>{col_w}}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    # F1 per class
    f1_t = teacher_metrics["f1_per_class"]
    f1_s = student_metrics["f1_per_class"]
    for i in range(num_classes):
        name = f"F1  {CLASS_NAMES[i] if i < len(CLASS_NAMES) else i}"
        delta = f1_s[i] - f1_t[i] if not (np.isnan(f1_s[i]) or np.isnan(f1_t[i])) else float("nan")
        print(f"{name:<22} {fmt(f1_t[i]):>{col_w}} {fmt(f1_s[i]):>{col_w}} {fmt(delta):>{col_w}}")

    f1_t_mac = teacher_metrics["f1_macro"]
    f1_s_mac = student_metrics["f1_macro"]
    delta_mac = f1_s_mac - f1_t_mac if not (np.isnan(f1_s_mac) or np.isnan(f1_t_mac)) else float("nan")
    print(f"{'F1  Macro':<22} {fmt(f1_t_mac):>{col_w}} {fmt(f1_s_mac):>{col_w}} {fmt(delta_mac):>{col_w}}")

    print("-" * len(header))

    # AUROC per class
    auc_t = teacher_metrics["auroc_per_class"]
    auc_s = student_metrics["auroc_per_class"]
    for i in range(num_classes):
        name = f"AUROC {CLASS_NAMES[i] if i < len(CLASS_NAMES) else i}"
        delta = auc_s[i] - auc_t[i] if not (np.isnan(auc_s[i]) or np.isnan(auc_t[i])) else float("nan")
        print(f"{name:<22} {fmt(auc_t[i]):>{col_w}} {fmt(auc_s[i]):>{col_w}} {fmt(delta):>{col_w}}")

    auc_t_mac = teacher_metrics["auroc_macro"]
    auc_s_mac = student_metrics["auroc_macro"]
    delta_auc_mac = auc_s_mac - auc_t_mac if not (np.isnan(auc_s_mac) or np.isnan(auc_t_mac)) else float("nan")
    print(f"{'AUROC Macro':<22} {fmt(auc_t_mac):>{col_w}} {fmt(auc_s_mac):>{col_w}} {fmt(delta_auc_mac):>{col_w}}")

    print("=" * len(header) + "\n")
