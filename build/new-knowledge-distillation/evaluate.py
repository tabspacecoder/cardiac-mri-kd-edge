"""CLI for comparing teacher vs student segmentation metrics (F1, AUROC)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cinema.log import get_logger
from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
from src.evaluate import evaluate_model, print_comparison
from src.student import build_student
from src.teacher import load_teacher

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate teacher vs student segmentation models (F1, AUROC)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Datasets,
        default=Datasets.ACDC,
        choices=list(Datasets),
    )
    parser.add_argument(
        "--view",
        type=View,
        default=View.SAX,
        choices=list(View),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Teacher checkpoint seed",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="tiny",
        choices=["tiny", "small"],
        help="Student size preset",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to student checkpoint (.pt). If omitted, evaluates an untrained student.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root dir for pre-processed NIfTI files. Downloads from HF if omitted.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )
    return parser.parse_args()


def main() -> None:
    """Load teacher and student, evaluate both, and print comparison."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    views = [args.view]

    logger.info(f"Loading teacher (dataset={args.dataset}, view={args.view}, seed={args.seed})")
    teacher = load_teacher(args.dataset, args.view, task=Task.SEGMENTATION, seed=args.seed)
    teacher = teacher.to(device)

    logger.info(f"Building student (preset={args.preset})")
    student, student_config = build_student(
        dataset=args.dataset,
        views=views,
        preset=args.preset,
        task=Task.SEGMENTATION,
    )

    if args.checkpoint is not None:
        logger.info(f"Loading student weights from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(checkpoint["student_state_dict"])
    else:
        logger.warning("No checkpoint provided — evaluating an untrained (random-weight) student")

    student = student.to(device)

    primary_data_cfg = student_config.data.sax if args.view == View.SAX else student_config.data.lax
    patch_size = tuple(primary_data_cfg.patch_size)

    logger.info("Building validation DataLoader …")
    _, val_loader = build_dataloader(
        dataset=[args.dataset],
        views=views,
        data_dir=args.data_dir,
        patch_size=patch_size,
        task=Task.SEGMENTATION,
        batch_size=args.batch_size,
        workers=args.workers,
        force_download=False,
    )

    view_str = str(args.view)  # View is StrEnum, str() returns the value e.g. "sax"

    logger.info("Evaluating teacher …")
    teacher_metrics = evaluate_model(teacher, val_loader, device, view=view_str)

    logger.info("Evaluating student …")
    student_metrics = evaluate_model(student, val_loader, device, view=view_str)

    print_comparison(teacher_metrics, student_metrics)


if __name__ == "__main__":
    main()
