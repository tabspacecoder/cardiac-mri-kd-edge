"""CLI for comparing teacher vs student segmentation metrics (Dice, HD95, EF MAE)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cinema.log import get_logger
from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
from src.evaluate import evaluate_model, export_results, print_comparison
from src.run_io import load_split_seed
from src.student import build_student
from src.student_unet import build_unet_student
from src.teacher import load_teacher

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate teacher vs student segmentation models (Dice, HD95, EF MAE)",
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
        "--architecture",
        type=str,
        default="convunetr",
        choices=["convunetr", "unet"],
        help="Student architecture the checkpoint was trained with: 'convunetr' "
             "(hybrid ViT-bottleneck student, src.student) or 'unet' (pure-CNN "
             "Setup V4 baseline, src.student_unet).",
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
        "--workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Which split to evaluate on. 'test' uses the held-out ACDC test set.",
    )
    parser.add_argument(
        "--no-hd95",
        action="store_true",
        help="Skip HD95 computation (slow for large 3-D volumes)",
    )
    parser.add_argument(
        "--no-ef",
        action="store_true",
        help="Skip ejection-fraction MAE computation",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, export eval_summary.csv/.xlsx and eval_metrics.json to "
             "<output-dir>/results/.",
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

    logger.info(f"Building student (architecture={args.architecture}, preset={args.preset})")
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
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(checkpoint["student_state_dict"])
    else:
        logger.warning("No checkpoint provided — evaluating an untrained (random-weight) student")

    student = student.to(device)

    primary_data_cfg = student_config.data.sax if args.view == View.SAX else student_config.data.lax
    patch_size = tuple(primary_data_cfg.patch_size)

    split_seed = load_split_seed(args.checkpoint)
    logger.info(f"Using split seed {split_seed} (recovered from run_config.json)")

    logger.info("Building DataLoader …")
    _, val_loader, test_loader = build_dataloader(
        dataset=[args.dataset],
        views=views,
        data_dir=args.data_dir,
        patch_size=patch_size,
        task=Task.SEGMENTATION,
        batch_size=1,
        workers=args.workers,
        seed=split_seed,
        force_download=False,
    )

    if args.split == "test":
        if test_loader is None:
            logger.warning(
                "No test split available for this dataset — falling back to val split. "
                "Only ACDC supports a held-out test set."
            )
        else:
            val_loader = test_loader

    view_str = str(args.view)
    num_classes = int(student_config.model.out_chans)

    logger.info("Evaluating teacher …")
    teacher_metrics = evaluate_model(
        teacher,
        val_loader,
        device,
        view=view_str,
        num_classes=num_classes,
        compute_hd95=not args.no_hd95,
        compute_ef=not args.no_ef,
    )

    logger.info("Evaluating student …")
    student_metrics = evaluate_model(
        student,
        val_loader,
        device,
        view=view_str,
        num_classes=num_classes,
        compute_hd95=not args.no_hd95,
        compute_ef=not args.no_ef,
    )

    print_comparison(teacher_metrics, student_metrics)

    if args.output_dir is not None:
        export_results(teacher_metrics, student_metrics, args.output_dir, num_classes=num_classes)


if __name__ == "__main__":
    main()
