"""CLI for measuring inference latency: teacher vs student."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cinema.log import get_logger
from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
from src.run_io import load_split_seed
from src.student import build_student
from src.student_unet import build_unet_student
from src.teacher import load_teacher
from src.timing import export_timing_results, print_timing_comparison, profile_inference, time_inference

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Measure inference latency for teacher vs student models",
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
        "--task",
        type=Task,
        default=Task.SEGMENTATION,
        choices=list(Task),
        help="Task type (segmentation or landmark_heatmap)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to student checkpoint (.pt). If omitted, times an untrained student.",
    )
    parser.add_argument(
        "--skip-teacher",
        action="store_true",
        help="Skip loading/timing the teacher model — only time the student. "
             "Useful on constrained hardware (e.g. Raspberry Pi) where the "
             "large teacher isn't needed for a student-only latency check.",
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
        default=1,
        help="Batch size for timing (1 gives true per-sample latency)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Number of warm-up batches before timing starts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, export timing_summary.csv and .xlsx to <output-dir>/results/",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Run torch.profiler after timing and print per-op breakdown",
    )
    parser.add_argument(
        "--n-profile-batches",
        type=int,
        default=10,
        help="Number of batches to profile (profiling adds overhead, keep low)",
    )
    parser.add_argument(
        "--export-trace",
        type=Path,
        default=None,
        help="If set, write a Chrome trace JSON to this path (open with chrome://tracing)",
    )
    return parser.parse_args()


def main() -> None:
    """Load teacher and student, time both on the validation set, and report."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    views = [args.view]

    teacher = None
    if not args.skip_teacher:
        logger.info(f"Loading teacher (dataset={args.dataset}, view={args.view}, seed={args.seed})")
        teacher = load_teacher(args.dataset, args.view, task=args.task, seed=args.seed)
        teacher = teacher.to(device)
    else:
        logger.info("Skipping teacher — timing student only")

    logger.info(f"Building student (architecture={args.architecture}, preset={args.preset})")
    if args.architecture == "unet":
        student, student_config = build_unet_student(
            dataset=args.dataset,
            views=views,
            preset=args.preset,
            task=args.task,
        )
    else:
        student, student_config = build_student(
            dataset=args.dataset,
            views=views,
            preset=args.preset,
            task=args.task,
        )

    if args.checkpoint is not None:
        logger.info(f"Loading student weights from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(checkpoint["student_state_dict"])
    else:
        logger.warning("No checkpoint provided — timing an untrained (random-weight) student")

    student = student.to(device)

    primary_data_cfg = student_config.data.sax if args.view == View.SAX else student_config.data.lax
    patch_size = tuple(primary_data_cfg.patch_size)

    split_seed = load_split_seed(args.checkpoint)
    logger.info(f"Using split seed {split_seed} (recovered from run_config.json)")

    logger.info("Building validation DataLoader …")
    _, val_loader, _ = build_dataloader(
        dataset=[args.dataset],
        views=views,
        data_dir=args.data_dir,
        patch_size=patch_size,
        task=args.task,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=split_seed,
        force_download=False,
    )

    view_str = str(args.view)

    if teacher is not None:
        logger.info(f"Timing teacher ({args.n_warmup} warm-up batches) …")
        teacher_timing = time_inference(
            teacher, val_loader, device, view=view_str, n_warmup=args.n_warmup
        )
    else:
        # Placeholder so export_timing_results (which expects both dicts) still works.
        teacher_timing = {
            "mean_ms": float("nan"), "std_ms": float("nan"), "median_ms": float("nan"),
            "p95_ms": float("nan"), "min_ms": float("nan"), "max_ms": float("nan"),
            "n_samples": 0.0, "total_ms": float("nan"),
        }

    logger.info("Timing student …")
    student_timing = time_inference(
        student, val_loader, device, view=view_str, n_warmup=args.n_warmup
    )

    if teacher is not None:
        print_timing_comparison(teacher_timing, student_timing)
    else:
        print("\nStudent-only timing (teacher skipped):")
        for key, label in [
            ("mean_ms", "Mean latency"), ("std_ms", "Std deviation"),
            ("median_ms", "Median latency"), ("p95_ms", "P95 latency"),
            ("min_ms", "Min latency"), ("max_ms", "Max latency"),
        ]:
            print(f"  {label:<20} {student_timing[key]:.3f} ms")
        print(f"  {'N samples':<20} {int(student_timing['n_samples'])}")
        print()

    if args.output_dir is not None:
        export_timing_results(
            teacher_timing,
            student_timing,
            args.output_dir,
            device=str(device),
        )

    if args.profile:
        if teacher is not None:
            logger.info("Profiling teacher …")
            teacher_df = profile_inference(
                teacher,
                val_loader,
                device,
                view=view_str,
                n_warmup=args.n_warmup,
                n_profile_batches=args.n_profile_batches,
                export_trace=args.export_trace,
            )
            print("\n=== Teacher per-op profile (top 20) ===")
            print(teacher_df.head(20).to_string(index=False))

        logger.info("Profiling student …")
        student_df = profile_inference(
            student,
            val_loader,
            device,
            view=view_str,
            n_warmup=args.n_warmup,
            n_profile_batches=args.n_profile_batches,
        )
        print("\n=== Student per-op profile (top 20) ===")
        print(student_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
