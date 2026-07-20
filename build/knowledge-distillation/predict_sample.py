"""Run a single teacher or student model on one ACDC test patient and save
its image/ground-truth/prediction to a .npz file for later visualisation.

This is the building block for output comparisons between the teacher and
the distilled students: run this script once per model (teacher locally,
tiny/small student on whatever device you actually want the prediction
from — e.g. the Raspberry Pi, by SSHing in and running it there), each time
with the same ``--split-seed`` and ``--patient-index``, so every model sees
the exact same held-out patient. ``make_gif.py`` then turns each saved
``.npz`` into a slice-by-slice comparison GIF.

Usage:
    # Teacher, run locally
    uv run python predict_sample.py --model teacher --dataset acdc \\
        --seed 0 --split-seed 42 --output-dir ./output/gif_compare/teacher

    # Student, run wherever you want the prediction measured from
    # (e.g. over SSH on a Raspberry Pi with the checkpoint already on it)
    uv run python predict_sample.py --model student --preset tiny \\
        --checkpoint output/experiments/run_model2_acdc_tiny_runseed42/best_model.pt \\
        --split-seed 42 --output-dir output/gif_compare/tiny
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from cinema.log import get_logger

from src.constants import Datasets, Task, View
from src.datasets import build_dataloader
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
        description="Run one model on a single ACDC test patient and save image/label/prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=["teacher", "student"],
        required=True,
        help="Which model to run — the frozen teacher, or a distilled student checkpoint",
    )
    parser.add_argument("--dataset", type=Datasets, default=Datasets.ACDC, choices=list(Datasets))
    parser.add_argument("--view", type=View, default=View.SAX, choices=list(View))
    parser.add_argument("--task", type=Task, default=Task.SEGMENTATION, choices=list(Task))
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Teacher checkpoint seed (only used when --model teacher)",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default="convunetr",
        choices=["convunetr", "unet"],
        help="Student architecture the checkpoint was trained with (only used "
             "when --model student): 'convunetr' (hybrid ViT-bottleneck "
             "student, src.student) or 'unet' (pure-CNN Setup V4 baseline, "
             "src.student_unet).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="tiny",
        choices=["tiny", "small"],
        help="Student size preset (only used when --model student)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to student checkpoint (.pt) — required when --model student",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        required=True,
        help="RNG seed for the ACDC train/val/test split. Pass the SAME value for every "
             "model you're comparing (teacher and every student) so they all evaluate on "
             "the identical held-out patient.",
    )
    parser.add_argument(
        "--patient-index",
        type=int,
        default=0,
        help="Index into the held-out test set (0 = first patient)",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write sample.npz (image, label, pred arrays) to",
    )
    return parser.parse_args()


def main() -> None:
    """Load one model, run it on one held-out ACDC patient, and save the result."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    views = [args.view]
    view_str = str(args.view)

    # Patch size is shared between teacher and student by design (see doc.tex,
    # Section "Teacher and Student Architectures") — build a student config
    # regardless of --model to read it, matching evaluate.py/time_inference.py.
    if args.architecture == "unet":
        student, student_config = build_unet_student(
            dataset=args.dataset, views=views, preset=args.preset, task=args.task
        )
    else:
        student, student_config = build_student(
            dataset=args.dataset, views=views, preset=args.preset, task=args.task
        )
    primary_data_cfg = (
        student_config.data.sax if args.view == View.SAX else student_config.data.lax
    )
    patch_size = tuple(primary_data_cfg.patch_size)

    if args.model == "teacher":
        logger.info(f"Loading teacher (dataset={args.dataset}, view={args.view}, seed={args.seed})")
        model = load_teacher(args.dataset, args.view, task=args.task, seed=args.seed).to(device)
        model_label = f"teacher_seed{args.seed}"
    else:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --model student")
        logger.info(f"Loading student weights from {args.checkpoint} (preset={args.preset})")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(checkpoint["student_state_dict"])
        model = student.to(device)
        model_label = f"student_{args.preset}"

    model.eval()

    logger.info(f"Building ACDC held-out test split (split_seed={args.split_seed}) …")
    _, val_loader, test_loader = build_dataloader(
        dataset=[args.dataset],
        views=views,
        data_dir=args.data_dir,
        patch_size=patch_size,
        task=args.task,
        batch_size=1,
        workers=0,
        seed=args.split_seed,
        force_download=False,
    )
    if test_loader is not None:
        sample_loader = test_loader
        split_name = "held-out test"
    else:
        # M&Ms/M&Ms2/Landmark only provide fixed pre-defined train/val splits
        # (no separate test set) — fall back to val. This is safe here with
        # zero leakage risk specifically because these datasets were never
        # touched during training at all for an ACDC-only-trained model; the
        # train-vs-val distinction only matters when the model was actually
        # trained on this same dataset.
        sample_loader = val_loader
        split_name = "validation (no dedicated test split for this dataset)"
        logger.warning(
            f"dataset={args.dataset} has no held-out test split — using the "
            "validation split instead. Only sound to compare against a model "
            "that was never trained on this dataset at all."
        )

    image_dict = label_dict = None
    it = iter(sample_loader)
    for i in range(args.patient_index + 1):
        try:
            image_dict, label_dict = next(it)
        except StopIteration:
            raise IndexError(
                f"--patient-index {args.patient_index} is out of range for the "
                f"{i} patients in this {split_name} split."
            ) from None

    image_dict = {k: v.to(device) for k, v in image_dict.items()}
    with torch.no_grad():
        logits = model(image_dict)[view_str]

    label = label_dict[view_str]
    if label.dim() == logits.dim():
        label = label.squeeze(1)
    pred = torch.argmax(logits, dim=1)

    # Drop batch (dim 0) and channel (dim 1, image only) — leaves the raw
    # spatial volume for every array so make_gif.py can slice through it.
    image_np = image_dict[view_str][0, 0].cpu().numpy()
    label_np = label[0].cpu().numpy()
    pred_np = pred[0].cpu().numpy()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sample.npz"
    np.savez(
        out_path,
        image=image_np,
        label=label_np,
        pred=pred_np,
        model=model_label,
        split_seed=args.split_seed,
        patient_index=args.patient_index,
    )
    logger.info(f"Saved {model_label} prediction to {out_path}")


if __name__ == "__main__":
    main()
