"""Argument parsing and typed config for the knowledge distillation pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.constants import Datasets, Task, View


@dataclass
class RunConfig:
    """Typed configuration for a distillation run.

    All fields correspond directly to CLI arguments parsed by :func:`parse_args`.
    """

    # ---- Dataset ----
    dataset: list[Datasets]
    task: Task
    views: list[View]
    seed: int
    run_seed: int
    data_dir: Path | None
    download: bool

    # ---- Student ----
    preset: str

    # ---- Training ----
    epochs: int
    batch_size: int
    lr: float
    workers: int
    eval_interval: int
    no_distill: bool

    # ---- Loss weights ----
    alpha_skip: float
    alpha_block: float
    alpha_attn: float
    alpha_resp: float
    alpha_task: float
    temperature: float

    # ---- I/O ----
    output_dir: Path


def parse_args() -> RunConfig:
    """Parse command-line arguments and return a typed :class:`RunConfig`.

    Returns:
        Populated RunConfig instance.
    """
    parser = argparse.ArgumentParser(
        description="Knowledge Distillation for CineMA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Dataset ----
    parser.add_argument(
        "--dataset",
        nargs="+",
        type=Datasets,
        default=[Datasets.ACDC],
        choices=list(Datasets),
        help="One or more datasets for training (e.g. --dataset acdc mnms)",
    )
    parser.add_argument(
        "--task",
        type=Task,
        default=Task.SEGMENTATION,
        choices=list(Task),
        help="Distillation task type",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        type=View,
        default=[View.SAX],
        choices=list(View),
        help="Views to distil. Segmentation: sax/lax_4c. Landmark: lax_2c/lax_4c.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Teacher model seed (selects which fine-tuned checkpoint to load)",
    )
    parser.add_argument(
        "--run-seed",
        type=int,
        default=42,
        help="Global RNG seed for training (Python/NumPy/PyTorch). "
             "Controls data splits and weight initialisation.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root directory for pre-processed NIfTI files. "
             "If omitted, data is downloaded from HuggingFace.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Force re-download of datasets even if already cached",
    )

    # ---- Student preset ----
    parser.add_argument(
        "--preset",
        type=str,
        default="tiny",
        choices=["tiny", "small"],
        help="Student model size preset",
    )

    # ---- Training ----
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak learning rate",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=5,
        help="Run validation every N epochs",
    )
    parser.add_argument(
        "--no-distill",
        action="store_true",
        help="Disable all KD losses and train with task loss only (baseline mode)",
    )

    # ---- Loss weights ----
    parser.add_argument(
        "--alpha-skip",
        type=float,
        default=0.5,
        help="Weight for skip-connection distillation loss",
    )
    parser.add_argument(
        "--alpha-block",
        type=float,
        default=0.0,
        help="Weight for per-block transformer feature distillation loss. "
             "Disabled by default (0.0); set >0 to enable.",
    )
    parser.add_argument(
        "--alpha-attn",
        type=float,
        default=0.0,
        help="Weight for attention map distillation loss. Disabled by default "
             "(0.0): enabling it monkey-patches Attention.forward to recompute "
             "the full Q.K matrix on every step for both models, roughly "
             "doubling encoder cost — very slow against a large ViT teacher on "
             "3D SAX volumes. Set >0 only if you specifically need "
             "attention-map distillation.",
    )
    parser.add_argument(
        "--alpha-resp",
        type=float,
        default=1.0,
        help="Weight for response (logit) distillation loss",
    )
    parser.add_argument(
        "--alpha-task",
        type=float,
        default=1.0,
        help="Weight for task (CE + Dice) loss against ground-truth labels",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=4.0,
        help="Temperature for response distillation (softens logits)",
    )

    # ---- I/O ----
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output"),
        help="Directory to save student weights, config, and training logs",
    )

    ns = parser.parse_args()
    return RunConfig(
        dataset=ns.dataset,
        task=ns.task,
        views=ns.views,
        seed=ns.seed,
        run_seed=ns.run_seed,
        data_dir=ns.data_dir,
        download=ns.download,
        preset=ns.preset,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        lr=ns.lr,
        workers=ns.workers,
        eval_interval=ns.eval_interval,
        no_distill=ns.no_distill,
        alpha_skip=ns.alpha_skip,
        alpha_block=ns.alpha_block,
        alpha_attn=ns.alpha_attn,
        alpha_resp=ns.alpha_resp,
        alpha_task=ns.alpha_task,
        temperature=ns.temperature,
        output_dir=ns.output_dir,
    )
