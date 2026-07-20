"""Top-level knowledge distillation pipeline."""

from __future__ import annotations

import torch
from cinema.log import get_logger

from src.args import RunConfig
from src.constants import Datasets, Task
from src.datasets import build_dataloader, build_multi_teacher_dataloaders
from src.run_io import EpochLogger, dump_config
from src.seeds import set_global_seeds
from src.student import build_student
from src.student_unet import build_unet_student
from src.teacher import load_teacher
from src.trainer import HybridDistillationTrainer

logger = get_logger(__name__)


def run(config: RunConfig) -> None:
    """Execute the full knowledge distillation pipeline.

    Steps:
        1. Set global seeds for reproducibility.
        2. Serialise the resolved :class:`~src.args.RunConfig` to disk.
        3. Load a frozen teacher from HuggingFace — one per dataset when
           ``config.dataset`` has more than one entry ("combined" training),
           since a single teacher fine-tuned for one dataset is
           architecturally wrong to distil against images from another.
        4. Build a smaller student derived from the (first dataset's)
           teacher config.
        5. Construct train/val DataLoaders — per-dataset train loaders in
           multi-teacher mode, so batches stay single-dataset and the
           matching teacher can be selected per batch.
        6. Run distillation training via
           :class:`~src.trainer.HybridDistillationTrainer`.

    Args:
        config: Typed run configuration (see :class:`~src.args.RunConfig`).
    """
    set_global_seeds(config.run_seed)
    logger.info(f"Global seed set to {config.run_seed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, config.output_dir)

    is_multi_dataset = len(config.dataset) > 1 and config.task != Task.LANDMARK_HEATMAP

    dataset_key: Datasets = config.dataset[0]
    if config.task == Task.LANDMARK_HEATMAP:
        dataset_key = Datasets.LANDMARK

    primary_view = config.views[0]

    if is_multi_dataset:
        logger.info(
            f"Combined multi-dataset training on {config.dataset} — "
            f"loading one teacher per dataset (view={primary_view}, seed={config.seed})"
        )
        teacher = {
            ds: load_teacher(ds, primary_view, task=config.task, seed=config.seed)
            for ds in config.dataset
        }
    else:
        logger.info(
            f"Loading teacher: task={config.task}, dataset={dataset_key}, "
            f"view={primary_view}, seed={config.seed}"
        )
        teacher = load_teacher(dataset_key, primary_view, task=config.task, seed=config.seed)

    logger.info(f"Building student (architecture={config.architecture}, preset={config.preset})")
    if config.architecture == "unet":
        student, student_config = build_unet_student(
            dataset=dataset_key,
            views=config.views,
            preset=config.preset,
            task=config.task,
        )
    else:
        student, student_config = build_student(
            dataset=dataset_key,
            views=config.views,
            preset=config.preset,
            task=config.task,
        )

    primary_data_cfg = (
        student_config.data.sax if config.task == Task.SEGMENTATION else student_config.data.lax
    )
    patch_size = tuple(primary_data_cfg.patch_size)

    logger.info("Building data loaders …")
    if is_multi_dataset:
        train_loader, val_loader = build_multi_teacher_dataloaders(
            datasets=config.dataset,
            views=config.views,
            data_dir=config.data_dir,
            patch_size=patch_size,
            task=config.task,
            batch_size=config.batch_size,
            workers=config.workers,
            seed=config.run_seed,
            force_download=config.download,
        )
    else:
        train_loader, val_loader, _ = build_dataloader(
            dataset=config.dataset,
            views=config.views,
            data_dir=config.data_dir,
            patch_size=patch_size,
            task=config.task,
            batch_size=config.batch_size,
            workers=config.workers,
            seed=config.run_seed,
            force_download=config.download,
        )

    epoch_logger = EpochLogger(config.output_dir)
    trainer = HybridDistillationTrainer(
        teacher=teacher,
        student=student,
        config=config,
        device=device,
        lazy_teacher_loading=config.lazy_teachers,
    )
    try:
        trainer.fit(train_loader, val_loader, epoch_logger=epoch_logger)
    finally:
        epoch_logger.close()
