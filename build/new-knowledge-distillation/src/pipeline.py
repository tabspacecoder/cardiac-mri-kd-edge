"""Top-level knowledge distillation pipeline."""

import torch
from cinema.log import get_logger

from src.args import RunConfig
from src.constants import Datasets, Task
from src.datasets import build_dataloader
from src.student import build_student
from src.teacher import load_teacher
from src.trainer import HybridDistillationTrainer

logger = get_logger(__name__)


def run(config: RunConfig) -> None:
    """Execute the full knowledge distillation pipeline.

    Steps:
        1. Load a frozen teacher from HuggingFace.
        2. Build a smaller student derived from the teacher config.
        3. Construct train/val DataLoaders.
        4. Run distillation training via :class:`~src.trainer.HybridDistillationTrainer`.

    Args:
        config: Typed run configuration (see :class:`~src.args.RunConfig`).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Teacher and student architecture derive from the primary (first) dataset.
    # For landmark tasks the dataset key is always "landmark"; the teacher
    # config is fetched by view, not by dataset name.
    dataset_key: Datasets = config.dataset[0]
    if config.task == Task.LANDMARK_HEATMAP:
        dataset_key = Datasets.LANDMARK

    primary_view = config.views[0]
    logger.info(
        f"Loading teacher: task={config.task}, dataset={dataset_key}, "
        f"view={primary_view}, seed={config.seed}"
    )
    teacher = load_teacher(dataset_key, primary_view, task=config.task, seed=config.seed)

    logger.info(f"Building student (preset={config.preset})")
    student, student_config = build_student(
        dataset=dataset_key,
        views=config.views,
        preset=config.preset,
        task=config.task,
    )

    # Extract spatial / channel dims from the student config.
    # Segmentation: data.sax (3-D).  Landmark: data.lax (2-D).
    if config.task == Task.SEGMENTATION:
        primary_data_cfg = student_config.data.sax
    else:
        primary_data_cfg = student_config.data.lax

    patch_size = tuple(primary_data_cfg.patch_size)

    logger.info("Building data loaders …")
    train_loader, val_loader = build_dataloader(
        dataset=config.dataset,
        views=config.views,
        data_dir=config.data_dir,
        patch_size=patch_size,
        task=config.task,
        batch_size=config.batch_size,
        workers=config.workers,
        force_download=config.download,
    )

    trainer = HybridDistillationTrainer(teacher=teacher, student=student, config=config, device=device)
    trainer.fit(train_loader, val_loader)
