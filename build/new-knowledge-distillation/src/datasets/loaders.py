"""Dataset and DataLoader construction for knowledge distillation."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from cinema.log import get_logger
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.constants import Datasets, Task

from .acdc_dataset import ACDCDataset
from .download import download_acdc, download_landmark, download_mnms, download_mnms2
from .landmark_dataset import LandmarkDataset
from .mnms2_dataset import MnMs2Dataset
from .mnms_dataset import MnMsDataset

logger = get_logger(__name__)


def _resolve_root(
    dataset: Datasets,
    data_dir: str | Path | None,
    is_multi: bool,
    download_fn: Callable[[bool], Path],
    force_download: bool = False,
) -> Path:
    """Return the local dataset root directory.

    For a single-dataset run, ``data_dir`` is used directly (or auto-downloaded).
    For a multi-dataset run, ``data_dir`` is treated as a parent containing
    per-dataset sub-directories whose names match the ``Datasets`` enum values.

    Args:
        dataset: Dataset enum member.
        data_dir: Explicit root path, or None to auto-download.
        is_multi: True when building as part of a multi-dataset run.
        download_fn: Callable that downloads the dataset and returns its root.
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the dataset root.
    """
    if data_dir is None:
        return download_fn(force_download=force_download)
    root = Path(data_dir)
    if is_multi:
        root = root / dataset.value
    return root


def _build_acdc_datasets(
    data_dir: str | Path | None,
    patch_size: tuple[int, int, int],
    val_fraction: float,
    seed: int,
    is_multi: bool,
    force_download: bool = False,
) -> tuple[Dataset, Dataset]:
    """Build ACDC train/val Datasets for SAX segmentation.

    Args:
        data_dir: Local root or None to auto-download.
        patch_size: Spatial padding size (H, W, D).
        val_fraction: Fraction of patients reserved for validation.
        seed: RNG seed for the stratified train/val split.
        is_multi: True when part of a multi-dataset build.
        force_download: If True, re-download even if already cached.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    root = _resolve_root(Datasets.ACDC, data_dir, is_multi, download_acdc, force_download)

    meta_df = pd.read_csv(root / "train.csv")
    rng = np.random.default_rng(seed)
    val_pids = (
        meta_df.groupby("pathology")
        .apply(
            lambda g: g.sample(
                max(1, int(len(g) * val_fraction)),
                random_state=int(rng.integers(1 << 31)),
            ),
            include_groups=False,
        )["pid"]
        .tolist()
    )
    train_df = meta_df[~meta_df["pid"].isin(val_pids)]
    val_df = meta_df[meta_df["pid"].isin(val_pids)]

    train_data = root / "train"
    train_ds = ACDCDataset(train_data, train_df, patch_size)
    val_ds = ACDCDataset(train_data, val_df, patch_size)
    logger.info(f"ACDC — {len(train_ds)} train, {len(val_ds)} val samples")
    return train_ds, val_ds


def _build_mnms_datasets(
    data_dir: str | Path | None,
    patch_size: tuple[int, int, int],
    is_multi: bool,
    force_download: bool = False,
) -> tuple[Dataset, Dataset]:
    """Build M&Ms train/val Datasets for SAX segmentation.

    Expects pre-split ``train_metadata.csv`` / ``val_metadata.csv`` under root,
    with ``train/`` and ``val/`` sub-directories.

    Args:
        data_dir: Local root or None to auto-download.
        patch_size: Spatial padding size (H, W, D).
        is_multi: True when part of a multi-dataset build.
        force_download: If True, re-download even if already cached.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    root = _resolve_root(Datasets.MNMS, data_dir, is_multi, download_mnms, force_download)

    train_df = pd.read_csv(root / "train_metadata.csv", dtype={"pid": str})
    val_df = pd.read_csv(root / "val_metadata.csv", dtype={"pid": str})

    train_ds = MnMsDataset(root / "train", train_df, patch_size)
    val_ds = MnMsDataset(root / "val", val_df, patch_size)
    logger.info(f"M&Ms — {len(train_ds)} train, {len(val_ds)} val samples")
    return train_ds, val_ds


def _build_mnms2_datasets(
    views: list[str],
    data_dir: str | Path | None,
    patch_size: tuple[int, ...],
    is_multi: bool,
    force_download: bool = False,
) -> tuple[Dataset, Dataset]:
    """Build M&Ms2 train/val Datasets for SAX and/or LAX_4C segmentation.

    Expects pre-split ``train_metadata.csv`` / ``val_metadata.csv`` under root,
    with ``train/`` and ``val/`` sub-directories.

    Args:
        views: Views to load (subset of ``["sax", "lax_4c"]``).
        data_dir: Local root or None to auto-download.
        patch_size: SAX spatial patch size (H, W, D); LAX size is inferred as
            the first two elements.
        is_multi: True when part of a multi-dataset build.
        force_download: If True, re-download even if already cached.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    root = _resolve_root(Datasets.MNMS2, data_dir, is_multi, download_mnms2, force_download)

    train_df = pd.read_csv(root / "train_metadata.csv", dtype={"pid": str})
    val_df = pd.read_csv(root / "val_metadata.csv", dtype={"pid": str})

    patch_size_sax = patch_size[:3] if "sax" in views else None
    patch_size_lax = patch_size[:2] if "lax_4c" in views else None

    train_ds = MnMs2Dataset(root / "train", train_df, views, patch_size_sax, patch_size_lax)
    val_ds = MnMs2Dataset(root / "val", val_df, views, patch_size_sax, patch_size_lax)
    logger.info(f"M&Ms2 views={views} — {len(train_ds)} train, {len(val_ds)} val samples")
    return train_ds, val_ds


def _build_landmark_datasets(
    view: str,
    data_dir: str | Path | None,
    patch_size: tuple[int, int],
    is_multi: bool,
    force_download: bool = False,
) -> tuple[Dataset, Dataset]:
    """Build Landmark train/val Datasets for heatmap distillation.

    Expects pre-split ``{view}_train.csv`` / ``{view}_val.csv`` under root.

    Args:
        view: LAX view name (``lax_2c`` or ``lax_4c``).
        data_dir: Local root or None to auto-download.
        patch_size: Spatial padding size (H, W).
        is_multi: True when part of a multi-dataset build.
        force_download: If True, re-download even if already cached.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    root = _resolve_root(Datasets.LANDMARK, data_dir, is_multi, download_landmark, force_download)

    train_df = pd.read_csv(root / f"{view}_train.csv")
    val_df = pd.read_csv(root / f"{view}_val.csv")

    train_ds = LandmarkDataset(root, train_df, view, patch_size)
    val_ds = LandmarkDataset(root, val_df, view, patch_size)
    logger.info(f"Landmark/{view} — {len(train_ds)} train, {len(val_ds)} val samples")
    return train_ds, val_ds


def _build_single_datasets(
    dataset: Datasets,
    views: list[str],
    data_dir: str | Path | None,
    patch_size: tuple[int, ...],
    task: Task,
    val_fraction: float,
    seed: int,
    is_multi: bool,
    force_download: bool = False,
) -> tuple[Dataset, Dataset]:
    """Dispatch to the appropriate dataset builder for one dataset.

    Args:
        dataset: Dataset enum member.
        views: View names to load.
        data_dir: Local root or None to auto-download.
        patch_size: Primary spatial patch size.
        task: Distillation task type.
        val_fraction: Validation fraction (ACDC only).
        seed: RNG seed for val split (ACDC only).
        is_multi: True when building as part of a multi-dataset run.
        force_download: If True, re-download even if already cached.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    if task == Task.LANDMARK_HEATMAP:
        return _build_landmark_datasets(
            view=views[0],
            data_dir=data_dir,
            patch_size=patch_size[:2],
            is_multi=is_multi,
            force_download=force_download,
        )

    # Segmentation tasks.
    if dataset == Datasets.ACDC:
        return _build_acdc_datasets(
            data_dir=data_dir,
            patch_size=patch_size[:3],
            val_fraction=val_fraction,
            seed=seed,
            is_multi=is_multi,
            force_download=force_download,
        )
    if dataset == Datasets.MNMS:
        return _build_mnms_datasets(
            data_dir=data_dir,
            patch_size=patch_size[:3],
            is_multi=is_multi,
            force_download=force_download,
        )
    if dataset == Datasets.MNMS2:
        return _build_mnms2_datasets(
            views=views,
            data_dir=data_dir,
            patch_size=patch_size,
            is_multi=is_multi,
            force_download=force_download,
        )
    raise NotImplementedError(
        f"Dataset '{dataset}' is not supported for segmentation."
    )


def build_dataloader(
    dataset: Datasets | list[Datasets],
    views: list[str],
    data_dir: str | Path | None,
    patch_size: tuple[int, ...],
    task: str = Task.SEGMENTATION,
    batch_size: int = 4,
    workers: int = 4,
    val_fraction: float = 0.1,
    seed: int = 0,
    force_download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation DataLoaders, optionally combining multiple datasets.

    When *dataset* is a list, each dataset is built independently and the
    resulting ``Dataset`` objects are concatenated via ``ConcatDataset`` before
    wrapping in ``DataLoader``.  All datasets must share the same views and task.

    For multi-dataset runs, if *data_dir* is provided it is treated as the
    parent directory containing per-dataset sub-directories (``acdc/``,
    ``mnms/``, ``mnms2/``, …), matching the layout of
    ``lib.dataset_downloader.DATA_DIR``.

    Args:
        dataset: Dataset name or list of dataset names
            (e.g. ``"ACDC"`` or ``["ACDC", "M&Ms"]``).
        views: View names to load (e.g. ``["sax"]`` or ``["sax", "lax_4c"]``).
        data_dir: Local dataset root (or parent root for multi-dataset), or
            None to auto-download each dataset.
        patch_size: Primary spatial patch size from the student config.
        task: Task type — determines dataset class and label format.
        batch_size: Samples per training batch.
        workers: Number of DataLoader worker processes.
        val_fraction: Fraction of patients reserved for validation (ACDC only).
        seed: Random seed for the train/val split (ACDC only).

    Returns:
        Tuple of (train_loader, val_loader).
    """
    task = Task(task)
    datasets = [dataset] if isinstance(dataset, Datasets) else list(dataset)
    is_multi = len(datasets) > 1

    all_train: list[Dataset] = []
    all_val: list[Dataset] = []
    for ds_name in datasets:
        train_ds, val_ds = _build_single_datasets(
            dataset=ds_name,
            views=views,
            data_dir=data_dir,
            patch_size=patch_size,
            task=task,
            val_fraction=val_fraction,
            seed=seed,
            is_multi=is_multi,
            force_download=force_download,
        )
        all_train.append(train_ds)
        all_val.append(val_ds)

    if is_multi:
        logger.info(f"Combined datasets: {datasets} — concatenating splits")

    train_combined: Dataset = ConcatDataset(all_train) if is_multi else all_train[0]
    val_combined: Dataset = ConcatDataset(all_val) if is_multi else all_val[0]

    train_loader = DataLoader(
        train_combined,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_combined,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, val_loader
