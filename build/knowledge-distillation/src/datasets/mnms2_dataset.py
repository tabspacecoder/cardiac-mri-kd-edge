"""M&Ms2 cardiac segmentation dataset (SAX + LAX_4C ED/ES frames)."""

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd
from torch.utils.data import Dataset


class MnMs2Dataset(Dataset):
    """M&Ms2 cardiac segmentation dataset (SAX and/or LAX_4C ED/ES frames).

    Supports SAX (3-D) and LAX_4C (2-D) views, individually or together.

    Data layout (preprocessed by CineMA)::

        data_dir/
        ├── pid1/
        │   ├── pid1_sax_ed.nii.gz
        │   ├── pid1_sax_ed_gt.nii.gz
        │   ├── pid1_sax_es.nii.gz
        │   ├── pid1_sax_es_gt.nii.gz
        │   ├── pid1_lax_4c_ed.nii.gz
        │   ├── pid1_lax_4c_ed_gt.nii.gz
        │   ├── pid1_lax_4c_es.nii.gz
        │   └── pid1_lax_4c_es_gt.nii.gz
        └── pid2/
            └── ...

    LAX_4C NIfTIs are stored as 3-D (x, y, 1); the singleton slice dimension is
    squeezed on load so tensors have shape (1, H, W).

    Args:
        data_dir: Directory containing patient sub-folders.
        meta_df: DataFrame with at least a ``pid`` column.
        views: Views to load — subset of ``["sax", "lax_4c"]``.
        patch_size_sax: Spatial size (H, W, D) for SAX padding. Required when
            ``"sax"`` is in *views*.
        patch_size_lax: Spatial size (H, W) for LAX_4C padding. Required when
            ``"lax_4c"`` is in *views*.
    """

    _FRAME_NAMES = ("ed", "es")

    def __init__(
        self,
        data_dir: Path,
        meta_df: pd.DataFrame,
        views: list[str],
        patch_size_sax: tuple[int, int, int] | None = None,
        patch_size_lax: tuple[int, int] | None = None,
    ) -> None:
        """Initialise the dataset.

        Args:
            data_dir: Path to folder containing per-patient sub-directories.
            meta_df: Metadata DataFrame with ``pid`` column.
            views: Views to load (e.g. ``["sax", "lax_4c"]``).
            patch_size_sax: Spatial size (H, W, D) for SAX padding.
            patch_size_lax: Spatial size (H, W) for LAX_4C padding.

        Raises:
            ValueError: If a required patch size is missing for a requested view.
        """
        if "sax" in views and patch_size_sax is None:
            raise ValueError("patch_size_sax is required when 'sax' is in views.")
        if "lax_4c" in views and patch_size_lax is None:
            raise ValueError("patch_size_lax is required when 'lax_4c' is in views.")

        self.data_dir = data_dir
        self.meta_df = meta_df.reset_index(drop=True)
        self.views = views

        if "sax" in views:
            self.sax_transform = Compose([
                ScaleIntensityd(keys="sax"),
                SpatialPadd(keys=["sax", "sax_label"], spatial_size=patch_size_sax, method="end"),
            ])
        if "lax_4c" in views:
            self.lax_transform = Compose([
                ScaleIntensityd(keys="lax_4c"),
                SpatialPadd(keys=["lax_4c", "lax_4c_label"], spatial_size=patch_size_lax, method="end"),
            ])

    def __len__(self) -> int:
        """Return number of samples (2 frames × number of patients)."""
        return len(self.meta_df) * len(self._FRAME_NAMES)

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return (image_dict, label_dict) for one frame.

        Args:
            idx: Sample index.

        Returns:
            Tuple of image_dict and label_dict, each keyed by view name.
            SAX image shape: (1, H, W, D). LAX_4C image shape: (1, H, W).
        """
        row_idx = idx // len(self._FRAME_NAMES)
        frame_name = self._FRAME_NAMES[idx % len(self._FRAME_NAMES)]
        pid = str(self.meta_df.iloc[row_idx]["pid"])
        pid_dir = self.data_dir / pid

        image_dict: dict[str, torch.Tensor] = {}
        label_dict: dict[str, torch.Tensor] = {}

        if "sax" in self.views:
            image = np.transpose(
                sitk.GetArrayFromImage(
                    sitk.ReadImage(str(pid_dir / f"{pid}_sax_{frame_name}.nii.gz"))
                ).astype(np.float32)
            )  # (x, y, z)
            label = np.transpose(
                sitk.GetArrayFromImage(
                    sitk.ReadImage(str(pid_dir / f"{pid}_sax_{frame_name}_gt.nii.gz"))
                ).astype(np.int8)
            )  # (x, y, z)
            sample = self.sax_transform({
                "sax": torch.from_numpy(image[None]),       # (1, x, y, z)
                "sax_label": torch.from_numpy(label[None]), # (1, x, y, z)
            })
            image_dict["sax"] = sample["sax"]
            label_dict["sax"] = sample["sax_label"]

        if "lax_4c" in self.views:
            # LAX NIfTIs are stored as (x, y, 1); squeeze the singleton slice dim.
            image = np.transpose(
                sitk.GetArrayFromImage(
                    sitk.ReadImage(str(pid_dir / f"{pid}_lax_4c_{frame_name}.nii.gz"))
                ).astype(np.float32)
            )[..., 0]  # (x, y)
            label = np.transpose(
                sitk.GetArrayFromImage(
                    sitk.ReadImage(str(pid_dir / f"{pid}_lax_4c_{frame_name}_gt.nii.gz"))
                ).astype(np.int8)
            )[..., 0]  # (x, y)
            sample = self.lax_transform({
                "lax_4c": torch.from_numpy(image[None]),       # (1, x, y)
                "lax_4c_label": torch.from_numpy(label[None]), # (1, x, y)
            })
            image_dict["lax_4c"] = sample["lax_4c"]
            label_dict["lax_4c"] = sample["lax_4c_label"]

        return image_dict, label_dict
