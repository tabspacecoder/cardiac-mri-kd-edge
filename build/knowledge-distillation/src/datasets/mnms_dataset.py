"""M&Ms cardiac segmentation dataset (SAX ED/ES frames)."""

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
import torch
from monai.transforms import Compose, ResizeWithPadOrCropd, ScaleIntensityd
from torch.utils.data import Dataset


class MnMsDataset(Dataset):
    """M&Ms cardiac segmentation dataset (SAX ED/ES frames).

    Each sample yields one ED or ES frame for a single patient.

    Data layout (preprocessed by CineMA)::

        data_dir/
        ├── pid1/
        │   ├── pid1_sax_ed.nii.gz
        │   ├── pid1_sax_ed_gt.nii.gz
        │   ├── pid1_sax_es.nii.gz
        │   └── pid1_sax_es_gt.nii.gz
        └── pid2/
            └── ...

    Args:
        data_dir: Directory containing patient sub-folders.
        meta_df: DataFrame with at least a ``pid`` column.
        patch_size: Spatial size (H, W, D) for padding.
    """

    _FRAME_NAMES = ("ed", "es")

    def __init__(
        self,
        data_dir: Path,
        meta_df: pd.DataFrame,
        patch_size: tuple[int, int, int],
    ) -> None:
        """Initialise the dataset.

        Args:
            data_dir: Path to folder containing per-patient sub-directories.
            meta_df: Metadata DataFrame with ``pid`` column.
            patch_size: Spatial size (H, W, D) for padding.
        """
        self.data_dir = data_dir
        self.meta_df = meta_df.reset_index(drop=True)
        self.patch_size = patch_size

        self.transform = Compose([
            ScaleIntensityd(keys="sax"),
            ResizeWithPadOrCropd(keys=["sax", "label"], spatial_size=patch_size),
        ])

    def __len__(self) -> int:
        """Return number of samples (2 frames × number of patients)."""
        return len(self.meta_df) * len(self._FRAME_NAMES)

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return (image_dict, label_dict) for one frame.

        Args:
            idx: Sample index.

        Returns:
            Tuple of image_dict and label_dict, each keyed by view name ``"sax"``.
            image shape: (1, H, W, D), label shape: (1, H, W, D).
        """
        row_idx = idx // len(self._FRAME_NAMES)
        frame_name = self._FRAME_NAMES[idx % len(self._FRAME_NAMES)]
        pid = str(self.meta_df.iloc[row_idx]["pid"])
        pid_dir = self.data_dir / pid

        image_path = pid_dir / f"{pid}_sax_{frame_name}.nii.gz"
        label_path = pid_dir / f"{pid}_sax_{frame_name}_gt.nii.gz"

        # SimpleITK loads (z, y, x) → transpose to (x, y, z)
        image = np.transpose(
            sitk.GetArrayFromImage(sitk.ReadImage(str(image_path))).astype(np.float32)
        )
        label = np.transpose(
            sitk.GetArrayFromImage(sitk.ReadImage(str(label_path))).astype(np.int8)
        )

        sample = {
            "sax": torch.from_numpy(image[None]),    # (1, x, y, z)
            "label": torch.from_numpy(label[None]),   # (1, x, y, z)
        }
        sample = self.transform(sample)

        image_dict = {"sax": sample["sax"]}
        label_dict = {"sax": sample["label"]}
        return image_dict, label_dict
