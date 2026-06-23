"""Landmark heatmap dataset for LAX views."""

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd
from torch.utils.data import Dataset

from .constants import HEATMAP_SIGMA


def _make_gaussian_heatmap(
    coords: list[tuple[int, int]],
    height: int,
    width: int,
    sigma: float = HEATMAP_SIGMA,
) -> np.ndarray:
    """Generate a stack of 2-D Gaussian heatmaps from pixel coordinates.

    Args:
        coords: List of (x, y) pixel coordinates, one per landmark.
        height: Image height in pixels.
        width: Image width in pixels.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        Float32 array of shape (N_landmarks, height, width) with values in [0, 1].
    """
    heatmaps = np.zeros((len(coords), height, width), dtype=np.float32)
    yy, xx = np.mgrid[:height, :width]
    for i, (cx, cy) in enumerate(coords):
        heatmaps[i] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return heatmaps


class LandmarkDataset(Dataset):
    """Cardiac landmark heatmap dataset for LAX views.

    Each sample yields one 2-D LAX frame with Gaussian heatmap labels for
    N_LANDMARKS anatomical landmarks (mitral valve, tricuspid valve, apex).

    Labels are float heatmaps (N_landmarks, H, W) in [0, 1], suitable for
    binary BCE + Dice distillation loss.

    Args:
        data_dir: Directory containing NIfTI images and CSV annotations.
        meta_df: DataFrame with columns uid, x1, y1, x2, y2, x3, y3.
        view: LAX view name (lax_2c or lax_4c).
        patch_size: Spatial size (H, W) for padding.
    """

    def __init__(
        self,
        data_dir: Path,
        meta_df: pd.DataFrame,
        view: str,
        patch_size: tuple[int, int],
    ) -> None:
        """Initialise the dataset.

        Args:
            data_dir: Root directory with per-uid NIfTI files.
            meta_df: Annotation DataFrame with uid + landmark coordinate columns.
            view: View name (lax_2c or lax_4c).
            patch_size: Spatial size (H, W) used for intensity scaling and padding.
        """
        self.data_dir = data_dir
        self.meta_df = meta_df.reset_index(drop=True)
        self.view = view
        self.patch_size = patch_size

        self.transform = Compose([
            ScaleIntensityd(keys=view),
            SpatialPadd(keys=view, spatial_size=list(patch_size), method="end"),
        ])

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.meta_df)

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return (image_dict, label_dict) for one sample.

        Args:
            idx: Sample index.

        Returns:
            Tuple of image_dict and label_dict keyed by view name.
            image shape: (1, H, W), label shape: (N_landmarks, H, W).
        """
        row = self.meta_df.iloc[idx]
        uid = row["uid"]
        image_path = self.data_dir / f"{uid}_{self.view}.nii.gz"

        # SimpleITK: (y, x) for 2-D NIfTI → transpose to (x, y).
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path))).astype(np.float32)
        if arr.ndim == 2:
            arr = arr.T  # (x, y)
        else:
            arr = arr[0].T  # take first frame if time dimension present

        width, height = arr.shape

        coords = [
            (int(row["x1"]), int(row["y1"])),
            (int(row["x2"]), int(row["y2"])),
            (int(row["x3"]), int(row["y3"])),
        ]
        heatmaps = _make_gaussian_heatmap(coords, height, width)

        sample = self.transform({self.view: torch.from_numpy(arr[None])})
        image_dict = {self.view: sample[self.view]}
        label_dict = {self.view: torch.from_numpy(heatmaps)}
        return image_dict, label_dict
