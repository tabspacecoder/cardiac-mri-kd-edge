"""Main inference script for SAX segmentation."""

import io
from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk  # noqa: N813
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd
from PIL import Image
from tqdm import tqdm

from sax_segmentation.models.convunetr import ConvUNetR
from sax_segmentation.log import get_logger

logger = get_logger(__name__)


def plot_segmentations(images: np.ndarray, labels: np.ndarray, t_step: int, filepath: Path) -> None:
    """Plot segmentations as animated GIF.

    Args:
        images: (x, y, z, t)
        labels: (x, y, z, t)
        t_step: step size for frames
        filepath: path to save the GIF file.
    """
    n_slices, n_frames = labels.shape[-2:]
    n_cols = 3
    n_rows = (n_slices + n_cols - 1) // n_cols  # Calculate rows needed for 3 columns
    frames = []

    for t in tqdm(range(n_frames), desc="Creating segmentation GIF frames"):
        # Create individual frame with SAX slices in grid layout (3 columns)
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2), dpi=150)

        # Handle different subplot arrangements
        if n_rows == 1 and n_cols == 1:
            axs = [[axs]]
        elif n_rows == 1:
            axs = [axs]
        elif n_cols == 1:
            axs = [[ax] for ax in axs]

        for z in range(n_slices):
            row = z // n_cols
            col = z % n_cols

            axs[row][col].imshow(images[..., z, t], cmap="gray")
            axs[row][col].imshow((labels[..., z, t, None] == 1) * np.array([108 / 255, 142 / 255, 191 / 255, 0.6]))
            axs[row][col].imshow((labels[..., z, t, None] == 2) * np.array([214 / 255, 182 / 255, 86 / 255, 0.6]))
            axs[row][col].imshow((labels[..., z, t, None] == 3) * np.array([130 / 255, 179 / 255, 102 / 255, 0.6]))
            axs[row][col].set_xticks([])
            axs[row][col].set_yticks([])

        # Hide unused subplots
        for z in range(n_slices, n_rows * n_cols):
            row = z // n_cols
            col = z % n_cols
            axs[row][col].set_visible(False)

        # Reduce spacing between subplots
        fig.tight_layout()
        fig.subplots_adjust(wspace=0.0, hspace=0.0)

        # Render figure to numpy array using BytesIO (universal across backends)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=150)
        buf.seek(0)
        img = Image.open(buf)
        frame = np.array(img.convert("RGB"))
        frames.append(frame)
        buf.close()
        plt.close(fig)

    # Create GIF directly from memory arrays
    with imageio.get_writer(filepath, mode="I", duration=50 * t_step, loop=0) as writer:
        for frame in tqdm(frames, desc="Saving segmentation GIF"):
            writer.append_data(frame)


def plot_volume_changes(labels: np.ndarray, t_step: int, filepath: Path) -> None:
    """Plot volume changes.

    Args:
        labels: (x, y, z, t)
        t_step: step size for frames
        filepath: path to save the PNG file.
    """
    n_frames = labels.shape[-1]
    xs = np.arange(n_frames) * t_step
    rv_volumes = np.sum(labels == 1, axis=(0, 1, 2)) * 10 / 1000
    myo_volumes = np.sum(labels == 2, axis=(0, 1, 2)) * 10 / 1000
    lv_volumes = np.sum(labels == 3, axis=(0, 1, 2)) * 10 / 1000
    lvef = (max(lv_volumes) - min(lv_volumes)) / max(lv_volumes) * 100
    rvef = (max(rv_volumes) - min(rv_volumes)) / max(rv_volumes) * 100

    fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
    ax.plot(xs, rv_volumes, color="#6C8EBF", label="Right Ventricle")
    ax.plot(xs, myo_volumes, color="#D6B656", label="Myocardium")
    ax.plot(xs, lv_volumes, color="#82B366", label="Left Ventricle")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Volume (ml)")
    ax.set_title(f"LVEF = {lvef:.2f}%\nRVEF = {rvef:.2f}%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1))
    fig.tight_layout()
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


class SegmentationInference:
    """Class for running SAX segmentation inference."""

    def __init__(
        self,
        trained_dataset: str = "mnms2",
        seed: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initialize the segmentation inference class.

        Args:
            trained_dataset: trained dataset name ('mnms2', 'mnms', or 'acdc').
            seed: random seed (usually 0 for the default model).
            device: device to run on (cuda or cpu).
            dtype: data type for inference (torch.float32 or torch.bfloat16).
        """
        self.trained_dataset = trained_dataset
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.model = None
        self.transform = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the fine-tuned model."""
        logger.info(f"Loading model trained on {self.trained_dataset} with seed {self.seed}...")
        view = "sax"
        self.model = ConvUNetR.from_finetuned(
            repo_id="mathpluscode/CineMA",
            model_filename=f"finetuned/segmentation/{self.trained_dataset}_{view}/{self.trained_dataset}_{view}_{self.seed}.safetensors",
            config_filename=f"finetuned/segmentation/{self.trained_dataset}_{view}/config.yaml",
        )
        self.model.eval()
        self.model.to(self.device)

        # setup preprocessing
        self.transform = Compose(
            [
                ScaleIntensityd(keys=view),
                SpatialPadd(keys=view, spatial_size=(192, 192, 16), method="end"),
            ]
        )
        logger.info("Model loaded successfully!")

    def run(
        self,
        image_path: str | Path,
        output_dir: str | Path = ".",
        t_step: int = 5,
        save_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run segmentation on SAX image.

        Args:
            image_path: path to SAX nifti image (should be shape x, y, z, t after loading).
            output_dir: directory to save outputs (GIF and PNG).
            t_step: process every n-th frame (default 5).
            save_logits: whether to save raw logits array.

        Returns:
            Tuple of (images, labels) where:
                - images: (x, y, z, t) or (x, y, z, n_frames//t_step)
                - labels: (x, y, z, t) with class indices 0-3
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        logger.info(f"Loading image from {image_path}...")
        # (t, z, y, x) from nifti -> (x, y, z, t) after transpose
        images = np.transpose(sitk.GetArrayFromImage(sitk.ReadImage(str(image_path))))
        images = images[..., ::t_step]
        n_slices, n_frames = images.shape[-2:]

        logger.info(f"Image shape: {images.shape}, Processing {n_frames} frames with {n_slices} slices...")

        view = "sax"
        labels_list = []

        for t in tqdm(range(n_frames), desc="Running segmentation"):
            batch = self.transform({view: torch.from_numpy(images[None, ..., t])})
            batch = {k: v[None, ...].to(device=self.device, dtype=torch.float32) for k, v in batch.items()}

            with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, enabled=torch.cuda.is_available()):
                logits = self.model(batch)[view]  # (1, 4, x, y, z)

            labels_list.append(torch.argmax(logits, dim=1)[0, ..., :n_slices])

        labels = torch.stack(labels_list, dim=-1).detach().cpu().numpy().astype(np.uint8)  # (x, y, z, t)

        # Save outputs
        logger.info("Generating visualizations...")
        gif_path = output_dir / f"segmentation_{view}_animation_{self.trained_dataset}_{self.seed}.gif"
        plot_segmentations(images, labels, t_step, gif_path)
        logger.info(f"Saved segmentation GIF to {gif_path}")

        png_path = output_dir / f"segmentation_{view}_mask_volume_{self.trained_dataset}_{self.seed}.png"
        plot_volume_changes(labels, t_step, png_path)
        logger.info(f"Saved volume plot to {png_path}")

        if save_logits:
            logits_path = output_dir / f"segmentation_{view}_logits_{self.trained_dataset}_{self.seed}.npy"
            np.save(logits_path, labels)
            logger.info(f"Saved segmentation logits to {logits_path}")

        return images, labels


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Run SAX segmentation inference")
    parser.add_argument("image_path", type=str, help="Path to SAX image (nifti)")
    parser.add_argument("--output-dir", type=str, default=".", help="Output directory")
    parser.add_argument("--trained-dataset", type=str, default="mnms2", help="Trained dataset")
    parser.add_argument("--seed", type=int, default=0, help="Model seed")
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of GPU")
    parser.add_argument("--t-step", type=int, default=5, help="Frame step size")

    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if torch.cuda.is_available() and not args.cpu:
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16

    segmenter = SegmentationInference(
        trained_dataset=args.trained_dataset,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )

    images, labels = segmenter.run(
        image_path=args.image_path,
        output_dir=args.output_dir,
        t_step=args.t_step,
    )

    print(f"Segmentation complete!")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Classes: 0=Background, 1=RV, 2=MYO, 3=LV")
