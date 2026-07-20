"""Build a slice-by-slice comparison GIF from a predict_sample.py output.

Each frame shows three panels side by side: the raw MRI slice, the slice
with the ground-truth mask overlaid, and the slice with this model's
predicted mask overlaid — looping through every slice of the 3-D volume.

Usage:
    uv run python make_gif.py --npz output/gif_compare/teacher/sample.npz \\
        --output output/gif_compare/teacher.gif --title Teacher
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# LV / MYO / RV overlay colors (background is left transparent).
_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    1: (255, 99, 71),  # LV — tomato
    2: (60, 179, 113),  # MYO — medium sea green
    3: (65, 105, 225),  # RV — royal blue
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Build a slice-by-slice image/ground-truth/prediction comparison GIF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--npz", type=Path, required=True, help="Output of predict_sample.py")
    parser.add_argument("--output", type=Path, required=True, help="Destination .gif path")
    parser.add_argument("--fps", type=float, default=4.0, help="Frames per second")
    parser.add_argument("--title", type=str, default=None, help="Label for the prediction panel")
    return parser.parse_args()


def _normalise(slice_2d: np.ndarray) -> np.ndarray:
    """Scale a 2-D array to [0, 1] for display.

    Args:
        slice_2d: Raw intensity slice.

    Returns:
        Float array in [0, 1].
    """
    lo, hi = slice_2d.min(), slice_2d.max()
    return (slice_2d - lo) / (hi - lo + 1e-8)


def _overlay(image_slice: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    """Blend a grayscale slice with a colored class-mask overlay.

    Args:
        image_slice: 2-D intensity slice.
        mask_slice: 2-D integer class-label slice (0 = background).

    Returns:
        HxWx3 uint8 RGB array.
    """
    base = _normalise(image_slice)
    rgb = np.stack([base, base, base], axis=-1)
    for cls, color in _CLASS_COLORS.items():
        m = mask_slice == cls
        if not np.any(m):
            continue
        for c in range(3):
            rgb[..., c] = np.where(m, 0.5 * rgb[..., c] + 0.5 * (color[c] / 255.0), rgb[..., c])
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    """Load a predict_sample.py .npz and render it as an animated comparison GIF."""
    args = parse_args()

    data = np.load(args.npz, allow_pickle=True)
    image, label, pred = data["image"], data["label"], data["pred"]
    title = args.title or str(data["model"]) if "model" in data else "Prediction"

    if image.shape != label.shape or image.shape != pred.shape:
        raise ValueError(
            f"image/label/pred shape mismatch: {image.shape} vs {label.shape} vs {pred.shape}"
        )

    # Slice through whichever axis is smallest — cardiac SAX volumes have far
    # fewer through-plane slices than in-plane resolution, and dataset code
    # doesn't guarantee a fixed (D, H, W) vs (H, W, D) convention here.
    slice_axis = int(np.argmin(image.shape))
    image = np.moveaxis(image, slice_axis, 0)
    label = np.moveaxis(label, slice_axis, 0)
    pred = np.moveaxis(pred, slice_axis, 0)
    n_slices = image.shape[0]

    frames: list[Image.Image] = []
    for z in range(n_slices):
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
        axes[0].imshow(_normalise(image[z]), cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Image")
        axes[1].imshow(_overlay(image[z], label[z]))
        axes[1].set_title("Ground truth")
        axes[2].imshow(_overlay(image[z], pred[z]))
        axes[2].set_title(title)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"Slice {z + 1}/{n_slices}")
        fig.tight_layout()

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(frame))
        plt.close(fig)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / args.fps)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"GIF saved to {args.output} ({n_slices} frames, {args.fps} fps)")


if __name__ == "__main__":
    main()
