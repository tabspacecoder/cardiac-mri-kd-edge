#!/usr/bin/env python3
"""Example usage of the SAX segmentation model."""

import argparse
import torch
from pathlib import Path

from sax_segmentation import SegmentationInference


def main():
    """Run segmentation on a sample SAX image."""
    # Default image path from local data folder
    default_image = Path(__file__).parent / "data" / "1_sax.nii.gz"
    
    parser = argparse.ArgumentParser(
        description="Segment Left and Right Ventricles from Cardiac SAX MRI"
    )
    parser.add_argument(
        "image_path",
        type=str,
        nargs="?",
        default=str(default_image),
        help=f"Path to SAX image file (NIfTI format, default: included sample image)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="segmentation_results",
        help="Directory to save outputs (default: ./segmentation_results)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mnms2", "mnms", "acdc"],
        default="mnms2",
        help="Which fine-tuned model to use (default: mnms2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the model (default: 0)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU instead of GPU",
    )
    parser.add_argument(
        "--t-step",
        type=int,
        default=5,
        help="Process every n-th frame (default: 5)",
    )

    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup device and dtype
    if args.cpu:
        device = torch.device("cpu")
        dtype = torch.float32
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16

    print(f"Using device: {device}")
    print(f"Using dtype: {dtype}")

    # Initialize segmentation model
    print(f"\nInitializing segmentation model (trained on {args.dataset})...")
    segmenter = SegmentationInference(
        trained_dataset=args.dataset,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )

    # Run segmentation
    print(f"\nRunning segmentation on {args.image_path}...")
    images, labels = segmenter.run(
        image_path=args.image_path,
        output_dir=output_dir,
        t_step=args.t_step,
    )

    print(f"\n✓ Segmentation complete!")
    print(f"  Input images shape: {images.shape}")
    print(f"  Segmentation labels shape: {labels.shape}")
    print(f"\n  Label legend:")
    print(f"    0 = Background")
    print(f"    1 = Right Ventricle (RV)")
    print(f"    2 = Myocardium (MYO)")
    print(f"    3 = Left Ventricle (LV)")
    print(f"\n  Outputs saved to: {output_dir.absolute()}")
    print(f"    - segmentation_sax_animation_*.gif")
    print(f"    - segmentation_sax_mask_volume_*.png")


if __name__ == "__main__":
    main()
