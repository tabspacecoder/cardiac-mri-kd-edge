"""Extract a single frame (default: the 10th) from each output-comparison GIF.

I can't execute code in this session for this project folder (the sandbox
can't mount this WSL/UNC-based workspace), so this is meant for you to run
locally — it just saves one PNG per GIF next to the source file.

Usage:
    uv run python extract_gif_frames.py
    uv run python extract_gif_frames.py --frame 5   # 1-indexed frame number
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

# (label, directory) — mirrors run_output_comparison.sh's OUT_DIR convention:
# acdc was run before dataset-namespacing was added (top-level gif_compare/),
# mnms was run after (gif_compare/mnms/).
_RUNS = [
    ("acdc", Path("output/gif_compare")),
    ("mnms", Path("output/gif_compare/mnms")),
]
_MODELS = ["teacher", "tiny", "small"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Extract one frame from each output-comparison GIF")
    parser.add_argument("--frame", type=int, default=10, help="1-indexed frame number to extract")
    return parser.parse_args()


def main() -> None:
    """Extract the requested frame from every acdc/mnms teacher/tiny/small GIF."""
    args = parse_args()
    frame_idx = args.frame - 1  # PIL's seek() is 0-indexed

    for dataset, directory in _RUNS:
        for model in _MODELS:
            gif_path = directory / f"{model}.gif"
            if not gif_path.exists():
                print(f"  ⚠ missing: {gif_path}")
                continue
            im = Image.open(gif_path)
            n_frames = getattr(im, "n_frames", 1)
            if frame_idx >= n_frames:
                print(f"  ⚠ {gif_path} only has {n_frames} frames — clamping to last frame")
            im.seek(min(frame_idx, n_frames - 1))
            out_path = directory / f"{model}_frame{args.frame}.png"
            im.convert("RGB").save(out_path)
            print(f"  ✓ {dataset}/{model}: frame {args.frame}/{n_frames} → {out_path}")


if __name__ == "__main__":
    main()
