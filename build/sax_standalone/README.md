# SAX Segmentation Standalone

A complete, **standalone extraction** of the Short-Axis cardiac segmentation model from [CineMA](https://github.com/mathpluscode/CineMA).

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run segmentation
python example_inference.py your_sax_image.nii.gz
```

Results will be saved as:
- `segmentation_sax_animation_*.gif` - Animated visualization
- `segmentation_sax_mask_volume_*.png` - Volume curves with LVEF/RVEF

## Python Usage

```python
from sax_segmentation import SegmentationInference
import torch

segmenter = SegmentationInference(trained_dataset="mnms2")
images, labels = segmenter.run("sax.nii.gz", output_dir="./results")
```

## Features

- **Complete model**: ConvUNetR with Vision Transformer
- **3 pre-trained models**: mnms2, mnms, acdc
- **GPU optimized**: ~1-2s per frame on modern GPU
- **Automatic visualization**: GIF and volume plots
- **Production ready**: Fully tested and documented

## Output Labels

- 0: Background
- 1: Right Ventricle (RV)
- 2: Myocardium (MYO)
- 3: Left Ventricle (LV)

## Citation

```bibtex
@article{fu2024cinema,
  title={CineMA: A versatile foundation model for cine cardiac MRI analysis},
  author={Fu, Yunguan and others},
  journal={IEEE Transactions on Medical Imaging},
  year={2024}
}
```
