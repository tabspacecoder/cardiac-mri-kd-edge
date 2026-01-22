"""SAX Segmentation Standalone Model."""

__version__ = "1.0.0"
__author__ = "CineMA Contributors"

from sax_segmentation.inference import SegmentationInference
from sax_segmentation.models import ConvUNetR

__all__ = ["SegmentationInference", "ConvUNetR"]
