"""Constants for knowledge distillation."""

from enum import StrEnum


class Datasets(StrEnum):
    """Supported dataset names for distillation."""

    ACDC = "acdc"
    MNMS = "mnms"
    MNMS2 = "mnms2"
    LANDMARK = "landmark"


class View(StrEnum):
    """Model input view types.

    SAX is 3D; LAX views are 2D.
    """

    SAX = "sax"
    LAX_2C = "lax_2c"
    LAX_4C = "lax_4c"


class Task(StrEnum):
    """Supported distillation task types.

    SEGMENTATION: multi-class voxel labelling (ConvUNetR, softmax output).
    LANDMARK_HEATMAP: per-landmark Gaussian heatmap regression (ConvUNetR, sigmoid output).
    LANDMARK_COORDINATE: direct (x, y) coordinate regression (ConvViT, linear output).
    """

    SEGMENTATION = "segmentation"
    LANDMARK_HEATMAP = "landmark_heatmap"
    LANDMARK_COORDINATE = "landmark_coordinate"


TEACHER_HF_REPO = "mathpluscode/CineMA"

# Finetuned segmentation checkpoints available on HuggingFace.
SEGMENTATION_VIEWS: dict[Datasets, list[View]] = {
    Datasets.ACDC:  [View.SAX],
    Datasets.MNMS:  [View.SAX],
    Datasets.MNMS2: [View.SAX, View.LAX_4C],
}
