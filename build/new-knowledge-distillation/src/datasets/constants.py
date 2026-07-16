"""Dataset-specific constants for knowledge distillation."""

from src.constants import View

# Landmark tasks (heatmap + coordinate) both support lax_2c and lax_4c.
# The dataset key for landmark is always "landmark".
LANDMARK_VIEWS: list[View] = [View.LAX_2C, View.LAX_4C]

# Number of anatomical landmarks predicted by the landmark models.
N_LANDMARKS = 3

ACDC_REPO = "mathpluscode/ACDC"
MNMS_REPO = "viennh2012/cardiac_cine_mnms"
MNMS2_REPO = "viennh2012/cardiac_cine_mnms2"
LANDMARK_REPO = "mathpluscode/Landmark"

# Gaussian sigma (pixels) for landmark heatmap generation.
HEATMAP_SIGMA = 7.0
