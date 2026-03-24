"""Dataset download helpers for knowledge distillation."""

from pathlib import Path

from cinema.log import get_logger
from huggingface_hub import snapshot_download

from src.datasets.constants import ACDC_REPO, LANDMARK_REPO, MNMS2_REPO, MNMS_REPO

logger = get_logger(__name__)


def _download_helper(name: str, repo_id: str, force_download: bool = False) -> Path:
    """Download a dataset from HuggingFace and return the local root.

    Args:
        name: Name of the dataset.
        repo_id: HuggingFace repository ID.
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the downloaded dataset directory.
    """
    logger.info(f"Downloading {name} from HuggingFace ({repo_id}) …")
    root = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["*.nii.gz", "*.csv"],
            force_download=force_download,
        )
    )
    logger.info(f"{name} cached at {root}")
    return root


def download_acdc(force_download: bool = False) -> Path:
    """Download the ACDC dataset from HuggingFace and return the local root.

    Args:
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the downloaded dataset directory.
    """
    return _download_helper("ACDC", ACDC_REPO, force_download=force_download)


def download_mnms(force_download: bool = False) -> Path:
    """Download the M&Ms dataset from HuggingFace and return the local root.

    Args:
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the downloaded dataset directory.
    """
    return _download_helper("M&Ms", MNMS_REPO, force_download=force_download)


def download_mnms2(force_download: bool = False) -> Path:
    """Download the M&Ms2 dataset from HuggingFace and return the local root.

    Args:
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the downloaded dataset directory.
    """
    return _download_helper("M&Ms2", MNMS2_REPO, force_download=force_download)


def download_landmark(force_download: bool = False) -> Path:
    """Download the Landmark dataset from HuggingFace and return the local root.

    Args:
        force_download: If True, re-download even if already cached.

    Returns:
        Path to the downloaded dataset directory.
    """
    return _download_helper("Landmark", LANDMARK_REPO, force_download=force_download)
