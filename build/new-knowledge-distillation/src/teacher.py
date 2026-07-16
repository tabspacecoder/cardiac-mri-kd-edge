"""Teacher model loading for knowledge distillation."""


from cinema import ConvUNetR
from cinema.log import get_logger

from src.constants import SEGMENTATION_VIEWS, TEACHER_HF_REPO, Datasets, Task, View
from src.datasets.constants import LANDMARK_VIEWS

logger = get_logger(__name__)


def load_teacher(
    dataset: Datasets | str,
    view: View | str,
    task: Task | str = Task.SEGMENTATION,
    seed: int = 0,
) -> ConvUNetR:
    """Load a fine-tuned teacher ConvUNetR from HuggingFace and freeze it.

    Supports segmentation and landmark heatmap tasks, both of which use
    ConvUNetR. Landmark coordinate regression (ConvViT) is not yet supported.

    Args:
        dataset: Dataset key — acdc/mnms/mnms2 for segmentation, or
            "landmark" for landmark tasks.
        view: View name (sax, lax_2c, lax_4c).
        task: Task type (segmentation, landmark_heatmap, landmark_coordinate).
        seed: Fine-tuned checkpoint seed (0, 1, or 2).

    Returns:
        Frozen ConvUNetR teacher model in eval mode.

    Raises:
        ValueError: If the dataset/view combination is not supported.
        NotImplementedError: For landmark_coordinate (uses ConvViT).
    """
    task = Task(task)
    view = View(view)
    dataset = Datasets(dataset)

    if task == Task.LANDMARK_COORDINATE:
        raise NotImplementedError(
            "Landmark coordinate distillation uses ConvViT (not ConvUNetR) "
            "and is not yet supported. Use landmark_heatmap instead."
        )

    if task == Task.SEGMENTATION:
        if dataset not in SEGMENTATION_VIEWS:
            raise ValueError(
                f"Unknown dataset '{dataset}' for segmentation. "
                f"Supported: {list(SEGMENTATION_VIEWS)}"
            )
        if view not in SEGMENTATION_VIEWS[dataset]:
            raise ValueError(
                f"View '{view}' not available for dataset '{dataset}'. "
                f"Supported: {SEGMENTATION_VIEWS[dataset]}"
            )
        model_filename = (
            f"finetuned/segmentation/{dataset}_{view}/{dataset}_{view}_{seed}.safetensors"
        )
        config_filename = f"finetuned/segmentation/{dataset}_{view}/config.yaml"

    else:  # landmark_heatmap
        if view not in LANDMARK_VIEWS:
            raise ValueError(
                f"View '{view}' not supported for landmark tasks. "
                f"Supported: {LANDMARK_VIEWS}"
            )
        model_filename = f"finetuned/landmark_heatmap/{view}/{view}_{seed}.safetensors"
        config_filename = f"finetuned/landmark_heatmap/{view}/config.yaml"

    logger.info(
        f"Loading teacher: task={task}, view={view}, seed={seed} from {TEACHER_HF_REPO}"
    )
    model = ConvUNetR.from_finetuned(
        repo_id=TEACHER_HF_REPO,
        model_filename=model_filename,
        config_filename=config_filename,
    )

    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Teacher loaded — {n_params:,} parameters (frozen)")
    return model
