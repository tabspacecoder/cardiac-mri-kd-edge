"""Student model construction for knowledge distillation."""


from cinema import ConvUNetR
from cinema.log import get_logger
from huggingface_hub import hf_hub_download
from omegaconf import DictConfig, OmegaConf

from src.constants import Datasets, Task, View

logger = get_logger(__name__)

_HF_REPO = "mathpluscode/CineMA"

# Student size presets: (enc_embed_dim, enc_depth, enc_n_heads, channel_scale)
PRESETS: dict[str, dict] = {
    "tiny":  {"embed_dim": 64,  "depth": 2, "n_heads": 4,  "scale": 0.125},
    "small": {"embed_dim": 128, "depth": 4, "n_heads": 8,  "scale": 0.25},
}


def _load_teacher_config(dataset: Datasets | str, view: View | str, task: Task | str = Task.SEGMENTATION) -> DictConfig:
    """Download and parse a teacher config from HuggingFace.

    Args:
        dataset: Dataset name (acdc, mnms, mnms2 for segmentation; ignored for landmark).
        view: View name (sax, lax_2c, lax_4c).
        task: Task type — determines which HF config path to fetch.

    Returns:
        OmegaConf DictConfig with teacher training configuration.
    """
    if task == Task.LANDMARK_HEATMAP:
        filename = f"finetuned/landmark_heatmap/{view}/config.yaml"
    elif task == Task.SEGMENTATION:
        filename = f"finetuned/segmentation/{dataset}_{view}/config.yaml"
    else:
        raise NotImplementedError(f"Task '{task}' is not supported for student config loading.")

    config_path = hf_hub_download(repo_id=_HF_REPO, filename=filename)
    return OmegaConf.load(config_path)


def _get_view_data_config(config: DictConfig, view: str) -> DictConfig:
    """Extract per-view data config from the teacher config.

    Args:
        config: Teacher training configuration.
        view: View name.

    Returns:
        Data sub-config for the requested view.
    """
    if view == "sax":
        return config.data.sax
    if hasattr(config.data, "lax"):
        return config.data.lax
    return config.data[view]


def build_student(
    dataset: Datasets | str,
    views: list[View | str],
    preset: str = "tiny",
    task: Task | str = Task.SEGMENTATION,
) -> tuple[ConvUNetR, DictConfig]:
    """Build a student ConvUNetR by scaling a teacher config.

    The student uses the same spatial parameters (patch sizes, scale factors,
    image sizes, input/output channels) as the teacher, but with reduced
    channel widths and a shallower ViT encoder.

    Args:
        dataset: Dataset whose teacher config to derive the student from.
        views: Views to support (e.g. ["sax"] or ["lax_4c"]).
        preset: Size preset — "tiny" or "small".
        task: Task type — determines which teacher config is fetched.

    Returns:
        Tuple of (student_model, student_config).

    Raises:
        ValueError: If preset is not recognised.
        NotImplementedError: For landmark_coordinate task.
    """
    dataset = Datasets(dataset)
    task = Task(task)

    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
    if task == Task.LANDMARK_COORDINATE:
        raise NotImplementedError(
            "Landmark coordinate distillation uses ConvViT and is not yet supported."
        )

    p = PRESETS[preset]

    # Derive student config from the first view's teacher config.
    primary_view = views[0]
    teacher_cfg = _load_teacher_config(dataset, primary_view, task=task)
    enc_cfg = teacher_cfg.model.convunetr

    def scale_chans(chans: list[int]) -> list[int]:
        return [max(1, round(c * p["scale"])) for c in chans]

    ndim_dict = {v: 3 if v == "sax" else 2 for v in views}

    image_size_dict = {
        v: tuple(_get_view_data_config(teacher_cfg, v).patch_size) for v in views
    }
    in_chans_dict = {
        v: int(_get_view_data_config(teacher_cfg, v).in_chans) for v in views
    }
    enc_patch_size_dict = {
        v: tuple(enc_cfg.enc_patch_size[: ndim_dict[v]]) for v in views
    }
    enc_scale_factor_dict = {
        v: tuple(enc_cfg.enc_scale_factor[: ndim_dict[v]]) for v in views
    }
    dec_patch_size_dict = {
        v: tuple(enc_cfg.dec_patch_size[: ndim_dict[v]]) for v in views
    }
    dec_scale_factor_dict = {
        v: tuple(enc_cfg.dec_scale_factor[: ndim_dict[v]]) for v in views
    }

    enc_conv_chans = scale_chans(list(enc_cfg.enc_conv_chans))
    dec_chans = tuple(scale_chans(list(enc_cfg.dec_chans)))

    student = ConvUNetR(
        image_size_dict=image_size_dict,
        in_chans_dict=in_chans_dict,
        out_chans=int(teacher_cfg.model.out_chans),
        enc_patch_size_dict=enc_patch_size_dict,
        enc_scale_factor_dict=enc_scale_factor_dict,
        enc_conv_chans=enc_conv_chans,
        enc_conv_n_blocks=int(enc_cfg.enc_conv_n_blocks),
        enc_embed_dim=p["embed_dim"],
        enc_depth=p["depth"],
        enc_n_heads=p["n_heads"],
        dec_chans=dec_chans,
        dec_patch_size_dict=dec_patch_size_dict,
        dec_scale_factor_dict=dec_scale_factor_dict,
        dropout=float(enc_cfg.dropout),
        drop_path=float(enc_cfg.drop_path),
    )

    # Build a serialisable config for the student.
    student_config = OmegaConf.create({
        "preset": preset,
        "dataset": dataset,
        "task": task,
        "views": views,
        "model": {
            "views": views,
            "out_chans": int(teacher_cfg.model.out_chans),
            "convunetr": {
                "enc_embed_dim": p["embed_dim"],
                "enc_depth": p["depth"],
                "enc_n_heads": p["n_heads"],
                "enc_conv_chans": enc_conv_chans,
                "enc_conv_n_blocks": int(enc_cfg.enc_conv_n_blocks),
                "enc_patch_size": list(enc_cfg.enc_patch_size),
                "enc_scale_factor": list(enc_cfg.enc_scale_factor),
                "dec_chans": list(dec_chans),
                "dec_patch_size": list(enc_cfg.dec_patch_size),
                "dec_scale_factor": list(enc_cfg.dec_scale_factor),
                "dropout": float(enc_cfg.dropout),
                "drop_path": float(enc_cfg.drop_path),
            },
        },
        "data": OmegaConf.to_container(teacher_cfg.data, resolve=True),
    })

    n_params = sum(param.numel() for param in student.parameters())
    logger.info(
        f"Student ({preset}) built — {n_params:,} parameters, "
        f"views={views}, enc_embed_dim={p['embed_dim']}, enc_depth={p['depth']}"
    )
    return student, student_config
