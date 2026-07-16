"""Student model construction for knowledge distillation.

A CNN UNet student that distills from the ViT-based CineMA teacher.
"""

from __future__ import annotations

import torch
from cinema.conv import Conv2d, Conv3d, ConvNormActBlock, ConvResBlock
from cinema.log import get_logger
from cinema.segmentation.convunetr import UpsampleDecoder
from huggingface_hub import hf_hub_download
from omegaconf import DictConfig, OmegaConf
from torch import nn

from src.constants import Datasets, Task, View

logger = get_logger(__name__)

_HF_REPO = "mathpluscode/CineMA"

PRESETS: dict[str, dict] = {
    "tiny": {"scale": 0.125},
    "small": {"scale": 0.25},
}


class Encoder(nn.Module):
    """Pure CNN encoder for a single view.

    Produces conv skip features at each downsampling stage plus a
    bottleneck feature map.  No ViT / patch embedding — the final
    output is still a spatial tensor.
    """

    def __init__(
        self,
        n_dims: int,
        in_chans: int,
        chans: list[int],
        patch_size: tuple[int, ...],
        scale_factor: tuple[int, ...],
        n_conv_blocks: int,
        kernel_size: int = 3,
        norm: str = "instance",
        dropout: float = 0.0,
    ) -> None:
        """Initialize the CNN encoder for a single view.

        Args:
            n_dims: Spatial dimensions (2 for LAX, 3 for SAX).
            in_chans: Number of input channels.
            chans: Channel counts per stage, from finest to coarsest.
            patch_size: Stride for the first downsampling layer.
            scale_factor: Stride for subsequent downsampling layers.
            n_conv_blocks: Number of ConvResBlocks per stage.
            kernel_size: Convolution kernel size.
            norm: Normalization type ("instance", "layer", or "group").
            dropout: Dropout rate.
        """
        super().__init__()

        self.conv_blocks = nn.ModuleList()
        curr_chans = in_chans

        patch_sizes = [patch_size] + [scale_factor] * (len(chans) - 1)

        for ch, ps in zip(chans, patch_sizes, strict=True):
            block = nn.Module()
            block.downsample = ConvNormActBlock(
                n_dims=n_dims,
                in_chans=curr_chans,
                out_chans=ch,
                kernel_size=ps,
                stride=ps,
                padding="valid",
                norm=norm,
            )
            block.conv = nn.ModuleList([
                ConvResBlock(
                    n_dims=n_dims,
                    in_chans=ch,
                    out_chans=ch,
                    kernel_size=kernel_size,
                    norm=norm,
                    dropout=dropout,
                )
                for _ in range(n_conv_blocks)
            ])
            self.conv_blocks.append(block)
            curr_chans = ch

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Encode an image into skip features and a bottleneck.

        Args:
            x: Input tensor ``(B, C, *spatial)``.

        Returns:
            Tuple of ``(skips, bottleneck)`` where ``skips`` contains
            one tensor per stage (except the last) and ``bottleneck``
            is the coarsest spatial feature map.
        """
        skips: list[torch.Tensor] = []
        for i, block in enumerate(self.conv_blocks):
            x = block.downsample(x)
            for conv in block.conv:
                x = conv(x)
            if i < len(self.conv_blocks) - 1:
                skips.append(x)
        return skips, x


class Student(nn.Module):
    """Pure CNN UNet student for knowledge distillation.

    Accepts the same ``image_dict`` → ``preds_dict`` interface as
    :class:`cinema.ConvUNetR` but has *no* Vision Transformer.
    Intermediate representations (skip features) are exposed via
    ``enc_down_dict`` so the existing hook-based trainer can capture
    them for feature-level distillation.
    """

    def __init__(
        self,
        views: list[str],
        n_dims_dict: dict[str, int],
        image_size_dict: dict[str, tuple[int, ...]],
        in_chans_dict: dict[str, int],
        out_chans: int,
        enc_chans: list[int],
        enc_patch_size_dict: dict[str, tuple[int, ...]],
        enc_scale_factor_dict: dict[str, tuple[int, ...]],
        enc_n_conv_blocks: int,
        dec_chans: tuple[int, ...],
        dec_patch_size_dict: dict[str, tuple[int, ...]],
        dec_scale_factor_dict: dict[str, tuple[int, ...]],
        dec_n_conv_blocks: int = 2,
        kernel_size: int = 3,
        norm: str = "instance",
        dropout: float = 0.0,
    ) -> None:
        """Initialize the CNN UNet student.

        Args:
            views: View names to support (e.g. ``["sax"]``).
            n_dims_dict: Spatial dimensions per view (2 or 3).
            image_size_dict: Expected input shape per view.
            in_chans_dict: Input channels per view.
            out_chans: Number of segmentation classes.
            enc_chans: Encoder channel counts from finest to coarsest.
            enc_patch_size_dict: First downsampling stride per view.
            enc_scale_factor_dict: Subsequent downsampling stride per view.
            enc_n_conv_blocks: ConvResBlocks per encoder stage.
            dec_chans: Decoder channel counts from finest to coarsest.
            dec_patch_size_dict: Final upsampling stride per view.
            dec_scale_factor_dict: Earlier upsampling strides per view.
            dec_n_conv_blocks: ConvResBlocks per decoder stage.
            kernel_size: Convolution kernel size.
            norm: Normalization type.
            dropout: Dropout rate.
        """
        super().__init__()
        self.views = views

        conv2d_cls = Conv2d
        conv3d_cls = Conv3d

        self.enc_down_dict = nn.ModuleDict()
        self.decoder_dict = nn.ModuleDict()
        self.pred_head_dict = nn.ModuleDict()

        for view in views:
            n_dims = n_dims_dict[view]

            self.enc_down_dict[view] = Encoder(
                n_dims=n_dims,
                in_chans=in_chans_dict[view],
                chans=enc_chans,
                patch_size=enc_patch_size_dict[view],
                scale_factor=enc_scale_factor_dict[view],
                n_conv_blocks=enc_n_conv_blocks,
                kernel_size=kernel_size,
                norm=norm,
                dropout=dropout,
            )

            self.decoder_dict[view] = UpsampleDecoder(
                n_dims=n_dims,
                chans=dec_chans,
                patch_size=dec_patch_size_dict[view],
                scale_factor=dec_scale_factor_dict[view],
                norm=norm,
                kernel_size=kernel_size,
                n_blocks=dec_n_conv_blocks,
                dropout=dropout,
            )

            pred_conv_cls = conv2d_cls if n_dims == 2 else conv3d_cls
            self.pred_head_dict[view] = pred_conv_cls(
                dec_chans[0], out_chans, kernel_size=1
            )

    def forward(self, image_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run segmentation on multi-view inputs.

        Args:
            image_dict: ``{view_name: tensor(B, C, *spatial)}``.

        Returns:
            ``{view_name: tensor(B, out_chans, *spatial)}`` per-view logits.
        """
        preds: dict[str, torch.Tensor] = {}
        for view in self.views:
            image = image_dict[view]
            skips, bottleneck = self.enc_down_dict[view](image)
            embeddings: list[torch.Tensor | None] = (
                [None] + list(skips) + [bottleneck]
            )
            x = self.decoder_dict[view](embeddings)
            preds[view] = self.pred_head_dict[view](x)
        return preds


def _load_teacher_config(
    dataset: Datasets | str,
    view: View | str,
    task: Task | str = Task.SEGMENTATION,
) -> DictConfig:
    filename: str
    if task == Task.LANDMARK_HEATMAP:
        filename = f"finetuned/landmark_heatmap/{view}/config.yaml"
    elif task == Task.SEGMENTATION:
        filename = f"finetuned/segmentation/{dataset}_{view}/config.yaml"
    else:
        raise NotImplementedError(
            f"Task '{task}' is not supported for student config loading."
        )

    config_path = hf_hub_download(repo_id=_HF_REPO, filename=filename)
    return OmegaConf.load(config_path)


def _get_view_data_config(config: DictConfig, view: str) -> DictConfig:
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
) -> tuple[Student, DictConfig]:
    """Build a pure-CNN student by scaling the teacher conv channels.

    Args:
        dataset: Dataset whose teacher config to derive the student from.
        views: Views to support (e.g. ``["sax"]`` or ``["lax_4c"]``).
        preset: Size preset — ``"tiny"`` or ``"small"``.
        task: Task type — determines which teacher config is fetched.

    Returns:
        Tuple of ``(student, student_config)``.
    """
    dataset = Datasets(dataset)
    task = Task(task)

    if preset not in PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from {list(PRESETS)}"
        )

    p = PRESETS[preset]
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
    # Match encoder — no ViT in between means decoder strides
    # must mirror encoder strides for correct spatial reconstruction.
    dec_patch_size_dict = {
        v: tuple(enc_cfg.enc_patch_size[: ndim_dict[v]]) for v in views
    }
    dec_scale_factor_dict = {
        v: tuple(enc_cfg.enc_scale_factor[: ndim_dict[v]]) for v in views
    }

    teacher_dec_chans = list(enc_cfg.dec_chans)

    enc_chans = scale_chans(teacher_dec_chans)
    dec_chans = tuple(enc_chans)

    student = Student(
        views=[str(v) for v in views],
        n_dims_dict=ndim_dict,
        image_size_dict=image_size_dict,
        in_chans_dict=in_chans_dict,
        out_chans=int(teacher_cfg.model.out_chans),
        enc_chans=enc_chans,
        enc_patch_size_dict=enc_patch_size_dict,
        enc_scale_factor_dict=enc_scale_factor_dict,
        enc_n_conv_blocks=int(enc_cfg.enc_conv_n_blocks),
        dec_chans=dec_chans,
        dec_patch_size_dict=dec_patch_size_dict,
        dec_scale_factor_dict=dec_scale_factor_dict,
        dec_n_conv_blocks=int(enc_cfg.enc_conv_n_blocks),
        kernel_size=3,
        norm="instance",
        dropout=float(enc_cfg.dropout),
    )

    student_config = OmegaConf.create({
        "preset": preset,
        "architecture": "cnn",
        "dataset": dataset,
        "task": task,
        "views": views,
        "model": {
            "views": views,
            "out_chans": int(teacher_cfg.model.out_chans),
            "enc_chans": enc_chans,
            "dec_chans": list(dec_chans),
            "enc_conv_n_blocks": int(enc_cfg.enc_conv_n_blocks),
            "enc_patch_size": list(enc_cfg.enc_patch_size),
            "enc_scale_factor": list(enc_cfg.enc_scale_factor),
            "dec_patch_size": list(enc_cfg.enc_patch_size),
            "dec_scale_factor": list(enc_cfg.enc_scale_factor),
            "dropout": float(enc_cfg.dropout),
        },
        "data": OmegaConf.to_container(teacher_cfg.data, resolve=True),
    })

    n_params = sum(param.numel() for param in student.parameters())
    logger.info(
        f"Student ({preset}) built — {n_params:,} parameters, "
        f"views={views}, enc_chans={enc_chans}"
    )
    return student, student_config
