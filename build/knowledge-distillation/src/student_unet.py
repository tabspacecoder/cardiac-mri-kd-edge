"""Pure-CNN UNet student construction (Setup V4 baseline — no ViT bottleneck).

Unlike the hybrid ConvUNetR students in :mod:`src.student`, this student has
no transformer stage at all: the encoder is a stack of plain convolutional
downsampling stages, and the decoder is a matching stack of upsampling
stages — a conventional UNet. Because there is no transformer, there are no
per-block or attention-map distillation targets; only skip-connection and
response (logit) distillation apply, plus task loss (see
``src.trainer.HybridDistillationTrainer``, which detects the absence of
``encoder.blocks``/``encoder.cls_token`` and disables block/attn hooks
automatically for this architecture).

Channel widths are scaled from the teacher's *decoder* channel counts
(``dec_chans``), using the same tiny/small scale factors as the hybrid
students, with encoder and decoder widths kept equal. This is a different
scaling recipe than the hybrid students use (they scale encoder and decoder
channels independently, off the teacher's respective encoder/decoder conv
channel counts) — the two student families are not scaled versions of the
same recipe, per the paper's own description of Setup V4.

The encoder's first stage strides down by the teacher's ENCODER patch size
(``enc_patch_size``); every later stage strides down by the teacher's
encoder scale factor (``enc_scale_factor``) — i.e. the same spatial stride
schedule as the teacher's own ``enc_down_dict`` conv stages (and the hybrid
students', which reuse it unscaled — see ``src.student``). This is required,
not a free choice: skip-connection distillation compares this model's
per-stage feature maps against the teacher's ``enc_down_dict`` stage outputs
index-for-index, and the 1x1 projector convs used for that comparison only
adapt channel counts, not spatial resolution — using the decoder-side
patch/scale-factor here instead produces same-length skip lists whose
spatial shapes don't actually match, which fails at runtime with a shape
mismatch inside the cosine-similarity loss the first time skip distillation
actually runs. The decoder inverts the encoder exactly: its first (deepest)
stage upsamples by the scale factor, repeated for every encoder stage but
the last, and its final stage upsamples by the patch size — the same style
of ConvTranspose + residual-conv-block stage used by cinema's own
``UpsampleDecoder``, just re-implemented directly here rather than reusing
that class, since ``UpsampleDecoder``'s skip-list bookkeeping is specific to
bridging a ViT gap that doesn't exist in this pure-CNN architecture.
"""

from __future__ import annotations

import torch
from cinema.conv import Conv2d, Conv3d, ConvNormActBlock, ConvResBlock, ConvTranspose2d, ConvTranspose3d
from cinema.log import get_logger
from huggingface_hub import hf_hub_download
from omegaconf import DictConfig, OmegaConf
from torch import nn

from src.constants import Datasets, Task, View

logger = get_logger(__name__)

_HF_REPO = "mathpluscode/CineMA"

# Same compression factors as the hybrid students (src/student.py PRESETS),
# applied to the teacher's decoder channel counts instead of a ViT
# embed_dim/depth/heads triple — there's no transformer to scale here.
PRESETS: dict[str, dict] = {
    "tiny": {"scale": 0.125},
    "small": {"scale": 0.25},
}


def _load_teacher_config(
    dataset: Datasets | str, view: View | str, task: Task | str = Task.SEGMENTATION
) -> DictConfig:
    """Download and parse a teacher config from HuggingFace (mirrors src/student.py).

    Args:
        dataset: Dataset name (acdc/mnms/mnms2 for segmentation; ignored for landmark).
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


class _UnetEncoder(nn.Module):
    """Stack of plain convolutional downsampling stages, no ViT tokenization.

    Stage 0 strides down by ``first_stride``; every later stage strides down
    by ``later_stride``. Each stage is a strided conv-norm-act block followed
    by ``n_blocks`` residual conv blocks, returning one feature map per
    stage (shallowest first, last entry is the bottleneck).
    """

    def __init__(
        self,
        n_dims: int,
        in_chans: int,
        stage_chans: list[int],
        first_stride: tuple[int, ...],
        later_stride: tuple[int, ...],
        n_blocks: int,
        norm: str = "layer",
        dropout: float = 0.0,
    ) -> None:
        """Initialize the module.

        Args:
            n_dims: Number of spatial dimensions, 2 or 3.
            in_chans: Number of input image channels.
            stage_chans: Output channel count for each stage, shallowest first.
            first_stride: Stride for stage 0 (teacher's decoder patch size).
            later_stride: Stride for every later stage (teacher's decoder scale factor).
            n_blocks: Number of residual conv blocks per stage.
            norm: Normalization layer type ('instance', 'layer', or 'group').
            dropout: Dropout rate inside each residual conv block.
        """
        super().__init__()
        self.stages = nn.ModuleList()
        chans_in = in_chans
        for i, chans_out in enumerate(stage_chans):
            stride = first_stride if i == 0 else later_stride
            stage = nn.Module()
            stage.down = ConvNormActBlock(
                n_dims=n_dims,
                in_chans=chans_in,
                out_chans=chans_out,
                norm=norm,
                kernel_size=stride,
                stride=stride,
                padding="valid",
            )
            stage.conv = nn.ModuleList(
                [
                    ConvResBlock(
                        n_dims=n_dims, in_chans=chans_out, out_chans=chans_out, dropout=dropout, norm=norm
                    )
                    for _ in range(n_blocks)
                ]
            )
            self.stages.append(stage)
            chans_in = chans_out

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass.

        Args:
            x: Input image, (batch, in_chans, *spatial_shape).

        Returns:
            One feature map per stage, shallowest first, last is the bottleneck.
        """
        skips = []
        for stage in self.stages:
            x = stage.down(x)
            for conv in stage.conv:
                x = conv(x)
            skips.append(x)
        return skips


class _UnetDecoder(nn.Module):
    """Stack of upsampling stages that exactly inverts :class:`_UnetEncoder`.

    Stage 0 (deepest, processes the bottleneck) upsamples by ``later_stride``
    and adds the second-deepest encoder skip; this repeats for every encoder
    stage but the last. The final stage upsamples by ``first_stride`` (the
    same amount the encoder's stage 0 strode down by) to reach full
    resolution, with no further skip needed.
    """

    def __init__(
        self,
        n_dims: int,
        stage_chans: list[int],
        first_stride: tuple[int, ...],
        later_stride: tuple[int, ...],
        n_blocks: int,
        kernel_size: int = 3,
        norm: str = "layer",
        dropout: float = 0.0,
    ) -> None:
        """Initialize the module.

        Args:
            n_dims: Number of spatial dimensions, 2 or 3.
            stage_chans: Same channel list as the encoder, shallowest first.
            first_stride: Stride to invert on the final (full-resolution) stage.
            later_stride: Stride to invert on every other stage.
            n_blocks: Number of residual conv blocks after each upsample.
            kernel_size: Kernel size for the residual conv blocks.
            norm: Normalization layer type.
            dropout: Dropout rate inside each residual conv block.
        """
        super().__init__()
        deconv_cls = ConvTranspose2d if n_dims == 2 else ConvTranspose3d
        n_stages = len(stage_chans)
        self.stages = nn.ModuleList()
        for j in range(n_stages):
            is_final = j == n_stages - 1
            stride = first_stride if is_final else later_stride
            in_chans = stage_chans[n_stages - 1 - j]
            out_chans = stage_chans[0] if is_final else stage_chans[n_stages - 2 - j]
            stage = nn.Module()
            stage.up = deconv_cls(in_chans, out_chans, kernel_size=stride, stride=stride)
            stage.conv = nn.ModuleList(
                [
                    ConvResBlock(
                        n_dims=n_dims,
                        in_chans=out_chans,
                        out_chans=out_chans,
                        dropout=dropout,
                        kernel_size=kernel_size,
                        norm=norm,
                    )
                    for _ in range(n_blocks)
                ]
            )
            self.stages.append(stage)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass.

        Args:
            skips: Encoder feature maps, shallowest first, last is the bottleneck.

        Returns:
            Full-resolution feature map, (batch, stage_chans[0], *spatial_shape).
        """
        skips = list(skips)
        x = skips.pop()  # bottleneck — no skip added at this depth
        n_stages = len(self.stages)
        for j, stage in enumerate(self.stages):
            x = stage.up(x)
            if j < n_stages - 1:
                x = x + skips.pop()
            for conv in stage.conv:
                x = conv(x)
        return x


class UnetStudent(nn.Module):
    """Pure-CNN UNet student — Setup V4 baseline, no transformer bottleneck."""

    def __init__(
        self,
        n_dims: int,
        in_chans: int,
        out_chans: int,
        stage_chans: list[int],
        patch_size: tuple[int, ...],
        scale_factor: tuple[int, ...],
        n_blocks: int,
        norm: str = "layer",
        dropout: float = 0.0,
        view: str = "sax",
    ) -> None:
        """Initialize the module.

        Args:
            n_dims: Number of spatial dimensions, 2 (LAX) or 3 (SAX).
            in_chans: Number of input image channels.
            out_chans: Number of output segmentation classes.
            stage_chans: Channel width per encoder/decoder stage, shallowest
                (largest spatial size) first, deepest (bottleneck) last.
            patch_size: Stride for the first encoder stage / last decoder stage.
            scale_factor: Stride for every other encoder/decoder stage.
            n_blocks: Residual conv blocks per stage.
            norm: Normalization layer type.
            dropout: Dropout rate.
            view: View key this student operates on (single-view only).
        """
        super().__init__()
        self.view = view
        self.out_chans = out_chans
        conv_cls = Conv2d if n_dims == 2 else Conv3d

        self.encoder = _UnetEncoder(
            n_dims=n_dims,
            in_chans=in_chans,
            stage_chans=stage_chans,
            first_stride=patch_size,
            later_stride=scale_factor,
            n_blocks=n_blocks,
            norm=norm,
            dropout=dropout,
        )
        self.decoder = _UnetDecoder(
            n_dims=n_dims,
            stage_chans=stage_chans,
            first_stride=patch_size,
            later_stride=scale_factor,
            n_blocks=n_blocks,
            norm=norm,
            dropout=dropout,
        )
        self.pred_head = conv_cls(stage_chans[0], out_chans, kernel_size=1)

    def forward(self, image_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            image_dict: Dict of input images, must contain ``self.view``,
                each (batch, in_chans, *spatial_shape).

        Returns:
            Dict with one key (``self.view``) mapping to logits,
            (batch, out_chans, *spatial_shape).
        """
        x = image_dict[self.view]
        skips = self.encoder(x)
        feat = self.decoder(skips)
        return {self.view: self.pred_head(feat)}


def build_unet_student(
    dataset: Datasets | str,
    views: list[View | str],
    preset: str = "tiny",
    task: Task | str = Task.SEGMENTATION,
) -> tuple[UnetStudent, DictConfig]:
    """Build a pure-CNN UNet student by scaling the teacher's decoder config.

    Args:
        dataset: Dataset whose teacher config to derive the student from.
        views: Views to support — only the first (primary) view is used;
            multi-view input is not supported for this architecture.
        preset: Size preset — "tiny" or "small".
        task: Task type — determines which teacher config is fetched.

    Returns:
        Tuple of (student_model, student_config).

    Raises:
        ValueError: If preset is not recognised.
        NotImplementedError: For landmark_coordinate task, or multi-view input.
    """
    dataset = Datasets(dataset)
    task = Task(task)

    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
    if task == Task.LANDMARK_COORDINATE:
        raise NotImplementedError(
            "Landmark coordinate distillation uses ConvViT and is not yet supported."
        )
    if len(views) > 1:
        raise NotImplementedError("UnetStudent only supports a single view.")

    scale = PRESETS[preset]["scale"]
    view = str(views[0])
    n_dims = 3 if view == "sax" else 2

    teacher_cfg = _load_teacher_config(dataset, view, task=task)
    enc_cfg = teacher_cfg.model.convunetr
    data_cfg = _get_view_data_config(teacher_cfg, view)

    # Stride schedule MUST match the teacher's enc_down_dict conv stages
    # (enc_patch_size for stage 0, enc_scale_factor for every stage after) —
    # that's what makes this model's per-stage feature maps the same spatial
    # shape as the teacher's, index-for-index, which skip-connection
    # distillation depends on (its 1x1 projector convs only adapt channel
    # counts, not spatial resolution). Channel widths still come from the
    # teacher's *decoder* channel counts (dec_chans) per the Setup V4 spec —
    # channel source and stride source are deliberately independent here.
    #
    # dec_chans is longer than enc_conv_chans in the teacher (cinema enforces
    # enc_n_conv_layers < dec_depth in check_conv_unetr_enc_dec_compatiblity:
    # the decoder has extra deep stages bridging down to the ViT bottleneck's
    # resolution, which have no encoder-side conv skip to match at all). This
    # student has no ViT stage, so it just builds len(dec_chans) stages using
    # the enc_patch_size/enc_scale_factor stride at every stage — its
    # shallowest len(enc_conv_chans) stages then land on exactly the same
    # resolutions as the teacher's enc_down_dict stages (verified stage 0 =
    # enc_patch_size, every later stage *= enc_scale_factor on both sides),
    # while its remaining deeper stages have no teacher counterpart. The
    # trainer's skip-connection hooks/projectors (src/trainer.py, src/losses.py)
    # zip student and teacher skip lists position-by-position with
    # strict=False, which — given student_skips is the longer list — pairs
    # every teacher skip against its matching student skip and simply drops
    # the student's extra deep stages from the loss, so no shape mismatch and
    # no manual truncation needed here.
    patch_size = tuple(int(v) for v in enc_cfg.enc_patch_size[:n_dims])
    scale_factor = tuple(int(v) for v in enc_cfg.enc_scale_factor[:n_dims])
    stage_chans = [max(1, round(c * scale)) for c in enc_cfg.dec_chans]
    in_chans = int(data_cfg.in_chans)
    out_chans = int(teacher_cfg.model.out_chans)

    student = UnetStudent(
        n_dims=n_dims,
        in_chans=in_chans,
        out_chans=out_chans,
        stage_chans=stage_chans,
        patch_size=patch_size,
        scale_factor=scale_factor,
        n_blocks=int(enc_cfg.enc_conv_n_blocks),
        dropout=float(enc_cfg.dropout),
        view=view,
    )

    student_config = OmegaConf.create({
        "preset": preset,
        "dataset": dataset,
        "task": task,
        "views": views,
        "architecture": "unet",
        "model": {
            "views": views,
            "out_chans": out_chans,
            "unet": {
                "stage_chans": stage_chans,
                "patch_size": list(patch_size),
                "scale_factor": list(scale_factor),
                "n_blocks": int(enc_cfg.enc_conv_n_blocks),
                "dropout": float(enc_cfg.dropout),
            },
        },
        "data": OmegaConf.to_container(teacher_cfg.data, resolve=True),
    })

    n_params = sum(p.numel() for p in student.parameters())
    logger.info(
        f"UNet student ({preset}) built — {n_params:,} parameters, "
        f"view={view}, stage_chans={stage_chans}"
    )
    return student, student_config
