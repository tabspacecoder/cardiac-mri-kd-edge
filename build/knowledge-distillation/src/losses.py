"""Loss functions for knowledge distillation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""

    def __init__(self, num_classes: int = 4, smooth: float = 1e-6) -> None:
        """Initialize Dice loss.

        Args:
            num_classes: Number of segmentation classes.
            smooth: Smoothing factor to avoid division by zero.
        """
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute Dice loss.

        Args:
            logits: Model output logits, (B, C, *spatial).
            targets: Ground truth labels, (B, *spatial).

        Returns:
            Dice loss value.
        """
        dims = tuple(range(2, logits.ndim))

        logits = logits.float()
        targets = targets.float()

        prediction = F.softmax(logits, dim=1)

        one_hot = F.one_hot(targets.long(), num_classes=self.num_classes)
        # one_hot: (B, *spatial, C) -> (B, C, *spatial)
        n = one_hot.ndim
        one_hot = one_hot.permute(0, n - 1, *range(1, n - 1)).float()

        intersection = torch.sum(prediction * one_hot, dim=dims)
        cardinality = torch.sum(prediction + one_hot, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        return 1.0 - dice_score[:, 1:].mean()  # exclude class 0 (background)


def _cosine_dissimilarity(a: Tensor, b: Tensor, dim: int = -1) -> Tensor:
    """Compute 1 - cosine_similarity averaged over the given dim."""
    return 1.0 - F.cosine_similarity(a, b, dim=dim).mean()


class KDLoss(nn.Module):
    """Multi-scale knowledge distillation loss.

    Combines five terms:
        - Skip connection feature distillation (low-level edges)
        - Per-block transformer feature distillation (mid-to-high semantics)
        - Attention map distillation (spatial reasoning)
        - Response (logit) distillation via KL divergence
        - Task loss (Dice + CrossEntropy vs ground truth)
    """

    def __init__(
        self,
        alpha_skip: float = 0.5,
        alpha_block: float = 1.0,
        alpha_attn: float = 0.5,
        alpha_resp: float = 1.0,
        alpha_task: float = 1.0,
        temperature: float = 4.0,
        skip_dims_student: list[int] | None = None,
        skip_dims_teacher: list[int] | None = None,
        block_dim_student: int = 384,
        block_dim_teacher: int = 768,
        attn_heads_student: int = 4,
        attn_heads_teacher: int = 12,
        n_dims: int = 3,
        num_classes: int = 4,
    ) -> None:
        """Initialize KD loss.

        Args:
            alpha_skip: Weight for skip-connection distillation loss.
            alpha_block: Weight for per-block transformer feature distillation loss.
            alpha_attn: Weight for attention map distillation loss.
            alpha_resp: Weight for response (logit) distillation loss.
            alpha_task: Weight for task (segmentation) loss.
            temperature: Temperature for response distillation (softens logits).
            skip_dims_student: Channel dimensions of each student skip feature.
            skip_dims_teacher: Channel dimensions of each teacher skip feature.
            block_dim_student: Embedding dimension of student transformer blocks.
            block_dim_teacher: Embedding dimension of teacher transformer blocks.
            attn_heads_student: Number of attention heads in student.
            attn_heads_teacher: Number of attention heads in teacher.
            n_dims: Spatial dimensions (2 for LAX, 3 for SAX).
            num_classes: Number of segmentation classes (derived from model out_chans).
        """
        super().__init__()
        self.alpha_skip = alpha_skip
        self.alpha_block = alpha_block
        self.alpha_attn = alpha_attn
        self.alpha_resp = alpha_resp
        self.alpha_task = alpha_task
        self.temperature = temperature

        # Skip connection projectors (Conv2d or Conv3d, kernel_size=1)
        conv_cls = nn.Conv2d if n_dims == 2 else nn.Conv3d
        self.skip_projectors = nn.ModuleList()
        if skip_dims_student is not None and skip_dims_teacher is not None:
            for s_dim, t_dim in zip(skip_dims_student, skip_dims_teacher, strict=False):
                proj = conv_cls(s_dim, t_dim, kernel_size=1, bias=False)
                nn.init.dirac_(proj.weight)
                self.skip_projectors.append(proj)

        # Block feature projectors (Conv3d with spatial singleton trick)
        self.block_projector = nn.Conv3d(
            block_dim_student,
            block_dim_teacher,
            kernel_size=1,
            bias=False,
        )
        nn.init.dirac_(self.block_projector.weight)

        # Attention head projectors (Conv1d over head dimension)
        self.attn_projector = nn.Conv1d(
            attn_heads_student,
            attn_heads_teacher,
            kernel_size=1,
            bias=False,
        )
        nn.init.dirac_(self.attn_projector.weight)

        self.dice_loss = DiceLoss(num_classes=num_classes)
        self.ce_loss = nn.CrossEntropyLoss()

    def _skip_loss(
        self,
        student_skips: list[Tensor],
        teacher_skips: list[Tensor],
    ) -> Tensor:
        """Compute skip-connection cosine distillation loss."""
        if not student_skips or not teacher_skips:
            return torch.tensor(
                0.0, device=student_skips[0].device if student_skips else "cpu"
            )

        losses = []
        for s_skip, t_skip, proj in zip(
            student_skips, teacher_skips, self.skip_projectors, strict=False
        ):
            # s_skip: (B, C_s, *spatial), t_skip: (B, C_t, *spatial)
            proj_s = proj(s_skip)
            # Cosine similarity over channel dimension (dim=1)
            losses.append(_cosine_dissimilarity(proj_s, t_skip, dim=1))
        return torch.stack(losses).mean()

    def _block_loss(
        self,
        student_blocks: list[Tensor],
        teacher_blocks: list[Tensor],
    ) -> Tensor:
        """Compute per-block transformer cosine distillation loss."""
        if not student_blocks or not teacher_blocks:
            return torch.tensor(
                0.0, device=student_blocks[0].device if student_blocks else "cpu"
            )

        losses = []
        for s_block, t_block in zip(student_blocks, teacher_blocks, strict=False):
            # s_block: (B, N, D_s), t_block: (B, N, D_t)
            # Use the same spatial singleton trick as the original feature projector
            proj_s = self.block_projector(s_block.permute(0, 2, 1)[:, :, :, None, None])
            proj_s = proj_s.permute(0, 2, 1, 3, 4).squeeze(-1).squeeze(-1)
            losses.append(_cosine_dissimilarity(proj_s, t_block, dim=-1))
        return torch.stack(losses).mean()

    def _attn_loss(
        self,
        student_attns: list[Tensor],
        teacher_attns: list[Tensor],
    ) -> Tensor:
        """Compute attention map cosine distillation loss."""
        if not student_attns or not teacher_attns:
            return torch.tensor(
                0.0, device=student_attns[0].device if student_attns else "cpu"
            )

        losses = []
        for s_attn, t_attn in zip(student_attns, teacher_attns, strict=False):
            # s_attn: (B, H_s, N_q, N_k), t_attn: (B, H_t, N_q, N_k)
            B, H_s, N_q, N_k = s_attn.shape
            H_t = t_attn.shape[1]
            # Flatten spatial/token dims, keep heads as channels
            s_flat = s_attn.reshape(B, H_s, N_q * N_k)
            t_flat = t_attn.reshape(B, H_t, N_q * N_k)
            # Project heads: (B, H_s, L) -> (B, H_t, L)
            proj_s = self.attn_projector(s_flat)
            # Cosine similarity over flattened token dimension (dim=-1)
            losses.append(_cosine_dissimilarity(proj_s, t_flat, dim=-1))
        return torch.stack(losses).mean()

    def forward(
        self,
        student_skips: list[Tensor],
        teacher_skips: list[Tensor],
        student_blocks: list[Tensor],
        teacher_blocks: list[Tensor],
        student_attns: list[Tensor],
        teacher_attns: list[Tensor],
        student_logits: Tensor,
        teacher_logits: Tensor,
        targets: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute multi-scale KD loss.

        Args:
            student_skips: Student skip features from conv blocks.
            teacher_skips: Teacher skip features from conv blocks.
            student_blocks: Student transformer block outputs.
            teacher_blocks: Teacher transformer block outputs.
            student_attns: Student attention maps.
            teacher_attns: Teacher attention maps.
            student_logits: Student model logits, (B, C, *spatial).
            teacher_logits: Teacher model logits, (B, C, *spatial).
            targets: Ground truth labels, (B, *spatial).

        Returns:
            Tuple of (total_loss, loss_components_dict).
        """
        skip_loss = self._skip_loss(student_skips, teacher_skips)
        block_loss = self._block_loss(student_blocks, teacher_blocks)
        attn_loss = self._attn_loss(student_attns, teacher_attns)

        # Response distillation (KL-div on temperature-softened logits).
        # logits are dense per-voxel maps (B, C, *spatial); "batchmean" only
        # divides by B, so it sums instead of averaging over the channel and
        # spatial dims (~6e5 voxels for a 192x192x16 SAX patch), inflating the
        # loss ~1e6x and letting it dominate every other term. Sum over the
        # class dim only, then mean over batch and spatial dims.
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        response_loss = F.kl_div(
            student_log_probs, teacher_probs, reduction="none"
        ).sum(dim=1).mean() * (self.temperature**2)

        dice_loss = self.dice_loss(student_logits, targets)
        ce_loss = self.ce_loss(student_logits.float(), targets.long())
        seg_loss = dice_loss + ce_loss

        total_loss = (
            self.alpha_skip * skip_loss
            + self.alpha_block * block_loss
            + self.alpha_attn * attn_loss
            + self.alpha_resp * response_loss
            + self.alpha_task * seg_loss
        )

        loss_components = {
            "total_loss": total_loss,
            "skip_loss": skip_loss,
            "block_loss": block_loss,
            "attn_loss": attn_loss,
            "response_loss": response_loss,
            "dice_loss": dice_loss,
            "ce_loss": ce_loss,
            "seg_loss": seg_loss,
        }

        return total_loss, loss_components
