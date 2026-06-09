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


class KDLoss(nn.Module):
    """Knowledge distillation loss combining feature, response, and task losses.

    Loss = alpha_feat * feature_mse_loss + alpha_resp * response_kl_loss + alpha_task * segmentation_loss
    """

    def __init__(
        self,
        alpha_feat: float = 1.0,
        alpha_resp: float = 1.0,
        alpha_task: float = 1.0,
        temperature: float = 4.0,
        feature_dim_student: int = 384,
        feature_dim_teacher: int = 768,
    ) -> None:
        """Initialize KD loss.

        Args:
            alpha_feat: Weight for feature distillation loss.
            alpha_resp: Weight for response (logit) distillation loss.
            alpha_task: Weight for task (segmentation) loss.
            temperature: Temperature for response distillation (softens logits).
            feature_dim_student: Embedding dimension of student model.
            feature_dim_teacher: Embedding dimension of teacher model.
        """
        super().__init__()
        self.alpha_feat = alpha_feat
        self.alpha_resp = alpha_resp
        self.alpha_task = alpha_task
        self.temperature = temperature
        self.feature_dim_student = feature_dim_student
        self.feature_dim_teacher = feature_dim_teacher

        self.feature_projector = nn.Conv3d(
            feature_dim_student,
            feature_dim_teacher,
            kernel_size=1,
            bias=False,
        )
        nn.init.dirac_(self.feature_projector.weight)

        self.dice_loss = DiceLoss(num_classes=4)
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        student_vit_output: Tensor,
        teacher_vit_output: Tensor,
        student_logits: Tensor,
        teacher_logits: Tensor,
        targets: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute KD loss.

        Args:
            student_vit_output: Student ViT output, (B, n_patches, embed_dim_student).
            teacher_vit_output: Teacher ViT output, (B, n_patches, embed_dim_teacher).
            student_logits: Student model logits, (B, C, *spatial).
            teacher_logits: Teacher model logits, (B, C, *spatial).
            targets: Ground truth labels, (B, *spatial).

        Returns:
            Tuple of (total_loss, loss_components_dict).
        """
        proj_student = self.feature_projector(
            student_vit_output.permute(0, 2, 1)[:, :, :, None, None]
        )
        proj_student = proj_student.permute(0, 2, 1, 3, 4).squeeze(-1).squeeze(-1)
        feature_loss = 1 - F.cosine_similarity(proj_student, teacher_vit_output, dim=-1).mean() # updated mse with the cosine similarity

        # Response distillation (KL-div on temperature-softened logits)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        response_loss = F.kl_div(
            student_log_probs, teacher_probs, reduction="batchmean"
        ) * (self.temperature**2)

        dice_loss = self.dice_loss(student_logits, targets)
        ce_loss = self.ce_loss(student_logits.float(), targets.long())
        seg_loss = dice_loss + ce_loss

        total_loss = (
            self.alpha_feat * feature_loss
            + self.alpha_resp * response_loss
            + self.alpha_task * seg_loss
        )

        loss_components = {
            "total_loss": total_loss,
            "feature_loss": feature_loss,
            "response_loss": response_loss,
            "dice_loss": dice_loss,
            "ce_loss": ce_loss,
            "seg_loss": seg_loss,
        }

        return total_loss, loss_components
