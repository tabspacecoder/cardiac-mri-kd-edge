"""Knowledge distillation trainer for cardiac MRI segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cinema.log import get_logger
from src.args import RunConfig
from src.constants import Task
from src.losses import KDLoss

logger = get_logger(__name__)


class HybridDistillationTrainer:
    """Knowledge distillation trainer orchestrating teacher-student training.

    Expects pre-built frozen ``teacher`` and trainable ``student`` models
    (typically :class:`cinema.ConvUNetR` instances) and a typed
    :class:`~src.args.RunConfig`.

    Hooks are registered on both models' ``encoder`` modules to capture
    intermediate ViT outputs for feature distillation.
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        config: RunConfig,
        device: torch.device | None = None,
    ) -> None:
        """Initialize the KD trainer.

        Args:
            teacher: Frozen teacher model (e.g. ConvUNetR).
            student: Trainable student model (e.g. ConvUNetR).
            config: Typed run configuration.
            device: Device to train on. Auto-detects CUDA if None.

        Raises:
            ValueError: If ``config.task`` is not ``Task.SEGMENTATION``.
        """
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.config = config
        self.primary_view = config.views[0]

        if config.task != Task.SEGMENTATION:
            raise ValueError(
                f"KDTrainer currently only supports segmentation, got {config.task}"
            )

        self.teacher = teacher.to(self.device)
        self.student = student.to(self.device)

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        self.teacher.eval()

        # Hooks for feature extraction
        self._teacher_vit_output: Tensor | None = None
        self._student_vit_output: Tensor | None = None
        self._register_hooks()

        # Infer embedding dimensions from cls token
        teacher_embed_dim = int(self.teacher.encoder.cls_token.shape[-1])
        student_embed_dim = int(self.student.encoder.cls_token.shape[-1])

        self.kd_loss = KDLoss(
            alpha_feat=config.alpha_feat,
            alpha_resp=config.alpha_resp,
            alpha_task=config.alpha_task,
            temperature=config.temperature,
            feature_dim_student=student_embed_dim,
            feature_dim_teacher=teacher_embed_dim,
        )
        self.kd_loss.to(self.device)

        self.optimizer = torch.optim.AdamW(
            list(self.student.parameters()) + list(self.kd_loss.parameters()),
            lr=config.lr,
            weight_decay=0.01,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs, eta_min=1e-6
        )

        self.epoch = 0
        self.best_val_dice = 0.0

        student_params = sum(p.numel() for p in self.student.parameters())
        teacher_params = sum(p.numel() for p in self.teacher.parameters())
        logger.info(f"Student model: {student_params:,} parameters")
        logger.info(f"Teacher model: {teacher_params:,} parameters")
        logger.info(f"Compression ratio: {teacher_params / student_params:.2f}x")

    def _register_hooks(self) -> None:
        """Register forward hooks on teacher and student encoders."""

        def teacher_hook(
            module: nn.Module,
            input: tuple[Any, ...],
            output: Tensor,
        ) -> None:
            self._teacher_vit_output = output

        def student_hook(
            module: nn.Module,
            input: tuple[Any, ...],
            output: Tensor,
        ) -> None:
            self._student_vit_output = output

        if not hasattr(self.teacher, "encoder"):
            raise AttributeError("Teacher model has no 'encoder' attribute")
        if not hasattr(self.student, "encoder"):
            raise AttributeError("Student model has no 'encoder' attribute")

        self.teacher.encoder.register_forward_hook(teacher_hook)
        self.student.encoder.register_forward_hook(student_hook)

    def train_step(
        self,
        image_dict: dict[str, Tensor],
        label_dict: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Execute a single training step.

        Args:
            image_dict: Input images per view.
            label_dict: Ground truth labels per view.

        Returns:
            Dictionary of loss components.
        """
        self.optimizer.zero_grad()

        image_dict = {k: v.to(self.device) for k, v in image_dict.items()}
        label_dict = {k: v.to(self.device) for k, v in label_dict.items()}

        # Teacher forward (frozen)
        self._teacher_vit_output = None
        with torch.no_grad():
            teacher_logits = self.teacher(image_dict)

        teacher_vit_output = self._teacher_vit_output
        if teacher_vit_output is None:
            raise RuntimeError("Failed to extract teacher ViT output — hook not called")

        # Student forward
        self._student_vit_output = None
        student_logits = self.student(image_dict)

        student_vit_output = self._student_vit_output
        if student_vit_output is None:
            raise RuntimeError("Failed to extract student ViT output — hook not called")

        # Extract primary view logits and labels
        student_logits_view = student_logits[self.primary_view]
        teacher_logits_view = teacher_logits[self.primary_view]
        targets = label_dict[self.primary_view]

        # Squeeze singleton channel dimension if present
        if targets.dim() > student_logits_view.dim() - 1:
            targets = targets.squeeze(1)

        total_loss, loss_components = self.kd_loss(
            student_vit_output=student_vit_output,
            teacher_vit_output=teacher_vit_output,
            student_logits=student_logits_view,
            teacher_logits=teacher_logits_view,
            targets=targets,
        )

        total_loss.backward()
        self.optimizer.step()

        return loss_components

    def validate(
        self,
        val_loader: DataLoader,
    ) -> dict[str, float]:
        """Run validation.

        Args:
            val_loader: Validation data loader.

        Returns:
            Dictionary of validation metrics.
        """
        self.student.eval()
        total_dice = 0.0
        total_samples = 0

        with torch.no_grad():
            for image_dict, label_dict in val_loader:
                image_dict = {k: v.to(self.device) for k, v in image_dict.items()}
                label_dict = {k: v.to(self.device) for k, v in label_dict.items()}

                student_logits = self.student(image_dict)
                student_logits_view = student_logits[self.primary_view]
                targets = label_dict[self.primary_view]

                # Squeeze singleton channel dimension if present
                if targets.dim() > student_logits_view.dim() - 1:
                    targets = targets.squeeze(1)

                pred_labels = torch.argmax(student_logits_view, dim=1)
                dice = self._compute_dice(pred_labels, targets)
                total_dice += dice * targets.shape[0]
                total_samples += targets.shape[0]

        avg_dice = total_dice / total_samples if total_samples > 0 else 0.0
        return {"val_dice": avg_dice}

    def _compute_dice(
        self,
        pred: Tensor,
        target: Tensor,
        num_classes: int = 4,
    ) -> float:
        """Compute average Dice score across classes.

        Args:
            pred: Predicted labels, (B, *spatial).
            target: Ground truth labels, (B, *spatial).
            num_classes: Number of classes.

        Returns:
            Average Dice score.
        """
        dice_scores = []
        for c in range(num_classes):
            pred_c = (pred == c).float()
            target_c = (target == c).float()
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            if union > 0:
                dice_scores.append((2.0 * intersection / union).item())
        return sum(dice_scores) / len(dice_scores) if dice_scores else 0.0

    def train_epoch(
        self,
        train_loader: DataLoader,
    ) -> dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader.

        Returns:
            Dictionary of average training metrics.
        """
        self.student.train()

        total_losses: dict[str, float] = {}
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {self.epoch}")
        for image_dict, label_dict in pbar:
            loss_components = self.train_step(image_dict, label_dict)

            for k, v in loss_components.items():
                if isinstance(v, Tensor):
                    v = v.item()
                total_losses[k] = total_losses.get(k, 0.0) + v

            num_batches += 1
            pbar.set_postfix(
                {k: f"{v / num_batches:.4f}" for k, v in total_losses.items()}
            )

        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        return avg_losses

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> None:
        """Run the full training loop.

        Args:
            train_loader: Training data loader.
            val_loader: Optional validation data loader.
        """
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.epoch, self.config.epochs):
            self.epoch = epoch

            train_metrics = self.train_epoch(train_loader)
            logger.info(
                f"Epoch {epoch} — "
                + ", ".join(f"{k}: {v:.4f}" for k, v in train_metrics.items())
            )

            if val_loader is not None and epoch % self.config.eval_interval == 0:
                val_metrics = self.validate(val_loader)
                logger.info(
                    f"Epoch {epoch} — Validation Dice: {val_metrics['val_dice']:.4f}"
                )

                if val_metrics["val_dice"] > self.best_val_dice:
                    self.best_val_dice = val_metrics["val_dice"]
                    self.save_checkpoint(self.config.output_dir / "best_model.pt")

            self.scheduler.step()

        self.save_checkpoint(self.config.output_dir / "final_model.pt")
        logger.info("Training complete!")

    def save_checkpoint(self, filepath: Path | str) -> None:
        """Save a training checkpoint.

        Args:
            filepath: Path to save the checkpoint.
        """
        filepath = Path(filepath)
        checkpoint = {
            "epoch": self.epoch,
            "student_state_dict": self.student.state_dict(),
            "kd_loss_state_dict": self.kd_loss.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_dice": self.best_val_dice,
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: Path | str) -> None:
        """Load a training checkpoint.

        Args:
            filepath: Path to the checkpoint file.
        """
        filepath = Path(filepath)
        checkpoint = torch.load(filepath, map_location=self.device)

        self.student.load_state_dict(checkpoint["student_state_dict"])
        self.kd_loss.load_state_dict(checkpoint["kd_loss_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_val_dice = checkpoint["best_val_dice"]

        logger.info(f"Checkpoint loaded from {filepath}")
