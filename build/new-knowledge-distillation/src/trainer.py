"""Knowledge distillation trainer for cardiac MRI segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from cinema.log import get_logger
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.args import RunConfig
from src.constants import Task
from src.losses import KDLoss

logger = get_logger(__name__)


class HybridDistillationTrainer:
    """Knowledge distillation trainer orchestrating teacher-student training.

    Expects pre-built frozen ``teacher`` (typically :class:`cinema.ConvUNetR`)
    and a trainable ``student`` model (:class:`~src.student.Student`) and a
    typed :class:`~src.args.RunConfig`.

    Hooks are registered on both models to capture multi-scale features
    (skip connections, and, when the student has a ViT encoder, transformer
    blocks and attention maps) for comprehensive distillation.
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

        # Multi-scale hook registries
        self._teacher_skip_outputs: list[Tensor] = []
        self._student_skip_outputs: list[Tensor] = []
        self._teacher_block_outputs: list[Tensor] = []
        self._student_block_outputs: list[Tensor] = []
        self._teacher_attn_outputs: list[Tensor] = []
        self._student_attn_outputs: list[Tensor] = []

        self._student_has_encoder = hasattr(self.student, "encoder")

        self._patch_attention_modules(self.teacher)
        if self._student_has_encoder:
            self._patch_attention_modules(self.student)

        self._register_hooks()

        # Infer dimensions from model architectures
        teacher_embed_dim = int(self.teacher.encoder.cls_token.shape[-1])
        teacher_n_heads = int(self.teacher.encoder.blocks[0].attn.n_heads)
        if self._student_has_encoder:
            student_embed_dim = int(self.student.encoder.cls_token.shape[-1])
            student_n_heads = int(self.student.encoder.blocks[0].attn.n_heads)
        else:
            student_embed_dim = 1
            student_n_heads = 1

        # Skip feature channel dimensions
        teacher_skip_dims = self._get_skip_dims(self.teacher)
        student_skip_dims = self._get_skip_dims(self.student)

        # Determine spatial dimensions from primary view
        n_dims = 3 if self.primary_view == "sax" else 2

        # Depth alignment for blocks and attention
        teacher_depth = len(self.teacher.encoder.blocks)
        if self._student_has_encoder:
            student_depth = len(self.student.encoder.blocks)
            self._teacher_block_indices = [
                int(i * teacher_depth // student_depth) for i in range(student_depth)
            ]
        else:
            student_depth = 0
            self._teacher_block_indices = []
        self._student_block_indices = list(range(student_depth))

        self.kd_loss = KDLoss(
            alpha_skip=config.alpha_skip,
            alpha_block=config.alpha_block,
            alpha_attn=config.alpha_attn,
            alpha_resp=config.alpha_resp,
            alpha_task=config.alpha_task,
            temperature=config.temperature,
            skip_dims_student=student_skip_dims,
            skip_dims_teacher=teacher_skip_dims,
            block_dim_student=student_embed_dim,
            block_dim_teacher=teacher_embed_dim,
            attn_heads_student=student_n_heads,
            attn_heads_teacher=teacher_n_heads,
            n_dims=n_dims,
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
        logger.info(
            f"KD loss: skip={config.alpha_skip}, "
            f"block={config.alpha_block}, attn={config.alpha_attn}, "
            f"resp={config.alpha_resp}, task={config.alpha_task}"
        )
        if self._student_has_encoder:
            logger.info(
                f"Block alignment: student {student_depth} -> "
                f"teacher {self._teacher_block_indices}"
            )
        else:
            logger.info("Student is CNN-only — block/attention losses disabled")

    def _patch_attention_modules(self, model: nn.Module) -> None:
        """Monkey-patch Attention.forward to expose attention weights.

        The cinema package is installed system-wide, so we can't modify
        its source. Instead we replace each Attention module's ``forward``
        instance attribute with a wrapper that computes and stores the raw
        attention matrix.  The wrapper accepts ``self`` explicitly because
        it is assigned as an instance attribute (Python does *not* bind it
        automatically in that case).

        Args:
            model: ConvUNetR model whose encoder.blocks will be patched.
        """
        if not hasattr(model, "encoder"):
            return

        for block in model.encoder.blocks:
            attn = block.attn
            # Save the original bound method so we can delegate to it.
            _orig_forward = attn.forward

            def _make_wrapped_forward(
                orig: Any,
                instance: nn.Module,
            ) -> Any:
                def wrapped(
                    q: Tensor,
                    k: Tensor | None = None,
                ) -> Tensor:
                    # ``orig`` is the original *bound* method, so we do
                    # not need to pass ``self`` explicitly.
                    out = orig(q, k)

                    # Reconstruct attention matrix manually
                    if k is None:
                        k = q
                    batch, n_q, _ch = q.shape
                    n_k = k.shape[1]
                    head_dim = instance.head_dim
                    scale = head_dim**-0.5

                    q_proj = (
                        instance.q(q)
                        .reshape(batch, n_q, instance.n_heads, head_dim)
                        .permute(0, 2, 1, 3)
                    )
                    kv = (
                        instance.kv(k)
                        .reshape(batch, n_k, 2, instance.n_heads, head_dim)
                        .permute(2, 0, 3, 1, 4)
                    )
                    k_proj, _v = kv.unbind(0)
                    q_proj = instance.q_norm(q_proj)
                    k_proj = instance.k_norm(k_proj)

                    attn_mat = (q_proj * scale) @ k_proj.transpose(-2, -1)
                    attn_mat = attn_mat.softmax(dim=-1)
                    instance.attention_weights = attn_mat

                    return out

                return wrapped

            # Assign as a plain function.  Because it lives on the
            # *instance*, PyTorch's ``Module.__call__`` will invoke it
            # directly as ``forward(q, k)`` (no implicit ``self``).
            attn.forward = _make_wrapped_forward(_orig_forward, attn)

    def _get_skip_dims(self, model: nn.Module) -> list[int]:
        """Extract channel dimensions for each skip connection conv block.

        Args:
            model: ConvUNetR model.

        Returns:
            List of channel counts for each conv block's skip features.
        """
        skip_dims = []
        if hasattr(model, "enc_down_dict"):
            down_module = model.enc_down_dict[self.primary_view]
            for block in down_module.conv_blocks:
                # Last conv layer in the block determines output channels
                if hasattr(block, "conv") and len(block.conv) > 0:
                    last_conv = block.conv[-1]
                    if hasattr(last_conv, "conv1"):
                        # MaskedConvBlock: conv1.out_channels == in_chans
                        skip_dims.append(last_conv.conv1.out_channels)
        return skip_dims

    def _register_hooks(self) -> None:
        """Register forward hooks on teacher and student for multi-scale features."""

        def make_skip_hook(registry: list[Tensor]) -> Any:
            def hook(module: nn.Module, input: tuple[Any, ...], output: Tensor) -> None:
                registry.append(output)

            return hook

        def make_block_hook(registry: list[Tensor]) -> Any:
            def hook(module: nn.Module, input: tuple[Any, ...], output: Tensor) -> None:
                registry.append(output)

            return hook

        def make_attn_hook(registry: list[Tensor]) -> Any:
            def hook(module: nn.Module, input: tuple[Any, ...], output: Tensor) -> None:
                if (
                    hasattr(module, "attention_weights")
                    and module.attention_weights is not None
                ):
                    registry.append(module.attention_weights)

            return hook

        if not hasattr(self.teacher, "encoder"):
            raise AttributeError("Teacher model has no 'encoder' attribute")

        # Register encoder block hooks on teacher (always has ViT)
        for i, block in enumerate(self.teacher.encoder.blocks):
            block.register_forward_hook(make_block_hook(self._teacher_block_outputs))
            block.attn.register_forward_hook(make_attn_hook(self._teacher_attn_outputs))

        if self._student_has_encoder:
            for i, block in enumerate(self.student.encoder.blocks):
                block.register_forward_hook(make_block_hook(self._student_block_outputs))
                block.attn.register_forward_hook(make_attn_hook(self._student_attn_outputs))

        # Register skip connection hooks
        if hasattr(self.teacher, "enc_down_dict"):
            teacher_down = self.teacher.enc_down_dict[self.primary_view]
            for block in teacher_down.conv_blocks:
                if hasattr(block, "conv") and len(block.conv) > 0:
                    block.conv[-1].register_forward_hook(
                        make_skip_hook(self._teacher_skip_outputs)
                    )

        if hasattr(self.student, "enc_down_dict"):
            student_down = self.student.enc_down_dict[self.primary_view]
            for block in student_down.conv_blocks:
                if hasattr(block, "conv") and len(block.conv) > 0:
                    block.conv[-1].register_forward_hook(
                        make_skip_hook(self._student_skip_outputs)
                    )

    def _clear_hooks(self) -> None:
        """Clear all hook registries."""
        self._teacher_skip_outputs.clear()
        self._student_skip_outputs.clear()
        self._teacher_block_outputs.clear()
        self._student_block_outputs.clear()
        self._teacher_attn_outputs.clear()
        self._student_attn_outputs.clear()

    def _align_blocks(
        self,
        student_blocks: list[Tensor],
        teacher_blocks: list[Tensor],
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Align student and teacher blocks using depth mapping.

        Args:
            student_blocks: All student block outputs.
            teacher_blocks: All teacher block outputs.

        Returns:
            Aligned (student_blocks, teacher_blocks) for distillation.
        """
        aligned_teacher = [teacher_blocks[i] for i in self._teacher_block_indices]
        return student_blocks, aligned_teacher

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
        self._clear_hooks()

        image_dict = {k: v.to(self.device) for k, v in image_dict.items()}
        label_dict = {k: v.to(self.device) for k, v in label_dict.items()}

        # Teacher forward (frozen)
        with torch.no_grad():
            teacher_logits = self.teacher(image_dict)

        # Student forward
        student_logits = self.student(image_dict)

        # Extract primary view logits and labels
        student_logits_view = student_logits[self.primary_view]
        teacher_logits_view = teacher_logits[self.primary_view]
        targets = label_dict[self.primary_view]

        # Squeeze singleton channel dimension if present
        if targets.dim() > student_logits_view.dim() - 1:
            targets = targets.squeeze(1)

        # Align blocks using depth mapping
        student_blocks, teacher_blocks = self._align_blocks(
            self._student_block_outputs,
            self._teacher_block_outputs,
        )
        student_attns, teacher_attns = self._align_blocks(
            self._student_attn_outputs,
            self._teacher_attn_outputs,
        )

        total_loss, loss_components = self.kd_loss(
            student_skips=self._student_skip_outputs,
            teacher_skips=self._teacher_skip_outputs,
            student_blocks=student_blocks,
            teacher_blocks=teacher_blocks,
            student_attns=student_attns,
            teacher_attns=teacher_attns,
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


# Alias for backward compatibility with pipeline.py
KDTrainer = HybridDistillationTrainer
