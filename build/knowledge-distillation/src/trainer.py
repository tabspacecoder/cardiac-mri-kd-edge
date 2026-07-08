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

    Up to five loss terms are available — skip-connection feature
    distillation, per-block transformer distillation, attention map
    distillation, response (logit) distillation, and task loss — each gated
    independently by its ``config.alpha_*`` weight, plus ``config.no_distill``
    for a task-loss-only baseline.

    Hooks are registered on both models to capture multi-scale features, but
    only for the categories whose alpha is nonzero (see ``self._distill_skip``
    /``_distill_block``/``_distill_attn``), so a zero weight fully skips the
    associated hook and compute cost rather than just zeroing its loss term.

    .. note::
        Per-block distillation (``alpha_block``) is cheap: it reads outputs
        already computed by the normal forward pass. Attention distillation
        (``alpha_attn``) is not: :meth:`_patch_attention_modules` re-computes
        the full Q·K attention matrix inside each Attention forward pass so
        that attention weights are accessible to the hook, roughly doubling
        the encoder's FLOPs on *both* models during training. Against a large
        ViT teacher (24-32 layers) on 3D SAX volumes this is the dominant
        training cost, so ``alpha_attn`` defaults to 0.0 in
        :mod:`src.args`. The patch is not applied at inference time, so it
        never affects the exported student.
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

        # Each hook category is gated on its own alpha so a zero weight fully
        # skips the associated cost — in particular attn distillation, whose
        # monkey-patch recomputes full Q.K attention on every step for both
        # models and roughly doubles encoder cost.
        self._distill_skip = not config.no_distill and config.alpha_skip > 0
        self._distill_block = not config.no_distill and config.alpha_block > 0
        self._distill_attn = not config.no_distill and config.alpha_attn > 0

        if self._distill_attn:
            self._patch_attention_modules(self.teacher)
            self._patch_attention_modules(self.student)
        self._register_hooks()

        teacher_embed_dim = int(self.teacher.encoder.cls_token.shape[-1])
        student_embed_dim = int(self.student.encoder.cls_token.shape[-1])
        teacher_n_heads = int(self.teacher.encoder.blocks[0].attn.n_heads)
        student_n_heads = int(self.student.encoder.blocks[0].attn.n_heads)

        teacher_skip_dims = self._get_skip_dims(self.teacher)
        student_skip_dims = self._get_skip_dims(self.student)

        n_dims = 3 if self.primary_view == "sax" else 2

        teacher_depth = len(self.teacher.encoder.blocks)
        student_depth = len(self.student.encoder.blocks)
        self._teacher_block_indices = [
            int(i * teacher_depth // student_depth) for i in range(student_depth)
        ]
        self._student_block_indices = list(range(student_depth))

        num_classes = int(self.student.out_chans) if hasattr(self.student, "out_chans") else 4

        # In no_distill mode all distillation alphas are zeroed so only task loss fires.
        self.kd_loss = KDLoss(
            alpha_skip=0.0 if config.no_distill else config.alpha_skip,
            alpha_block=0.0 if config.no_distill else config.alpha_block,
            alpha_attn=0.0 if config.no_distill else config.alpha_attn,
            alpha_resp=0.0 if config.no_distill else config.alpha_resp,
            alpha_task=config.alpha_task,
            temperature=config.temperature,
            skip_dims_student=student_skip_dims,
            skip_dims_teacher=teacher_skip_dims,
            block_dim_student=student_embed_dim,
            block_dim_teacher=teacher_embed_dim,
            attn_heads_student=student_n_heads,
            attn_heads_teacher=teacher_n_heads,
            n_dims=n_dims,
            num_classes=num_classes,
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
        self.metric_history: list[dict[str, float]] = []

        student_params = sum(p.numel() for p in self.student.parameters())
        teacher_params = sum(p.numel() for p in self.teacher.parameters())
        logger.info(f"Student: {student_params:,} params | Teacher: {teacher_params:,} params")
        logger.info(f"Compression ratio: {teacher_params / student_params:.2f}×")
        mode = "baseline (task-loss only)" if config.no_distill else "full KD"
        logger.info(f"Training mode: {mode}")

    def _patch_attention_modules(self, model: nn.Module) -> None:
        """Monkey-patch each Attention.forward to store raw attention weights.

        The cinema package is installed from source, so rather than modifying
        it we replace each Attention module's ``forward`` instance attribute
        with a wrapper that recomputes and stores the Q·K softmax matrix.

        Cost: the wrapper performs an extra Q·K matrix multiply per block,
        roughly doubling encoder cost during training.  The patch is *not*
        applied at inference time (only called from __init__ during training).

        Args:
            model: ConvUNetR model whose encoder.blocks will be patched.
        """
        if not hasattr(model, "encoder"):
            return

        for block in model.encoder.blocks:
            attn = block.attn
            _orig_forward = attn.forward

            def _make_wrapped_forward(
                orig: Any,
                instance: nn.Module,
            ) -> Any:
                def wrapped(
                    q: Tensor,
                    k: Tensor | None = None,
                ) -> Tensor:
                    out = orig(q, k)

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
                    instance.attention_weights = attn_mat.softmax(dim=-1)

                    return out

                return wrapped

            attn.forward = _make_wrapped_forward(_orig_forward, attn)

    def _get_skip_dims(self, model: nn.Module) -> list[int]:
        """Extract channel dimensions for each skip-connection conv block.

        Args:
            model: ConvUNetR model.

        Returns:
            List of channel counts for each conv block's skip features.
        """
        skip_dims = []
        if hasattr(model, "enc_down_dict"):
            down_module = model.enc_down_dict[self.primary_view]
            for block in down_module.conv_blocks:
                if hasattr(block, "conv") and len(block.conv) > 0:
                    last_conv = block.conv[-1]
                    if hasattr(last_conv, "conv1"):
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
                if hasattr(module, "attention_weights") and module.attention_weights is not None:
                    registry.append(module.attention_weights)
            return hook

        if not hasattr(self.teacher, "encoder"):
            raise AttributeError("Teacher model has no 'encoder' attribute")
        if not hasattr(self.student, "encoder"):
            raise AttributeError("Student model has no 'encoder' attribute")

        if self._distill_block:
            for block in self.teacher.encoder.blocks:
                block.register_forward_hook(make_block_hook(self._teacher_block_outputs))
            for block in self.student.encoder.blocks:
                block.register_forward_hook(make_block_hook(self._student_block_outputs))

        if self._distill_attn:
            for block in self.teacher.encoder.blocks:
                block.attn.register_forward_hook(make_attn_hook(self._teacher_attn_outputs))
            for block in self.student.encoder.blocks:
                block.attn.register_forward_hook(make_attn_hook(self._student_attn_outputs))

        if self._distill_skip:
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
        """Align student and teacher blocks via depth index mapping.

        Args:
            student_blocks: All student block outputs.
            teacher_blocks: All teacher block outputs.

        Returns:
            Aligned (student_blocks, teacher_blocks) for distillation.
        """
        if not teacher_blocks:
            return student_blocks, teacher_blocks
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

        student_logits = self.student(image_dict)

        # Skip teacher forward entirely in baseline mode — saves ~50% step time
        # since the teacher is a large ViT and its outputs are unused when all
        # distillation alphas are zero.
        if not self.config.no_distill:
            with torch.no_grad():
                teacher_logits_view = self.teacher(image_dict)[self.primary_view]
        else:
            teacher_logits_view = torch.zeros_like(student_logits[self.primary_view])

        student_logits_view = student_logits[self.primary_view]
        targets = label_dict[self.primary_view]

        if targets.dim() > student_logits_view.dim() - 1:
            targets = targets.squeeze(1)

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
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=5.0)
        self.optimizer.step()

        return loss_components

    def validate(self, val_loader: DataLoader) -> dict[str, float]:
        """Run validation and return average Dice score.

        Args:
            val_loader: Validation data loader.

        Returns:
            Dictionary with key ``val_dice``.
        """
        self.student.eval()
        total_dice = 0.0
        total_samples = 0

        with torch.no_grad():
            for image_dict, label_dict in val_loader:
                image_dict = {k: v.to(self.device) for k, v in image_dict.items()}
                label_dict = {k: v.to(self.device) for k, v in label_dict.items()}

                student_logits = self.student(image_dict)
                self._clear_hooks()
                student_logits_view = student_logits[self.primary_view]
                targets = label_dict[self.primary_view]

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

    def train_epoch(self, train_loader: DataLoader) -> dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader.

        Returns:
            Dictionary of average training loss components.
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

        return {k: v / num_batches for k, v in total_losses.items()}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epoch_logger: Any | None = None,
    ) -> None:
        """Run the full training loop.

        Args:
            train_loader: Training data loader.
            val_loader: Optional validation data loader.
            epoch_logger: Optional :class:`~src.run_io.EpochLogger` instance;
                if provided, per-epoch metrics are streamed to a CSV file.
        """
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.epoch, self.config.epochs):
            self.epoch = epoch

            train_metrics = self.train_epoch(train_loader)
            logger.info(
                f"Epoch {epoch} — "
                + ", ".join(f"{k}: {v:.4f}" for k, v in train_metrics.items())
            )

            row: dict[str, float] = {"epoch": float(epoch), **train_metrics}

            if val_loader is not None and epoch % self.config.eval_interval == 0:
                val_metrics = self.validate(val_loader)
                logger.info(f"Epoch {epoch} — Val Dice: {val_metrics['val_dice']:.4f}")
                row.update(val_metrics)

                if val_metrics["val_dice"] > self.best_val_dice:
                    self.best_val_dice = val_metrics["val_dice"]
                    self.save_checkpoint(self.config.output_dir / "best_model.pt")

            self.metric_history.append(row)
            if epoch_logger is not None:
                epoch_logger.log(epoch, {k: v for k, v in row.items() if k != "epoch"})

            self.scheduler.step()

        self.save_checkpoint(self.config.output_dir / "final_model.pt")
        logger.info("Training complete!")

    def save_checkpoint(self, filepath: Path | str) -> None:
        """Save a training checkpoint.

        Args:
            filepath: Path to save the checkpoint.
        """
        filepath = Path(filepath)
        torch.save(
            {
                "epoch": self.epoch,
                "student_state_dict": self.student.state_dict(),
                "kd_loss_state_dict": self.kd_loss.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_dice": self.best_val_dice,
            },
            filepath,
        )
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: Path | str) -> None:
        """Load a training checkpoint.

        Args:
            filepath: Path to the checkpoint file.
        """
        filepath = Path(filepath)
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)

        self.student.load_state_dict(checkpoint["student_state_dict"])
        self.kd_loss.load_state_dict(checkpoint["kd_loss_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_val_dice = checkpoint["best_val_dice"]

        logger.info(f"Checkpoint loaded from {filepath}")


# Backward-compatibility alias
KDTrainer = HybridDistillationTrainer
