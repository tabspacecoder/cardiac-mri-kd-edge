"""Smoke tests: loss shapes, model construction, and reproducibility utilities.

These tests run entirely offline — no HuggingFace downloads, no GPU required.
They verify that the key primitives are wired up correctly and that shapes are
as expected.

Run with:
    uv run python -m pytest tests/ -v
"""

from __future__ import annotations

import random
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ── DiceLoss ────────────────────────────────────────────────────────────────

class TestDiceLoss:
    def test_output_is_scalar(self) -> None:
        from src.losses import DiceLoss

        loss = DiceLoss(num_classes=4)
        logits = torch.randn(2, 4, 8, 8, 4)
        targets = torch.randint(0, 4, (2, 8, 8, 4))
        out = loss(logits, targets)
        assert out.shape == torch.Size([])

    def test_perfect_prediction_near_zero(self) -> None:
        from src.losses import DiceLoss

        loss = DiceLoss(num_classes=4)
        targets = torch.randint(0, 4, (1, 8, 8, 4))
        # Construct logits that argmax to the targets exactly
        logits = torch.full((1, 4, 8, 8, 4), -10.0)
        logits.scatter_(1, targets.unsqueeze(1), 10.0)
        out = loss(logits, targets)
        assert out.item() < 0.05

    def test_num_classes_propagated(self) -> None:
        from src.losses import DiceLoss

        loss2 = DiceLoss(num_classes=2)
        assert loss2.num_classes == 2
        loss4 = DiceLoss(num_classes=4)
        assert loss4.num_classes == 4


# ── KDLoss ──────────────────────────────────────────────────────────────────

class TestKDLoss:
    def _make_loss(self, n_dims: int = 3) -> object:
        from src.losses import KDLoss

        return KDLoss(
            skip_dims_student=[8],
            skip_dims_teacher=[16],
            block_dim_student=64,
            block_dim_teacher=128,
            attn_heads_student=2,
            attn_heads_teacher=4,
            n_dims=n_dims,
            num_classes=4,
        )

    def test_forward_returns_scalar_and_dict(self) -> None:
        loss = self._make_loss()
        B, C, H, W, D = 1, 4, 8, 8, 4
        spatial = (H, W, D)

        s_skip = [torch.randn(B, 8, *spatial)]
        t_skip = [torch.randn(B, 16, *spatial)]
        s_block = [torch.randn(B, 16, 64)]
        t_block = [torch.randn(B, 16, 128)]
        s_attn = [torch.randn(B, 2, 16, 16)]
        t_attn = [torch.randn(B, 4, 16, 16)]
        s_logits = torch.randn(B, C, *spatial)
        t_logits = torch.randn(B, C, *spatial)
        targets = torch.randint(0, C, (B, *spatial))

        total, components = loss(
            s_skip, t_skip, s_block, t_block, s_attn, t_attn, s_logits, t_logits, targets
        )
        assert total.shape == torch.Size([])
        assert "total_loss" in components
        assert "dice_loss" in components

    def test_no_distill_mode_skip_and_block_zero(self) -> None:
        from src.losses import KDLoss

        loss = KDLoss(alpha_skip=0, alpha_block=0, alpha_attn=0, alpha_resp=0, alpha_task=1.0)
        s_logits = torch.randn(1, 4, 8, 8, 4)
        t_logits = torch.randn(1, 4, 8, 8, 4)
        targets = torch.randint(0, 4, (1, 8, 8, 4))
        total, c = loss([], [], [], [], [], [], s_logits, t_logits, targets)
        assert c["skip_loss"].item() == 0.0
        assert c["block_loss"].item() == 0.0
        assert c["attn_loss"].item() == 0.0


# ── set_global_seeds ─────────────────────────────────────────────────────────

class TestSetGlobalSeeds:
    def test_reproducible_torch_randn(self) -> None:
        from src.seeds import set_global_seeds

        set_global_seeds(0)
        a = torch.randn(10)
        set_global_seeds(0)
        b = torch.randn(10)
        assert torch.allclose(a, b)

    def test_reproducible_numpy(self) -> None:
        from src.seeds import set_global_seeds

        set_global_seeds(42)
        a = np.random.randn(10)
        set_global_seeds(42)
        b = np.random.randn(10)
        assert np.allclose(a, b)

    def test_reproducible_python_random(self) -> None:
        from src.seeds import set_global_seeds

        set_global_seeds(7)
        a = [random.random() for _ in range(10)]
        set_global_seeds(7)
        b = [random.random() for _ in range(10)]
        assert a == b


# ── EpochLogger ──────────────────────────────────────────────────────────────

class TestEpochLogger:
    def test_csv_written_and_readable(self, tmp_path: object) -> None:
        import pandas as pd
        from src.run_io import EpochLogger

        logger = EpochLogger(tmp_path)
        logger.log(0, {"train_loss": 1.0, "val_dice": 0.5})
        logger.log(1, {"train_loss": 0.8, "val_dice": 0.6})
        logger.close()

        df = pd.read_csv(tmp_path / "training_log.csv")
        assert list(df.columns) == ["epoch", "train_loss", "val_dice"]
        assert len(df) == 2
        assert df.iloc[1]["val_dice"] == pytest.approx(0.6)


# ── dump_config ───────────────────────────────────────────────────────────────

class TestDumpConfig:
    def test_json_round_trip(self, tmp_path: object) -> None:
        import json
        from pathlib import Path
        from src.args import RunConfig
        from src.constants import Datasets, Task, View
        from src.run_io import dump_config

        config = RunConfig(
            dataset=[Datasets.ACDC],
            task=Task.SEGMENTATION,
            views=[View.SAX],
            seed=0,
            run_seed=42,
            data_dir=None,
            download=False,
            preset="tiny",
            epochs=10,
            batch_size=2,
            lr=1e-3,
            workers=2,
            eval_interval=5,
            no_distill=False,
            alpha_skip=0.5,
            alpha_block=1.0,
            alpha_attn=0.5,
            alpha_resp=1.0,
            alpha_task=1.0,
            temperature=4.0,
            output_dir=Path(tmp_path),
        )
        dump_config(config, Path(tmp_path))
        payload = json.loads((Path(tmp_path) / "run_config.json").read_text())
        assert payload["preset"] == "tiny"
        assert payload["run_seed"] == 42
        assert payload["no_distill"] is False


# ── evaluate_model smoke ──────────────────────────────────────────────────────

class TestEvaluateModel:
    """Verify evaluate_model returns the expected keys without crashing."""

    def _make_dummy_loader(self) -> object:
        from torch.utils.data import DataLoader, TensorDataset

        images = torch.randn(4, 1, 16, 16, 8)
        labels = torch.randint(0, 4, (4, 1, 16, 16, 8))
        ds = TensorDataset(images, labels)

        # Wrap to yield (image_dict, label_dict) as the real datasets do
        class _DictDataset(torch.utils.data.Dataset):
            def __init__(self, imgs: object, lbls: object) -> None:
                self.imgs = imgs
                self.lbls = lbls

            def __len__(self) -> int:
                return len(self.imgs)

            def __getitem__(self, i: int) -> tuple:
                return {"sax": self.imgs[i]}, {"sax": self.lbls[i]}

        return DataLoader(_DictDataset(images, labels), batch_size=1)

    def _make_dummy_model(self, num_classes: int = 4) -> object:
        class _Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv3d(1, num_classes, 1)

            def forward(self, x: dict) -> dict:
                return {"sax": self.conv(x["sax"])}

        return _Model()

    def test_returns_expected_keys(self) -> None:
        from src.evaluate import evaluate_model

        model = self._make_dummy_model()
        loader = self._make_dummy_loader()
        device = torch.device("cpu")

        metrics = evaluate_model(model, loader, device, view="sax", compute_hd95=False, compute_ef=False)
        assert "dice_per_class" in metrics
        assert "dice_macro" in metrics
        assert "hd95_per_class" in metrics
        assert "ef_mae" in metrics

    def test_dice_per_class_length(self) -> None:
        from src.evaluate import evaluate_model

        model = self._make_dummy_model()
        loader = self._make_dummy_loader()
        metrics = evaluate_model(
            model, loader, torch.device("cpu"), view="sax",
            num_classes=4, compute_hd95=False, compute_ef=False,
        )
        assert len(metrics["dice_per_class"]) == 4
