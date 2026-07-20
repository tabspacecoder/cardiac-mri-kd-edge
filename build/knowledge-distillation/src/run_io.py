"""Utilities for serialising RunConfig and logging per-epoch metrics to CSV."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

from cinema.log import get_logger

from src.args import RunConfig

logger = get_logger(__name__)


def dump_config(config: RunConfig, output_dir: Path) -> None:
    """Write the resolved RunConfig to ``<output_dir>/run_config.json``.

    Args:
        config: Typed run configuration.
        output_dir: Directory to write into (created if absent).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run_config.json"

    def _serialise(v: object) -> object:
        if hasattr(v, "value"):
            return v.value
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, list):
            return [_serialise(i) for i in v]
        return v

    payload = {k: _serialise(v) for k, v in dataclasses.asdict(config).items()}
    path.write_text(json.dumps(payload, indent=2))
    logger.info(f"RunConfig saved to {path}")


def load_split_seed(checkpoint: Path | str | None) -> int:
    """Return the ``run_seed`` used to build this checkpoint's train/val/test split.

    Reads ``run_config.json`` from the checkpoint's directory (written by
    :func:`dump_config` at training time) and returns its ``run_seed`` field.
    This **must** match the seed passed to ``build_dataloader`` at evaluation
    or timing time — otherwise datasets with a seed-dependent random split
    (currently only ACDC; M&Ms/M&Ms2/Landmark use fixed pre-defined splits)
    will regenerate a *different* train/val/test partition than the one
    actually used during training, silently leaking training patients into
    the "held-out" val/test set being evaluated.

    Args:
        checkpoint: Path to a student checkpoint (.pt), or None if evaluating
            an untrained (random-weight) student.

    Returns:
        The training ``run_seed`` if it can be recovered, else ``0`` — which
        matches ``build_dataloader``'s own default, so behaviour is unchanged
        when no checkpoint/config is available (e.g. untrained-student runs).
    """
    if checkpoint is None:
        return 0
    config_path = Path(checkpoint).parent / "run_config.json"
    if not config_path.exists():
        logger.warning(
            f"No run_config.json found next to {checkpoint} — falling back to "
            "split seed 0. If this checkpoint was trained with a different "
            "run_seed, evaluation may leak training patients into the val/test set."
        )
        return 0
    cfg = json.loads(config_path.read_text())
    seed = cfg.get("run_seed")
    if seed is None:
        logger.warning(f"{config_path} has no 'run_seed' field — falling back to split seed 0.")
        return 0
    return int(seed)


class EpochLogger:
    """Streams per-epoch training and validation metrics to a CSV file.

    The file is flushed after every epoch so partial runs are readable.

    Args:
        output_dir: Directory to write ``training_log.csv`` into.
    """

    _ALWAYS_COLS = ("epoch",)

    def __init__(self, output_dir: Path) -> None:
        """Initialise the logger and open the CSV file.

        Args:
            output_dir: Directory to write ``training_log.csv`` into.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        self._path = output_dir / "training_log.csv"
        self._file = self._path.open("w", newline="")
        self._writer: csv.DictWriter | None = None
        logger.info(f"Epoch log → {self._path}")

    def log(self, epoch: int, metrics: dict[str, float]) -> None:
        """Append one row of metrics for the given epoch.

        The header is written on the first call; subsequent calls must supply
        the same keys (extras are silently ignored).

        Args:
            epoch: Current epoch number (0-indexed).
            metrics: Scalar metrics to record.
        """
        row = {"epoch": epoch, **metrics}
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow({k: row.get(k, "") for k in self._writer.fieldnames})
        self._file.flush()

    def close(self) -> None:
        """Close the underlying file handle."""
        self._file.close()
