"""
The train stage: src/train.py.

Holds the three YAML sections that describe the fit - `train_split:`,
`hyperparams:` and `loss:` - plus the two run-time knobs train.py owns,
`device` and `run_dir`. src/eval.py reads all of these as well: it has to
rebuild the same model and open the same split, so they are declared here once
and inherited rather than repeated.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices

from .base import BaseModel, ConfigBase, Field, NoneableInt, RepoPath

__all__ = ["Hyperparams", "LossConfig", "TrainConfig", "TrainSplitConfig"]


class TrainSplitConfig(BaseModel):
    """`train_split:` - which session is train, val and test, and how it is cut."""

    type: Literal["session", "mixed", "holdout"] = "session"
    test_sess: list[int] = Field(default_factory=lambda: [3])
    val_sess: list[int] = Field(default_factory=lambda: [2])
    standardize: bool = False
    test_stride: int = 50
    val_stride: int = 300
    test_num_players: NoneableInt = None
    test_max_obs_per_player: int = 10**25
    test_players: list[int] | None = None


class Hyperparams(BaseModel):
    """`hyperparams:` - optimizer, model size, sampling and early stopping."""

    lr: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 32
    epochs: int = 100
    patience: int = 6
    min_delta: float = 0.001
    dropout: float = 0.3
    num_filters: int = 64
    num_files_per_group: int = 30
    max_zero_mask_fraction: float = 1
    early_stopping_metric: Literal["macro_f1", "val_loss"] = "macro_f1"
    max_or_min: Literal["max", "min"] = "max"
    max_non_event_fraction: float = 0.2


class LossConfig(BaseModel):
    """`loss:` - the torch.nn criterion train.py and eval.py score with."""

    type: Literal["BCEWithLogitsLoss", "BCELoss"] = "BCEWithLogitsLoss"


class TrainConfig(ConfigBase):
    """What src/train.py needs on top of the shared fields."""

    train_split: TrainSplitConfig = Field(default_factory=TrainSplitConfig)
    hyperparams: Hyperparams = Field(default_factory=Hyperparams)
    loss: LossConfig = Field(default_factory=LossConfig)

    device: str = Field(
        default="auto",
        validation_alias=AliasChoices("IMU_DEVICE", "device"),
        description="train/eval: auto, cpu, cuda or mps",
    )
    run_dir: RepoPath | None = Field(
        default=None,
        validation_alias=AliasChoices("IMU_RUN_DIR", "run_dir"),
        description="train: where to write the run; eval: which run to score",
    )

    def legacy_cfg(self) -> dict:
        """The plain-dict view that `processing.run_model_utils` still expects."""
        return {"train_split": self.train_split.model_dump()}
