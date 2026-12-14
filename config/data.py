"""
The data stage: src/align.py and src/data.py.

`NpzConfig` is the YAML `npz:` section - it defines what a window is, which
signals it carries and which columns are the labels. The npz folder name is
derived from it, so it also decides which dataset a later stage opens.

`DataConfig` adds the knobs the two preparation steps run with.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices

from .base import REPO_ROOT, BaseModel, ConfigBase, Field, RepoPath

__all__ = ["DataConfig", "NpzConfig"]


class NpzConfig(BaseModel):
    """`npz:` - what a window is, and which signals and labels it carries."""

    event_dir: RepoPath = REPO_ROOT / "data" / "events_merged_aligned"
    win_size: int = 600
    resamples_per_event: int = 5
    # int | float, and in that order: the npz folder name embeds this value, so
    # a config that says 1 has to stay "ratio1" rather than become "ratio1.0".
    ratio_event: int | float = 1
    feature_cols: list[str] = Field(
        default_factory=lambda: [
            "accelerometer x", "accelerometer y", "accelerometer z",
            "gyroscope x", "gyroscope y", "gyroscope z",
            "quaternion 1", "quaternion i", "quaternion j", "quaternion k",
        ]
    )
    target_events: dict[str, str] = Field(
        default_factory=lambda: {
            "acc": "acceleration_event_aligned",
            "dec": "deceleration_event_aligned",
            "sprint": "sprint_event_aligned",
        }
    )
    freq_labelling: bool = False
    event_align: int = 0
    min_event_test_fraction: float = 0.13

    @property
    def event_cols(self) -> list[str]:
        """The merged-CSV columns the labels are read from."""
        return list(self.target_events.values())

    @property
    def label_names(self) -> list[str]:
        """The short label names, in model-output order."""
        return list(self.target_events.keys())


class DataConfig(ConfigBase):
    """What src/align.py and src/data.py need on top of the shared fields."""

    npz: NpzConfig = Field(default_factory=NpzConfig)

    raw_dir: RepoPath = Field(
        default=REPO_ROOT / "data" / "raw" / "hockey",
        validation_alias=AliasChoices("IMU_RAW_DIR", "raw_dir"),
        description="align: the raw practice folders",
    )
    overwrite: bool = Field(
        default=False,
        validation_alias=AliasChoices("IMU_OVERWRITE", "overwrite"),
        description="align: re-align sessions whose merged CSV already exists",
    )
    make_zip: bool = Field(
        default=True,
        validation_alias=AliasChoices("IMU_MAKE_ZIP", "make_zip"),
        description="data: also zip the npz folder (the zip is for Kaggle upload)",
    )

    @property
    def npz_dir(self) -> Path:
        """The npz folder name encodes the three parameters that define a variant."""
        variant = (
            f"w{self.npz.win_size}"
            f"_res{self.npz.resamples_per_event}"
            f"_ratio{self.npz.ratio_event}"
        )
        return self.base_dir / "npz" / variant
