"""
The eval stage: src/eval.py.

Scoring a run means rebuilding what it was trained with, so `EvalConfig`
inherits the train stage wholesale and adds the one thing that is decided at
evaluation time: the decision threshold.
"""

from __future__ import annotations

from pydantic import AliasChoices

from .base import Field
from .train import TrainConfig

__all__ = ["EvalConfig"]


class EvalConfig(TrainConfig):
    """What src/eval.py needs on top of the train stage."""

    threshold: float = Field(
        default=0.5,
        validation_alias=AliasChoices("IMU_THRESHOLD", "threshold"),
        description="eval: probability above which a label counts as present",
        ge=0.0,
        le=1.0,
    )
