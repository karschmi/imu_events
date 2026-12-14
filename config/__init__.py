"""
The single source of truth for every knob in the pipeline.

The four steps (align -> data -> train -> eval) used to take argparse flags.
They don't any more: everything is a field of the settings below, and every
field can be set from the environment through its alias. A run is therefore
fully described by the environment it runs in, which is what run.sh sets up.

Layout
------
One module per stage, each owning the settings sections and the run-time knobs
that stage is about, and this file collecting them:

  config/base.py    paths, validators and `ConfigBase` - the alias scheme, the
                    preset source, and the fields no single stage owns
                    (config, sessions, base_dir, steps, ...)
  config/presets.py `PRESETS` - the named configs IMU_CONFIG selects from
  config/data.py    `NpzConfig` (the `npz:` section) and `DataConfig`
                    - align and data: raw_dir, overwrite, make_zip, npz_dir
  config/train.py   `TrainSplitConfig`, `Hyperparams`, `LossConfig` and
                    `TrainConfig` - the fit, plus device and run_dir
  config/eval.py    `EvalConfig` - the train stage plus the decision threshold
  config/__init__   `Settings`, the union of all three, which is what the
                    pipeline steps actually load

Each stage config stands on its own, so a notebook can load just `DataConfig`.
The steps load `Settings`, because every one of them reads across stages: data
needs the split to know which session is held out, eval needs the fit to
rebuild the model.

Where a value comes from, highest priority first:

  1. keyword arguments to `Settings(...)`      (tests, notebooks)
  2. environment variables, by alias           (IMU_DEVICE, IMU_NPZ__WIN_SIZE, ...)
  3. a .env file in the repo root              (same names)
  4. the preset named by IMU_CONFIG            (config/presets.py), or a run's
     config.json snapshot when one is given
  5. the defaults spelled out in the stage modules

Aliases
-------
Nested sections are addressed with a double underscore, so the settings key
`hyperparams.epochs` is the environment variable `IMU_HYPERPARAMS__EPOCHS`.
To check what a given environment produces, print the resolved settings:

    python -c "from config import load_settings; print(load_settings().model_dump_json(indent=2))"

Examples
--------
    IMU_CONFIG=prezi_300 python src/train.py
    IMU_SESSIONS="1 2 3" IMU_HYPERPARAMS__EPOCHS=1 IMU_DEVICE=cpu python src/train.py
"""

from __future__ import annotations

import os

from .base import (
    DEFAULT_CONFIG,
    PRESETS,
    REPO_ROOT,
    RUNS_DIR,
    SRC_DIR,
    ConfigBase,
    config_source,
    resolve_config_overrides,
    resolve_path,
)
from .data import DataConfig, NpzConfig
from .eval import EvalConfig
from .train import Hyperparams, LossConfig, TrainConfig, TrainSplitConfig

__all__ = [
    "ConfigBase",
    "DEFAULT_CONFIG",
    "PRESETS",
    "DataConfig",
    "EvalConfig",
    "Hyperparams",
    "LossConfig",
    "NpzConfig",
    "REPO_ROOT",
    "RUNS_DIR",
    "SRC_DIR",
    "Settings",
    "TrainConfig",
    "TrainSplitConfig",
    "config_source",
    "load_settings",
    "resolve_config_overrides",
    "resolve_path",
]


class Settings(DataConfig, EvalConfig):
    """Every stage at once - the object the pipeline steps load.

    `EvalConfig` brings the train stage with it, so this is data + train + eval
    with each field declared exactly once.
    """


def load_settings(
    config: str | os.PathLike | None = None,
    model: type[ConfigBase] = Settings,
    **overrides,
):
    """Load settings. An explicit `config` wins over IMU_CONFIG.

    Pass `model` to load a single stage, e.g. `load_settings(model=DataConfig)`.
    """
    if config is None:
        return model(**overrides)
    with config_source(config):
        if str(config).endswith(".json"):
            # A run snapshot already carries its `config` field; passing the
            # path as init kwarg would shadow it with the file name.
            return model(**overrides)
        return model(config=str(config), **overrides)
