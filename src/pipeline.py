"""
Shared plumbing for the four pipeline steps (align -> data -> train -> eval).

Every step is a standalone script, but they all need the same things: the
settings (see the config/ package), the npz folder derived from them, and the
torch bits that train.py and eval.py both build. Those live here so the steps
stay thin.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Running a script in src/ puts src/ on sys.path, not the repo root, where the
# settings package lives. config.base then adds src/ itself, for the lazy
# `processing` and `models` imports below.
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import REPO_ROOT, RUNS_DIR, ConfigBase, Settings, resolve_path  # noqa: E402,F401

__all__ = [
    "REPO_ROOT",
    "RUNS_DIR",
    "announce",
    "apply_norm_stats",
    "build_criterion",
    "build_model",
    "latest_run_dir",
    "log",
    "open_dataset",
    "pick_device",
    "resolve_path",
    "save_norm_stats",
    "write_json",
]


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


def announce(step: str, settings: ConfigBase) -> None:
    log(step, f"config   : {settings.config}")
    log(step, f"sessions : {', '.join(settings.sessions)}")


# --------------------------------------------------------------------------
# run directories - how train.py hands a model over to eval.py
# --------------------------------------------------------------------------
def latest_run_dir(config_name: str) -> Path:
    """The newest runs/<config>_<timestamp>/ folder, used when eval gets no IMU_RUN_DIR."""
    candidates = sorted(
        (p for p in RUNS_DIR.glob(f"{config_name}_*") if (p / "model.pt").is_file()),
        key=lambda p: p.name,
    )
    if not candidates:
        raise SystemExit(
            f"No finished run for config '{config_name}' under {RUNS_DIR}\n"
            f"Run:  IMU_CONFIG={config_name} python src/train.py"
        )
    return candidates[-1]


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# torch / dataset helpers shared by train.py and eval.py
# --------------------------------------------------------------------------
def pick_device(requested: str):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_criterion(settings: Settings):
    """The loss named by the config."""
    import torch.nn as nn

    return getattr(nn, settings.loss.type)()


def open_dataset(settings: Settings, step: str):
    """Open the npz windows for this config and return (dataset, train, val, test)."""
    import processing.run_model_utils as rm

    npz_path = settings.npz_dir
    if not npz_path.is_dir():
        raise SystemExit(
            f"No npz windows at {npz_path}\n"
            f"Run:  IMU_CONFIG={settings.config_name} python src/data.py"
        )
    log(step, f"npz input : {npz_path}")

    dataset = rm.IMUPlayerDataset(
        str(npz_path), "run", settings.sessions, lookup_dir=None, max_cache_size=30
    )
    train_idx, val_idx, test_idx = rm.get_split(
        dataset,
        split=settings.train_split.type,
        test_session=settings.train_split.test_sess,
        val_session=settings.train_split.val_sess,
        cfg=settings.legacy_cfg(),
    )
    log(step, f"windows: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test")
    return dataset, train_idx, val_idx, test_idx


def build_model(settings: Settings, device):
    """The CNN described by the config, on the requested device."""
    import models.cnn as cnn

    return cnn.CNN_large_rf(
        in_channels=len(settings.npz.feature_cols),
        num_filters=settings.hyperparams.num_filters,
        output_size=len(settings.npz.target_events),
        dropout=settings.hyperparams.dropout,
    ).to(device)


def save_norm_stats(run_dir: Path, mean, std) -> None:
    """Persist the train-set mean/std so eval.py standardizes the same way."""
    import numpy as np

    np.savez(run_dir / "norm_stats.npz", mean=mean, std=std)


def apply_norm_stats(dataset, run_dir: Path, step: str) -> None:
    """Re-attach the standardization used during training, if there was any."""
    import numpy as np

    stats_path = run_dir / "norm_stats.npz"
    if not stats_path.is_file():
        return
    stats = np.load(stats_path)
    dataset.mean, dataset.std = stats["mean"], stats["std"]
    dataset.standardize = True
    log(step, f"standardizing with the train-set statistics from {stats_path.name}")
