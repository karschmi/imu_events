#!/usr/bin/env python
"""
Run the IMU event pipeline end to end.

The pipeline has three stages, which can be run together or one at a time:

  1. extract  raw/hockey/Practice_<s>/*.csv  ->  events_merged_aligned/merged_data_<s>.csv
  2. npz      merged_data_<s>.csv            ->  <base_dir>/npz/w<win>_res<res>_ratio<ratio>/
  3. train    the npz windows                ->  a trained CNN + metrics in runs/<run name>/

Examples
--------
    # everything, using data/prezi/cfgs_yaml/prezi_600.yaml
    python src/run.py all --config prezi_600

    # one stage at a time
    python src/run.py extract --config prezi_600
    python src/run.py npz     --config prezi_600
    python src/run.py train   --config prezi_600

    # a quick smoke test before committing to the full run
    python src/run.py all --config prezi_600 --sessions 1 2 3 --epochs 1

Paths inside the YAML configs are written relative to the notebooks that used
to drive this pipeline (``../../data/...``). They are re-anchored to the repo
root here, so this script works from any working directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

# --- make `src/` importable regardless of the working directory -------------
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

DEFAULT_CONFIG_DIR = REPO_ROOT / "data" / "prezi" / "cfgs_yaml"
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw" / "hockey"

# Event columns produced by the alignment step, keyed by the signal and
# threshold that define them. Mirrors notebooks/class_traindata/event_extraction.
ALIGNMENT_RULES = (
    # (target_col, signal_col, threshold, min_duration_ms)
    ("acceleration_event_aligned", "acceleration in m/s2", 0.9, None),
    ("deceleration_event_aligned", "acceleration in m/s2", -0.9, None),
    ("sprint_event_aligned", "speed in m/s", 5.5, 1000),
)

DROP_COLS = [
    "formatted local time_pos",
    "formatted local time_inertial",
    "heart rate in bpm",
    "rr interval in ms as n1,n2,...",
    "Unnamed: 21",
    "number_inertial",
    "number_pos",
    "Unnamed: 13",
]


# --------------------------------------------------------------------------
# config / path helpers
# --------------------------------------------------------------------------
def resolve_path(raw: str | os.PathLike) -> Path:
    """Anchor a config path at the repo root, dropping notebook-relative '..'."""
    path = Path(str(raw).replace("\\", "/"))
    if path.is_absolute():
        return path
    parts = [p for p in path.parts if p not in ("..", ".")]
    return (REPO_ROOT / Path(*parts)).resolve() if parts else REPO_ROOT


def load_config(name: str) -> dict:
    """Load a YAML config by bare name (prezi_600) or by path."""
    candidate = Path(name)
    if candidate.suffix != ".yaml":
        candidate = candidate.with_suffix(".yaml")
    if not candidate.is_file():
        candidate = DEFAULT_CONFIG_DIR / candidate.name
    if not candidate.is_file():
        available = sorted(p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml"))
        raise SystemExit(
            f"Config '{name}' not found.\n"
            f"Looked for: {candidate}\n"
            f"Available in {DEFAULT_CONFIG_DIR}: {', '.join(available) or '(none)'}"
        )
    with open(candidate, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(candidate)
    cfg["_config_name"] = candidate.stem
    return cfg


def npz_output_dir(cfg: dict) -> Path:
    """The npz folder name encodes the three parameters that define a variant."""
    npz = cfg["npz"]
    variant = f'w{npz["win_size"]}_res{npz["resamples_per_event"]}_ratio{npz["ratio_event"]}'
    return resolve_path(cfg["base_dir"]) / "npz" / variant


def sessions_for(cfg: dict, override: list[str] | None) -> list[str]:
    return [str(s) for s in (override if override else cfg["sessions"])]


def log(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", flush=True)


# --------------------------------------------------------------------------
# stage 1 - extract aligned events from the raw sensor exports
# --------------------------------------------------------------------------
def stage_extract(cfg: dict, sessions: list[str], raw_dir: Path, overwrite: bool) -> Path:
    """Merge inertial + position exports per session and flag aligned events."""
    from data.load_data import load_data
    import processing.event_utilities as eu

    out_dir = resolve_path(cfg["npz"]["event_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log("extract", f"raw input : {raw_dir}")
    log("extract", f"output    : {out_dir}")

    if not raw_dir.is_dir():
        raise SystemExit(
            f"Raw data directory not found: {raw_dir}\n"
            "Download the hockey sessions first - see the OneDrive link in "
            "data/raw/hockey/."
        )

    for session in tqdm(sessions, desc="Extracting sessions"):
        target = out_dir / f"merged_data_{session}.csv"
        if target.exists() and not overwrite:
            log("extract", f"session {session}: {target.name} exists, skipping (--overwrite to redo)")
            continue

        data = load_data(
            practice_folders=session,
            base_dir=str(raw_dir),
            inertial=True,
            positions=True,
            export=False,
            export_summary=False,
            use_dtypes=True,
        )
        inertial, positions = data.get("inertial"), data.get("positions")
        if inertial is None or positions is None:
            log("extract", f"session {session}: missing inertial/position export, skipping")
            continue

        merged = pd.merge(
            inertial, positions, on=["ts in ms", "mapped id", "session"], how="outer"
        )
        merged = merged.drop(columns=[c for c in DROP_COLS if c in merged], errors="ignore")
        merged = merged.rename(columns={"mapped id": "player_id"})

        for target_col, signal_col, threshold, min_duration in ALIGNMENT_RULES:
            kwargs = {} if min_duration is None else {"min_duration_ms": min_duration}
            merged = eu.align_labels(
                merged,
                signal_col=signal_col,
                player_col="player_id",
                threshold=threshold,
                target_col=target_col,
                **kwargs,
            )

        merged.to_csv(target, index=False)
        log("extract", f"session {session}: wrote {target.name} ({len(merged):,} rows)")

        del data, inertial, positions, merged
        gc.collect()

    counts = eu.get_num_events(
        data_dir=str(out_dir),
        sessions=sessions,
        target_cols=[rule[0] for rule in ALIGNMENT_RULES],
    )
    log("extract", f"event counts per session:\n{counts}")
    return out_dir


# --------------------------------------------------------------------------
# stage 2 - turn the merged CSVs into training windows
# --------------------------------------------------------------------------
def stage_npz(cfg: dict, sessions: list[str], make_zip: bool) -> Path:
    """Build event / non-event windows per session and save them as npz shards."""
    from processing.new_npz_utils import adding_noise, time_dropout
    from processing.npz_multilabel import (
        extract_event_windows,
        extract_non_event_windows,
        test_windows,
        windows_to_npz,
    )

    npz_cfg, split_cfg, hp = cfg["npz"], cfg["train_split"], cfg["hyperparams"]
    event_dir = resolve_path(npz_cfg["event_dir"])
    out_dir = npz_output_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    event_cols = list(npz_cfg["target_events"].values())
    feature_cols = npz_cfg["feature_cols"]
    test_sess = str(split_cfg["test_sess"][0])
    val_sess = str(split_cfg["val_sess"][0])

    log("npz", f"merged input : {event_dir}")
    log("npz", f"output       : {out_dir}")
    log("npz", f"test session {test_sess}, val session {val_sess}, train = the rest")

    stats: dict[str, dict] = {}

    for session in tqdm(sessions, desc="Processing sessions"):
        path_merged = event_dir / f"merged_data_{session}.csv"
        if not path_merged.exists():
            log("npz", f"session {session}: {path_merged.name} not found, skipping")
            stats[session] = {"merged file not found": 0}
            continue

        data = pd.read_csv(path_merged, sep=",")
        imu_data = data[data["accelerometer x"].notna()].copy().reset_index(drop=True)

        if session == test_sess:
            # Held-out session: strided windows, built per player to cap memory.
            y_counts: Counter = Counter()
            for player_id in imu_data["player_id"].unique():
                player_data = imu_data[imu_data["player_id"] == player_id]
                windows_dict, per_player = test_windows(
                    imu_data=player_data,
                    window_length=npz_cfg["win_size"],
                    event_cols=event_cols,
                    stride=split_cfg["test_stride"],
                    max_obs_per_player=split_cfg["test_max_obs_per_player"],
                    event_align=npz_cfg["event_align"],
                    min_event_test_fraction=npz_cfg["min_event_test_fraction"],
                    freq_labelling=npz_cfg["freq_labelling"],
                )
                if not windows_dict:
                    continue
                windows_to_npz(
                    output_dir=str(out_dir),
                    session=session,
                    feature_cols=feature_cols,
                    window_dicts=[windows_dict],
                )
                y_counts.update(per_player)
            session_counts = dict(y_counts)

        elif session == val_sess:
            windows_dict, y_counts = test_windows(
                imu_data=imu_data,
                window_length=npz_cfg["win_size"],
                event_cols=event_cols,
                stride=split_cfg["val_stride"],
                min_event_test_fraction=npz_cfg["min_event_test_fraction"],
                event_align=npz_cfg["event_align"],
            )
            windows_to_npz(
                output_dir=str(out_dir),
                session=session,
                feature_cols=feature_cols,
                window_dicts=[windows_dict],
            )
            session_counts = dict(y_counts)

        else:
            # Training session: oversample events, then draw matched non-events.
            event_windows, event_counts = extract_event_windows(
                imu_data=imu_data,
                window_length=npz_cfg["win_size"],
                resamples_per_event=npz_cfg["resamples_per_event"],
                event_cols=event_cols,
                augmentations=[time_dropout, adding_noise],
                feature_cols=feature_cols,
                max_zero_mask_fraction=hp["max_zero_mask_fraction"],
                event_align=npz_cfg["event_align"],
            )
            non_event_windows, non_event_counts = extract_non_event_windows(
                imu_data=imu_data,
                window_length=npz_cfg["win_size"],
                num_event_windows=sum(event_counts.values()),
                ratio_event=npz_cfg["ratio_event"],
                event_cols=event_cols,
                player_col="player_id",
                random_seed=420,
                augmentations=[time_dropout, adding_noise],
                feature_cols=feature_cols,
                max_zero_mask_fraction=hp["max_zero_mask_fraction"],
                max_non_event_fraction=hp["max_non_event_fraction"],
            )
            windows_to_npz(
                output_dir=str(out_dir),
                session=session,
                feature_cols=feature_cols,
                window_dicts=[event_windows, non_event_windows],
            )
            session_counts = {**event_counts, **non_event_counts}
            del event_windows, non_event_windows

        stats[session] = session_counts
        del data, imu_data
        gc.collect()

    if make_zip:
        archive = shutil.make_archive(str(out_dir), "zip", root_dir=str(out_dir))
        log("npz", f"zipped to {archive}")

    log("npz", f"all sessions written to {out_dir}")
    for session, counts in stats.items():
        try:
            counts = dict(sorted(counts.items(), key=lambda kv: json.loads(kv[0])))
        except (TypeError, ValueError):
            pass  # keys are not the usual JSON label vectors
        log("npz", f"session {session}: {counts}")

    return out_dir


# --------------------------------------------------------------------------
# stage 3 - train, validate and test the CNN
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


def stage_train(cfg: dict, sessions: list[str], args) -> Path:
    """Train on the npz windows, then evaluate on the held-out session."""
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import (
        classification_report,
        f1_score,
        multilabel_confusion_matrix,
        precision_score,
        recall_score,
    )
    from torch.utils.data import BatchSampler, DataLoader, SubsetRandomSampler

    import models.CNN_rf as CNN_rf
    import processing.run_model_utils as rm

    hp = cfg["hyperparams"]
    npz_path = npz_output_dir(cfg)
    if not npz_path.is_dir():
        raise SystemExit(
            f"No npz windows at {npz_path}\n"
            f"Run:  python src/run.py npz --config {cfg['_config_name']}"
        )

    device = pick_device(args.device)
    epochs = args.epochs if args.epochs is not None else hp["epochs"]
    run_dir = REPO_ROOT / "runs" / f"{cfg['_config_name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log("train", f"npz input : {npz_path}")
    log("train", f"device    : {device}")
    log("train", f"output    : {run_dir}")

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            project="npz_multi", name=cfg["_config_name"], config=cfg, mode="online"
        )

    # --- data ---
    dataset = rm.IMUPlayerDataset(
        str(npz_path), "run", sessions, lookup_dir=None, max_cache_size=30
    )
    train_idx, val_idx, test_idx = rm.get_split(
        dataset,
        split=cfg["train_split"]["type"],
        test_session=cfg["train_split"]["test_sess"],
        val_session=cfg["train_split"]["val_sess"],
        cfg=cfg,
    )
    log("train", f"windows: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test")
    if not len(train_idx) or not len(val_idx):
        raise SystemExit(
            "Train or validation split is empty - check that the sessions in the "
            "config were actually built into npz windows."
        )

    if cfg["train_split"]["standardize"]:
        log("train", "computing train-set mean/std")
        dataset.mean, dataset.std = dataset.compute_mean_std(train_idx)
        dataset.standardize = True

    def grouped(indices, shuffle):
        return rm.GroupedSampler(
            dataset=dataset,
            subset_indices=indices,
            batch_size=hp["batch_size"],
            num_files_per_group=hp["num_files_per_group"],
            batches_per_group=500000,
            shuffle=shuffle,
        )

    train_loader = DataLoader(
        dataset, batch_sampler=grouped(train_idx, True), num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        dataset, batch_sampler=grouped(val_idx, False), num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        dataset,
        batch_sampler=BatchSampler(
            SubsetRandomSampler(test_idx), batch_size=hp["batch_size"], drop_last=False
        ),
        num_workers=0,
        pin_memory=True,
    )

    # --- model ---
    label_names = list(cfg["npz"]["target_events"].keys())
    model = CNN_rf.CNN_large_rf(
        in_channels=len(cfg["npz"]["feature_cols"]),
        num_filters=hp["num_filters"],
        output_size=len(label_names),
        dropout=hp["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=hp["max_or_min"], factor=0.5, patience=3
    )
    early_stopper = rm.EarlyStopping(
        patience=hp["patience"], min_delta=hp["min_delta"], mode=hp["max_or_min"]
    )

    history = {"train_loss": [], "val_loss": [], "macro_f1": []}

    # --- training ---
    for epoch in range(epochs):
        log("train", f"epoch {epoch + 1}/{epochs}")

        model.train()
        running = 0.0
        for inputs, labels, _ in tqdm(train_loader, desc="  training", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss = running / max(len(train_loader), 1)

        model.eval()
        running = 0.0
        preds, targets = [], []
        with torch.no_grad():
            for inputs, labels, _ in tqdm(val_loader, desc="  validation", leave=False):
                inputs, labels = inputs.to(device), labels.to(device).float()
                outputs = model(inputs)
                running += criterion(outputs, labels).item()
                probs = torch.sigmoid(outputs).cpu().numpy()
                preds.extend((probs > 0.5).astype(int))
                targets.extend(labels.cpu().numpy())
        val_loss = running / max(len(val_loader), 1)

        preds_np, targets_np = np.array(preds), np.array(targets)
        macro_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["macro_f1"].append(macro_f1)

        per_label = {}
        for i, name in enumerate(label_names):
            report = classification_report(
                targets_np[:, i].astype(int),
                preds_np[:, i].astype(int),
                output_dict=True,
                zero_division=0,
            )
            per_label[name] = report.get(
                "1", {"precision": 0.0, "recall": 0.0, "f1-score": 0.0}
            )

        log(
            "train",
            f"  train_loss={train_loss:.4f} val_loss={val_loss:.4f} macro_f1={macro_f1:.4f}",
        )

        if wandb_run is not None:
            payload = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "macro_f1": macro_f1,
                "epoch": epoch + 1,
            }
            for name, m in per_label.items():
                payload[f"{name}/precision"] = m["precision"]
                payload[f"{name}/recall"] = m["recall"]
                payload[f"{name}/f1"] = m["f1-score"]
            wandb_run.log(payload)

        # The config names which metric drives scheduling and early stopping.
        monitored = {"val_loss": val_loss, "macro_f1": macro_f1}[
            hp["early_stopping_metric"]
        ]
        scheduler.step(monitored)
        early_stopper(monitored, model)
        if early_stopper.should_stop:
            log("train", "early stopping triggered, restoring best weights")
            early_stopper.restore_best_weights(model)
            break

    # --- test ---
    model.eval()
    all_preds, all_targets, all_indices = [], [], []
    running = 0.0
    with torch.no_grad():
        for inputs, labels, batch_idx in tqdm(test_loader, desc="  testing", leave=False):
            inputs, labels = inputs.to(device), labels.to(device).float()
            outputs = model(inputs)
            running += criterion(outputs, labels).item()
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_preds.extend((probs > 0.5).astype(int))
            all_targets.extend(labels.cpu().numpy())
            all_indices.extend(batch_idx)
    test_loss = running / max(len(test_loader), 1)

    preds_np, targets_np = np.array(all_preds), np.array(all_targets)
    results = {"test_loss": test_loss, "per_label": {}}

    for i, cm in enumerate(multilabel_confusion_matrix(targets_np, preds_np)):
        name = label_names[i]
        y_true, y_pred = targets_np[:, i].astype(int), preds_np[:, i].astype(int)
        results["per_label"][name] = {
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "confusion_matrix": cm.tolist(),
        }
        log("train", f"  {name}: {results['per_label'][name]['f1']:.4f} f1, cm={cm.tolist()}")

    log("train", f"test_loss={test_loss:.4f}")

    # --- event-level detection on the held-out session ---
    if args.event_detection:
        from processing.event_level_detection import event_detection

        try:
            *_, metrics_df = event_detection(
                cfg,
                dataset,
                all_preds,
                all_indices,
                max_gap_ms=cfg["npz"]["win_size"] * 10 + 100,
            )
            metrics_df.to_csv(run_dir / "event_level_metrics.csv", index=False)
            log("train", f"event-level metrics:\n{metrics_df}")
        except FileNotFoundError as exc:
            log("train", f"skipping event-level detection: {exc}")

    # --- persist ---
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    log("train", f"saved model and metrics to {run_dir}")

    if wandb_run is not None:
        wandb_run.finish()

    return run_dir


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "stage",
        choices=["all", "extract", "npz", "train"],
        help="which part of the pipeline to run",
    )
    parser.add_argument(
        "--config",
        default="prezi_600",
        help="YAML config name in data/prezi/cfgs_yaml, or a path (default: prezi_600)",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        metavar="S",
        help="override the sessions listed in the config, e.g. --sessions 1 2 3",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"raw practice folders for the extract stage (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="re-extract sessions whose merged_data_<s>.csv already exists",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="skip zipping the npz folder (the zip exists only for Kaggle upload)",
    )
    parser.add_argument(
        "--epochs", type=int, help="override hyperparams.epochs, handy for a smoke test"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (default), cpu, cuda, or mps",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="log to Weights & Biases (requires `wandb login` first; off by default)",
    )
    parser.add_argument(
        "--event-detection",
        action="store_true",
        help="also run event-level detection after testing (needs the merged CSVs)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    sessions = sessions_for(cfg, args.sessions)

    log("run", f"config   : {cfg['_config_path']}")
    log("run", f"sessions : {', '.join(sessions)}")
    log("run", f"stage    : {args.stage}")

    started = time.time()
    if args.stage in ("all", "extract"):
        stage_extract(cfg, sessions, args.raw_dir, args.overwrite)
    if args.stage in ("all", "npz"):
        stage_npz(cfg, sessions, make_zip=not args.no_zip)
    if args.stage in ("all", "train"):
        stage_train(cfg, sessions, args)

    log("run", f"done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
