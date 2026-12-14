#!/usr/bin/env python
"""
Step 4 - evaluate a trained run on the held-out test session.

Loads the checkpoint written by src/train.py together with the config it was
trained with, runs the test windows through it and writes per-label precision,
recall, f1 and confusion matrices:

  runs/<config>_<timestamp>/model.pt  ->  runs/<config>_<timestamp>/test_metrics.json

With no IMU_RUN_DIR the newest finished run for the config is evaluated.

Settings come from the environment (see the config/ package); this step reads
IMU_CONFIG, IMU_SESSIONS, IMU_DEVICE, IMU_RUN_DIR and IMU_THRESHOLD.

Examples
--------
    IMU_CONFIG=prezi_600 python src/eval.py
    IMU_RUN_DIR=runs/prezi_600_20251214_120000 IMU_THRESHOLD=0.4 python src/eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

# Running a script in src/ puts src/ on sys.path, not the repo root, where the
# settings package lives.
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, load_settings  # noqa: E402
from pipeline import (  # noqa: E402
    announce,
    apply_norm_stats,
    build_criterion,
    build_model,
    latest_run_dir,
    log,
    open_dataset,
    pick_device,
    write_json,
)

STEP = "eval"


def evaluate(settings: Settings, run_dir: Path, device):
    """Score the checkpoint in run_dir on the test split and save the metrics."""
    import numpy as np
    import torch
    from sklearn.metrics import (
        f1_score,
        multilabel_confusion_matrix,
        precision_score,
        recall_score,
    )
    from torch.utils.data import BatchSampler, DataLoader, SubsetRandomSampler

    threshold = settings.threshold
    checkpoint = run_dir / "model.pt"
    if not checkpoint.is_file():
        raise SystemExit(
            f"No checkpoint at {checkpoint}\n"
            f"Run:  IMU_CONFIG={settings.config_name} python src/train.py"
        )

    log(STEP, f"run       : {run_dir}")
    log(STEP, f"device    : {device}")

    # --- data ---
    dataset, _, _, test_idx = open_dataset(settings, STEP)
    if not len(test_idx):
        raise SystemExit(
            "Test split is empty - check that the test session in the config was "
            "actually built into npz windows."
        )
    apply_norm_stats(dataset, run_dir, STEP)

    test_loader = DataLoader(
        dataset,
        batch_sampler=BatchSampler(
            SubsetRandomSampler(test_idx),
            batch_size=settings.hyperparams.batch_size,
            drop_last=False,
        ),
        num_workers=0,
        pin_memory=True,
    )

    # --- model ---
    model = build_model(settings, device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    criterion = build_criterion(settings)

    # --- test ---
    all_preds, all_targets = [], []
    running = 0.0
    with torch.no_grad():
        for inputs, labels, _ in tqdm(test_loader, desc="  testing", leave=False):
            inputs, labels = inputs.to(device), labels.to(device).float()
            outputs = model(inputs)
            running += criterion(outputs, labels).item()
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_preds.extend((probs > threshold).astype(int))
            all_targets.extend(labels.cpu().numpy())
    test_loss = running / max(len(test_loader), 1)

    preds_np, targets_np = np.array(all_preds), np.array(all_targets)
    label_names = settings.npz.label_names
    results = {
        "test_loss": test_loss,
        "threshold": threshold,
        "num_windows": int(len(targets_np)),
        "macro_f1": float(f1_score(targets_np, preds_np, average="macro", zero_division=0)),
        "per_label": {},
    }

    for i, cm in enumerate(multilabel_confusion_matrix(targets_np, preds_np)):
        name = label_names[i]
        y_true, y_pred = targets_np[:, i].astype(int), preds_np[:, i].astype(int)
        results["per_label"][name] = {
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "confusion_matrix": cm.tolist(),
        }
        log(STEP, f"  {name}: {results['per_label'][name]['f1']:.4f} f1, cm={cm.tolist()}")

    log(STEP, f"test_loss={test_loss:.4f} macro_f1={results['macro_f1']:.4f}")

    out_path = run_dir / "test_metrics.json"
    write_json(out_path, results)
    log(STEP, f"saved metrics to {out_path}")

    return results


def run_config_name(run_dir: Path, fallback: str) -> str:
    """The config a run was trained with, as train.py recorded it."""
    meta_path = run_dir / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("config", fallback)
    return fallback


def main() -> int:
    settings = load_settings()
    run_dir = settings.run_dir

    # A run folder carries the settings it was trained with, so prefer that
    # snapshot: it keeps the evaluation honest even if the preset has since been
    # edited. The environment still wins over it, so IMU_THRESHOLD and friends apply.
    if run_dir is not None and (run_dir / "config.json").is_file():
        settings = load_settings(run_dir / "config.json")
        trained_as = run_config_name(run_dir, settings.config_name)
        log(STEP, f"using the config snapshot in {run_dir.name} (trained as '{trained_as}')")
    if run_dir is None:
        run_dir = latest_run_dir(settings.config_name)

    announce(STEP, settings)

    started = time.time()
    evaluate(settings, run_dir, pick_device(settings.device))
    log(STEP, f"done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
