#!/usr/bin/env python
"""
Step 3 - train the CNN on the npz windows.

Trains on the training sessions, validates on the validation session after
every epoch, and stops early on the metric named by the config. The held-out
test session is not touched here - that is step 4, src/eval.py.

  <base_dir>/npz/w<win>_res<res>_ratio<ratio>/  ->  runs/<config>_<timestamp>/

The run folder holds everything eval.py needs: model.pt, the config it was
trained with, the per-epoch history and, when the config standardizes, the
train-set mean/std.

Settings come from the environment (see the config/ package); this step reads
IMU_CONFIG, IMU_SESSIONS, IMU_DEVICE, IMU_RUN_DIR and the IMU_HYPERPARAMS__*
knobs.

Examples
--------
    IMU_CONFIG=prezi_600 python src/train.py
    IMU_HYPERPARAMS__EPOCHS=1 IMU_DEVICE=cpu python src/train.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from tqdm import tqdm

# Running a script in src/ puts src/ on sys.path, not the repo root, where the
# settings package lives.
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RUNS_DIR, Settings, load_settings  # noqa: E402
from pipeline import (  # noqa: E402
    announce,
    build_criterion,
    build_model,
    log,
    open_dataset,
    pick_device,
    save_norm_stats,
    write_json,
)

STEP = "train"


def train(settings: Settings, run_dir, device):
    """Fit the model, writing checkpoint, history and metadata into run_dir."""
    import numpy as np
    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader

    import processing.run_model_utils as rm

    hp = settings.hyperparams
    epochs = hp.epochs
    run_dir.mkdir(parents=True, exist_ok=True)
    log(STEP, f"device    : {device}")
    log(STEP, f"output    : {run_dir}")

    # --- data ---
    dataset, train_idx, val_idx, _ = open_dataset(settings, STEP)
    if not len(train_idx) or not len(val_idx):
        raise SystemExit(
            "Train or validation split is empty - check that the sessions in the "
            "config were actually built into npz windows."
        )

    if settings.train_split.standardize:
        log(STEP, "computing train-set mean/std")
        dataset.mean, dataset.std = dataset.compute_mean_std(train_idx)
        dataset.standardize = True
        save_norm_stats(run_dir, dataset.mean, dataset.std)

    def grouped(indices, shuffle):
        return rm.GroupedSampler(
            dataset=dataset,
            subset_indices=indices,
            batch_size=hp.batch_size,
            num_files_per_group=hp.num_files_per_group,
            batches_per_group=500000,
            shuffle=shuffle,
        )

    train_loader = DataLoader(
        dataset, batch_sampler=grouped(train_idx, True), num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        dataset, batch_sampler=grouped(val_idx, False), num_workers=0, pin_memory=True
    )

    # --- model ---
    model = build_model(settings, device)
    criterion = build_criterion(settings)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=hp.max_or_min, factor=0.5, patience=3
    )
    early_stopper = rm.EarlyStopping(
        patience=hp.patience, min_delta=hp.min_delta, mode=hp.max_or_min
    )

    history = {"train_loss": [], "val_loss": [], "macro_f1": []}

    # --- training ---
    for epoch in range(epochs):
        log(STEP, f"epoch {epoch + 1}/{epochs}")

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

        log(
            STEP,
            f"  train_loss={train_loss:.4f} val_loss={val_loss:.4f} macro_f1={macro_f1:.4f}",
        )

        # The config names which metric drives scheduling and early stopping.
        monitored = {"val_loss": val_loss, "macro_f1": macro_f1}[hp.early_stopping_metric]
        scheduler.step(monitored)
        early_stopper(monitored, model)
        if early_stopper.should_stop:
            log(STEP, "early stopping triggered, restoring best weights")
            early_stopper.restore_best_weights(model)
            break

    # --- persist ---
    torch.save(model.state_dict(), run_dir / "model.pt")
    write_json(run_dir / "history.json", history)
    write_json(
        run_dir / "run_meta.json",
        {
            "config": settings.config_name,
            "sessions": settings.sessions,
            "npz_dir": str(settings.npz_dir),
            "epochs_run": len(history["train_loss"]),
            "epochs_requested": epochs,
            "device": str(device),
            "labels": settings.npz.label_names,
        },
    )
    write_json(run_dir / "config.json", settings.model_dump(mode="json", exclude={"run_dir"}))
    log(STEP, f"saved model and history to {run_dir}")

    return run_dir


def main() -> int:
    settings = load_settings()
    announce(STEP, settings)

    run_dir = settings.run_dir or (
        RUNS_DIR / f"{settings.config_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    )

    started = time.time()
    train(settings, run_dir, pick_device(settings.device))
    log(STEP, f"done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
