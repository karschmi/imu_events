#!/usr/bin/env python
"""
Step 2 - turn the aligned sessions into the npz windows used for training.

Each merged session CSV is cut into fixed-length windows and saved as npz
shards, one group of files per session and player:

  data/events_merged_aligned/merged_data_<s>.csv
      ->  <base_dir>/npz/w<win>_res<res>_ratio<ratio>/

How a session is windowed depends on its role in the split named by the config:
the test session gets strided windows per player, the validation session gets
strided windows in one pass, and every training session gets oversampled event
windows plus a matched draw of non-event windows.

Settings come from the environment (see the config/ package); this step reads
IMU_CONFIG, IMU_SESSIONS, the IMU_NPZ__* window parameters and IMU_MAKE_ZIP.

Examples
--------
    IMU_CONFIG=prezi_600 python src/data.py
    IMU_SESSIONS="1 2 3" IMU_MAKE_ZIP=0 python src/data.py
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Running a script in src/ puts src/ on sys.path, not the repo root, where the
# settings package lives.
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, load_settings  # noqa: E402
from pipeline import announce, log  # noqa: E402

STEP = "data"


def build_windows(settings: Settings):
    """Build event / non-event windows per session and save them as npz shards."""
    from processing.new_npz_utils import adding_noise, time_dropout
    from processing.npz_multilabel import (
        extract_event_windows,
        extract_non_event_windows,
        test_windows,
        windows_to_npz,
    )

    npz_cfg, split_cfg, hp = settings.npz, settings.train_split, settings.hyperparams
    event_dir = npz_cfg.event_dir
    out_dir = settings.npz_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    event_cols = npz_cfg.event_cols
    feature_cols = npz_cfg.feature_cols
    test_sess = str(split_cfg.test_sess[0])
    val_sess = str(split_cfg.val_sess[0])

    log(STEP, f"merged input : {event_dir}")
    log(STEP, f"output       : {out_dir}")
    log(STEP, f"test session {test_sess}, val session {val_sess}, train = the rest")

    stats: dict[str, dict] = {}

    for session in tqdm(settings.sessions, desc="Processing sessions"):
        path_merged = event_dir / f"merged_data_{session}.csv"
        if not path_merged.exists():
            log(STEP, f"session {session}: {path_merged.name} not found, skipping")
            stats[session] = {"merged file not found": 0}
            continue

        data = pd.read_csv(path_merged, sep=",", engine="pyarrow")
        imu_data = data[data["accelerometer x"].notna()].copy().reset_index(drop=True)

        if session == test_sess:
            # Held-out session: strided windows, built per player to cap memory.
            y_counts: Counter = Counter()
            for player_id in imu_data["player_id"].unique():
                player_data = imu_data[imu_data["player_id"] == player_id]
                windows_dict, per_player = test_windows(
                    imu_data=player_data,
                    window_length=npz_cfg.win_size,
                    event_cols=event_cols,
                    stride=split_cfg.test_stride,
                    max_obs_per_player=split_cfg.test_max_obs_per_player,
                    event_align=npz_cfg.event_align,
                    min_event_test_fraction=npz_cfg.min_event_test_fraction,
                    freq_labelling=npz_cfg.freq_labelling,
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
                window_length=npz_cfg.win_size,
                event_cols=event_cols,
                stride=split_cfg.val_stride,
                min_event_test_fraction=npz_cfg.min_event_test_fraction,
                event_align=npz_cfg.event_align,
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
                window_length=npz_cfg.win_size,
                resamples_per_event=npz_cfg.resamples_per_event,
                event_cols=event_cols,
                augmentations=[time_dropout, adding_noise],
                feature_cols=feature_cols,
                max_zero_mask_fraction=hp.max_zero_mask_fraction,
                event_align=npz_cfg.event_align,
            )
            non_event_windows, non_event_counts = extract_non_event_windows(
                imu_data=imu_data,
                window_length=npz_cfg.win_size,
                num_event_windows=sum(event_counts.values()),
                ratio_event=npz_cfg.ratio_event,
                event_cols=event_cols,
                player_col="player_id",
                random_seed=420,
                augmentations=[time_dropout, adding_noise],
                feature_cols=feature_cols,
                max_zero_mask_fraction=hp.max_zero_mask_fraction,
                max_non_event_fraction=hp.max_non_event_fraction,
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

    if settings.make_zip:
        archive = shutil.make_archive(str(out_dir), "zip", root_dir=str(out_dir))
        log(STEP, f"zipped to {archive}")

    log(STEP, f"all sessions written to {out_dir}")
    for session, counts in stats.items():
        try:
            counts = dict(sorted(counts.items(), key=lambda kv: json.loads(kv[0])))
        except (TypeError, ValueError):
            pass  # keys are not the usual JSON label vectors
        log(STEP, f"session {session}: {counts}")

    return out_dir


def main() -> int:
    settings = load_settings()
    announce(STEP, settings)
    build_windows(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
