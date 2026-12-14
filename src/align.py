#!/usr/bin/env python
"""
Step 1 - align the LPS and IMU streams of each session into one table.

The two exports of a practice session sit side by side but are sampled
differently: the inertial file carries the IMU channels, the positions file the
LPS speed/acceleration. They are merged on (timestamp, player, session) into a
single row per sample, and the LPS signals are then turned into the aligned
event flags that later steps use as labels.

  data/raw/hockey/Practice_<s>/  ->  data/events_merged_aligned/merged_data_<s>.csv

Settings come from the environment (see the config/ package); this step reads
IMU_CONFIG, IMU_SESSIONS, IMU_RAW_DIR and IMU_OVERWRITE.

Examples
--------
    IMU_CONFIG=prezi_600 python src/align.py
    IMU_SESSIONS="1 2 3" IMU_OVERWRITE=1 python src/align.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Running a script in src/ puts src/ on sys.path, not the repo root, where the
# settings package lives.
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, load_settings  # noqa: E402
from pipeline import announce, log  # noqa: E402

STEP = "align"

# Event columns derived from the LPS signals, keyed by the signal and threshold
# that define them. Mirrors notebooks/class_traindata/event_extraction.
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


def align(settings: Settings):
    """Merge inertial + position exports per session and flag aligned events."""
    from data.load_data import load_data
    import processing.event_utilities as eu

    raw_dir = settings.raw_dir
    out_dir = settings.npz.event_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log(STEP, f"raw input : {raw_dir}")
    log(STEP, f"output    : {out_dir}")

    if not raw_dir.is_dir():
        raise SystemExit(
            f"Raw data directory not found: {raw_dir}\n"
            "Download the hockey sessions first - see the OneDrive link in "
            "data/raw/hockey/."
        )

    for session in tqdm(settings.sessions, desc="Aligning sessions"):
        target = out_dir / f"merged_data_{session}.csv"
        if target.exists() and not settings.overwrite:
            log(
                STEP,
                f"session {session}: {target.name} exists, skipping "
                "(IMU_OVERWRITE=1 to redo)",
            )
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
            log(STEP, f"session {session}: missing inertial/position export, skipping")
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
        log(STEP, f"session {session}: wrote {target.name} ({len(merged):,} rows)")

        del data, inertial, positions, merged
        gc.collect()

    counts = eu.get_num_events(
        data_dir=str(out_dir),
        sessions=settings.sessions,
        target_cols=[rule[0] for rule in ALIGNMENT_RULES],
    )
    log(STEP, f"event counts per session:\n{counts}")
    return out_dir


def main() -> int:
    settings = load_settings()
    announce(STEP, settings)
    align(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
