from __future__ import annotations


def _win(win_size: int) -> dict:
    return {"npz": {"win_size": win_size}}


PRESETS: dict[str, dict] = {
    f"prezi_{win_size}": _win(win_size)
    for win_size in (100, 200, 300, 400, 500, 600, 700, 900, 1100)
}

PRESETS["prezi_600_new"] = {
    "npz": {"win_size": 600, "resamples_per_event": 4},
    "hyperparams": {"max_non_event_fraction": 0.4},
}
