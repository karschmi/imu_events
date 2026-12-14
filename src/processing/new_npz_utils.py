import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

### === Extract windows ===

def extract_event_windows(
    imu_data: pd.DataFrame,
    window_length: int = 500,
    resamples_per_event: int = 5,
    event_col: str = "acceleration_event_aligned",
    augmentations: list = None,
    feature_cols: list[str] = None,
    max_zero_mask_fraction: float = 0.0
    ) -> list[pd.DataFrame]:
    
    only_events = imu_data[imu_data[event_col].notna()]
    grouped_by_event = only_events.groupby(event_col)

    event_windows_dict = defaultdict(list)

    for event_id in grouped_by_event.groups.keys():
        event_data = grouped_by_event.get_group(event_id)
        start_idx = event_data.index[0]
        end_idx = event_data.index[-1]
        len_event = end_idx - start_idx + 1

        if len_event > window_length:
            print(f"Event {event_id} is too long ({len_event} samples), skipping.")
            continue

        min_start = max(end_idx - window_length + 1, 0)
        max_start = min(start_idx, len(imu_data) - window_length)

        possible_starts = np.unique(
            np.round(np.linspace(min_start, max_start, num=resamples_per_event)).astype(int)
            )
        if len(possible_starts) < resamples_per_event:
            padding = np.random.choice(possible_starts, size=resamples_per_event - len(possible_starts), replace=True)
            possible_starts = np.concatenate([possible_starts, padding])

        for window_start in possible_starts:
            window_end = window_start + window_length
            window = imu_data.iloc[window_start:window_end].copy()
            window["y"] = 1

            if augmentations and feature_cols:
                for aug_fn in augmentations:
                    window = aug_fn(window, feature_cols)

            if feature_cols and max_zero_mask_fraction > 0:
                pre_len = len(window) // 2
                post_len = len(window) - pre_len

                # Mask beginning (Vorlauf)
                if pre_len > 0:
                    rand_frac = np.random.uniform(0, max_zero_mask_fraction)
                    num_to_mask = max(1, int(rand_frac * pre_len))
                    window.loc[window.index[:num_to_mask], feature_cols] = 0

                # Mask end (Nachlauf)
                if post_len > 0:
                    rand_frac = np.random.uniform(0, max_zero_mask_fraction)
                    num_to_mask = max(1, int(rand_frac * post_len))
                    window.loc[window.index[-num_to_mask:], feature_cols] = 0

            player_id = window["player_id"].iloc[0]
            event_windows_dict[player_id].append(window)

    num_event_windows = sum(len(windows) for windows in event_windows_dict.values())

    return event_windows_dict, num_event_windows

def extract_non_event_windows(
    imu_data: pd.DataFrame,
    window_length: int,
    num_event_windows: int,
    ratio_event: int,
    event_col: str = "acceleration_event_aligned",
    player_col: str = "player_id",
    random_seed: int = 42, 
    augmentations: list = None,
    feature_cols: list[str] = None,
    max_zero_mask_fraction: float = 0.3
) -> list[pd.DataFrame]:
    
    num_non_event_windows = int(num_event_windows * ratio_event)
    print("Extracting {} non-event windows of length {}...".format(num_non_event_windows, window_length))
    
    np.random.seed(random_seed)

    valid_starts = []

    # Precompute mask of event rows
    event_mask = imu_data[event_col].notna().values
    player_ids = imu_data[player_col].values
    total_length = len(imu_data)

    event_cumsum = np.cumsum(event_mask)
    valid_starts = []

    for start_idx in range(total_length - window_length, 20):
        end_idx = start_idx + window_length

        # Fast event check using cumulative sum
        if event_cumsum[end_idx - 1] - (event_cumsum[start_idx - 1] if start_idx > 0 else 0) > 0:
            continue

        # Player consistency (avoid calling set() each time)
        if player_ids[start_idx] != player_ids[end_idx - 1]:
            continue
        if not np.all(player_ids[start_idx:end_idx] == player_ids[start_idx]):
            continue

        valid_starts.append(start_idx)

    if len(valid_starts) < num_non_event_windows:
        raise ValueError(f"Only {len(valid_starts)} non-event windows available, but {num_non_event_windows} requested.")

    chosen_starts = np.random.choice(valid_starts, size=num_non_event_windows, replace=False)
    
    non_event_windows_dict = defaultdict(list)

    for i, start in enumerate(chosen_starts):
        
        window = imu_data.iloc[start:start + window_length].copy()
        window["y"] = 0
    
        if augmentations and feature_cols:
            for aug_fn in augmentations:
                window = aug_fn(window, feature_cols)

            if feature_cols and max_zero_mask_fraction > 0:
                pre_len = len(window) // 2
                post_len = len(window) - pre_len

                # Mask beginning (Vorlauf)
                if pre_len > 0:
                    rand_frac = np.random.uniform(0, max_zero_mask_fraction)
                    num_to_mask = max(1, int(rand_frac * pre_len))
                    window.loc[window.index[:num_to_mask], feature_cols] = 0

                # Mask end (Nachlauf)
                if post_len > 0:
                    rand_frac = np.random.uniform(0, max_zero_mask_fraction)
                    num_to_mask = max(1, int(rand_frac * post_len))
                    window.loc[window.index[-num_to_mask:], feature_cols] = 0

        player_id = window[player_col].iloc[0]
        non_event_windows_dict[player_id].append(window)

    num_non_event_windows = sum(len(w) for w in non_event_windows_dict.values())
    
    return non_event_windows_dict, num_non_event_windows

### === Special design for Testing ===

def test_windows(
    imu_data: pd.DataFrame,
    player_id_col: str = "player_id",
    window_length: int = 500,
    event_col: str = "acceleration_event_aligned",
    stride: int = 2
) -> dict[str, list[pd.DataFrame]]:
    
    windows_dict = defaultdict(list)
    num_event_windows = 0
    num_non_event_windows = 0

    event_values = imu_data[event_col].to_numpy()
    player_ids = imu_data[player_id_col].to_numpy()

    for start_idx in range(0, len(imu_data) - window_length + 1, stride):

        end_idx = start_idx + window_length

        window_events = event_values[start_idx:end_idx]
        window_player_ids = player_ids[start_idx:end_idx]

        if np.unique(window_player_ids).size != 1:
            continue

        y_val = 1 if np.any(pd.notna(window_events)) else 0

        window = imu_data.iloc[start_idx:end_idx].copy()
        window["y"] = y_val

        player_id = window[player_id_col].iloc[0]

        windows_dict[player_id].append(window)

        num_event_windows += y_val
        num_non_event_windows += 1 - y_val

    return windows_dict, num_event_windows, num_non_event_windows

### === Save windows to directories ===

def windows_to_npz(
    imu_data: pd.DataFrame,
    output_dir: str,
    session: str,
    feature_cols: list[str],
    window_dicts: list[dict],
    target_col: str = "y",
):
    data_dir, meta_dir = prepare_output_dirs(output_dir=output_dir, session=session)

    merged_windows_dict = defaultdict(list)
    for window_dict in window_dicts:
        for player_id, windows in window_dict.items():
            merged_windows_dict[player_id].extend(windows)

    for player_id in imu_data["player_id"].unique():
        windows = merged_windows_dict.get(player_id, [])
        if not windows:
            continue

        x_list, y_list, meta_list = [], [], []

        for w in windows:
            x_list.append(w[feature_cols].to_numpy(dtype=np.float32))
            y_list.append(w[target_col].iloc[0])
            meta_list.append(w.iloc[-1].to_dict())

        save_npz_and_meta(
            player_id=player_id,
            x_list=x_list,
            y_list=y_list,
            meta_list=meta_list,
            data_dir=data_dir,
            meta_dir=meta_dir
        )

# Helper function to save npz and metadata

def prepare_output_dirs(output_dir, session):
    session_folder = f"session_{session}"
    data_dir = os.path.join(output_dir, "data", session_folder)
    meta_dir = os.path.join(output_dir, "meta", session_folder)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    return data_dir, meta_dir


def save_npz_and_meta(player_id, x_list, y_list, meta_list, data_dir, meta_dir):
    x_final = np.stack(x_list).astype(np.float32)
    y_final = np.array(y_list).astype(np.float32).reshape(-1, 1)

    np.savez(os.path.join(data_dir, f"train_data_{int(player_id)}.npz"), x=x_final, y=y_final)

    meta_df = pd.DataFrame(meta_list)
    meta_df["path"] = data_dir
    meta_df["index"] = range(len(meta_df))
    meta_df.to_csv(os.path.join(meta_dir, f"meta_data_{int(player_id)}.csv"), index=False)


### === Diagnostic functions ===

def plot_event_windows(event_windows: list[pd.DataFrame], event_index: int, resamples_per_event: int = 5):

    fig, ax = plt.subplots(figsize=(14, 7))
    offset_step = 5  # vertical separation between windows

    for j in range(resamples_per_event):
        window_idx = event_index * resamples_per_event + j
        window = event_windows[window_idx].copy()

        signal = window["accelerometer x"]
        offset_signal = signal + j * offset_step

        ax.plot(window.index, offset_signal, label=f'Window {j+1}', linewidth=1.2)

        # Highlight alignment markers
        aligned_mask = window["acceleration_event_aligned"].notna()
        aligned_indices = window.index[aligned_mask]
        for x in aligned_indices:
            ax.axvline(x=x, color='orange', alpha=0.08, linewidth=2)

    event_id = event_windows[event_index * resamples_per_event]["event_id"].iloc[0]
    player_id = event_windows[event_index * resamples_per_event].get("player_id", pd.Series(["Unknown"])).iloc[0]

    ax.set_title(f"Accelerometer X for Player {player_id} - Event ID: {event_id}", fontsize=14)
    ax.set_xlabel("IMU Data Index", fontsize=12)
    ax.set_ylabel("Accelerometer X (offset by window)", fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.show()


# === Data Augmentation ===

def time_dropout(window: pd.DataFrame, feature_cols: list[str], dropout_prob=0.5):
    window = window.copy()
    for col in feature_cols:
        mask = np.random.rand(len(window)) < dropout_prob
        window.loc[mask, col] = 0.0
    return window

def adding_noise(window: pd.DataFrame, feature_cols: list[str], noise_level=0.3):
    window = window.copy()
    for col in feature_cols:
        noise = np.random.normal(0, noise_level, size=len(window))
        window[col] += noise
    return window