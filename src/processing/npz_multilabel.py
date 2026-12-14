import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from typing import List
from collections import defaultdict, Counter

### === Extract windows ===

def extract_event_windows(
    imu_data: pd.DataFrame,
    window_length: int = 600,
    resamples_per_event: int = 5,
    event_cols: List[str] = ["acceleration_event_aligned", "deceleration_event_aligned", "sprint_event_aligned"],
    augmentations: list = None,
    feature_cols: List[str] = None,
    max_zero_mask_fraction: float = 0.5,
    event_align: int = 0
) -> tuple[dict, dict]:

    event_windows_dict = defaultdict(list)

    y_comb_counter = Counter()
    skipped_event_counter = np.zeros(len(event_cols), dtype=int)

    for idx, col in enumerate(event_cols):
        only_events = imu_data[imu_data[col].notna()]
        grouped_by_event = only_events.groupby(col)

        for _, event_data in grouped_by_event:
            start_idx = max(event_data.index[0] + event_align, 0)
            end_idx = max(event_data.index[-1] + event_align, 0)
            len_event = end_idx - start_idx + 1

            if len_event > window_length:
                skipped_event_counter[idx] += 1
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

                y_vector = []
                for j, e_col in enumerate(event_cols):
                    if j == idx:
                        y_vector.append(1)  # primary event type — always included
                    else:
                        in_window_ids = window[e_col].dropna().unique()
                        is_fully_contained = 0
                        for e_id in in_window_ids:
                            if pd.isna(e_id):
                                continue
                            event_rows = imu_data[imu_data[e_col] == e_id]
                            event_start = max(event_rows.index[0] + event_align, 0)
                            event_end = max(event_rows.index[-1] + event_align, 0)
                            if event_start >= window_start and event_end < window_end:
                                is_fully_contained = 1
                                break
                        y_vector.append(is_fully_contained)

                window["y"] = [None] * (len(window) - 1) + [y_vector]
                
                update_y_combination_counts(y_comb_counter, y_vector)

                if augmentations and feature_cols:
                    window = window.copy()
                    for aug_fn in augmentations:
                        window = aug_fn(window, feature_cols)
                    
                    window = apply_zero_masking(window, feature_cols, event_cols, max_zero_mask_fraction)

                player_id = window["player_id"].iloc[0]
                event_windows_dict[player_id].append(window)
    
    print("\nSkipped events due to length > window_length:")
    for col, count in zip(event_cols, skipped_event_counter):
        print(f" - {col}: {count} skipped")

    return event_windows_dict, dict(y_comb_counter)


def extract_non_event_windows(
    imu_data: pd.DataFrame,
    window_length: int,
    num_event_windows: int,
    ratio_event: int,
    event_cols: List[str] = ["acceleration_event_aligned", "deceleration_event_aligned", "sprint_event_aligned"],
    player_col: str = "player_id",
    random_seed: int = 42, 
    augmentations: list = None,
    feature_cols: List[str] = None,
    stride: int = 15,
    max_zero_mask_fraction: float = 0.5,
    max_non_event_fraction: float = 0.5
) -> tuple[dict, int]:

    num_non_event_windows = int(num_event_windows * ratio_event)
    print(f"Extracting {num_non_event_windows} non-event windows of length {window_length}...")

    np.random.seed(random_seed)
    y_comb_counter = Counter()

    event_mask = imu_data[event_cols].notna().any(axis=1).values

    player_ids = imu_data[player_col].values
    event_cumsum = np.cumsum(event_mask)

    # Step 1: Generate all possible starting points
    all_possible_starts = np.arange(0, len(imu_data) - window_length + 1)

    # Step 2: Shuffle them to randomize sampling order
    np.random.seed(random_seed)
    np.random.shuffle(all_possible_starts)

    # Step 3: Scan shuffled indices and collect valid windows
    valid_starts = []
    for start_idx in all_possible_starts:
        end_idx = start_idx + window_length

        if end_idx > len(imu_data):
            continue

        # Event check: allow at most x% event rows
        event_rows = event_mask[start_idx:end_idx]
        event_fraction = np.mean(event_rows)
        if event_fraction > max_non_event_fraction:
            continue

        # Player check
        if player_ids[start_idx] != player_ids[end_idx - 1]:
            continue
        if not np.all(player_ids[start_idx:end_idx] == player_ids[start_idx]):
            continue

        valid_starts.append(start_idx)

        if len(valid_starts) >= num_non_event_windows:
            break

    # Step 4: Raise if not enough
    if len(valid_starts) < num_non_event_windows:
        raise ValueError(f"Only {len(valid_starts)} valid non-event windows found, but {num_non_event_windows} required.")

    chosen_starts = np.random.choice(valid_starts, size=num_non_event_windows, replace=False)

    non_event_windows_dict = defaultdict(list)

    for start in chosen_starts:
        window = imu_data.iloc[start:start + window_length].copy()

        y_vector = [0] * len(event_cols)
        window["y"] = [None] * (len(window) - 1) + [y_vector]  # only store on last row
        update_y_combination_counts(y_comb_counter, y_vector)

        if augmentations and feature_cols:
            for aug_fn in augmentations:
                window = aug_fn(window, feature_cols)
        
        window = apply_zero_masking(window, feature_cols, event_cols, max_zero_mask_fraction)

        player_id = window[player_col].iloc[0]
        non_event_windows_dict[player_id].append(window)

    return non_event_windows_dict, dict(y_comb_counter)

### === Special design for Testing ===
def test_windows(
    imu_data: pd.DataFrame,
    event_cols: List[str],
    player_id_col: str = "player_id",
    window_length: int = 600,
    stride: int = 30,
    max_obs_per_player: int = 1000000,
    event_align: int = 0,
    min_event_test_fraction: float = 0.15,
    freq_labelling: bool = False
) -> tuple[dict[str, list[pd.DataFrame]], int, int]:
    
    windows_dict = defaultdict(list)
    y_comb_counter = Counter()
    player_ids = imu_data[player_id_col].to_numpy()

    window_count = 0

    for start_idx in range(0, len(imu_data) - window_length + 1, stride):
        
        if window_count >= max_obs_per_player:
            break

        end_idx = start_idx + window_length
        window_player_ids = player_ids[start_idx:end_idx]

        # Skip windows with mixed players
        if np.unique(window_player_ids).size != 1:
            continue

        window = imu_data.iloc[start_idx:end_idx].copy()
        y_vector = []

        for e_col in event_cols:
            event_mask = window[e_col].notna().astype(float)

            if freq_labelling:
                event_tail = event_mask[-50:]  # Last 50 observations
                event_count = event_tail.sum()  # Count of non-null events
                is_event = int(event_count >= 45)
                y_vector.append(is_event)

            else:
                fraction = event_mask.mean()
                y_vector.append(1 if fraction > min_event_test_fraction else 0)

            # in_window_ids = window[e_col].dropna().unique()
            # is_fully_contained = 0
            # for e_id in in_window_ids:
            #     if pd.isna(e_id):
            #         continue
            #     event_rows = imu_data[imu_data[e_col] == e_id]
            #     event_start = max(event_rows.index[0] + event_align, 0)
            #     event_end = max(event_rows.index[-1] + event_align, 0)
            #     if event_start >= start_idx and event_end < end_idx:
            #         is_fully_contained = 1
            #         break
            # y_vector.append(is_fully_contained)

        window["y"] = [None] * (len(window) - 1) + [y_vector]

        update_y_combination_counts(y_comb_counter, y_vector)

        player_id = window_player_ids[0]
        windows_dict[player_id].append(window)
        window_count += 1

    return windows_dict, dict(y_comb_counter)



### === save windows to npz ===

def windows_to_npz(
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

    for player_id, windows in merged_windows_dict.items():
        if not windows:
            continue

        x_list, y_list, meta_list = [], [], []

        for w in windows:
            x_list.append(w[feature_cols].to_numpy(dtype=np.float32))

            y_vec = w[target_col].iloc[-1]  # multilabel is stored on last row
            y_list.append(np.array(y_vec, dtype=np.float32))  # ensure consistent shape

            meta_list.append(w.iloc[-1].to_dict())

        save_npz_and_meta(
            player_id=player_id,
            x_list=x_list,
            y_list=y_list,
            meta_list=meta_list,
            data_dir=data_dir,
            meta_dir=meta_dir
        )

### === helper functions  for windows_to_npz() ===

def prepare_output_dirs(output_dir, session):
    session_folder = f"session_{session}"
    data_dir = os.path.join(output_dir, "data", session_folder)
    meta_dir = os.path.join(output_dir, "meta", session_folder)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    return data_dir, meta_dir

def save_npz_and_meta(player_id, x_list, y_list, meta_list, data_dir, meta_dir):
    x_final = np.stack(x_list).astype(np.float32)
    y_final = np.stack(y_list).astype(np.float32)  # each y is a vector now (not reshaped)

    np.savez(os.path.join(data_dir, f"train_data_{int(player_id)}.npz"), x=x_final, y=y_final)

    meta_df = pd.DataFrame(meta_list)
    meta_df["path"] = data_dir
    meta_df["index"] = range(len(meta_df))
    meta_df.to_csv(os.path.join(meta_dir, f"meta_data_{int(player_id)}.csv"), index=False)

def update_y_combination_counts(y_comb_counter: Counter, y_vector: list):
    key = str(y_vector)
    y_comb_counter[key] += 1

# === Data Augmentation ===

def time_dropout(window: pd.DataFrame, feature_cols: list[str], dropout_prob=0.5):
    for col in feature_cols:
        mask = np.random.rand(len(window)) < dropout_prob
        window.loc[mask, col] = 0.0
    return window

def adding_noise(window: pd.DataFrame, feature_cols: list[str], noise_level=0.3):
    for col in feature_cols:
        noise = np.random.normal(0, noise_level, size=len(window))
        window[col] += noise
    return window

def apply_zero_masking(window: pd.DataFrame, feature_cols: List[str], event_cols: List[str], max_zero_mask_fraction: float) -> pd.DataFrame:
    
    event_mask = window[event_cols].notna().any(axis=1)
    event_indices = event_mask[event_mask].index

    if len(event_indices) == 0:
        first_event_pos = np.random.randint(0, len(window))  # inclusive 0, exclusive len
        last_event_pos = np.random.randint(first_event_pos, len(window))
        pre_len = first_event_pos
        post_len = len(window) - last_event_pos - 1

    else: 
        first_event_pos = window.index.get_loc(event_indices[0])
        last_event_pos = window.index.get_loc(event_indices[-1])
        pre_len = first_event_pos
        post_len = len(window) - last_event_pos - 1

    # Mask beginning (Vorlauf)
    if pre_len > 0:
        frac = np.random.uniform(0, max_zero_mask_fraction)
        num = max(1, int(frac * pre_len))
        pre_indices = window.index[:num]
        window.loc[pre_indices, feature_cols] = 0

    # Mask end (Nachlauf)
    if post_len > 0:
        frac = np.random.uniform(0, max_zero_mask_fraction)
        num = max(1, int(frac * post_len))
        post_indices = window.index[-num:]
        window.loc[post_indices, feature_cols] = 0
    return window

