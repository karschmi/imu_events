import pandas as pd
import os 
import numpy as np
from tqdm import tqdm
import glob

def encode_binary_targets(data: pd.DataFrame, target_events: dict) -> pd.DataFrame:
    """
    Perform initial preprocessing on raw sensor data for training.

    Steps:
    - Only select IMU data by filtering NAs in accelerometer column
    - Creates binary event flags for all event types
    - Sorts data by player and timestamp to preserve temporal order
    """
    assert isinstance(target_events, dict), "target_events must be a dict"

    # Step 1: Filter to only get IMU Data
    data = data[data['accelerometer x'].notna()].copy()

    # Step 2: Create binary target columns indicating presence of events

    for event, raw_target_col in target_events.items():
        if raw_target_col not in data.columns:
            print(f"Warning: Column '{raw_target_col}' not found in data. Skipping event '{event}'.")
            continue
      
        target_col = f"is_{event}_event"

        if event == "cod":
            data[target_col] = data[raw_target_col].astype(int)
        else:
            data[target_col] = data[raw_target_col].notna().astype(int)

    # Step 3: Ensure chronological order per player
    data.sort_values(by=['player_id', 'ts in ms'], inplace=True)

    # Step 4: target_cols
    target_cols = [f"is_{event}_event" for event in target_events.keys()]

    return data, target_cols

### ==== Save windows function ===####

def save_windows(
        data,
        session,
        feature_cols,
        target_cols,
        output_dir,
        cfg,
        window_size=100,
        freq_window=50,
        target_scheme = "win_50", 
        upsampling=False,
        upsampling_freq=20,
        time_sensitive = False,
        resample=False,
        mixed = False,
        ):
    
    #1 Create folder where files are saved
    data_dir, meta_dir = prepare_output_dirs(output_dir=output_dir, session=session)

    #2 Disable upsampling for test session to enable plotting
    if "upsampling_type" in cfg["npz"]: 
        if cfg["npz"]["upsampling_type"] == "plot" and session == str(cfg["train_split"]["test_sess"]) and cfg["train_split"]["type"] == "session":
            upsampling = False
            print(f"Upsampling is set to False for test session.{session}")

    #3 Resample data to 10ms intervals
    if resample:
        data = resample_to_ms(data, freq='10ms')
        print(f"Data resampled to 10ms intervals. New shape: {data.shape}")

    upsampling_org = upsampling
    
    # Loop over each player-session group
    for player_id, player_df in tqdm(data.groupby('player_id', as_index=False), desc="Saving npz and csv files..."):
        if "upsampling_type" in cfg["npz"] and "test_players" in cfg["train_split"]: 
            if cfg["npz"]["upsampling_type"] == "plot" and player_id in cfg["train_split"]["test_players"] and cfg["train_split"]["type"] == "holdout":
                upsampling = False
            elif upsampling_org:
                upsampling = True
        
        x_list, y_list, meta_list = generate_player_windows(
            player_df, feature_cols, target_cols,
            window_size, freq_window, upsampling, upsampling_freq,
            time_sensitive, target_scheme, cfg, mixed
        )

        if not x_list:
            print(f"No valid windows for player {player_id} in session {session}. Skipping.")
            continue

        save_npz_and_meta(player_id, x_list, y_list, meta_list, data_dir, meta_dir)

    return f"Saved {len(os.listdir(output_dir))} files for each player in session {session}"

###==== Helper functions for save_windows ===####

def generate_player_windows(player_df, feature_cols, target_cols, window_size, freq_window,
                             upsampling, upsampling_freq, time_sensitive, target_scheme, cfg, mixed=False):
    
    x_list, y_list, meta_list = [], [], []
    
    n_obs = len(player_df)
    x_all = player_df[feature_cols].values
    y_all = player_df[target_cols].values
    t = player_df['ts in ms'].values
    imu_index = window_size
    event_names = list(cfg["npz"]["target_events"].keys()) 

    while imu_index < n_obs:
        if mixed:
            start_feat = imu_index - window_size
            end = imu_index
            after_end = imu_index + window_size
            if start_feat < 0 or after_end > n_obs:
                imu_index += freq_window
                continue
            x_window = x_all[start_feat:after_end]
            y_window_raw = y_all[start_feat:after_end]
            if target_scheme.startswith("freq_"):
                y_window = get_labels(y_all[start_feat:end], freq_window, event_names, target_scheme, mixed)
            else:    
                y_window = get_labels(y_window_raw, freq_window, event_names, target_scheme, mixed)
            meta = player_df.iloc[end - 1].to_dict()

        else:   
            start = imu_index - window_size
            end = imu_index
            if time_sensitive:
                if (t[end - 1] - t[start] > window_size * 11) or (t[end - 1] - t[start] < window_size * 0.9):
                    imu_index += freq_window
                    continue
            x_window = x_all[start:end]
            y_window_raw = y_all[start:end]
            y_window = get_labels(y_window_raw, freq_window, event_names, target_scheme, mixed)
            meta = player_df.iloc[end - 1].to_dict()
        
        x_list.append(x_window)
        y_list.append(y_window)

        for i, event in enumerate(event_names):
            meta[f"{event}_p"] = y_window[i]
        meta_list.append(meta)

        # Determine next step size based on event presence
        event_present = np.any(y_window_raw[-freq_window:, :] > 0)
        if upsampling:
            step_size = upsampling_freq if event_present else freq_window
        else:
            step_size = freq_window

        imu_index += step_size

    return x_list, y_list, meta_list

def resample_to_ms(data: pd.DataFrame, freq: str = '10ms') -> pd.DataFrame:
    # Step 1: Filter non-null accelerometer x
    filtered = data[data['accelerometer x'].notna()].copy()

    # Step 2: Sort by player ID and timestamp
    filtered.sort_values(by=["player_id", "ts in ms"], inplace=True)

    # Step 3: Add datetime column
    filtered['timestamp'] = pd.to_datetime(filtered['ts in ms'], unit='ms')

    # Step 4: Set multi-index for player and time
    filtered.set_index(['player_id', 'timestamp'], inplace=True)

    # Step 5: Resample per player, interpolate missing numeric values
    resampled = (
        filtered.groupby(level='player_id')
        .resample(freq, level='timestamp')
        .mean(numeric_only=True)
        .interpolate()
        .reset_index()
    )

    return resampled

def prepare_output_dirs(output_dir, session):
    session_folder = f"session_{session}"
    data_dir = os.path.join(output_dir, "data", session_folder)
    meta_dir = os.path.join(output_dir, "meta", session_folder)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    return data_dir, meta_dir

def save_npz_and_meta(player_id, x_list, y_list, meta_list, data_dir, meta_dir):
    x_final = np.stack(x_list).astype(np.float32)
    y_final = np.array(y_list).astype(np.float32)

    np.savez(os.path.join(data_dir, f"train_data_{player_id}.npz"), x=x_final, y=y_final)

    meta_df = pd.DataFrame(meta_list)
    meta_df["path"] = data_dir
    meta_df["index"] = range(len(meta_df))
    meta_df.to_csv(os.path.join(meta_dir, f"meta_data_{player_id}.csv"), index=False)

def get_labels(y_window_raw, freq_window , event_names, target_scheme="window_50", mixed=False):
    """
    Define multiple schemes to add labels to every feature_window.
    - "window_x": if at least x% of the window size is filled with events, then label as 1
    - "freq_x": if at least x% of the last freq_window size is filled with events, then label as 1
    """
    
    def calc_thresholds(labels, threshold_ratio):
        event_counts = labels.sum(axis=0)
        thresholds = np.array([
            1 if "cod" in event.lower() else threshold_ratio
            for event in event_names
        ])
        return (event_counts >= thresholds).astype(np.int8)

    window_size = len(y_window_raw)

    if target_scheme.startswith("window_"):
        pct = int(target_scheme.split("_")[1])
        ratio = window_size * (pct / 100.0)
        y_window = calc_thresholds(y_window_raw, ratio)
        return y_window
        
    elif target_scheme.startswith("freq_"):
        pct = int(target_scheme.split("_")[1])
        # if mixed:
        #     sub_labels = y_window_raw[window_size-freq_window:window_size]
        # else:
        sub_labels = y_window_raw[-freq_window:]
        ratio = freq_window * (pct / 100.0)
        y_window = calc_thresholds(sub_labels, ratio)
        return y_window

    else:
        raise ValueError(f"Unknown target type: {target_scheme}. Must start with 'window_' or 'freq_'.")


####==== Diagnostic functions ===####

def get_num_events(cfg, base_dir, sessions):
    # Extract target scheme and event config
    target_scheme = cfg["npz"]["target_scheme"]
    window_size = cfg["npz"]["win_size"]
    freq_window = cfg["npz"]["win_freq"]
    upsampling_freq = cfg["npz"]["upsampling_freq"]
    event_names = list(cfg["npz"]["target_events"].keys())

    # Build path to npz directory
    npz_dir = os.path.join(
        base_dir, 
        "npz",
        f"{target_scheme}_w{window_size}_f{freq_window}_up{upsampling_freq}"
    )

    y_full = []
    n_obs = 0

    for session in sessions:
        session_path = os.path.join(npz_dir, "data", f"session_{session}")
        npz_files = glob.glob(os.path.join(session_path, "train_data_*.npz"))

        for npz_file in npz_files:
            y = np.load(npz_file, allow_pickle=True)["y"]
            y_full.append(y)
            n_obs += y.shape[0]

    if not y_full:
        return {f"{e}_event": 0 for e in event_names} | {"number observations": 0}

    y_full = np.concatenate(y_full, axis=0)

    num_events = {
        f"{event}_event": int(np.sum(y_full[:, i])) for i, event in enumerate(event_names)
    }
    num_events["number observations"] = n_obs

    return num_events
