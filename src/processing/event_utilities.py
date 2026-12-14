#Install dependencies
import pandas as pd
import numpy as np
from typing import Tuple, Union
import os

# Event Handling
def _rename_with_first_row(df: pd.DataFrame) -> pd.DataFrame:
    """
    Use the first row of the DataFrame as column headers (if not NaN),
    then remove the first row.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with updated column names and reset index.
    """
    if df.empty:
        return df                        # nothing to do

    first_row = df.iloc[0]
    new_cols = [
        str(first_row[col]) if pd.notna(first_row[col]) else col
        for col in df.columns
    ]
    df = df.copy()
    df.columns = new_cols
    #rename last column to "session"
    df.rename(columns={df.columns[-1]: "session"}, inplace=True)
    df = df.iloc[1:].reset_index(drop=True)
    return df


def split_events(data: pd.DataFrame)-> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split raw event data into separate DataFrames by event type.

    Parameters
    ----------
    data : pd.DataFrame
        The full DataFrame containing all event records.

    Returns
    -------
    tuple of pd.DataFrame
        Tuple containing DataFrames for:
        (accelerations, changes_of_direction, decelerations, sprints)
    """
    data = data.dropna(how="all").reset_index(drop=True)

    event_types = {
        "accelerations": ["Accelerations", "Acceleration", "Skating Accelerations"],
        "decelerations": ["Decelerations", "Deceleration", "Skating Decelerations"],
        "changes_of_direction": ["Changes of Direction", "Change of Direction"],
        "sprints": ["Sprints", "Sprint"]
    }

    # Split by event type
    def filter_and_clean(event_labels):
        df_sub = data[data["Event type"].isin(event_labels)].copy()
        df_sub.drop(columns=["Event type"], inplace=True, errors="ignore")
        df_sub = _rename_with_first_row(df_sub)
        return df_sub.reset_index(drop=True)
    
    accelerations_df = filter_and_clean(event_types["accelerations"])
    decelerations_df = filter_and_clean(event_types["decelerations"])
    changes_of_dir_df = filter_and_clean(event_types["changes_of_direction"])
    sprints_df = filter_and_clean(event_types["sprints"])

    # Drop noise columns
    changes_of_dir_df.drop(columns=['Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11'], errors="ignore", inplace=True)
    sprints_df.drop(columns=['Unnamed: 10', 'Unnamed: 11'], errors="ignore", inplace=True)

    return accelerations_df, changes_of_dir_df, decelerations_df, sprints_df

def return_time_of_event(data: Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],event_type: str,index: int,player_id: int) -> Tuple[float, float]:
    """
    Return the start and end timestamps for a specific event.

    Parameters
    ----------
    data : pd.DataFrame or tuple of pd.DataFrame
        Either a raw event DataFrame or a pre-split tuple of events.
    event_type : str
        One of: "Accelerations", "Changes of Direction", "Decelerations", "Sprints".
    index : int
        Index of the event (0-based).
    player_id : int
        ID of the player to filter for.

    Returns
    -------
    tuple of float
        (start time in ms, end time in ms)
    """
    if not isinstance(data, tuple):
        data = split_events(data)

    event_map = {
        "Accelerations": data[0],
        "Changes of Direction": data[1],
        "Decelerations": data[2],
        "Sprints": data[3],
    }
    if event_type not in event_map:
        raise ValueError(f"Invalid event type: {event_type}")
    
    df = event_map[event_type]
    df = df[df["Player ID"] == player_id]

    if df.empty:
        raise ValueError(f"No data found for player ID {player_id} and event type {event_type}.")
    # Check if the index is within bounds
    if index >= len(data):
        index = len(data) - 1
        # Print a warning message
        print(f"Index {index} is out of bounds. Using the last event instead.")
    # Get the start and end time of the event
    start_time = df.iloc[index]["Timestamp (ms)"]
    end_time = start_time + df.iloc[index]["Duration (s)"] * 1000
    return start_time, end_time


def get_event_data(data_events: Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],data_sensor: pd.DataFrame,event_type: str,index: int, player_id: int,buffer: int = 0,combined: bool = False) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Extract sensor data for a specific event and player, optionally with buffer zones.

    Parameters
    ----------
    data_events : pd.DataFrame or tuple
        Event data (either raw or already split).
    data_sensor : pd.DataFrame
        Sensor data for all players.
    event_type : str
        One of: "Accelerations", "Changes of Direction", "Decelerations", "Sprints".
    index : int
        Index of the event.
    player_id : int
        Player ID to filter on.
    buffer : int
        Buffer time in ms before and after event.
    combined : bool
        Whether to return buffers separately (False) or as additional segments (True).

    Returns
    -------
    pd.DataFrame or tuple of pd.DataFrame
        Sensor data during the event (and optionally before/after).
    """
    start_time, end_time = return_time_of_event(data_events, event_type, index, player_id)
    start_b = start_time - buffer
    end_b = end_time + buffer
    df = data_sensor[data_sensor["mapped id"] == player_id].copy()

    if combined:
        event_data = df[(df["ts in ms"] >= start_time) & (df["ts in ms"] <= end_time)]
        buffer_start = df[(df["ts in ms"] >= start_b) & (df["ts in ms"] < start_time)]
        buffer_end = df[(df["ts in ms"] > end_time) & (df["ts in ms"] <= end_b)]
        return event_data.reset_index(drop=True), buffer_start.reset_index(drop=True), buffer_end.reset_index(drop=True)

    # Filter by time range and player ID
    filtered_data = df[(df["ts in ms"] >= start_b) & (df["ts in ms"] <= end_b)]
    return filtered_data.reset_index(drop=True)


#Event Annotation 

def annotate_event_intervals(
    events: pd.DataFrame,
    sensor_data: pd.DataFrame,
    event_id_col: str,
    flag_col: str,
    player_id_col: str = "Player ID",
    session_col: str = "session",
    start_col: str = "Timestamp (ms)",
    end_col: str = "end time",
    sensor_pid_col: str = "player_id",
    sensor_ts_col: str = "ts in ms"
) -> pd.DataFrame:
    """
    Mark sensor_data rows that fall within any event interval, grouping by session and player.

    Parameters
    ----------
    events : pd.DataFrame
        DataFrame with columns [player_id_col, start_col, end_col, session_col].
        Its index will be used as the event ID (stringified).
    sensor_data : pd.DataFrame
        The inertial/position data containing sensor_pid_col, sensor_ts_col, session_col.
    event_id_col : str
        Name for the new event-ID column in sensor_data.
    flag_col : str
        Name of the new flag column in sensor_data.
    (other parameters)
    
    Returns
    -------
    pd.DataFrame
        Copy of sensor_data with `flag_col` marking each row by its event ID.
    """
    df = sensor_data.copy()
    df[flag_col] = np.nan

    # Reset index so that each event has a unique integer ID
    ev = events.reset_index().rename(columns={"index": event_id_col})

    # Group events by session & player once
    grouped = ev.groupby([session_col, player_id_col], sort=False)
    for (sess, pid), group in grouped:
        # Build the base mask for this session+player only once
        base_mask = (
            (df[session_col] == sess) &
            (df[sensor_pid_col] == pid)
        )
        if not base_mask.any():
            continue

        # For each event in this group, only do the timestamp comparison
        for _, row in group.iterrows():
            start_ts = row[start_col]
            end_ts   = row[end_col]
            ev_id    = row[event_id_col]

            # Now apply only the ts range on the sliced-down base_mask
            mask = base_mask & (df[sensor_ts_col] >= start_ts) & (df[sensor_ts_col] <= end_ts)
            if df.loc[mask, flag_col].isna().all():
                # If all are NaN, set the event ID
                df.loc[mask, flag_col] = ev_id
            #df.loc[mask & df[flag_col].isna(), flag_col] = ev_id

    return df


def merge_and_annotate_events(
    inertial_data: pd.DataFrame,
    positions_data: pd.DataFrame,
    accelerations: pd.DataFrame,
    decelerations: pd.DataFrame,
    changes_of_direction: pd.DataFrame,
    sprints: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge inertial + position data and annotate four event types.

    1. Merge on ['mapped id', 'ts in ms', 'sensor id', 'session'] (outer join).
    2. Fill missing local timestamps, drop unused cols, rename mapped id → player_id.
    3. Compute 'end time' and standardize 'session' in each event df.
    4. Call `annotate_event_intervals` for each event type:
       - accelerations  → 'acceleration_event' flag
       - decelerations  → 'deceleration_event' flag
       - sprints        → 'sprint_event' flag
       - changes        → 'change_of_direction_event' boolean

    Parameters
    ----------
    inertial_data : pd.DataFrame
        Raw inertial sensor readings.
    positions_data : pd.DataFrame
        Raw position readings.
    accelerations : pd.DataFrame
    decelerations : pd.DataFrame
    changes_of_direction : pd.DataFrame
    sprints : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        The merged DataFrame with four new event flag columns.
    """
    # 1) Merge data
    merged = pd.merge(
        inertial_data,
        positions_data,
        on=["mapped id", "ts in ms", "sensor id", "session"],
        how="outer",
        suffixes=("_inertial", "_pos")
    )

    # 2) Fill & clean
    #merged["formatted local time"] = merged["formatted local time_inertial"].fillna(merged["formatted local time_pos"])
    drop_cols = [
        "formatted local time_pos",
        "formatted local time_inertial",
        "heart rate in bpm",
        "rr interval in ms as n1,n2,...",
        "Unnamed: 21",
        "number_inertial", "number_pos",
        "Unnamed: 13"
    ]
    merged = merged.drop(columns=[c for c in drop_cols if c in merged], errors="ignore")
    merged = merged.rename(columns={
        #"formatted local time_inertial": "formatted local time",
        "mapped id": "player_id"
    })

    # 3) Prepare event dataframes
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["end time"] = df["Duration (s)"] * 1000 + df["Timestamp (ms)"]
        return df

    acc = _prepare(accelerations)
    dec = _prepare(decelerations)
    spr = _prepare(sprints)
    chg = changes_of_direction.copy()  # only flags at exact ts

    # 4) Annotate each
    merged = annotate_event_intervals(
        events=acc,
        sensor_data=merged,
        event_id_col="acc_event_id",
        flag_col="acceleration_event"
    )
    merged = annotate_event_intervals(
        events=dec,
        sensor_data=merged,
        event_id_col="dec_event_id",
        flag_col="deceleration_event"
    )
    merged = annotate_event_intervals(
        events=spr,
        sensor_data=merged,
        event_id_col="sprint_event_id",
        flag_col="sprint_event"
    )

    # Changes of direction: exact match flag
    # 5) Vectorized change-of-direction flag
    # Build a set of (session, player, timestamp) tuples
    chg_keys = set(zip(
        chg["session"],
        chg["Player ID"],
        chg["Timestamp (ms)"]
    ))
    merged["_chg_key"] = list(zip(
        merged["session"],
        merged["player_id"],
        merged["ts in ms"]
    ))
    merged["change_of_direction_event"] = merged["_chg_key"].isin(chg_keys)
    merged.drop(columns="_chg_key", inplace=True)

    return merged



# Align Labels

def align_labels(
    df: pd.DataFrame,
    signal_col: str = "acceleration in m/s2",
    ts_col: str = "ts in ms",
    player_col: str = "player_id",
    threshold: float = 0.9,      # acceleration (m/s²) that starts an event
    min_duration_ms: int = 1000,  # event must last ≥ 1 s
    max_gap_ms: int = 100,          # tolerate gaps of ≤ 250 ms inside an event
    target_col: str = "acceleration_event_aligned"
) -> pd.DataFrame:
    """
    Flag rows that fall inside an "event”.

    A window qualifies as an event when:
    • At least one calibrated sample reports `acceleration >= threshold`
    • Those samples form a continuous block lasting ≥ `min_duration_ms`
      (tiny holes ≤ `max_gap_ms` are allowed)
    • Once an event window is found, *every* row (calibrated or IMU) whose
      timestamp falls inside that window is marked.

    Returns a copy of `df` with a new/updated column
    `acceleration_event_aligned` (1 = inside an event, 0 = outside).
    """

    # Work on a copy and make sure rows are ordered by player & time
    out = df.sort_values([player_col, ts_col]).copy()
    out[target_col] = np.nan          # default: “no event”

    event_id = 0  # ← global counter across *all* players

    # ------------------------------------------------------------------
    # 1. Process each player separately so their timelines never overlap
    # ------------------------------------------------------------------
    for pid, player_data in out.groupby(player_col, sort=False):

        # --------------------------------------------------------------
        # 2. Pick calibrated rows that exceed the threshold
        #    (IMU rows have NaN in `signal_col` → automatically skipped)
        # --------------------------------------------------------------
        if threshold <= 0: # for deceleration, filter where signal is below threshold
            signal_rows = player_data[player_data[signal_col] <= threshold]

        else:
            signal_rows = player_data[player_data[signal_col] >= threshold]

        if signal_rows.empty:
            continue   # nothing over the threshold for this player

        # --------------------------------------------------------------
        # 3. Break those rows into “segments” whenever the gap between
        #    consecutive hits is > max_gap_ms
        # --------------------------------------------------------------
        time_gaps = signal_rows[ts_col].diff().fillna(0)      # ms between hits
        new_segment = time_gaps > max_gap_ms                 # True = new block
        segment_id = new_segment.cumsum()                    # 0,1,2,…

        # --------------------------------------------------------------
        # 4. Check each segment: if it lasts long enough, flag the window
        # --------------------------------------------------------------
        for _ , seg_rows in signal_rows.groupby(segment_id):

            start_ms = seg_rows[ts_col].iloc[0]
            end_ms   = seg_rows[ts_col].iloc[-1]
            duration = end_ms - start_ms

            if duration >= min_duration_ms:
                # Mark *all* rows (IMU + calibrated) that fall inside
                event_id += 1   

                mask = (
                    (out[player_col] == pid) &
                    (out[ts_col] >= start_ms) &
                    (out[ts_col] <= end_ms)
                )
                out.loc[mask, target_col] = event_id
    return out


## Diagnostic Functions


def get_num_events(
    data_dir: str,
    sessions: list,
    target_cols: list
) -> pd.DataFrame:
    """
    Count the number of distinct events for each target column across sessions
    by taking the maximum event number in each column (events are numbered 1,2,3...).

    Parameters
    ----------
    data_dir : str
        Directory containing the event data files.
    sessions : list
        List of session identifiers.
    target_cols : list
        List of event label columns (numbered 1, 2, 3…).

    Returns
    -------
    pd.DataFrame
        DataFrame with sessions as rows and event counts per column,
        sorted by highest total.
    """
    all_results = []

    for session in sessions:

        filepath = os.path.join(data_dir, f"merged_data_{session}.csv")

        file_missing = not os.path.exists(filepath)

        if file_missing:
            print(f"Missing: merged_data_{session} in {data_dir}")
            continue

        row_result = {"session": session}

        df = pd.read_csv(filepath, usecols=target_cols)

        for col in target_cols:
            if col in df.columns:
                max_event = df[col].max(skipna=True)
                row_result[col] = int(max_event) if pd.notna(max_event) else 0
            else:
                row_result[col] = 0

        all_results.append(row_result)

    result_df = pd.DataFrame(all_results)
    result_df["total_events"] = result_df[target_cols].sum(axis=1)

    return result_df
