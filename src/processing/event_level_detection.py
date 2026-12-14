import os
import pandas as pd

## === Main function === ##

def event_detection(cfg, dataset, all_preds, all_indices, max_gap_ms=1000):

    # 1. Get predicted events
    event_cols = list(cfg["npz"]["target_events"].values())
    pred_event_df = get_predicted_events(cfg, all_preds, event_cols, dataset, all_indices, max_gap_ms=max_gap_ms)

    # 2. Prepare corresponding gt data
    test_sess = cfg["train_split"]["test_sess"][0]
    path_merged = os.path.join(cfg["npz"]["event_dir"], f"merged_data_{test_sess}.csv")
    if not os.path.exists(path_merged):
        raise FileNotFoundError(f"File not found: {path_merged}")

    data = pd.read_csv(path_merged, sep=",")
    imu_data = data[data["accelerometer x"].notna()].copy().reset_index(drop=True)

    # Automatically determine relevant players from predictions
    predicted_pids = pred_event_df["player_id"].unique()
    imu_data = imu_data[imu_data["player_id"].isin(predicted_pids)]

    # Limit to first N rows per predicted player
    imu_data = (
        imu_data.groupby("player_id", group_keys=False)
        .apply(lambda g: g.iloc[:cfg["train_split"]["test_max_obs_per_player"]])
        .reset_index(drop=True)
    )
   
    # 3. Get predicted events and ground truth events 
    
    gt_event_df = get_gt_events(event_cols, imu_data)

    # 4. Match ground truth events to predictions

    matched_pred = []

    for _, pred in pred_event_df.iterrows():
        matches = gt_event_df[
            (gt_event_df["event_type"] == pred["event_type"]) &
            (gt_event_df["player_id"] == pred["player_id"]) &
            (gt_event_df["end_time"] >= pred["start_time"]) &
            (gt_event_df["start_time"] <= pred["end_time"])
        ]
        correct = not matches.empty
        matched_pred.append({**pred, "correct": correct})

    matched_pred_df = pd.DataFrame(matched_pred)

    # 5. Match ground truth events to predictions

    matched_gt = []

    for _, gt in gt_event_df.iterrows():
        matches = pred_event_df[
            (pred_event_df["event_type"] == gt["event_type"]) &
            (pred_event_df["player_id"] == gt["player_id"]) &
            (pred_event_df["end_time"] >= gt["start_time"]) &
            (pred_event_df["start_time"] <= gt["end_time"])
        ]
        detected = not matches.empty
        matched_gt.append({**gt, "detected": detected})

    matched_gt_event_df = pd.DataFrame(matched_gt)

    # 6. Calculate metrics

    metrics = {}
    for label in event_cols:
        # Recall = TP / (TP + FN)
        gt_total = (matched_gt_event_df["event_type"] == label).sum()
        gt_detected = ((matched_gt_event_df["event_type"] == label) &
                       (matched_gt_event_df["detected"])).sum()

        recall = gt_detected / gt_total if gt_total > 0 else 0.0

        # Precision = TP / (TP + FP)
        pred_total = (matched_pred_df["event_type"] == label).sum()
        pred_correct = ((matched_pred_df["event_type"] == label) &
                        (matched_pred_df["correct"])).sum()

        precision = pred_correct / pred_total if pred_total > 0 else 0.0

        # F1
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "gt_events": gt_total,
            "predicted_events": pred_total
        }

    metrics_df = pd.DataFrame.from_dict(metrics, orient="index")

    save_export_practice(cfg, pred_event_df)

    return gt_event_df, pred_event_df, matched_pred_df, matched_gt_event_df, metrics_df

## === Helper functions === ##

def get_predicted_events(cfg, all_preds_np, label_names, dataset, all_indices, max_gap_ms=1000):
    
    win_ms = cfg["npz"]["win_size"] * 10

    # combine predictions with metadata
    selected_cols = ["ts in ms", "formatted local time_x", "player_id", "full name_x"]
    
    meta_df = dataset.retrieve_metadata_batch(all_indices)[selected_cols].reset_index(drop=True)
    meta_df["start_window"] = meta_df["ts in ms"] - cfg["npz"]["win_size"]*10
    meta_df["end_window"] = meta_df["ts in ms"]
    
    pred_df = pd.DataFrame(all_preds_np, columns=label_names)
    pred_meta_df = pd.concat([meta_df, pred_df], axis=1)

    predicted_events = []

    for label in label_names:
        active_rows = pred_meta_df[pred_meta_df[label] == 1].copy()

        for pid, group in active_rows.groupby("player_id"):

            group = group.sort_values("ts in ms")
            gaps = group["ts in ms"].diff().fillna(0) > max_gap_ms
            group["event_id"] = gaps.cumsum()

            for _, event in group.groupby("event_id"):
                start = event["start_window"].min()
                end = event["end_window"].max()
                
                predicted_events.append({
                    "event_type": label,
                    "event_id": len(predicted_events) + 1,
                    "player_id": pid,
                    "Name": event["full name_x"].iloc[0],
                    "start_time": start,
                    "end_time": end,
                    "duration": end - start,
                    "Formatted Local Time": event["formatted local time_x"].iloc[0]
                })

    return pd.DataFrame(predicted_events)

def get_gt_events(event_cols, imu_data):
    
    gt_event_list = []
    for col in event_cols:
        only_events = imu_data[imu_data[col].notna()]
        grouped_by_event = only_events.groupby(col)
        for event_id, group in grouped_by_event:
            start = group["ts in ms"].min()
            end = group["ts in ms"].max()

            gt_event_list.append({
                "event_type": col,
                "event_id": event_id,
                "player_id": group["player_id"].iloc[0],
                "start_time": start,
                "end_time": end,
                "duration": end - start
            })
            
    gt_event_df = pd.DataFrame(gt_event_list)
    return gt_event_df


# === Diagnostic functions === #

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm

def plot_event_timeline(gt_event_df, pred_event_df, player_id=None, event_type=None, start_time=None, end_time=None):
    gt_event_df["player_id"] = gt_event_df["player_id"].astype(int)
    pred_event_df["player_id"] = pred_event_df["player_id"].astype(int)

    # Filter by player
    if player_id is not None:
        gt_event_df = gt_event_df[gt_event_df["player_id"] == player_id]
        pred_event_df = pred_event_df[pred_event_df["player_id"] == player_id]

    # Filter by event type
    if event_type is not None:
        gt_event_df = gt_event_df[gt_event_df["event_type"] == event_type]
        pred_event_df = pred_event_df[pred_event_df["event_type"] == event_type]

    # Filter by time window
    if start_time is not None:
        gt_event_df = gt_event_df[gt_event_df["end_time"] >= start_time]
        pred_event_df = pred_event_df[pred_event_df["end_time"] >= start_time]
    if end_time is not None:
        gt_event_df = gt_event_df[gt_event_df["start_time"] <= end_time]
        pred_event_df = pred_event_df[pred_event_df["start_time"] <= end_time]

    if gt_event_df.empty and pred_event_df.empty:
        print("No events to plot for the given filters.")
        return

    fig, ax = plt.subplots(figsize=(12, 4))
    y_gt = 1
    y_pred = 0.5

    # Color maps
    gt_colors = cm.get_cmap("Blues", max(len(gt_event_df), 1))
    pred_colors = cm.get_cmap("Oranges", max(len(pred_event_df), 1))

    # Plot ground truth
    for i, (_, row) in enumerate(gt_event_df.iterrows()):
        color = gt_colors(i / len(gt_event_df))
        ax.plot([row["start_time"], row["end_time"]], [y_gt, y_gt], color=color, linewidth=6)

    # Plot predictions
    for i, (_, row) in enumerate(pred_event_df.iterrows()):
        color = pred_colors(i / len(pred_event_df))
        ax.plot([row["start_time"], row["end_time"]], [y_pred, y_pred], color=color, linewidth=6)

    # Labels
    ax.set_xlabel("Timestamp (ms)")
    ax.set_yticks([y_pred, y_gt])
    ax.set_yticklabels(["Predicted", "Ground Truth"])
    ax.set_title(f"Event Timeline{f' for Player {player_id}' if player_id else ''}{f', Event: {event_type}' if event_type else ''}")
    ax.grid(True)

    legend_handles = [
        mpatches.Patch(color='blue', label='Ground Truth'),
        mpatches.Patch(color='orange', label='Predicted'),
    ]
    ax.legend(handles=legend_handles)

    # Apply time bounds
    if start_time is not None or end_time is not None:
        ax.set_xlim(start_time if start_time is not None else ax.get_xlim()[0],
                    end_time if end_time is not None else ax.get_xlim()[1])

    plt.tight_layout()
    plt.show()

def save_export_practice(cfg, pred_event_df):
    """
    Save event summaries to xlsx file.
    """
    save_path = os.path.join(cfg["export_practice"]["export_dir"],cfg["run_name"] ,f"test_session{cfg['train_split']['test_sess'][0]}")
    os.makedirs(save_path, exist_ok=True)

    export_practice = pred_event_df.copy()
    export_practice["duration"] = round((export_practice["end_time"] - export_practice["start_time"]) / 1000, 3)

    export_practice_renamed = export_practice.rename(columns={
        "start_time": "Timestamp (ms)",
        "Formatted Local Time": "Timestamp in local format",
        "player_id": "Player ID",
        "full name_x": "Name",
        "event_type": "Event Type",
        "duration": "Duration (s)",
    })

    columns_order = ["Timestamp (ms)", "Timestamp in local format", "Player ID", "Name", "Event Type", "Duration (s)"]
    export_practice_final = export_practice_renamed[columns_order]
    
    output_file = os.path.join(save_path, "pred_events.xlsx")
    export_practice_final.to_excel(output_file, index=False)
    return print("Practice export saved successfully.")