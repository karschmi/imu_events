import pandas as pd
import plotly.express as px
import streamlit as st
import os

# ---- Load Your Data ----
# Predicted Events
predicted_path = "pred_events_session_3.xlsx"
pred_export = pd.read_excel(predicted_path)
pred_export['Timestamp'] = pd.to_datetime(pred_export['Timestamp in local format'], errors='coerce')
pred_export['Source'] = 'Predicted'
pred_export = pred_export[['Player ID', 'Name', 'Timestamp', 'Event Type', 'Duration (s)', 'Source']]

# Ground Truth Events
gt_path = "\export-Practice.xlsx"
gt_export = pd.read_excel(gt_path)
gt_export = gt_export.iloc[4:].reset_index(drop=True)

# Filter valid rows based on datetime in column 1
def is_valid_row(row):
    try:
        pd.to_datetime(row[1])
        return True 
    except:
        return False

gt_export = gt_export[gt_export.apply(is_valid_row, axis=1)].reset_index(drop=True)

# Rename columns
gt_export = gt_export.rename(columns={
    gt_export.columns[0]: 'Timestamp (ms)',
    gt_export.columns[1]: 'Timestamp',
    gt_export.columns[2]: 'Player ID',
    gt_export.columns[3]: 'Name',
    gt_export.columns[4]: 'Event Type',
    gt_export.columns[5]: 'Duration (s)'
})

# Clean and filter
gt_export['Timestamp'] = pd.to_datetime(gt_export['Timestamp'], errors='coerce')
gt_export['Source'] = 'Ground Truth'
gt_export = gt_export[['Player ID', 'Name', 'Timestamp', 'Event Type', 'Duration (s)', 'Source']]
gt_export = gt_export[~gt_export['Event Type'].str.lower().str.contains("change", na=False)]

# Normalize Event Type naming
event_mapping = {
    "acceleration_event_aligned": "Acceleration",
    "deceleration_event_aligned": "Deceleration",
    "sprint_event_aligned": "Sprint"
}

pred_export['Event Type'] = pred_export['Event Type'].replace(event_mapping)
gt_export['Event Type'] = gt_export['Event Type'].replace(event_mapping)

# Add 'Display Name'
pred_export['Display Name'] = pred_export['Name'] + " (Predicted)"
gt_export['Display Name'] = gt_export['Name'] + " (Ground Truth)"

# Combine datasets
combined_df = pd.concat([pred_export, gt_export], ignore_index=True)

# ---- Streamlit UI ----
st.title("🏒 Predicted vs Ground Truth Events Timeline")

all_players = sorted(combined_df['Name'].dropna().unique())
all_events = sorted(combined_df['Event Type'].dropna().unique())

selected_players = st.multiselect("Select Player(s):", options=all_players)
selected_events = st.multiselect("Select Event Type(s):", options=all_events)

df = combined_df.copy()

if selected_players:
    df = df[df['Name'].isin(selected_players)]
if selected_events:
    df = df[df['Event Type'].isin(selected_events)]

df['End'] = df['Timestamp'] + pd.to_timedelta(df['Duration (s)'], unit='s')

fig = px.timeline(
    df,
    x_start='Timestamp',
    x_end='End',
    y='Display Name',
    color='Source',
    hover_data=['Name', 'Event Type', 'Duration (s)', 'Player ID'],
    title="Predicted vs Ground Truth Events Over Time",
    opacity=0.5
)

fig.update_traces(marker_line_color='black', marker_line_width=0.5)
fig.update_layout(
    xaxis_title="Time",
    yaxis_title="Player",
    legend_title="Source",
)
fig.update_yaxes(autorange='reversed')

st.plotly_chart(fig, use_container_width=True)
