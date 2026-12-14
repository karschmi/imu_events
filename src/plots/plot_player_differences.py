RAW = True  # Set to True if your data is in raw format (semicolon-separated)
data_path = "data/raw/hockey/practice_1/Practice_inertial.csv"  # Replace with your actual data path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List


def compare_players_by_timespan(
    dataframe: pd.DataFrame,
    player_1_id: int,
    player_2_id: int,
    timespan_1: List[int],
    timespan_2: List[int],
    sensor_columns: List[str],
    label_1: str = "Player 1 - Event A",
    label_2: str = "Player 2 - Event B",
    use_violin: bool = False,
    show_outliers: bool = False
) -> None:
    """
    Compares sensor data from two players during two specified time spans.

    Args:
        dataframe (pd.DataFrame): The full IMU dataset.
        player_1_id (int): ID of the first player.
        player_2_id (int): ID of the second player.
        timespan_1 (List[int]): [start, end] in ms for first player's event.
        timespan_2 (List[int]): [start, end] in ms for second player's event.
        sensor_columns (List[str]): List of IMU sensor columns to compare.
        label_1 (str): Label for the first player's event.
        label_2 (str): Label for the second player's event.
        use_violin (bool): Whether to use violin plots instead of boxplots.
        show_outliers (bool): Show outliers in boxplot.
    """
    df1 = dataframe[
        (dataframe['mapped id'] == player_1_id) &
        (dataframe['ts in ms'] >= timespan_1[0]) &
        (dataframe['ts in ms'] <= timespan_1[1])
    ]
    print(f"Player 1 DataFrame shape: {df1.shape}")

    df2 = dataframe[
        (dataframe['mapped id'] == player_2_id) &
        (dataframe['ts in ms'] >= timespan_2[0]) &
        (dataframe['ts in ms'] <= timespan_2[1])
    ]
    print(f"Player 2 DataFrame shape: {df2.shape}")

    if df1.empty or df2.empty:
        print("Warning: One of the dataframes is empty after filtering.")
        return

    for col in sensor_columns:
        data = []
        if col in df1.columns:
            data.append(pd.DataFrame({
                "Value": df1[col].dropna(),
                "Group": label_1
            }))
        if col in df2.columns:
            data.append(pd.DataFrame({
                "Value": df2[col].dropna(),
                "Group": label_2
            }))

        if not data:
            print(f"No valid data for column: {col}")
            continue

        merged = pd.concat(data)

        plt.figure(figsize=(8, 5))
        if use_violin:
            sns.violinplot(x="Group", y="Value", data=merged, cut=0, inner="box")
        else:
            sns.boxplot(x="Group", y="Value", data=merged, showfliers=show_outliers)

        plt.title(f"Comparison of {col}")
        plt.ylabel("Sensor Value")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    
    compare_players_by_timespan(
        dataframe=pd.read_csv(data_path, sep=";" if RAW else ","),  # Replace with your actual data path
        player_1_id=100, # Eetu Luostarinen
        player_2_id=104, # Gustav Forsling
        # The timespans should be similar to each other to have a meaningful comparison
        timespan_1=[1745246888685, 1745246893576],
        timespan_2=[1745247125234, 1745247126084],
        sensor_columns=["accelerometer x", "accelerometer y", "accelerometer z"],  # Replace with your actual sensor columns
        label_1="Player 1 - Event A",
        label_2="Player 2 - Event B",
        use_violin=False,
        show_outliers=True
    )