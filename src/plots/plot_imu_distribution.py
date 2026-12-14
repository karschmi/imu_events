"""
This file is used to plot the IMU data distribution for whole training sessions
TODO: Either in this file or another adapt these methods to only plot the IMU data
for certain events like sprints, accelerations, decelerations, ...
"""
    

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from typing import Optional, List, Union
import os

# Config variables
PRACTICE = "practice_1"
RAW = True # True if raw data file, False if preprocessed
PREPROCESSED_DIRECTORY = "gravity_False_butter_False_std_True"
PLAYER_ID = 261  # Set to a specific player ID if needed
TIMESPAN = [1745246492390, 1745246492570]  # Set to a specific time span if needed, e.g., [start_time, end_time]


def _plot_sensor_distributions_boxplot(
    dataframe: pd.DataFrame,
    columns_to_plot: list,
    title_prefix: str = "",
    show_outliers: bool = False,
    use_violin: bool = False
) -> None:
    """
    Generates boxplots or violin plots for specified columns, handling large datasets.

    Args:
        dataframe (pd.DataFrame): The input dataframe.
        columns_to_plot (list): List of column names to plot.
        title_prefix (str): Prefix for plot title.
        show_outliers (bool): Whether to show outliers in the plot.
        use_violin (bool): If True, use violin plots instead of boxplots.
    """
    if not columns_to_plot:
        print(f"No columns provided for plotting {title_prefix}.")
        return

    plot_data = dataframe[columns_to_plot].copy()

    if plot_data.isnull().all().all():
        print(f"All data in selected columns for '{title_prefix}' is NaN. Skipping plot.")
        return
    if plot_data.empty:
        print(f"No data available for plotting '{title_prefix}'. Skipping plot.")
        return

    plt.figure(figsize=(max(12, 2 * len(columns_to_plot)), 6))

    if use_violin:
        sns.violinplot(data=plot_data, cut=0, inner="box", linewidth=1.1)
    else:
        sns.boxplot(data=plot_data, showfliers=show_outliers, whis=(.1,99.9))

    plt.title(f'{title_prefix} for player {PLAYER_ID} in timespan {TIMESPAN}', fontsize=15)
    plt.ylabel('Sensor Values', fontsize=12)
    plt.xlabel('Sensor Axis/Component', fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()



# TODO: 1. Simplify this method     
# 2. Should not have multiple Histograms within one single plot 
# Maybe we have so much data that only a KDE is better than a Histogram?
def _plot_sensor_distributions_histogram(
    dataframe: pd.DataFrame,
    columns_to_plot: List[str],
    title_prefix: str = "Sensor",
    bins: Union[int, str] = 'auto',
    plot_kde: bool = True,
    plot_stat: str = "density"
) -> None:
    """
    Plots individual sensor value distributions (histogram and/or KDE) for each column.

    Args:
        dataframe (pd.DataFrame): The input dataframe.
        columns_to_plot (list): A list of column names to plot.
        title_prefix (str, optional): Prefix for plot titles. Defaults to "Sensor".
        bins (int or str, optional): Bin count or strategy for histograms. Defaults to 'auto'.
        plot_kde (bool, optional): Whether to overlay KDE. Defaults to True.
        plot_stat (str, optional): Y-axis statistic ('count', 'frequency', 'probability', 'percent', 'density').
    """
    if dataframe.empty:
        print(f"[{title_prefix}] DataFrame is empty. Skipping plots.")
        return

    actual_columns = [col for col in columns_to_plot if col in dataframe.columns]
    if not actual_columns:
        print(f"[{title_prefix}] None of the specified columns found. Skipping plots.")
        return

    n_cols = len(actual_columns)
    fig, axes = plt.subplots(n_cols, 1, figsize=(10, 4 * n_cols), constrained_layout=True, sharex=True, sharey=True)

    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, actual_columns):
        col_data = dataframe[col].dropna()
        if col_data.empty:
            print(f"[{title_prefix}] Column '{col}' is empty after dropping NaNs. Skipping.")
            continue

        sns.histplot(
            data=col_data,
            bins=bins,
            kde=plot_kde,
            stat=plot_stat,
            ax=ax,
            color='skyblue',
            edgecolor='black',
        )

        ax.set_title(f"{title_prefix} - {col}", fontsize=14)
        ax.set_xlabel("Value", fontsize=12)
        ax.set_ylabel(plot_stat.capitalize(), fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.suptitle(f"{title_prefix} for player {PLAYER_ID} in timespan {TIMESPAN}", fontsize=16)
    plt.show()



# TODO: Entweder parameter entfernen und in methode hardcoden oder einheitlich mit 
# preprocessing Methode machen
# -> Können auch so gelassen werden, da man sie ja sowieso nicht übergeben muss
def get_imu_data_statistics(
                            csv_path: str,
                            raw: bool,
                            player_id: Optional[int] = None,
                            timespan: Optional[List[float]] = None,
                            accelerometer_cols = ['accelerometer x', 'accelerometer y', 'accelerometer z'],
                            gyroscope_cols = ['gyroscope x', 'gyroscope y', 'gyroscope z'],
                            quaternion_cols = ['quaternion 1', 'quaternion i', 'quaternion j', 'quaternion k']
                            ) -> None:
    """
    This method is used to get a feel for the distribution of the IMU data.
    It can be used to generate plots and print statistics for the different
    sensors, which is beneficial for seeing the changes through the preprocessing
    steps
    
    raw: Use True if the csv_path leads to the raw Kinexon data, False if it's the preprocessed version
    """
        
    try:
        # The raw data files from Kinexon have sep=";"
        if raw:
            df = pd.read_csv(csv_path, na_values=[''], sep=";")
        else:
            df = pd.read_csv(csv_path, na_values=[''], sep=",")

        # TODO: Remove if unnecessary??
        # Data Cleaning: Convert sensor data columns to numeric, coercing errors
        # This will turn non-numeric values (like empty strings if not caught by na_values) into NaN
        #sensor_columns_to_convert = accelerometer_cols + gyroscope_cols + quaternion_cols
        #for col in sensor_columns_to_convert:
        #    if col in df.columns:
        #        df[col] = pd.to_numeric(df[col], errors='coerce')
        #    else:
        #        print(f"Warning: Column '{col}' not found in the CSV.")

    except FileNotFoundError:
        print(f"Error: The file '{csv_path}' was not found. Please check the path.")
        df = pd.DataFrame() # Create an empty DataFrame to prevent further errors
    except Exception as e:
        print(f"An error occurred while loading or processing the CSV: {e}")
        df = pd.DataFrame() # Create an empty DataFrame

    if not df.empty:
        
        if player_id is not None:
            # Filter the DataFrame for the specified player ID
            df = df[df['mapped id'] == player_id]
            if df.empty:
                print(f"No data found for player ID {player_id}.")
                return

        if timespan is not None:
            # Filter the DataFrame for the specified time span
            df = df[(df['ts in ms'] >= timespan[0]) & (df['ts in ms'] <= timespan[1])]
            if df.empty:
                print(f"No data found for the specified time span {timespan}.")
                return

        # Combine all sensor columns for easier processing if needed
        all_sensor_cols = accelerometer_cols + gyroscope_cols + quaternion_cols

        # TODO: Remove if unnecessary
        # Filter out columns that might not exist if warnings were printed above
        # accelerometer_cols = [col for col in accelerometer_cols if col in df.columns]
        # gyroscope_cols = [col for col in gyroscope_cols if col in df.columns]
        # quaternion_cols = [col for col in quaternion_cols if col in df.columns]
        # all_sensor_cols = [col for col in all_sensor_cols if col in df.columns]
 
        # 1. Calculate and Display Descriptive Statistics of the IMU data
        print("\n--- Descriptive Statistics for Sensor Data ---")

        # Use more readable number format
        pd.set_option('display.float_format', lambda x: '%.3f' % x)

        print("\nAccelerometer Data:")
        print(df[accelerometer_cols].describe())
            
        print("\nGyroscope Data:")
        print(df[gyroscope_cols].describe())

        print("\nQuaternion Data:")
        print(df[quaternion_cols].describe())
    
        # Generate Boxplots of the data
        print("\n--- Generating Boxplots for Sensor Data ---")
        _plot_sensor_distributions_boxplot(df, accelerometer_cols, title_prefix="Accelerometer", show_outliers=True)
        _plot_sensor_distributions_boxplot(df, gyroscope_cols, title_prefix="Gyroscope", show_outliers=True)
        _plot_sensor_distributions_boxplot(df, quaternion_cols, title_prefix="Quaternion", show_outliers=True)

        # Generate Histograms/KDEs of the data
        print("\n--- Generating Histograms/KDEs for Sensor Data ---")
        _plot_sensor_distributions_histogram(df, accelerometer_cols, title_prefix="Accelerometer")
        _plot_sensor_distributions_histogram(df, gyroscope_cols, title_prefix="Gyroscope")
        _plot_sensor_distributions_histogram(df, quaternion_cols, title_prefix="Quaternion")
        
    else:
        print("\nDataFrame is empty. Cannot perform analysis. Please check CSV loading steps.")


def main():
    print(f"Generating plots for {PRACTICE}")
    script_dir = os.getcwd()
    if RAW: 
        data_base = os.path.abspath(os.path.join(script_dir, 'data/raw/hockey'))
    else:
        data_base = os.path.abspath(os.path.join(script_dir, 'data/preprocessed', PREPROCESSED_DIRECTORY))
    csv_path = os.path.join(data_base, PRACTICE, 'Practice_inertial.csv')
    
    get_imu_data_statistics(
       csv_path,
       raw=RAW,
       player_id=PLAYER_ID,  # Set to a specific player ID if needed
       timespan=TIMESPAN,  # Set to a specific time span if needed
   )
    
    print("Plotting finished")


if __name__ == "__main__":
    main()