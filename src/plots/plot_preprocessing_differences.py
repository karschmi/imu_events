import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os


PREPROCESSED_DIRECTORY = "gravity_True_std_True"
PRACTICE = "practice_1"
COLUMN = "accelerometer z"


def _remove_position_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes all the rows that contain position data, because then the imu sensor data is NaN
    """
    df_filtered = df[df['x in m'].isna()]
    return df_filtered 


def compare_distributions_boxplot(csv_before, csv_after, column):
    # Load datasets
    df_before = pd.read_csv(csv_before, sep=";")
    df_after = pd.read_csv(csv_after)

    df_before_filtered = _remove_position_columns(df_before)
    df_after_filtered = _remove_position_columns(df_after)

    # Extract the column of interest
    data_before = df_before_filtered[column].dropna()
    data_after = df_after_filtered[column].dropna()

    # Set seaborn style
    sns.set(style="whitegrid")

    # Set up figure with 6 subplots (3 rows x 2), grouped vertically: Before above After
    fig, axes = plt.subplots(2, 1, figsize=(10, 15), sharex=True, gridspec_kw={'hspace': 0.4})

    # --- Boxplots ---
    sns.boxplot(x=data_before, ax=axes[0], color='skyblue', orient='h', whis=(.1,99.9))
    axes[0].set_title('Boxplot - Before Preprocessing')

    sns.boxplot(x=data_after, ax=axes[1], color='salmon', orient='h')
    axes[1].set_title('Boxplot - After Preprocessing')

    # Common x-label
    axes[1].set_xlabel(column)

    plt.tight_layout()
    plt.show()


def compare_distributions_histogram(csv_before, csv_after, column, bins=30, kde_bw_adjust=1):
    # Load datasets
    df_before = pd.read_csv(csv_before, sep=";")
    df_after = pd.read_csv(csv_after)

    df_before_filtered = _remove_position_columns(df_before)
    df_after_filtered = _remove_position_columns(df_after)
    
    # Extract the column of interest
    data_before = df_before_filtered[column].dropna()
    data_after = df_after_filtered[column].dropna()

    # Set seaborn style
    sns.set(style="whitegrid")

    # Set up figure with 6 subplots (3 rows x 2), grouped vertically: Before above After
    fig, axes = plt.subplots(2, 1, figsize=(10, 15), sharex=True, gridspec_kw={'hspace': 0.4})

    # --- Histograms ---
    sns.histplot(data_before, bins=bins, color='skyblue', ax=axes[0], kde=False, stat="density", element="step", fill=True)
    axes[0].set_title('Histogram - Before Preprocessing')

    sns.histplot(data_after, bins=bins, color='salmon', ax=axes[1], kde=False, stat="density", element="step", fill=True)
    axes[1].set_title('Histogram - After Preprocessing')

    # Common x-label
    axes[1].set_xlabel(column)

    plt.tight_layout()
    plt.show()


def compare_distributions_kde(csv_before, csv_after, column, bins=30, kde_bw_adjust=1):
    # Load datasets
    df_before = pd.read_csv(csv_before, sep=";")
    df_after = pd.read_csv(csv_after)

    df_before_filtered = _remove_position_columns(df_before)
    df_after_filtered = _remove_position_columns(df_after)
    
    # Extract the column of interest
    data_before = df_before_filtered[column].dropna()
    data_after = df_after_filtered[column].dropna()

    # Set seaborn style
    sns.set(style="whitegrid")

    # Set up figure with 6 subplots (3 rows x 2), grouped vertically: Before above After
    fig, axes = plt.subplots(2, 1, figsize=(10, 15), sharex=True, gridspec_kw={'hspace': 0.4})

    # --- KDE Plots ---
    sns.kdeplot(data_before, bw_adjust=kde_bw_adjust, ax=axes[0], color='blue', fill=True)
    axes[0].set_title('KDE - Before Preprocessing')

    sns.kdeplot(data_after, bw_adjust=kde_bw_adjust, ax=axes[1], color='red', fill=True)
    axes[1].set_title('KDE - After Preprocessing')

    # Common x-label
    axes[1].set_xlabel(column)

    plt.tight_layout()
    plt.show()

def main():
    print(f"Generating difference plots for {PRACTICE}")
    
    script_dir = os.getcwd()
    data_base_raw = os.path.abspath(os.path.join(script_dir, 'data/raw/hockey'))
    data_base_prepr = os.path.abspath(os.path.join(script_dir, 'data/preprocessed', PREPROCESSED_DIRECTORY))
    csv_path_raw = os.path.join(data_base_raw, PRACTICE, 'Practice_inertial.csv')
    csv_path_prepr = os.path.join(data_base_prepr, PRACTICE, 'Practice_inertial.csv') 
    
    compare_distributions_boxplot(
     csv_path_raw, csv_path_prepr, COLUMN
    )

    print("Plotting finished")

if __name__ == '__main__':
    main()