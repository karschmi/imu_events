import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
from typing import List, Union
from sklearn.preprocessing import StandardScaler

# TODO: Remove NaN handling in this method, this should be done by a separate method
def _apply_butterworth_low_pass_filter_to_df(
    data_df: pd.DataFrame,
    columns_to_filter: List[str],
    fs: float,
    cutoff_freq: float = 15.0, # as suggested in Khandan et al
    filter_order: int = 4, # as suggested in Khandan et al
) -> pd.DataFrame:
    """
    Applies a Butterworth low-pass filter to specified columns of a DataFrame.

    This function is designed to be part of a preprocessing pipeline. It modifies
    the input DataFrame by overwriting the specified columns with their
    filtered versions.

    Args:
        data_df (pd.DataFrame): DataFrame containing the time series data.
        columns_to_filter (List[str]): List of column names in data_df to filter.
        fs (float): Sampling frequency of the data in Hz. Must be positive.
        cutoff_freq (float, optional): Cutoff frequency for the low-pass filter in Hz.
                                      Must be less than the Nyquist frequency (fs/2).
                                      Defaults to 15.0 Hz.
        filter_order (int, optional): Order of the Butterworth filter. Defaults to 4.
        nan_handling (str, optional): How to handle NaN values in columns to be filtered.
                                      'skip_column': Warn and leave the column unfiltered (as NaNs).
                                      'interpolate_linear': Linearly interpolate NaNs before filtering.
                                      Defaults to 'skip_column'.

    Returns:
        pd.DataFrame: The DataFrame with specified columns filtered.
                      If critical errors occur (e.g., invalid fs or cutoff_freq),
                      the original DataFrame might be returned with warnings printed,
                      or columns intended for filtering might be filled with NaNs.
    """
    if data_df.empty:
        print("Info: Input DataFrame is empty. Returning the empty DataFrame.")
        return data_df

    output_df = data_df.copy() # Work on a copy

    if fs <= 0:
        print("Error: Sampling frequency (fs) must be positive. No filtering applied.")
        # Fill relevant columns with NaN if they were intended for filtering
        for col in columns_to_filter:
            if col in output_df.columns:
                output_df[col] = np.nan
        return output_df

    nyquist_freq = 0.5 * fs
    if cutoff_freq <= 0 or cutoff_freq >= nyquist_freq:
        print(
            f"Error: Cutoff frequency ({cutoff_freq} Hz) must be positive and less "
            f"than Nyquist frequency ({nyquist_freq} Hz). No filtering applied for these parameters."
        )

    # Design the Butterworth filter
    # b, a are the numerator and denominator polynomials of the IIR filter
    try:
        b, a = butter(filter_order, cutoff_freq / nyquist_freq, btype='low', analog=False)
    except ValueError as e:
        print(f"Error designing Butterworth filter (order: {filter_order}, cutoff: {cutoff_freq} Hz, fs: {fs} Hz): {e}. No filtering applied.")


    print(f"\nApplying Butterworth low-pass filter (cutoff: {cutoff_freq} Hz, order: {filter_order}, fs: {fs} Hz)...")
    for col in columns_to_filter:
        if col in output_df.columns:
            signal_to_filter = output_df[col].copy() # Work with a copy of the series

            # Ensure there's enough data for the filter
            # filtfilt needs len(x) > padlen, where padlen = 3 * max(len(a), len(b))
            # For Butterworth, len(a) and len(b) are typically filter_order + 1
            min_len_required = 3 * (filter_order + 1)

            if len(signal_to_filter) > min_len_required:
                try:
                    filtered_signal = filtfilt(b, a, signal_to_filter)
                    output_df[col] = filtered_signal # Overwrite the column with filtered data
                except ValueError as ve:
                    print(f"ValueError during filtering column '{col}': {ve}.")
            else:
                print(f"Not enough data points in column '{col}' (length: {len(signal_to_filter)}, "
                      f"minimum required: >{min_len_required}).")
        else:
            print(f"Warning: Column '{col}' not found in DataFrame. Skipping.")

    print("Butterworth filtering processing complete.")
    return output_df


def _standardize_data(
    filtered_df,
    columns_to_process
):
    print(f"\nApplying Standardization to columns: {columns_to_process}...")
    
    columns_for_std = [col for col in columns_to_process if col in filtered_df.columns and pd.api.types.is_numeric_dtype(filtered_df[col])]
    
    if not columns_for_std:
        print("Warning: No numeric columns available for standardization after filtering.")
        return
    else:
        # Create a copy of the subset for standardization to avoid SettingWithCopyWarning
        # Note: Somehow this is giving me the SettingWithCopyWarning
        data_to_standardize = filtered_df[columns_for_std].copy()
        
        scaler = StandardScaler()
      
        scaled_values = scaler.fit_transform(data_to_standardize)
        
        # Assign the standardized values back to the DataFrame
        filtered_df[columns_for_std] = scaled_values
        print(f"Standardization complete for columns: {columns_for_std}")
        return filtered_df


def _remove_gravity_constant(raw_df):
    """
    Removes the gravity from the accelerometer z column
    """
    if 'accelerometer z' in raw_df.columns:
        if pd.api.types.is_numeric_dtype(raw_df['accelerometer z']):
            print(f"\nSubtracting 1 from column 'accelerometer z' to remove gravity component...")
            raw_df['accelerometer z'] = raw_df['accelerometer z'] - 1
            print(f"Gravity component removal from 'accelerometer z' complete.")
        else:
            print(f"Warning: Column 'accelerometer z' specified for gravity removal is not numeric. Skipping gravity removal.")
    else:
        print(f"Warning: Column 'accelerometer z' specified for gravity removal not found in filtered DataFrame. Skipping gravity removal.")

    return raw_df

# Could be moved to a utils folder for other methods to use because could be used further
def _remove_position_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes all the rows that contain position data, because then the imu sensor data is NaN
    """
    df_filtered = df[df['x in m'].isna()]
    return df_filtered 


# Boolean flags for each of the pre-processing methods could be added to the parameters 
# to only perform specific subsets of the preprocessing steps 
def preprocess_player_imu_data(
    input_csv_path: str,
    output_csv_path: str,
    columns_to_process: List[str],
    remove_gravity: bool,
    butter_filter: bool,
    standardize: bool,
    sampling_rate: float,
    filter_cutoff: float,
    filter_ord: int,
):
    """
    Example preprocessing pipeline for a single inertial file.
    Reads data, applies filtering, and saves the processed data.
    """
    try:
        # 1. Read data
        raw_df = pd.read_csv(input_csv_path, sep=";")
        print(f"Read data from {input_csv_path}, shape: {raw_df.shape}")
    except FileNotFoundError:
        print(f"Error: Input file not found at {input_csv_path}")
        return
    except pd.errors.EmptyDataError:
        print(f"Error: Input file at {input_csv_path} is empty.")
        return
    except Exception as e:
        print(f"Error reading {input_csv_path}: {e}")
        return

    if raw_df.empty:
        print(f"Skipping processing for empty file: {input_csv_path}")
        return
    
    # 2. Removing rows which contain position data
    filtered_df = _remove_position_columns(raw_df)
    
    # 3. Checking whether there are still Nans left in the IMU columns
    any_nans_left_in_imu_data = filtered_df[columns_to_process].isna().any().any()

    if any_nans_left_in_imu_data:
        print(f"The data still contains NaNs after filtering out position rows. Cannot preprocess")
        return
    
    # 4. Removing 1g as gravity from accelerometer z column
    if remove_gravity:
        filtered_df = _remove_gravity_constant(filtered_df)
    
    
    # 2. Apply Butterworth filter
    if butter_filter:    
        filtered_df = _apply_butterworth_low_pass_filter_to_df(
            data_df=filtered_df,
            columns_to_filter=columns_to_process,
            fs=sampling_rate,
            cutoff_freq=filter_cutoff,
            filter_order=filter_ord,
        )
    
    # 3. Standardize the data to zero mean and unit variance
    if standardize:
        filtered_df = _standardize_data(filtered_df, columns_to_process)  
    
    
    # 4. Save processed data
    try:
        filtered_df.to_csv(output_csv_path, index=False)
        print(f"Successfully saved filtered data to {output_csv_path}")
    except Exception as e:
        print(f"Error saving filtered data to {output_csv_path}: {e}")
