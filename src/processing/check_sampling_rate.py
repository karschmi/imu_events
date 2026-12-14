import pandas as pd
import matplotlib.pyplot as plt
import os


def _remove_position_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes all the rows that contain position data, because then the imu sensor data is NaN
    """
    df_filtered = df[df['x in m'].isna()]
    return df_filtered 


# Example script to check sampling rate to see if resampling might be necessary
# Can be extended to loop through all files
script_dir = os.getcwd()

csv_path = os.path.abspath(os.path.join(script_dir, '../../data/raw/hockey/practice_1/Practice_inertial.csv'))
df = pd.read_csv(csv_path, sep=";")

df = _remove_position_columns(df)

# Compute time differences
df['delta_ms'] = df['ts in ms'].diff()

# Find rows where delta is not 5 ms
irregular_rows = df[(df['delta_ms'] != 9)]

# To include the previous row for context
previous_rows = df.loc[irregular_rows.index - 1]

# Combine both for inspection
result = pd.concat([previous_rows, irregular_rows]).sort_index()

print(result)

