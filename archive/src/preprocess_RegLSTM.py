import pandas as pd
import torch 


def get_imu(inertial):
    """ 
    Filter inertial.csv to get only the imu_data (10ms recorings) contained in it
    Add flag is_imu=True to identify imu data after merge with positions.csv
    """
    # rename mapped id to player id
    inertial = inertial.rename(columns={"mapped id": "player id"})

    # select these columns
    selected_cols = ['ts in ms', 'player id', 'accelerometer x', 'accelerometer y', 'accelerometer z', 'gyroscope x', 'gyroscope y', 'gyroscope z', 'quaternion 1', 'quaternion i', 'quaternion j', 'quaternion k',"session"]
    inertial = inertial[selected_cols]

    # Remove all LPS observations and is_imu column
    inertial = inertial[inertial["accelerometer x"].notna()]    
    inertial["is_imu"] = True
 
    # Sort by player id and timestamp
    inertial = inertial.sort_values(by=["player id", "ts in ms"])
    inertial = inertial.reset_index(drop=True)

    return inertial

def get_response(positions):
    """ 
    Filter positions.csv to get only the response_data (50ms recorings) contained in it
    Add flag is_imu=False to identify imu data after merge with positions.csv
    """
    # Same for positions
    positions = positions.rename(columns={"mapped id": "player id",})
    selected_cols = ["ts in ms", "player id","x in m", "y in m", "z in m", "speed in m/s", "acceleration in m/s2","session"]
    positions = positions[selected_cols]
    positions["is_imu"] = False
    positions = positions.sort_values(by=["player id", "ts in ms"])
    positions = positions.reset_index(drop=True)

    return positions


def merge_imu_response(inertial, positions):
    """
    Merge positions and inertial to a joint df
    """

    imu = get_imu(inertial)
    response = get_response(positions)

    merged = pd.merge(imu, response, how = "outer", on = ["ts in ms", "player id", "is_imu","session"])
    
    merged = merged.sort_values(by=["player id", "ts in ms"])
    merged = merged.reset_index(drop=True)
    
    return merged


def get_imu_response_groups(merged_df):
    """
    Identify obs groups containing one response and its respective IMU data.
    Create index column mapping imu data to response data.

    New group starts when:
    1. When Switch from IMU to Response data
    2. When Player ID changes (new player id)
    3. When two response after one another
    """
    #1. 
    end_of_block = (merged_df['is_imu'] == True) & (merged_df['is_imu'].shift(1) == False)
    
    #2. 
    player_change = merged_df['player id'] != merged_df['player id'].shift(1)

    #3.
    response_repeat = (merged_df['is_imu'] == False) & (merged_df['is_imu'].shift(1) == False)

    #Combine those two
    boundary_rows = end_of_block | player_change | response_repeat

    merged_df['group_id'] = boundary_rows.cumsum()  

    return merged_df

def filter_by_count(merged_group, ref_count=6):
    """
    Only keep obs groups which have exactly 6 components (1 response, 5 imu)
    """

    # get group counts
    group_counts = merged_group.groupby('group_id').size()

    # filter the dataframe to only include valid groups
    valid_groups = group_counts[group_counts == ref_count].index
    merged_group = merged_group[merged_group['group_id'].isin(valid_groups)]

    # reset the index
    merged_group = merged_group.reset_index(drop=True)

    return merged_group

def get_window_tensor(data_set, features):
    """
    Create a tensor of shape [total_obs x feature_dim] <-> [n x 50]
    Where feature dim are 10 features each of the five 10ms imu obs mapping to a single response

    1. Create flag for the last imu before a response obs.
    2. The 4 preceding obs are joined with this into a tensor

    """

    #1. Flag data_set to keep only last one of the 5 imu_obs

    data_set = data_set
    data_set["is_keep"] = False

    # Get index of imu_obs which are one before response obs (for response "is_imu"==False)
    # Set their "is_keep"=True
    one_before_response = data_set[data_set["is_imu"] == False].index - 1
    data_set.loc[one_before_response, "is_keep"] = True 
    
    # Remove all response data 
    keep_imu = data_set[data_set['is_imu'] == True].reset_index(drop=True)

    # Get locations of the imu_obs to keep
    flag = keep_imu[keep_imu["is_keep"]].index

    # Select only relevant columns
    relevant_columns = features
    keep_imu = keep_imu[relevant_columns]

    # For computational speed convert to numpy
    keep_imu_np = keep_imu[features].to_numpy()

    #2. Join 

    window_list = []

    # Create dataset_tensor of all data obs
    for i in flag:

        #df where each row is one 10ms obs
        window_obs = keep_imu_np[i-4:i+1] 

        #tensor of [5x10] 5 imu obs, 10 features
        window_joined = torch.tensor(window_obs, dtype=torch.float32)

        #tensor of [1x50] 50 features and 1 obs
        window_flattened = window_joined.reshape(-1)

        window_list.append(window_flattened)

    #add it all to one tensor [total_obs x feature_dim]
    window_tensor = torch.stack(window_list)

    return window_tensor

def get_seq_tensor(data_set, seq_len, is_x, window_tensor=None, targets=None):
    """
    1: Identify the non-buffer rows

    2: Slice the desired dataset 
    
    Use is_x to adapt features and targets differently

    """
    #1 

    buffer = data_set[data_set["is_imu"] == is_x]

    if is_x == True:
        if window_tensor is None:
            raise TypeError("missing 1 required positional argument: 'window_tensor'")

        # Group by 'player id' and 'group_id', then get the last observation of each group
        buffer = buffer.groupby(["player id", "group_id"]).tail(1)
    
    else:
        if targets == None:
            raise TypeError("missing 1 required positional argument: 'targets'")

    # Add a new column 'is_buffer' and set it to False
    buffer["is_buffer"] = False

    buffer_len = seq_len -1 

    # Set 'is_buffer' to True for the first `buffer_len` observations for each player
    buffer_obs_player = buffer.groupby("player id").head(buffer_len).index
    buffer.loc[buffer_obs_player, "is_buffer"] = True

    # Get new index for slicing the tensor
    buffer = buffer.reset_index(drop=True)
    buffer_flag = buffer[~buffer["is_buffer"]].index

    #2 

    buffered_list = []

    # For feature data use a tensor of [total_obs x 50]
    if is_x == True:
        
        for i in buffer_flag + 1: #Account for slicing index
        
            # creates tensor of [seq_len x 50] for features and [seq_len x 1] for targets
            buffered_list.append(window_tensor[i-seq_len:i])

        #add it all to one tensor [total_obs x feature_dim]
        dataset_tensor = torch.stack(buffered_list)

    # For targets use data_set and convert it to [total_obs x 50]
    if is_x == False:
        buffer_np = buffer[targets].to_numpy()
        
        for i in buffer_flag: #Account for single index accessing

            buffered_seq = buffer_np[i]
            buffered_tensor = torch.tensor(buffered_seq, dtype=torch.float32)

            #tensor of [seq_len x 50] for features and [seq_len x 1] for targets
            buffered_list.append(buffered_tensor)

        #add it all to one tensor [total_obs x feature_dim]
        dataset_tensor = torch.stack(buffered_list)

    return dataset_tensor
