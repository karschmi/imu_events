def retrieve_meta_data(data_set, player_ids):
    """
    Get player_ids of the seq_x_tensor and seq_y_tensor objects

    Idea: Derive it from ordered data_set, similar as before

    1. Only keep one row for each group_id containing the meta_data including the player_id

    2. Remove the buffer_obs

    3. Get for data_set obs the respective meta_data in the same order as used in the prediction
    """
    ##1

    # For ease just take target data as also contains player_id 
    # is already one row per group_id
    data_row_per_groupid = data_set[data_set["is_imu"] == False]

    ##2
    buffer = data_set[data_set["is_imu"] == False]
    
    # Add a new column 'is_buffer' and set it to False
    buffer["is_buffer"] = False

    buffer_len = seq_len -1 

    # Set 'is_buffer' to True for the first `buffer_len` observations for each player
    buffer_obs_player = buffer.groupby("player id").head(buffer_len).index
    buffer.loc[buffer_obs_player, "is_buffer"] = True

    # Get new index for slicing the tensor
    buffer_flag = ~buffer["is_buffer"]

    ##3

    filtered_rows_per_group = data_row_per_groupid[buffer_flag]

    # Take the meta_data columns
    meta_data_per_groupid = filtered_rows_per_group[["player id"]]

    # get slicer for player_ids within
    player_flag = meta_data_per_groupid["player id"].isin(player_ids)

    # Retrieve the data columns
    meta_data = meta_data_per_groupid[player_flag]

    return meta_data

def csv_error_players(y, preds, meta_data):
    """
    Define function which computes the prediction errors for each observation. 
    Then exports it jointly with the meta data
    """

    # First compute errors based on models predictions and predictions 
    errors = torch.abs(y - preds)  # shape: (n_samples,)

    #Transform them into a vector
    error_vals = errors.squeeze()
    true_vals = y.squeeze()
    pred_vals = preds.squeeze()

    # Convert to numpy for pandas
    errors_np = error_vals.cpu().numpy()
    true_np = true_vals.cpu().numpy()
    pred_np = pred_vals.cpu().numpy()

    # Build DataFrame
    model_info_df = pd.DataFrame({
        'true_y': true_np,
        'pred_y': pred_np,
        'abs_error': errors_np
    })

    # Include meta_data
    meta_data = meta_data.reset_index(drop=True)

    # Concatenate along columns
    df_export = pd.concat([model_info_df, meta_data], axis=1)

    # Export to CSV
    df_export.to_csv('Analysis of Residuals/lstm_errors.csv', index=False)
    
    print("✅ Exported errors to 'lstm_prediction_errors.csv'")


def meta_data_loader(seq_xtrain, seq_ytrain, meta_data):
    """ 
    Can be used to extract the player_ids of the training data.
    But as we focus on the test data performance I did not finish 
    """

    train_dataset = TensorDataset(seq_xtrain, seq_ytrain, meta_data)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=64,
        shuffle=True  # << Shuffle happens here
    )

    return None
