import numpy as np
import pandas as pd
import torch
import sys
import os
from sklearn.model_selection import train_test_split
sys.path.append(os.path.abspath("../src"))
import preprocess_RegLSTM as dp

from typing import List, Tuple, Any
import torch

def standardize_tensors(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epsilon: float = 1e-8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Standardizes train, validation, and test tensors using the mean and std of the training set.

    Args:
        x_train (torch.Tensor): Training input tensor of shape (samples, seq_len, features).
        y_train (torch.Tensor): Training target tensor of shape (samples, seq_len, targets).
        x_val (torch.Tensor): Validation input tensor.
        y_val (torch.Tensor): Validation target tensor.
        x_test (torch.Tensor): Test input tensor.
        y_test (torch.Tensor): Test target tensor.
        epsilon (float): Small constant to avoid division by zero.

    Returns:
        Tuple containing standardized versions of:
        (x_train, y_train, x_val, y_val, x_test, y_test)
    """

    # Compute input stats from training set
    x_mean = x_train.mean(dim=(0, 1), keepdim=True)
    x_std = x_train.std(dim=(0, 1), keepdim=True)

    # Standardize inputs
    x_train_std = (x_train - x_mean) / (x_std + epsilon)
    x_val_std = (x_val - x_mean) / (x_std + epsilon)
    x_test_std = (x_test - x_mean) / (x_std + epsilon)

    # Compute target stats from training set
    y_mean = y_train.mean(dim=(0, 1), keepdim=True)
    y_std = y_train.std(dim=(0, 1), keepdim=True)

    # Standardize targets
    y_train_std = (y_train - y_mean) / (y_std + epsilon)
    y_val_std = (y_val - y_mean) / (y_std + epsilon)
    y_test_std = (y_test - y_mean) / (y_std + epsilon)

    return x_train_std, y_train_std, x_val_std, y_val_std, x_test_std, y_test_std


def mixed_player_split(
    data: Any,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    seq_len: int = 5,
    features: List[str] = [
        "accelerometer x", "accelerometer y", "accelerometer z",
        "gyroscope x", "gyroscope y", "gyroscope z",
        "quaternion 1", "quaternion i", "quaternion j", "quaternion k"
    ],
    targets: List[str] = ["acceleration in m/s2"]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Splits IMU sequence data into standardized train, validation, and test sets.
    """

    # Step 1: Aggregate high-frequency IMU data
    window_xdata = dp.get_window_tensor(data, features)

    # Step 2: Extract sequences
    seq_xdata = dp.get_seq_tensor(data, seq_len, is_x=True, window_tensor=window_xdata)
    seq_ydata = dp.get_seq_tensor(data, seq_len, is_x=False, targets=targets)

    print("Shape of seq_xdata:", seq_xdata.shape)
    print("Shape of seq_ydata:", seq_ydata.shape)

    # Step 3: Split into train+val and test
    x_temp, seq_xtest, y_temp, seq_ytest = train_test_split(
        seq_xdata, seq_ydata, test_size=1 - (train_ratio + val_ratio), shuffle=True
    )

    # Step 4: Split temp into train and validation
    val_fraction = val_ratio / (train_ratio + val_ratio)  # relative to x_temp
    seq_xtrain, seq_xval, seq_ytrain, seq_yval = train_test_split(
        x_temp, y_temp, test_size=val_fraction, shuffle=True
    )

    print("Training shapes:", seq_xtrain.shape, seq_ytrain.shape)
    print("Validation shapes:", seq_xval.shape, seq_yval.shape)
    print("Test shapes:", seq_xtest.shape, seq_ytest.shape)

    # Step 5: Standardize
    epsilon = 1e-8
    seq_xtrain_std, seq_ytrain_std, seq_xval_std, seq_yval_std, seq_xtest_std, seq_ytest_std = standardize_tensors(
        seq_xtrain, seq_ytrain, seq_xval, seq_yval, seq_xtest, seq_ytest, epsilon
    )

    return seq_xtrain_std, seq_ytrain_std, seq_xval_std, seq_yval_std, seq_xtest_std, seq_ytest_std


def player_holdout_split(
    data,
    train_ratio=0.7,
    val_ratio=0.1,
    seq_len: int = 5,
    features: List[str] = [
        "accelerometer x", "accelerometer y", "accelerometer z",
        "gyroscope x", "gyroscope y", "gyroscope z",
        "quaternion 1", "quaternion i", "quaternion j", "quaternion k"
    ],
    targets: List[str] = ["acceleration in m/s2"]
):
    """
    Splits the data into train, validation, and test sets based on player ID (no overlap between sets).
    """

    # Get unique player IDs
    player_id_unique = data["player id"].unique()
    np.random.shuffle(player_id_unique)

    n_players = len(player_id_unique)

    n_train = int(n_players * train_ratio)
    n_val = int(n_players * val_ratio)

    train_players = player_id_unique[:n_train]
    val_players = player_id_unique[n_train:n_train + n_val]
    test_players = player_id_unique[n_train + n_val:]

    # Get subsets
    train_set = data[data["player id"].isin(train_players)]
    val_set = data[data["player id"].isin(val_players)]
    test_set = data[data["player id"].isin(test_players)]

    print(f"Train players: {len(train_players)}, Val players: {len(val_players)}, Test players: {len(test_players)}")

    # Step 1: Window the data
    window_xtrain = dp.get_window_tensor(train_set, features)
    window_xval = dp.get_window_tensor(val_set, features)
    window_xtest = dp.get_window_tensor(test_set, features)

    # Step 2: Create sequence tensors
    seq_xtrain = dp.get_seq_tensor(train_set, seq_len, is_x=True, window_tensor=window_xtrain)
    seq_ytrain = dp.get_seq_tensor(train_set, seq_len, is_x=False, targets=targets)

    seq_xval = dp.get_seq_tensor(val_set, seq_len, is_x=True, window_tensor=window_xval)
    seq_yval = dp.get_seq_tensor(val_set, seq_len, is_x=False, targets=targets)

    seq_xtest = dp.get_seq_tensor(test_set, seq_len, is_x=True, window_tensor=window_xtest)
    seq_ytest = dp.get_seq_tensor(test_set, seq_len, is_x=False, targets=targets)

    print("Shapes:")
    print("Train:", seq_xtrain.shape, seq_ytrain.shape)
    print("Val:", seq_xval.shape, seq_yval.shape)
    print("Test:", seq_xtest.shape, seq_ytest.shape)

    # Step 3: Standardize
    epsilon = 1e-8
    seq_xtrain_std, seq_ytrain_std, seq_xval_std, seq_yval_std, seq_xtest_std, seq_ytest_std = standardize_tensors(
        seq_xtrain, seq_ytrain, seq_xval, seq_yval, seq_xtest, seq_ytest, epsilon
    )

    return seq_xtrain_std, seq_ytrain_std, seq_xval_std, seq_yval_std, seq_xtest_std, seq_ytest_std
