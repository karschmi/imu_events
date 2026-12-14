import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from typing import List, Tuple, Dict, Any, Optional, Union

"""
CNN-LSTM Model for Classification

This module provides implementations for CNN-LSTM models for time series 
classification, with functionality for data preprocessing, model definition,
training, and evaluation.
"""

import torch.nn as nn
import matplotlib.pyplot as plt


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load and preprocess the sensor data.

    Args:
        filepath: Path to the CSV file with sensor data

    Returns:
        DataFrame with preprocessed sensor data
    """
    df = pd.read_csv(filepath, sep=",")

    # Keep only rows with accelerometer x present
    df = df[df['accelerometer x'].notna()].copy()
    
    # Correct any spelling inconsistency in columns
    df.rename(columns={'accelaration_event': 'acceleration_event'}, inplace=True)
    
    # Ensure flag is integer
    df['acceleration_event'] = df['acceleration_event'].notna().astype(int)
    
    # Sort by player and timestamp
    df.sort_values(by=['player_id', 'ts in ms'], inplace=True)
    
    return df


def segment_player(
    df_player: pd.DataFrame, 
    window_size: int, 
    stride: int, 
    feature_cols: List[str], 
    label_col: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment a player's time series data into sliding windows.

    Args:
        df_player: DataFrame containing a single player's data
        window_size: Size of the sliding window
        stride: Stride (step size) between windows
        feature_cols: List of column names to use as features
        label_col: Column name of the label/target variable

    Returns:
        Tuple of (X, y) where X is the windowed features and y is the binary labels
    """
    X, y = [], []
    data = df_player[feature_cols].values
    labels = df_player[label_col].values
    n_samples = len(df_player)
    
    for start in range(0, n_samples - window_size + 1, stride):
        end = start + window_size
        window_data = data[start:end]
        # If any sample in the window has an event, label the entire window as positive
        window_label = 1 if labels[start:end].sum() > 0 else 0
        X.append(window_data)
        y.append(window_label)
        
    return np.array(X), np.array(y)


def prepare_data(
    df: pd.DataFrame, 
    feature_cols: List[str],
    label_col: str,
    window_size: int,
    stride: int,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Prepare data for model training by segmenting and splitting into train/test sets.

    Args:
        df: DataFrame with sensor data
        feature_cols: List of column names for features
        label_col: Column name of the target variable
        window_size: Size of the sliding window
        stride: Stride between consecutive windows
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility

    Returns:
        X_train, y_train, X_test, y_test as PyTorch tensors
    """
    # Get unique player IDs
    player_ids = df['player_id'].unique()
    
    # Process each player's data separately
    x_all, y_all, players_all = [], [], []
    for pid in player_ids:
        df_p = df[df['player_id'] == pid]
        Xp, yp = segment_player(df_p, window_size, stride, feature_cols, label_col)
        x_all.append(Xp)
        y_all.append(yp)
        players_all.extend([pid] * len(yp))
    
    # Combine data from all players
    X_all = np.vstack(x_all)
    y_all = np.concatenate(y_all)
    players_all = np.array(players_all)
    
    # Split by player IDs to avoid data leakage
    train_pids, test_pids = train_test_split(player_ids, test_size=test_size, random_state=random_state)
    
    # Create masks for train/test split
    train_mask = np.isin(players_all, train_pids)
    X_train_np, y_train_np = X_all[train_mask], y_all[train_mask]
    X_test_np, y_test_np = X_all[~train_mask], y_all[~train_mask]
    
    # Convert to PyTorch tensors
    X_train = torch.from_numpy(X_train_np).float()
    y_train = torch.from_numpy(y_train_np).float()
    X_test = torch.from_numpy(X_test_np).float()
    y_test = torch.from_numpy(y_test_np).float()
    
    return X_train, y_train, X_test, y_test


class LSTMModel(nn.Module):
    """
    LSTM model for binary classification of time series data.
    """
    
    def __init__(
        self, 
        input_size: int, 
        hidden_size: int, 
        output_size: int = 1, 
        num_layers: int = 1, 
        dropout: float = 0.0
    ):
        """
        Initialize the LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in LSTM
            output_size: Number of output units (typically 1 for binary classification)
            num_layers: Number of stacked LSTM layers
            dropout: Dropout rate (applied between LSTM layers)
        """
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=dropout
        )

        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Decode the last hidden state
        out = self.fc(out[:, -1, :])

        # Apply sigmoid for binary classification
        out = torch.sigmoid(out)

        return out


class CNN_LSTM_Model(nn.Module):
    """
    Combined CNN-LSTM model for time series classification.
    """
    
    def __init__(
        self, 
        input_size: int, 
        num_filters: int, 
        lstm_hidden_size: int, 
        output_size: int = 1,
        kernel_size: int = 3, 
        num_lstm_layers: int = 1, 
        dropout: float = 0.0
    ):
        """
        Initialize the CNN-LSTM model.

        Args:
            input_size: Number of input features
            num_filters: Number of CNN filters
            lstm_hidden_size: Number of hidden units in LSTM
            output_size: Number of outputs (typically 1 for binary classification)
            kernel_size: Size of CNN kernel
            num_lstm_layers: Number of stacked LSTM layers
            dropout: Dropout rate
        """
        super(CNN_LSTM_Model, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=num_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # Calculate the size of the CNN output that will be fed to the LSTM
        # For 1D CNN with valid padding: output_length = input_length - kernel_size + 1
        # (The sequence length will be reduced, but we maintain the same feature dim)
        self.lstm = nn.LSTM(
            input_size=num_filters, 
            hidden_size=lstm_hidden_size, 
            num_layers=num_lstm_layers, 
            batch_first=True, 
            dropout=dropout if num_lstm_layers > 1 else 0
        )
        self.fc = nn.Linear(lstm_hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the CNN-LSTM network.

        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size)

        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Reshape for CNN: [batch, features, sequence]
        # Input is [batch, sequence, features]
        x = x.permute(0, 2, 1)
        
        # Apply CNN
        x = self.conv1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Reshape for LSTM: [batch, sequence, features]
        x = x.permute(0, 2, 1)
        
        # Apply LSTM
        _, (h_n, _) = self.lstm(x)
        
        # Get the output from the last layer of LSTM
        out = h_n[-1, :, :]
        
        # Apply fully connected layer
        out = self.fc(out)
        
        # Apply sigmoid for binary classification
        out = torch.sigmoid(out)
        
        return out


def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    num_epochs: int = 20,
    device: Optional[torch.device] = None
) -> Dict[str, List[float]]:
    """
    Train the model and return training history.

    Args:
        model: PyTorch model to train
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        batch_size: Training batch size
        learning_rate: Learning rate for optimizer
        num_epochs: Number of training epochs
        device: PyTorch device to use (CPU/GPU)

    Returns:
        Dictionary containing training history (losses)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Move model and data to the specified device
    model = model.to(device)
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    # Create DataLoader for batch training
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    # Loss function and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    history = {
        'epoch_train_loss': [],
        'epoch_test_loss': []
    }
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        total_observations = 0
        
        # Mini-batch training
        for batch_x, batch_y in train_loader:
            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs.flatten(), batch_y)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
            total_observations += batch_x.size(0)
            
        # Calculate average loss for the epoch
        avg_epoch_loss = epoch_loss / total_observations
        history['epoch_train_loss'].append(avg_epoch_loss)
        
        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test)
            test_loss = criterion(test_outputs.flatten(), y_test).item()
            history['epoch_test_loss'].append(test_loss)
        
        # Print progress
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_epoch_loss:.4f}, Test Loss: {test_loss:.4f}")
    
    return history


def evaluate_model(
    model: nn.Module, 
    X_test: torch.Tensor, 
    y_test: torch.Tensor,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluate the trained model and return metrics.

    Args:
        model: Trained PyTorch model
        X_test: Test features
        y_test: Test labels (ground truth)
        threshold: Classification threshold for binary predictions

    Returns:
        Dictionary containing evaluation metrics
    """
    # Set model to evaluation mode
    model.eval()
    
    # Move data to the same device as the model
    device = next(model.parameters()).device
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    # Make predictions
    with torch.no_grad():
        y_pred_probs = model(X_test).flatten()
    
    # Convert to numpy for sklearn metrics
    y_pred_probs_np = y_pred_probs.cpu().numpy()
    y_test_np = y_test.cpu().numpy()
    
    # Apply threshold for binary classification
    y_pred_binary = (y_pred_probs_np > threshold).astype(int)
    
    # Calculate metrics
    cm = confusion_matrix(y_test_np, y_pred_binary)
    report = classification_report(y_test_np, y_pred_binary, output_dict=True)
    
    # Compile results
    results = {
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': y_pred_probs_np,
        'true_labels': y_test_np,
        'binary_predictions': y_pred_binary
    }
    
    return results


def plot_training_history(history: Dict[str, List[float]]) -> None:
    """
    Plot the training and validation loss over epochs.

    Args:
        history: Dictionary with training history data
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(history['epoch_train_loss']) + 1), history['epoch_train_loss'], label='Train Loss')
    plt.plot(range(1, len(history['epoch_test_loss']) + 1), history['epoch_test_loss'], label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()


def print_evaluation_results(results: Dict[str, Any]) -> None:
    """
    Print the evaluation results in a human-readable format.

    Args:
        results: Dictionary containing evaluation metrics
    """
    print("Confusion Matrix:")
    print(results['confusion_matrix'])
    
    print("\nClassification Report:")
    report = results['classification_report']
    
    # Format and print classification report
    print(f"              precision    recall  f1-score   support")
    print()
    
    for label, metrics in report.items():
        if label in ['0', '1', 0, 1]:  # Class labels
            print(f"         {label}   {metrics['precision']:.4f}    {metrics['recall']:.4f}    {metrics['f1-score']:.4f}   {metrics['support']}")
    
    print()
    print(f"    accuracy                           {report['accuracy']:.4f}   {sum(metrics['support'] for _, metrics in report.items() if isinstance(metrics, dict) and 'support' in metrics)}")
    
    if 'macro avg' in report:
        m = report['macro avg']
        print(f"   macro avg   {m['precision']:.4f}    {m['recall']:.4f}    {m['f1-score']:.4f}   {m['support']}")
    
    if 'weighted avg' in report:
        w = report['weighted avg']
        print(f"weighted avg   {w['precision']:.4f}    {w['recall']:.4f}    {w['f1-score']:.4f}   {w['support']}")