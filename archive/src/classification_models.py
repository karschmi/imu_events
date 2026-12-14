#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Classification LSTM module for sensor data analysis.
This module provides functionality for loading, preprocessing, 
and classifying time series sensor data using LSTM neural networks.
In particular it is used to classify whether an acceleration event 
happened in a given timeframe
"""

import typing

import pandas as pd
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt


def load_and_pre_process_data(filepath: str) -> pd.DataFrame:
    """
    Load the sensor data from a CSV file and perform initial preprocessing.
    
    Args:
        filepath: Path to the CSV file containing sensor data
        
    Returns:
        Preprocessed DataFrame with sensor data
    """
    df = pd.read_csv(filepath, sep=",")
    
    # Keep only rows with accelerometer x present
    df = df[df['accelerometer x'].notna()].copy()
    
    # Correct any spelling inconsistency in column
    df.rename(columns={'accelaration_event': 'acceleration_event'}, inplace=True)
    
    # Ensure flag is integer
    df['acceleration_event'] = df['acceleration_event'].notna().astype(int)
    
    # Sort by player and timestamp
    df.sort_values(by=['player_id', 'ts in ms'], inplace=True)
    
    return df  

def create_sequences(df, sensor_columns, sequence_length=50, step=10):
    """
    Create sequences from time series data for LSTM processing.
    
    Args:
        df: DataFrame containing sensor data
        sensor_columns: List of columns containing sensor readings
        sequence_length: Length of sequences to create
        step: Step size between sequences
        
    Returns:
        X: Sequence data
        y: Labels
    """
    # Method currently not used! (It is a rewrite of segment_player)
    sequences = []
    labels = []
    
    for player_id in df['player_id'].unique():
        player_data = df[df['player_id'] == player_id]
        
        # Get sensor data and labels
        sensor_data = player_data[sensor_columns].values
        event_labels = player_data['acceleration_event'].values
        
        # Create sequences
        for i in range(0, len(player_data) - sequence_length, step):
            sequences.append(sensor_data[i:i + sequence_length])
            # Use the label of the last timestep in the sequence
            labels.append(event_labels[i + sequence_length - 1])
    
    return np.array(sequences), np.array(labels)


def segment_player(df_player, window_size, stride, feature_cols, label_col):
    """
    For each player segment the time series sensor data into different windows
    and store the data in an array and attach a label to the window, whether
    an acceleration event happened or not
    """
    X, y = [], []
    data = df_player[feature_cols].values
    labels = df_player[label_col].values
    n_samples = len(df_player)
    for start in range(0, n_samples - window_size + 1, stride):
        end = start + window_size
        window_data = data[start:end]
        window_label = 1 if labels[start:end].sum() > 0 else 0
        X.append(window_data)
        y.append(window_label)
    return np.array(X), np.array(y)


def prepare_data(df, window_size, stride, feature_cols, label_col):
    # TODO: Give better method name
    """
    For each player prepare the data for the LSTM model by segmenting it
    into windows and adding labels for each segment as ground truth
    """
    player_ids = df['player_id'].unique()

    x_all, y_all, players_all = [], [], []
    for pid in player_ids:
        # Separate the full Dataframe df into player specific Dataframes df_p
        df_p = df[df['player_id'] == pid]
        # For each player segment the data into time windows
        Xp, yp = segment_player(df_p, window_size, stride, feature_cols, label_col)
        x_all.append(Xp)
        y_all.append(yp)
        # For what players_all?
        players_all.extend([pid] * len(yp))

    X_all = np.vstack(x_all)
    y_all = np.concatenate(y_all)
    players_all = np.array(players_all)
    
    return X_all, y_all, players_all, player_ids


def create_dataloaders_and_test_set(
    player_ids,
    players_all,
    X_all,
    y_all,
    test_size,
    val_size,
    batch_size 
):
    # split the PLAYERS into train and test group by their ids
    train_pids, test_pids = train_test_split(player_ids, test_size=test_size, random_state=42)
    
    # Create a mask for training set on players_all
    train_mask = np.isin(players_all, train_pids)
    # Split the actual DATA into train and test group
    X_train_np, y_train_np = X_all[train_mask], y_all[train_mask]
    X_test_np, y_test_np = X_all[~train_mask], y_all[~train_mask]
    
    print(f"Train windows: {X_train_np.shape}, Test windows: {X_test_np.shape}")

    # Transform the data into Pytorch tensors
    X_train = torch.from_numpy(X_train_np).float()
    y_train = torch.from_numpy(y_train_np).float()

    X_test = torch.from_numpy(X_test_np).float()
    y_test = torch.from_numpy(y_test_np).float()
    
    # Split the train_dataset into training and validation datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_size = int(val_size * len(train_dataset))  # 20% for validation
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    # Create DataLoaders for training and validation
    train_loader = DataLoader(
        dataset=train_subset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        dataset=val_subset,
        batch_size=batch_size,
        shuffle=False
    )
    
    return train_loader, val_loader, X_test, y_test, y_train
        

class LSTMClassifier(nn.Module):
    """LSTM model for time series classification."""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.2):
        """
        Initialize LSTM classifier.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Number of hidden units
            output_dim: Number of output classes
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(LSTMClassifier, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """Forward pass through the network."""
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Get output from last time step
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


class TimeSeriesCNN(nn.Module):
    def __init__(self,
                 input_channels,
                 sequence_length,
                 num_classes):
        super(TimeSeriesCNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=32, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        # Second convolutional block
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Third convolutional block
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(kernel_size=2)
        
        # Calculate the size after convolutions for the fully connected layer
        # sequence_length -> sequence_length//2 -> sequence_length//4 -> sequence_length//8
        self.feature_size = 128 * (sequence_length // 8)
        
        # Fully connected layers
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(self.feature_size, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Input shape: (batch_size, input_channels, sequence_length)
        
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # Third conv block
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
    """
    Train the neural network model.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of training epochs
        device: Device to use for training
        
    Returns:
        Trained model and training history
    """
    model.to(device)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            predictions = []
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                predictions.append(outputs)
                loss = criterion(outputs.squeeze(), labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = correct / total
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
    
    return model, history, predictions


def plot_training_history(history):
    """
    Plot training history.
    
    Args:
        history: Dictionary containing training and validation metrics
    """
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

def show_training_classification_report(
    predictions,
    y_train) -> None:
    # Concatenate predictions and targets
    all_preds = torch.cat(predictions).cpu().numpy()
    all_targets = y_train[:len(all_preds)].cpu().numpy()

    # Convert probabilities to binary labels
    binary_preds = (all_preds > 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(all_targets, binary_preds)
    print("Confusion Matrix:\n", cm)

    # Classification report
    report = classification_report(all_targets, binary_preds, digits=4)
    print("\nClassification Report:\n", report)
    

def show_testing_classification_report(
    model,
    X_test,
    y_test,
    device,
    criterion
) -> None:
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # Disable gradient computation
        outputs = model(X_test.to(device)).flatten()
        loss = criterion(outputs, y_test.to(device)).item()  # Compute loss
        predictions = (torch.sigmoid(outputs) > 0.5).cpu().numpy()  # Convert logits to probabilities and binary predictions
        acc = (predictions == y_test.cpu().numpy()).mean()  # Compute accuracy
    print(f"Test Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")

    y_pred = (torch.sigmoid(model(X_test.to(device)).flatten()) > 0.5).cpu().numpy()

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
