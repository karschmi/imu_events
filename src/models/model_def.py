import torch
import torch.nn as nn
import torch.nn.functional as F


class base_CNN(nn.Module):
    def __init__(self, in_channels, num_filters=64, kernel_size=5, dropout=0.2, output_size=1):
        super(base_CNN, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, num_filters, kernel_size=kernel_size),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout)
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)  # Global average pooling

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_filters, output_size)
        )

    def forward(self, x):
        # Expecting input shape: (batch_size, channels, sequence_length)
        x = x.transpose(1, 2)
        x = self.conv_block(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x  # For binary classification, apply sigmoid in training loop
    

# Define the LSTM model
class base_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1, dropout=0.0):
        super(base_LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)

        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Decode the last hidden state
        out = self.fc(out[:, -1, :])
        return out
    


class AdvancedCNN(nn.Module):
    def __init__(
        self,
        in_channels,
        num_filters=64,
        kernel_size=3,
        num_blocks=3,
        dropout=0.3,
        output_size=1,
        use_residual=False
    ):
        super(AdvancedCNN, self).__init__()

        layers = []
        current_channels = in_channels

        for i in range(num_blocks):
            block = nn.Sequential(
                nn.Conv1d(current_channels, num_filters, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.Conv1d(num_filters, num_filters, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Dropout(dropout)
            )
            layers.append(block)
            current_channels = num_filters  # After first block, input channels = num_filters

        self.conv_blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_filters, num_filters // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(num_filters // 2, output_size)
        )

        self.use_residual = use_residual
        if use_residual and in_channels == num_filters:
            self.residual_connection = True
        else:
            self.residual_connection = False

    def forward(self, x):
        # x: [B, T, C] → [B, C, T]
        x = x.transpose(1, 2)
        identity = x if self.residual_connection else None

        out = self.conv_blocks(x)

        if self.residual_connection:
            out += identity  # residual connection (optional)

        out = self.global_pool(out)
        out = self.fc(out)
        return out
    


# ### Run via ssh 
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class ResidualBlock1D(nn.Module):
    """
    A basic 1D residual block with two Conv-BN-ReLU layers and a skip connection.
    """
    def __init__(self, channels, kernel_size=3, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        out += identity
        return self.relu(out)

class SEBlock1D(nn.Module):
    """
    Squeeze-and-Excitation (SE) block to recalibrate channel-wise features.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.se(x)
        return x * weight

class AdvancedCNNBlock(nn.Module):
    """
    One block of Conv-BN-ReLU → ResidualBlock1D → SEBlock1D → MaxPool → Dropout
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.3, use_se=True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.res = ResidualBlock1D(out_channels, kernel_size, dropout)
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.res(x)
        x = self.se(x)
        x = self.pool(x)
        return self.drop(x)

# import torch
# import torch.nn as nn
# from torch.nn import TransformerEncoder, TransformerEncoderLayer

# class HybridCNNTransformer(nn.Module):
#     """
#     A hybrid model: CNN blocks → TransformerEncoder → Bi-LSTM → classifier.
#     Includes layer normalization and better dropout for deeper learning.
#     """
#     def __init__(
#         self,
#         in_channels,
#         num_filters=128,
#         num_blocks=3,
#         kernel_size=5,
#         dropout=0.4,
#         num_transformer_layers=2,
#         nhead=4,
#         dim_feedforward=256,
#         lstm_hidden=128,
#         output_size=1
#     ):
#         super().__init__()

#         # CNN feature extractor (stacked blocks)
#         self.cnn = nn.Sequential(*[
#             AdvancedCNNBlock(
#                 in_channels if i == 0 else num_filters,
#                 num_filters,
#                 kernel_size,
#                 dropout,
#                 use_se=True
#             ) for i in range(num_blocks)
#         ])

#         # Transformer encoder
#         encoder_layer = TransformerEncoderLayer(
#             d_model=num_filters,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             dropout=dropout,
#             batch_first=False
#         )
#         self.transformer = TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
#         self.norm = nn.LayerNorm(num_filters)  # Optional: improves training stability

#         # Bi-LSTM
#         self.lstm = nn.LSTM(
#             input_size=num_filters,
#             hidden_size=lstm_hidden,
#             num_layers=1,
#             batch_first=True,
#             bidirectional=True
#         )

#         # Final classifier
#         self.classifier = nn.Sequential(
#             nn.Linear(2 * lstm_hidden, lstm_hidden),
#             nn.ReLU(inplace=True),
#             nn.Dropout(dropout),
#             nn.Linear(lstm_hidden, output_size)
#         )

#     def forward(self, x):
#         # x: [B, T, C] -> [B, C, T]
#         x = x.transpose(1, 2)

#         # CNN feature extraction
#         x = self.cnn(x)  # [B, num_filters, T']

#         # Transformer expects [T', B, F]
#         x = x.permute(2, 0, 1)
#         x = self.transformer(x)
#         x = self.norm(x)
#         x = x.permute(1, 0, 2)  # [B, T', num_filters]

#         # Bi-LSTM
#         self.lstm.flatten_parameters()
#         x, _ = self.lstm(x)

#         # Use last time-step (or avg-pool instead if desired)
#         feat = x[:, -1, :]

#         return self.classifier(feat)

# class EnsembleAverage(nn.Module):
#     """
#     Simple ensemble wrapper that averages predictions of multiple models.
#     """
#     def __init__(self, models: list):
#         super().__init__()
#         self.models = nn.ModuleList(models)

#     def forward(self, x):
#         preds = [model(x) for model in self.models]
#         stacked = torch.stack(preds, dim=0)  # [num_models, B, output_size]
#         return torch.mean(stacked, dim=0)
    
#     ## ensemble = EnsembleAverage([cnn_model, transformer_only])


import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

# --- ResidualBlock1D, SEBlock1D, AdvancedCNNBlock defined as in your code above ---

class HybridCNNTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        num_filters=128,
        num_blocks=3,
        kernel_size=5,
        dropout=0.4,
        num_transformer_layers=2,
        nhead=4,
        dim_feedforward=256,
        lstm_hidden=128,
        output_size=1
    ):
        super().__init__()
        self.cnn = nn.Sequential(*[
            AdvancedCNNBlock(
                in_channels if i == 0 else num_filters,
                num_filters,
                kernel_size,
                dropout,
                use_se=True
            ) for i in range(num_blocks)
        ])
        encoder_layer = TransformerEncoderLayer(
            d_model=num_filters,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        self.norm = nn.LayerNorm(num_filters)

        self.lstm = nn.LSTM(
            input_size=num_filters,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(2 * lstm_hidden, lstm_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, output_size)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.cnn(x)
        x = x.permute(2, 0, 1)
        x = self.transformer(x)
        x = self.norm(x)
        x = x.permute(1, 0, 2)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        feat = x[:, -1, :]
        return self.classifier(feat)

class PureCNNModel(nn.Module):
    def __init__(self, in_channels, num_filters=128, kernel_size=5, dropout=0.4, output_size=1):
        super().__init__()
        self.conv = nn.Sequential(
            AdvancedCNNBlock(in_channels, num_filters, kernel_size, dropout),
            AdvancedCNNBlock(num_filters, num_filters, kernel_size, dropout)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_filters, num_filters // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(num_filters // 2, output_size)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.pool(x)
        return self.classifier(x)

class MLPTimeDistributed(nn.Module):
    def __init__(self, in_channels, hidden_size=128, output_size=1, dropout=0.3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        # x: [B, T, C]
        return self.model(torch.mean(x, dim=1))  # simple average across time

class EnsembleAverage(nn.Module):
    def __init__(self, models: list):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        preds = [model(x) for model in self.models]
        stacked = torch.stack(preds, dim=0)  # [num_models, B, output_size]
        return torch.mean(stacked, dim=0)



import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        scale = self.se(x)
        return x * scale

class BasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, se=False, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.downsample = downsample
        self.se = SEBlock1D(out_channels) if se else nn.Identity()

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)

class ResNet1D(nn.Module):
    def __init__(self, in_channels, base_filters=64, layers=[2, 2, 2, 2], dropout=0.3, se=True, output_size=1):
        super().__init__()
        self.in_channels = base_filters
        self.conv1 = nn.Conv1d(in_channels, base_filters, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(base_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(base_filters, layers[0], dropout=dropout, se=se)
        self.layer2 = self._make_layer(base_filters * 2, layers[1], stride=2, dropout=dropout, se=se)
        self.layer3 = self._make_layer(base_filters * 4, layers[2], stride=2, dropout=dropout, se=se)
        self.layer4 = self._make_layer(base_filters * 8, layers[3], stride=2, dropout=dropout, se=se)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_filters * 8, base_filters * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(base_filters * 2, output_size)
        )

    def _make_layer(self, out_channels, blocks, stride=1, dropout=0.0, se=True):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

        layers = [BasicBlock1D(self.in_channels, out_channels, stride, downsample, se=se, dropout=dropout)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(out_channels, out_channels, se=se, dropout=dropout))

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: [B, T, C] -> [B, C, T]
        x = x.transpose(1, 2)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.global_pool(x)
        return self.fc(x)


# model = model_def.HybridCNNTransformer(
#     in_channels=cfg["model"]["in_channels"],
#     num_filters=128,
#     kernel_size=5,
#     dropout=0.4,
#     output_size=cfg["model"]["output_size"]
# )
# model_cnn = model_def.PureCNNModel(
#     in_channels=cfg["model"]["in_channels"],
#     num_filters=128,
#     kernel_size=5,
#     dropout=0.4,
#     output_size=cfg["model"]["output_size"]
# )

# model_hybrid = model_def.HybridCNNTransformer(
#     in_channels=cfg["model"]["in_channels"],
#     num_filters=128,
#     kernel_size=5,
#     dropout=0.4,
#     output_size=cfg["model"]["output_size"]
# )

# model_mlp = model_def.MLPTimeDistributed(
#     in_channels=cfg["model"]["in_channels"],
#     hidden_size=128,
#     output_size=cfg["model"]["output_size"],
#     dropout=0.3
# )
# model = model_def.EnsembleAverage([model_cnn, model_hybrid, model_mlp])

# model = model_def.ResNet1D(
#     in_channels=cfg["model"]["in_channels"],
#     base_filters=64,
#     layers=[3, 4, 23, 3],  # Equivalent to ResNet18
#     dropout=0.3,
#     se=True,
#     output_size=cfg["model"]["output_size"]
# )