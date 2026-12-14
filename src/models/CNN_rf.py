import torch.nn as nn

class CNN_large_rf(nn.Module):
    def __init__(self, in_channels, num_filters=64, output_size=1, dropout=0.2):
        super(CNN_large_rf, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, num_filters, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),  # RF: 3 → 6

            nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),  # RF: 6 + 4 → 10 × 2 = 20

            nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),  # RF: 20 + 8 → 28 × 2 = 56

            nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=8, dilation=8),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),  # RF: 56 + 16 → 72 × 2 = 144

            nn.Conv1d(num_filters, num_filters, kernel_size=3, padding=16, dilation=16),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(2),  # RF: 144 + 32 → 176 × 2 = 352
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(num_filters, output_size)
        )

    def forward(self, x):
        x = x.transpose(1, 2)  # Assuming input shape (batch, seq_len, channels)
        x = self.conv_block(x)
        x = self.global_pool(x)
        x = self.fc(x)
        return x