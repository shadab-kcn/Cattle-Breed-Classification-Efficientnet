import torch
import torch.nn as nn


class CNNLSTM(nn.Module):

    def __init__(
        self,
        num_features,
        num_classes
    ):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv1d(num_features, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.AdaptiveAvgPool1d(32)
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.fc = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, num_classes)
        )

    def extract_embedding(self, x):

        x = x.permute(0, 2, 1)

        x = self.conv(x)

        x = x.permute(0, 2, 1)

        out, _ = self.lstm(x)

        # Mean pooling (must match the MLP training pipeline)
        embedding = out.mean(dim=1)

        return embedding

    def forward(self, x, return_embedding=False):

        embedding = self.extract_embedding(x)

        if return_embedding:
            return embedding

        return self.fc(embedding)