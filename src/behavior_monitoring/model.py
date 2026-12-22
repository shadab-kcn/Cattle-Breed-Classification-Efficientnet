"""
Model architectures ported from Behaviour_Recognition_MmCows
(mmcows_cnn_lstm.py, mmcows_cnn_gru.py, mmcows_cnn_transformer.py).

All three share the same CNN front end (Conv1d(4->64) -> Conv1d(64->128),
each BatchNorm+ReLU+Dropout+MaxPool1d) and differ only in the temporal
head (LSTM / GRU / Transformer encoder) and how the final timestep
representation is pooled. Only CNNGRU currently has a matching trained
checkpoint (models/behavior_monitoring/best_model.pth) -- the other two
are kept here so a future checkpoint drop-in is a config change, not a
code change (see settings.BEHAVIOR_MODEL_FILENAMES).
"""

import torch
import torch.nn as nn


def _make_cnn_frontend():
    """Shared (B, 4, SEQ_LEN) -> (B, 128, SEQ_LEN // 4) CNN front end."""
    return nn.Sequential(
        nn.Conv1d(4, 64, kernel_size=5, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.MaxPool1d(2),

        nn.Conv1d(64, 128, kernel_size=5, padding=2),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.MaxPool1d(2),
    )


def _make_classifier(hidden_size, dropout, num_classes):
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(hidden_size, 64),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(64, num_classes),
    )


class CNNGRU(nn.Module):
    """The winning architecture -- this is what best_model.pth was trained
    with. Input: (B, SEQ_LEN, 4). Output: (B, num_classes) logits."""

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.3, num_classes=7):
        super().__init__()

        self.cnn = _make_cnn_frontend()

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.classifier = _make_classifier(hidden_size, dropout, num_classes)

    def forward(self, x):
        # (B, SEQ_LEN, 4) -> (B, 4, SEQ_LEN)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        # (B, 128, SEQ_LEN // 4) -> (B, SEQ_LEN // 4, 128)
        x = x.permute(0, 2, 1)

        # GRU has no cell state (unlike LSTM) -- only a hidden state comes back
        _, hidden = self.gru(x)
        x = hidden[-1]

        return self.classifier(x)


class CNNLSTM(nn.Module):
    """Not currently backed by a trained checkpoint. Kept for parity with
    the notebook comparison and so a future best_cnn_lstm.pth just works."""

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.3, num_classes=7):
        super().__init__()

        self.cnn = _make_cnn_frontend()

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.classifier = _make_classifier(hidden_size, dropout, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        _, (hidden, _) = self.lstm(x)
        x = hidden[-1]

        return self.classifier(x)


class PositionalEncoding(nn.Module):
    def __init__(self, seq_len, d_model):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x):
        return x + self.pos_embedding


class CNNTransformer(nn.Module):
    """Not currently backed by a trained checkpoint. Kept for parity with
    the notebook comparison and so a future best_cnn_transformer.pth just
    works. seq_len must equal the CNN front end's output length
    (BEHAVIOR_SEQ_LEN // 4)."""

    def __init__(
        self,
        seq_len=64,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        num_classes=7,
        nhead=4,
        dim_feedforward=256,
    ):
        super().__init__()

        self.cnn = _make_cnn_frontend()

        self.pos_encoding = PositionalEncoding(seq_len=seq_len, d_model=hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = _make_classifier(hidden_size, dropout, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        x = self.pos_encoding(x)
        x = self.transformer(x)

        # Mean pool over time -- analogous to using the final hidden state
        # in the recurrent models, since attention has no natural "last step"
        x = x.mean(dim=1)

        return self.classifier(x)


def build_model(architecture: str, seq_len: int, model_config: dict) -> nn.Module:
    """Factory matching the Cow Dashboard's architecture selectbox keys
    ('cnn_lstm', 'cnn_gru', 'transformer') to a fresh, untrained module."""

    hidden_size = model_config["hidden_size"]
    num_layers = model_config["num_layers"]
    dropout = model_config["dropout"]
    num_classes = model_config["num_classes"]

    if architecture == "cnn_gru":
        return CNNGRU(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_classes=num_classes,
        )

    if architecture == "cnn_lstm":
        return CNNLSTM(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_classes=num_classes,
        )

    if architecture == "transformer":
        return CNNTransformer(
            seq_len=seq_len // 4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_classes=num_classes,
            nhead=model_config["nhead"],
            dim_feedforward=model_config["dim_feedforward"],
        )

    raise ValueError(
        f"Unknown behavior architecture '{architecture}'. "
        "Expected one of: 'cnn_lstm', 'cnn_gru', 'transformer'."
    )
