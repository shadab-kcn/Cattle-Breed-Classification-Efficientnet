import os

import numpy as np
import torch
import torch.nn.functional as F

from src.behavior_monitoring.model import build_model

from src.config.settings import (
    BEHAVIOR_MODEL_DIR,
    BEHAVIOR_MODEL_FILENAMES,
    BEHAVIOR_MODEL_CONFIG,
    BEHAVIOR_SEQ_LEN,
    BEHAVIOR_NORM_MEAN,
    BEHAVIOR_NORM_STD,
)

MEAN = np.array(BEHAVIOR_NORM_MEAN, dtype=np.float32)
STD = np.array(BEHAVIOR_NORM_STD, dtype=np.float32)


def load_behavior_model(architecture: str, device: str = "cpu"):

    if architecture not in BEHAVIOR_MODEL_FILENAMES:
        raise ValueError(
            f"Unknown behavior architecture '{architecture}'. "
            f"Expected one of: {list(BEHAVIOR_MODEL_FILENAMES.keys())}."
        )

    model_path = os.path.join(BEHAVIOR_MODEL_DIR, BEHAVIOR_MODEL_FILENAMES[architecture])

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained checkpoint for architecture '{architecture}':\n{model_path}\n"
            "Only 'cnn_gru' (best_model.pth) has a trained checkpoint right now."
        )

    model = build_model(architecture, seq_len=BEHAVIOR_SEQ_LEN, model_config=BEHAVIOR_MODEL_CONFIG)

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    try:
        model.load_state_dict(checkpoint)
    except RuntimeError as e:
        raise RuntimeError(
            f"Behavior model checkpoint for '{architecture}' is incompatible with "
            f"the current architecture.\n{e}"
        )

    model.to(device)
    model.eval()

    return model


def normalize_windows(X: np.ndarray) -> np.ndarray:
    """Applies the fixed TRAIN-split normalization stats (not per-sample
    stats) -- this must match training exactly. X: (N, SEQ_LEN, 4) or
    (SEQ_LEN, 4)."""
    return (X.astype(np.float32) - MEAN) / (STD + 1e-8)


@torch.no_grad()
def predict_behavior_batch(X: np.ndarray, model, device: str = "cpu"):
    """Runs inference over a batch of windows.

    X: normalized array of shape (N, SEQ_LEN, 4).
    Returns (predictions: np.ndarray[N] int, confidences: np.ndarray[N] float).
    """
    tensor = torch.tensor(X, dtype=torch.float32).to(device)

    outputs = model(tensor)
    probs = F.softmax(outputs, dim=1)
    confidences, predictions = torch.max(probs, dim=1)

    return predictions.cpu().numpy(), confidences.cpu().numpy()
