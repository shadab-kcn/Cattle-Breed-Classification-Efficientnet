import os
import torch
import torch.nn.functional as F

from src.gait_lameness.gait_model import CNNLSTM

from src.config.settings import (
    GAIT_MODEL_PATH,
    NUM_FEATURES,
    NUM_CLASSES
)


def load_gait_model(device="cpu"):

    if not os.path.exists(GAIT_MODEL_PATH):
        raise FileNotFoundError(
            f"Gait model not found:\n{GAIT_MODEL_PATH}"
        )

    model = CNNLSTM(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        GAIT_MODEL_PATH,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    try:
        model.load_state_dict(checkpoint)

    except RuntimeError as e:
        raise RuntimeError(
            "Gait model checkpoint is incompatible with the current architecture.\n"
            f"{e}"
        )

    model.to(device)
    model.eval()

    return model


def predict_gait(tensor, model, device="cpu"):

    tensor = tensor.to(device)

    with torch.no_grad():

        outputs = model(tensor)

        probs = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), confidence.item()