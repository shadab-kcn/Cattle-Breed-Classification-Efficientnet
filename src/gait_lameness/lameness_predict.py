import os
import torch
import torch.nn.functional as F

from src.gait_lameness.lameness_model import LamenessMLP

from src.config.settings import (
    INPUT_DIM,
    NUM_CLASSES,
    LAMENESS_MODEL_PATH
)


def load_lameness_model(device="cpu"):

    if not os.path.exists(LAMENESS_MODEL_PATH):
        raise FileNotFoundError(
            f"Lameness model not found:\n{LAMENESS_MODEL_PATH}"
        )

    model = LamenessMLP(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        LAMENESS_MODEL_PATH,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    try:
        model.load_state_dict(checkpoint)

    except RuntimeError as e:
        raise RuntimeError(
            "Lameness model checkpoint is incompatible with the current architecture.\n"
            f"{e}"
        )

    model.to(device)
    model.eval()

    return model


def predict_lameness(
    embedding,
    model,
    device="cpu"
):

    if embedding.ndim == 1:
        embedding = embedding.unsqueeze(0)

    embedding = embedding.to(device)

    with torch.no_grad():

        outputs = model(embedding)

        probs = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), confidence.item()