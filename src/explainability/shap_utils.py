import numpy as np
import torch
import shap

from src.config.settings import BACKGROUND_EMBEDDINGS_PATH


_background_embeddings = None


def load_background_embeddings():
    global _background_embeddings

    if _background_embeddings is None:
        _background_embeddings = np.load(BACKGROUND_EMBEDDINGS_PATH)

    return _background_embeddings


def run_shap_on_embedding(
    model,
    embedding,
    device="cpu",
    nsamples=200
):
    """
    Compute SHAP values on the 256-dimensional latent embedding.

    Args:
        model: LamenessMLP
        embedding: torch.Tensor (256,) or (1,256)
        device: cpu/cuda
        nsamples: KernelSHAP samples

    Returns:
        np.ndarray of shape (256,)
    """

    model.eval()

    if isinstance(embedding, torch.Tensor):
        embedding = embedding.detach().cpu().numpy()

    if embedding.ndim == 1:
        embedding = embedding.reshape(1, -1)

    background = load_background_embeddings()

    def model_forward(x):

        x = torch.tensor(
            x,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)

        return probs.cpu().numpy()

    explainer = shap.KernelExplainer(
        model_forward,
        background
    )

    shap_values = explainer.shap_values(
        embedding,
        nsamples=nsamples
    )

    # SHAP >=0.47
    if isinstance(shap_values, np.ndarray):

        if shap_values.ndim == 3:
            shap_values = np.mean(
                np.abs(shap_values[0]),
                axis=1
            )

        elif shap_values.ndim == 2:
            shap_values = shap_values[0]

    # Older SHAP
    elif isinstance(shap_values, list):

        shap_values = np.mean(
            np.abs(np.stack(shap_values)),
            axis=0
        )[0]

    else:
        raise ValueError(
            f"Unsupported SHAP output: {type(shap_values)}"
        )

    print("\n===== SHAP DEBUG =====")
    print("Shape :", shap_values.shape)
    print("Min   :", shap_values.min())
    print("Max   :", shap_values.max())
    print("Mean  :", shap_values.mean())
    print("Std   :", shap_values.std())
    print("First 20 values:")
    print(shap_values[:20])
    print("======================\n")

    return shap_values