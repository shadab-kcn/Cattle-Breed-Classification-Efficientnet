"""
Grad-CAM explainability for the breed classifier -- the production-code
counterpart to Breed_Classification_Explainability.ipynb's Section 2
(single-checkpoint Grad-CAM). Loads no new state: reuses whatever model
was already loaded by predict.load_model(), so the app only pays the
Grad-CAM cost when a user actually opens that section.

Usage (mirrors predict_breed()):
    model, class_names, transform = load_model()
    breed, confidence, cam, display_image, pred_idx = explain_breed_gradcam(
        image_path, model, class_names, transform
    )
"""

import numpy as np
import torch
from PIL import Image

from src.breed_classification.model import get_target_layer
from src.explainability.gradcam_utils import GradCAM2D, unnormalize_image

# checkpoint's own norm stats are used by predict.load_model()'s transform,
# but Grad-CAM's unnormalize step needs those exact numbers back out --
# rather than re-deriving them from the transform object, we accept them
# as parameters (see explain_breed_gradcam) so this stays correct even if
# a checkpoint is trained with non-ImageNet stats in the future.

_gradcam_cache = {}  # id(model) -> GradCAM2D, so hooks are only registered once per model


def _get_gradcam(model):
    key = id(model)
    if key not in _gradcam_cache:
        arch = getattr(model, "arch", None)
        if arch is None:
            raise RuntimeError(
                "Model has no .arch attribute -- it must be loaded via "
                "src.breed_classification.predict.load_model(), which stashes "
                "the checkpoint's arch on the model for exactly this purpose."
            )
        target_layer = get_target_layer(model, arch)
        _gradcam_cache[key] = GradCAM2D(model, target_layer)
    return _gradcam_cache[key]


def explain_breed_gradcam(image_path, model, class_names, transform, device=None, norm_mean=None, norm_std=None):
    """Runs the breed classifier on one image and returns both the
    prediction and a Grad-CAM heatmap explaining it.

    norm_mean/norm_std: the checkpoint's own normalization stats. Defaults
    to whatever load_model() stashed on the model (model.norm_mean /
    model.norm_std, taken straight from the checkpoint), so in normal use
    you don't need to pass these at all -- only override if you're calling
    this with a model built some other way.

    Returns:
        breed (str), confidence (float, 0-100), cam (np.ndarray HxW in [0,1]),
        display_image (np.ndarray HxW x3 in [0,1], ready for imshow),
        pred_idx (int)
    """
    if device is None:
        device = next(model.parameters()).device

    if norm_mean is None:
        norm_mean = getattr(model, "norm_mean", [0.485, 0.456, 0.406])
    if norm_std is None:
        norm_std = getattr(model, "norm_std", [0.229, 0.224, 0.225])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image)
    image_batch = image_tensor.unsqueeze(0).to(device)

    gradcam = _get_gradcam(model)

    # Grad-CAM needs gradients flowing through the forward pass, so this
    # intentionally does NOT use torch.no_grad() (unlike predict_breed()).
    model.eval()
    cam, pred_idx = gradcam.generate(image_batch)

    with torch.no_grad():
        logits = model(image_batch)
        probs = torch.softmax(logits, dim=1)
        confidence = probs[0, pred_idx].item() * 100

    breed = class_names[pred_idx]
    display_image = unnormalize_image(image_tensor, norm_mean, norm_std)

    return breed, confidence, cam, display_image, pred_idx
