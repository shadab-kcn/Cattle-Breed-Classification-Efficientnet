"""
Grad-CAM explainability for facial identification.

There's no notebook template for this one (unlike breed/gait), because the
identification backbone has its classification head stripped off and used
as an embedding extractor (see model.py's module docstring) -- there's no
"predicted class" logit to backprop the way standard Grad-CAM does. The
fix, following the pointer already left in pipeline.py's docstring
("hooking a 2D conv layer instead of the 1D one" -- GradCAM1D's original
target): reuse the same hook mechanics (GradCAM2D, gradcam_utils.py), but
backprop the *cosine similarity to the matched gallery embedding* instead
of a classifier logit. That directly answers the question the identify
step actually asks -- "why did the model think this image matches cow
X?" -- rather than a proxy question about class membership that doesn't
apply to an open-set embedding model.

If there's no gallery match to explain against (empty gallery, or you want
to explain "what does the model see" independent of any comparison), pass
target_embedding=None and the score becomes the embedding vector's own L2
norm -- still a real, differentiable scalar, so Grad-CAM still runs, but
note this isn't answering the same question as the matched-similarity mode
and is more of a debugging fallback than a decision explanation.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.facial_recognition.model import get_target_layer
from src.explainability.gradcam_utils import GradCAM2D, unnormalize_image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_gradcam_cache = {}  # id(model) -> GradCAM2D, so hooks are only registered once per model


def _get_gradcam(model, arch):
    key = id(model)
    if key not in _gradcam_cache:
        target_layer = get_target_layer(model, arch)
        _gradcam_cache[key] = GradCAM2D(model, target_layer)
    return _gradcam_cache[key]


def explain_identity_match(image_path, embedding_model, transform, arch, device="cpu", target_embedding=None):
    """Runs the embedding model on one image and returns a Grad-CAM
    heatmap for why it matched (or resembles) target_embedding.

    target_embedding: the gallery embedding (np.ndarray) the query was
        compared against -- pass the matched cow's stored embedding from
        records_db to explain an identify() result. None falls back to
        explaining embedding-norm saliency (see module docstring).

    Returns:
        cam (np.ndarray, HxW in [0, 1]),
        display_image (np.ndarray, HxW x3 in [0, 1], ready for imshow)
    """
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image)
    image_batch = image_tensor.unsqueeze(0).to(device)

    gradcam = _get_gradcam(embedding_model, arch)

    if target_embedding is not None:
        target = torch.tensor(
            np.asarray(target_embedding, dtype=np.float32), device=device
        ).unsqueeze(0)

        def score_fn(embedding):
            return F.cosine_similarity(embedding, target)[0]
    else:
        def score_fn(embedding):
            return embedding.norm()

    # Grad-CAM needs gradients flowing through the forward pass, so this
    # intentionally does NOT use torch.no_grad().
    embedding_model.eval()
    cam, _ = gradcam.generate(image_batch, score_fn=score_fn)

    display_image = unnormalize_image(image_tensor, IMAGENET_MEAN, IMAGENET_STD)

    return cam, display_image
