import torch
from PIL import Image


@torch.no_grad()
def embed_image(image_path: str, model, transform, device: str = "cpu"):
    """Runs one image through the stripped-head backbone and returns a 1D
    numpy embedding vector."""
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    embedding = model(tensor).squeeze(0).cpu().numpy()
    return embedding


# =========================================================
# THRESHOLD CALIBRATION -- read before trusting FACE_ID_SIMILARITY_THRESHOLD
# =========================================================
# settings.FACE_ID_SIMILARITY_THRESHOLD (0.6 by default) is a starting
# guess, not a calibrated value. To calibrate it properly once you have a
# populated gallery:
#   1. For every enrolled cow, compute cosine similarity between each of
#      its own gallery embeddings (genuine pairs) and against every other
#      cow's embeddings (impostor pairs).
#   2. Plot the two similarity distributions -- you want a threshold that
#      sits in the gap between them.
#   3. If they overlap heavily, that's a signal the backbone's features
#      aren't separating individuals well enough for open-set use (see the
#      design note in model.py) -- worth reporting as a limitation either
#      way, since it's a direct, quantifiable measure of how much the
#      "not retrained for verification" shortcut costs you.
