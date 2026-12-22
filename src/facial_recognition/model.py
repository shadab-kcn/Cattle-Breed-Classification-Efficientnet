"""
Repurposes the closed-set cow-identification classifier trained in
train_cow_identification_multiseed.ipynb as an open-set embedding
extractor, so new cows can be enrolled without retraining.

Design note (important, read before tuning FACE_ID_SIMILARITY_THRESHOLD):
The notebook trains a plain N-way classifier (ResNet/EfficientNet/MobileNet
backbone + linear head over the 44 training cows). We strip the final
linear layer and keep the pooled backbone features as the embedding.
Those features were optimized to separate the *original* 44 cows, not for
general face-verification -- so this works as a v1 identify/enroll flow,
but a newly enrolled cow's embedding quality depends on how well the
backbone's learned features happen to generalize to an unseen individual.
If enrollment accuracy turns out too unreliable in practice, the real fix
is a metric-learning objective (triplet/ArcFace) trained explicitly to
produce a verification-friendly embedding space -- worth flagging as
future work either way, and a strong one if you frame it as "this v1
demonstrates the identify+enroll loop is feasible."
"""

import torch
import torch.nn as nn
from torchvision import models, transforms

from src.config.settings import FACE_ID_ARCH, FACE_ID_IMG_SIZE, FACE_ID_MODEL_PATH

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_classifier(arch: str, num_classes: int) -> nn.Module:
    """Mirrors build_model() in train_cow_identification_multiseed.ipynb exactly,
    so the saved state_dict loads with no shape mismatches."""
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b2":
        m = models.efficientnet_b2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Unknown FACE_ID_ARCH: {arch}")
    return m


def _strip_head(model: nn.Module, arch: str) -> int:
    """Replaces the final classification layer with nn.Identity() in place,
    turning the classifier into a feature extractor. Returns the embedding dim."""
    if arch in ("resnet18", "resnet50"):
        embed_dim = model.fc.in_features
        model.fc = nn.Identity()
    elif arch in ("efficientnet_b0", "efficientnet_b2"):
        embed_dim = model.classifier[1].in_features
        model.classifier[1] = nn.Identity()
    elif arch == "mobilenet_v3_large":
        embed_dim = model.classifier[3].in_features
        model.classifier[3] = nn.Identity()
    else:
        raise ValueError(f"Unknown FACE_ID_ARCH: {arch}")
    return embed_dim


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last conv block before global pooling -- the Grad-CAM hook point.
    Valid to call AFTER _strip_head() (i.e. on the embedding model actually
    used for identify/enroll) since the conv backbone is untouched by head
    stripping; only the final linear layer is replaced."""
    if arch in ("resnet18", "resnet50"):
        return model.layer4[-1]
    elif arch in ("efficientnet_b0", "efficientnet_b2"):
        return model.features[-1]
    elif arch == "mobilenet_v3_large":
        return model.features[-1]
    else:
        raise ValueError(f"No known Grad-CAM target layer for FACE_ID_ARCH: {arch}")


def load_embedding_model(device: str = "cpu"):
    """Loads the trained identification checkpoint, converts it to an embedding
    extractor, and returns (model, transform, embed_dim).

    IMPORTANT: FACE_ID_ARCH in settings.py must match whichever architecture
    actually won your multi-seed comparison, and the state_dict is loaded
    with the ORIGINAL classifier head (against however many training cows
    there were) before the head is stripped -- this is necessary because
    the checkpoint's saved weights include that head's shape, even though
    we throw it away immediately after loading.
    """
    import os
    if not os.path.exists(FACE_ID_MODEL_PATH):
        raise FileNotFoundError(
            f"Facial identification checkpoint not found:\n{FACE_ID_MODEL_PATH}\n\n"
            "Copy the best <model>_seed<seed>.pt file exported by "
            "train_cow_identification_multiseed.ipynb into "
            "models/facial_recognition/ (see src/config/settings.py "
            "for the exact expected filename), and make sure FACE_ID_ARCH "
            "matches that checkpoint's architecture."
        )

    # NUM_CLASSES here only needs to match the checkpoint's original head
    # shape so load_state_dict succeeds -- it has no effect after the head
    # is stripped below. We infer it from the checkpoint itself rather than
    # hardcoding the training-time cow count.
    raw_state_dict = torch.load(FACE_ID_MODEL_PATH, map_location=device)
    if isinstance(raw_state_dict, dict) and "state_dict" in raw_state_dict:
        raw_state_dict = raw_state_dict["state_dict"]

    head_weight_key = next(
        (k for k in raw_state_dict if k.endswith("fc.weight") or k.endswith("classifier.1.weight")
         or k.endswith("classifier.3.weight")),
        None,
    )
    if head_weight_key is None:
        raise RuntimeError(
            "Could not infer the original number of training classes from the "
            "checkpoint's state_dict keys -- checkpoint format may not match "
            "the training notebook's build_model()."
        )
    num_training_classes = raw_state_dict[head_weight_key].shape[0]

    model = _build_classifier(FACE_ID_ARCH, num_training_classes)
    model.load_state_dict(raw_state_dict)

    embed_dim = _strip_head(model, FACE_ID_ARCH)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((FACE_ID_IMG_SIZE, FACE_ID_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return model, transform, embed_dim
