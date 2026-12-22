import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import ResNet, BasicBlock


def _resnet10(num_classes=1000):
    """ResNet-10: not shipped by torchvision, no pretrained weights -- trained
    from random init. Included for parity with the comparison notebook in case
    you ever want to reload a resnet10 checkpoint."""
    return ResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes)


def build_model(arch, num_classes):
    """
    Builds a backbone + classifier head that EXACTLY matches
    Breed_Classification_Training_Pipeline.ipynb's build_model(), so any
    checkpoint saved there loads here with load_state_dict() and no shape
    mismatches. Head shape is identical across architectures -- differences
    in results come from the backbone only.
    """

    head = lambda in_features: nn.Sequential(
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes),
    )

    if arch == "resnet10":
        backbone = _resnet10()
        backbone.fc = head(backbone.fc.in_features)

    elif arch == "resnet18":
        backbone = models.resnet18(weights=None)
        backbone.fc = head(backbone.fc.in_features)

    elif arch == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=None)
        backbone.classifier = head(backbone.classifier[1].in_features)

    elif arch == "efficientnet_b2":
        backbone = models.efficientnet_b2(weights=None)
        backbone.classifier = head(backbone.classifier[1].in_features)

    else:
        raise ValueError(f"Unknown arch: {arch}")

    return backbone


# Backward-compatible alias -- old code that imported get_model(num_classes)
# still works, defaulting to the architecture you selected as best.
def get_model(num_classes, arch="efficientnet_b0"):
    return build_model(arch, num_classes)


def get_target_layer(model, arch):
    """Last conv block before global pooling -- the standard Grad-CAM hook
    point for a CNN classifier. Mirrors grad_cam_target_layer() in
    Breed_Classification_Explainability.ipynb exactly, so plots produced
    in the app match what that notebook shows for the same checkpoint."""
    if arch in ("resnet10", "resnet18"):
        return model.layer4[-1]
    elif arch in ("efficientnet_b0", "efficientnet_b2"):
        return model.features[-1]
    else:
        raise ValueError(f"No known Grad-CAM target layer for arch: {arch}")