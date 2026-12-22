import os
import torch
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image

from src.breed_classification.model import build_model
from src.config.settings import BREED_MODEL_PATH

# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================================================
# LOAD MODEL
# =========================================================
#
# Checkpoints from Breed_Classification_Training_Pipeline.ipynb are
# self-contained dicts: {state_dict, arch, class_names, img_size,
# norm_mean, norm_std, ...}. We rebuild the exact architecture from
# `arch`, load the weights, and derive class list + transform from the
# checkpoint itself -- so switching architectures (e.g. B2 -> B0) or
# retraining with a different class list never requires touching this
# file again, only re-running the notebook and copying the new .pth.


def load_model():

    if not os.path.exists(BREED_MODEL_PATH):
        raise FileNotFoundError(
            "Breed classifier checkpoint not found:\n"
            f"{BREED_MODEL_PATH}\n\n"
            "Copy the best_<arch>.pth file exported by "
            "Breed_Classification_Training_Pipeline.ipynb into "
            "models/breed_classifier/ (see src/config/settings.py "
            "for the exact expected filename)."
        )

    checkpoint = torch.load(BREED_MODEL_PATH, map_location=DEVICE)

    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            "This checkpoint is a raw state_dict, not the bundled format "
            "(state_dict + arch + class_names + ...) produced by the "
            "current training notebook. Re-export from the notebook, or "
            "if you're intentionally loading an old-format checkpoint, "
            "load it directly with build_model(arch, num_classes) instead."
        )

    class_names = checkpoint["class_names"]

    model = build_model(checkpoint["arch"], len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # Stashed for explain_breed_gradcam() below, so callers that only have
    # `model` (not the checkpoint dict) can still resolve the right Grad-CAM
    # target layer. Plain string attribute -- nn.Module allows this fine,
    # it's only Parameter/Module/Tensor assignment that's intercepted.
    model.arch = checkpoint["arch"]
    model.norm_mean = checkpoint["norm_mean"]
    model.norm_std = checkpoint["norm_std"]

    transform = transforms.Compose([
        transforms.Resize((checkpoint["img_size"], checkpoint["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=checkpoint["norm_mean"],
            std=checkpoint["norm_std"]
        )
    ])

    print(
        f"Loaded breed classifier: arch={checkpoint['arch']} | "
        f"classes={class_names} | "
        f"val_acc={checkpoint.get('val_accuracy', 'n/a')}"
    )

    return model, class_names, transform

# =========================================================
# PREDICTION
# =========================================================

def predict_breed(image_path, model, class_names, transform, device=DEVICE):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    with torch.no_grad():

        outputs = model(image)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    breed = class_names[predicted.item()]

    confidence_score = confidence.item() * 100

    return breed, confidence_score

# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    model, class_names, transform = load_model()

    image_path = "test_image_5.jpg"

    breed, confidence = predict_breed(image_path, model, class_names, transform)

    print("\n")
    print(f"Predicted Breed: {breed}")
    print(f"Confidence: {confidence:.2f}%")
    print("\n")