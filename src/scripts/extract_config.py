import numpy as np
import torch
import os

# === Paths (adjust as needed) ===
DATASET_PATH = "datasets/cowscreening_db/val/val_chunk_0.npz"
GAIT_MODEL_PATH = "models/gait_lameness/best_cnn_lstm_gait.pth"
LAMENESS_MODEL_PATH = "models/gait_lameness/best_mlp_lame.pth"
SETTINGS_FILE = "config/settings_val.py"

# === Inspect dataset ===
data = np.load(DATASET_PATH)
X = data["X"]
y = data["y"]

seq_len = X.shape[1]
num_features = X.shape[2]
unique_labels = np.unique(y)

# Try to extract feature names if stored
if "feature_names" in data:
    feature_names = list(data["feature_names"])
else:
    feature_names = [f"F{i}" for i in range(num_features)]

# === Inspect models (optional, just prints architecture) ===
try:
    gait_model = torch.load(GAIT_MODEL_PATH, map_location="cpu")
    print("Loaded gait model:", type(gait_model))
except Exception as e:
    print("Could not load gait model:", e)

try:
    lame_model = torch.load(LAMENESS_MODEL_PATH, map_location="cpu")
    print("Loaded lameness model:", type(lame_model))
except Exception as e:
    print("Could not load lameness model:", e)

# === Build class label mapping ===
# If labels are 0–4, map to severity levels
severity_map = {
    0: "Healthy",
    1: "Mild Lameness",
    2: "Moderate Lameness",
    3: "Severe Lameness",
    4: "Critical Lameness"
}

class_labels = {}
for lbl in unique_labels:
    lbl_int = int(lbl)
    if lbl_int in severity_map:
        class_labels[lbl_int] = severity_map[lbl_int]
    else:
        class_labels[lbl_int] = f"Class {lbl_int}"

# === Write settings.py ===
os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)

with open(SETTINGS_FILE, "w") as f:
    f.write("# Auto-generated settings file\n\n")
    f.write(f"SEQ_LEN = {seq_len}\n")
    f.write(f"NUM_FEATURES = {num_features}\n\n")

    f.write("FEATURE_NAMES = [\n")
    for name in feature_names:
        f.write(f"    \"{name}\",\n")
    f.write("]\n\n")

    f.write("CLASS_LABELS = {\n")
    for k, v in class_labels.items():
        f.write(f"    {k}: \"{v}\",\n")
    f.write("}\n\n")

    f.write(f"GAIT_MODEL_PATH = \"{GAIT_MODEL_PATH}\"\n")
    f.write(f"LAMENESS_MODEL_PATH = \"{LAMENESS_MODEL_PATH}\"\n")
    f.write("DEVICE = \"cuda\"  # or \"cpu\"\n")

print(f"✅ settings.py written to {SETTINGS_FILE}")