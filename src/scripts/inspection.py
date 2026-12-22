import numpy as np

# Path to one of your chunks
file_path = "datasets/cowscreening_db/train/train_chunk_0.npz"

data = np.load(file_path)
X, y = data["X"], data["y"]

print("Dataset shape:", X.shape)  # (num_samples, seq_len, num_features)
print("Labels shape:", y.shape)
print("Unique labels:", np.unique(y))

# Check if feature names are stored
if "feature_names" in data:
    print("Feature names:", data["feature_names"])
else:
    print("No feature names stored, will need to assign manually.")