"""
Pulls individual windows out of your test/chunk_*.npz files and saves
each as its own single-window .npz -- ready to upload one at a time on
the Gait Lameness page during a demo -- plus a manifest.csv telling you
the ground-truth label for each one, so you can say "true label: X" and
compare it to what the model predicts live.

Label mapping (matches src/config/settings.py CLASS_LABELS):
    raw .npz label (1-5, Illnessdegree_N)  ->  model class index (0-4)
    raw_label - 1 = class_index
    0: Healthy | 1: Mild Lameness | 2: Moderate Lameness |
    3: Severe Lameness | 4: Critical Lameness

Usage:
    python export_test_samples.py
(edit CONFIG below -- points at your corrected preprocessing output by default)
"""

import os
import glob
import json
import numpy as np

# =========================
# CONFIG
# =========================
test_dir = os.path.join("data_preprocessed", "test")
output_dir = "demo_samples"
samples_per_class = 3   # how many demo files to export per severity class
SPLIT_SEED = 42

CLASS_LABELS = {
    0: "Healthy",
    1: "Mild Lameness",
    2: "Moderate Lameness",
    3: "Severe Lameness",
    4: "Critical Lameness",
}

os.makedirs(output_dir, exist_ok=True)
rng = np.random.RandomState(SPLIT_SEED)


def main():
    chunk_files = sorted(glob.glob(os.path.join(test_dir, "*.npz")))
    if not chunk_files:
        print(f"No .npz files found in {test_dir}")
        return

    X_parts, y_parts, group_parts = [], [], []
    for f in chunk_files:
        d = np.load(f)
        X_parts.append(d["X"])
        y_parts.append(d["y"])
        # groups may not exist on older chunks -- fall back to "unknown"
        if "groups" in d:
            group_parts.append(d["groups"])
        else:
            group_parts.append(np.array(["unknown"] * len(d["y"])))

    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)

    print(f"Loaded {len(X)} test windows across {len(chunk_files)} chunk file(s).")

    manifest = []

    for raw_label in sorted(set(y.tolist())):
        class_index = raw_label - 1
        class_name = CLASS_LABELS.get(class_index, f"unknown class {class_index}")

        indices = np.where(y == raw_label)[0]
        if len(indices) == 0:
            continue

        chosen = rng.choice(indices, size=min(samples_per_class, len(indices)), replace=False)

        for i, idx in enumerate(chosen):
            window = X[idx][np.newaxis, ...]  # shape (1, 256, 13) -- pipeline reads X[0]
            cow_id = str(groups[idx])

            fname = f"demo_class{class_index}_{class_name.replace(' ', '')}_cow{cow_id}_{i}.npz"
            fpath = os.path.join(output_dir, fname)
            np.savez_compressed(fpath, X=window)

            manifest.append({
                "file": fname,
                "raw_label_1to5": int(raw_label),
                "model_class_index_0to4": int(class_index),
                "true_label_name": class_name,
                "cow_id": cow_id,
            })

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nExported {len(manifest)} demo files to: {output_dir}")
    print(f"Ground-truth manifest saved to: {manifest_path}")
    print("\nQuick reference (upload the file, compare to this true label):")
    for row in manifest:
        print(f"  {row['file']}  ->  true: {row['true_label_name']} (cow {row['cow_id']})")


if __name__ == "__main__":
    main()
