"""
Verifies that preprocess_gait_corrected.py actually finished -- not just
that it produced some files. A run interrupted partway (closed terminal,
laptop sleep, etc.) still leaves real .npz chunks behind, so "files
exist" isn't proof of a complete run. This checks the output against the
raw source folders and flags exactly what's missing.

Usage:
    python check_preprocessing.py
(edit CONFIG below to match your paths)
"""

import os
import re
import glob
import json
import numpy as np

# =========================
# CONFIG -- match preprocess_gait_corrected.py
# =========================
base_path = r"C:\Users\ramch\Downloads\cow_screening\raw"
output_dir = "data_preprocessed"

CLASS_LABELS = {0: "Healthy", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Critical"}


def fail(msg):
    print(f"[FAIL] {msg}")


def warn(msg):
    print(f"[WARN] {msg}")


def ok(msg):
    print(f"[OK]   {msg}")


def main():
    problems = 0

    # =========================
    # STEP 1 -- what SHOULD exist, from the raw source folders
    # =========================
    if not os.path.isdir(base_path):
        fail(f"base_path doesn't exist: {base_path}")
        return

    folder_names = sorted([
        f for f in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, f))
    ])

    expected_cow_ids = set()
    expected_folder_labels = {}  # folder -> illness level parsed from folder name
    for folder in folder_names:
        m = re.match(r"(\d+)_(\d+)", folder)
        if m:
            expected_cow_ids.add(m.group(1))
            expected_folder_labels[folder] = int(m.group(2))
        else:
            expected_cow_ids.add(folder)

    print(f"Raw source: {len(folder_names)} session folders, {len(expected_cow_ids)} unique cows.\n")

    # =========================
    # STEP 2 -- split_assignment.json exists and is self-consistent
    # =========================
    split_path = os.path.join(output_dir, "split_assignment.json")
    if not os.path.exists(split_path):
        fail(f"split_assignment.json not found at {split_path} -- preprocessing "
             f"likely never got past the split step. Rerun from scratch.")
        return

    with open(split_path) as f:
        split_info = json.load(f)

    assigned_cows = set(split_info["train_cows"]) | set(split_info["val_cows"]) | set(split_info["test_cows"])
    missing_from_assignment = expected_cow_ids - assigned_cows
    if missing_from_assignment:
        fail(f"{len(missing_from_assignment)} cow(s) from the raw folder never got a "
             f"split assignment at all: {sorted(missing_from_assignment)}")
        problems += 1
    else:
        ok(f"All {len(expected_cow_ids)} cows have a split assignment "
           f"(train={len(split_info['train_cows'])}, val={len(split_info['val_cows'])}, "
           f"test={len(split_info['test_cows'])}).")

    # =========================
    # STEP 3 -- every split folder exists, chunks load, and no cow is missing
    #           from its OWN assigned split's actual data
    # =========================
    all_actual_cows_seen = set()

    for split_name in ["train", "val", "test"]:
        split_dir = os.path.join(output_dir, split_name)
        assigned = set(split_info.get(f"{split_name}_cows", []))

        if not os.path.isdir(split_dir):
            fail(f"{split_name}/ folder doesn't exist at all -- preprocessing was "
                 f"interrupted before this split got any data written.")
            problems += 1
            continue

        chunk_files = sorted(glob.glob(os.path.join(split_dir, "*.npz")))
        if not chunk_files:
            fail(f"{split_name}/ exists but has zero .npz chunks -- interrupted "
                 f"before this split's first flush.")
            problems += 1
            continue

        # Try loading every chunk -- catches truncated/corrupt files from a
        # process that got killed mid-write.
        X_parts, y_parts, group_parts, corrupt = [], [], [], []
        for cf in chunk_files:
            try:
                d = np.load(cf)
                X_parts.append(d["X"])
                y_parts.append(d["y"])
                group_parts.append(d["groups"] if "groups" in d else np.array(["unknown"] * len(d["y"])))
            except Exception as e:
                corrupt.append((cf, str(e)))

        if corrupt:
            for cf, err in corrupt:
                fail(f"{split_name}/{os.path.basename(cf)} is corrupt/unreadable: {err}")
            problems += 1

        if not X_parts:
            continue

        y_all = np.concatenate(y_parts)
        groups_all = np.concatenate(group_parts)
        actual_cows = set(groups_all.tolist())
        all_actual_cows_seen |= actual_cows

        missing_cows = assigned - actual_cows
        if missing_cows:
            fail(f"{split_name}: {len(missing_cows)} cow(s) assigned to this split "
                 f"but never actually written -- run stopped mid-way through them: "
                 f"{sorted(missing_cows)}")
            problems += 1
        else:
            ok(f"{split_name}: all {len(assigned)} assigned cows have data "
               f"({len(y_all)} windows total across {len(chunk_files)} chunk file(s)).")

        # Class coverage within this split
        present_labels = sorted(set(y_all.tolist()))
        present_class_indices = [int(l) - 1 for l in present_labels]
        missing_classes = set(CLASS_LABELS.keys()) - set(present_class_indices)
        if missing_classes:
            missing_names = [CLASS_LABELS[c] for c in sorted(missing_classes)]
            warn(f"{split_name}: missing class(es) entirely: {missing_names} "
                 f"-- either a genuinely incomplete run, or (for val/test) just an "
                 f"unlucky small-N stratification split. Check against the "
                 f"'label N: X cows -> train=.. val=.. test=..' lines the "
                 f"preprocessing script printed for this split.")

        counts = {CLASS_LABELS[int(l)-1]: int((y_all == l).sum()) for l in present_labels}
        print(f"         {split_name} class distribution: {counts}")

    # =========================
    # STEP 4 -- overall cow coverage across ALL splits combined
    # =========================
    print()
    fully_missing_cows = expected_cow_ids - all_actual_cows_seen
    if fully_missing_cows:
        fail(f"{len(fully_missing_cows)} cow(s) from the raw source never appear "
             f"in ANY split's actual data -- these were never processed at all: "
             f"{sorted(fully_missing_cows)}")
        problems += 1
    else:
        ok(f"Every cow from the raw source ({len(expected_cow_ids)}) appears somewhere "
           f"in the processed output.")

    # =========================
    # VERDICT
    # =========================
    print()
    if problems == 0:
        print("VERDICT: Preprocessing appears COMPLETE. Safe to proceed to training.")
    else:
        print(f"VERDICT: Preprocessing is INCOMPLETE ({problems} issue(s) found). "
              f"The script has no resume capability -- delete {output_dir}/ and "
              f"rerun preprocess_gait_corrected.py from scratch. See the tip below "
              f"to stop this happening again.")
        print("\nTip: Windows sleep/screen-lock can kill a running terminal process. "
              "Before rerunning, either:\n"
              "  - Settings -> System -> Power & battery -> set 'Sleep' to Never "
              "while plugged in, for the duration of the run, or\n"
              "  - run it via: python -c \"import ctypes; "
              "ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)\" "
              "in the same session before starting, which tells Windows not to "
              "sleep while your script is the active process.")


if __name__ == "__main__":
    main()
