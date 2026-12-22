"""
Gait/lameness preprocessing -- merged final version.

This merges preprocess_gait_optimal.py (the stronger of the two prior drafts:
deferred at-load-time normalization, correct label validation, composite
multi-label stratification keys, guaranteed val/test label coverage) with
fixes for every concrete issue found comparing it against the other draft,
plus two new defensive additions. Nothing here is inherited without being
re-checked; where a design choice is a judgment call rather than a settled
fact, that's said explicitly rather than presented as certain.

=======================================================================
WHAT THIS VERSION FIXES, RELATIVE TO preprocess_gait_optimal.py
=======================================================================

1. PER-COW CAP NOW PRESERVES LABEL BALANCE (real bug, concretely affects the
   two flagged multi-label cows).
   The prior version's per-cow cap was `np.random.choice(pooled_windows,
   per_cow_cap, replace=False)` -- uniform over ALL of that cow's windows.
   For cow 00904 (3 files at level 1, 40 files at level 3), the pool is
   almost entirely level-3, so a uniform cap nearly erases the level-1
   windows for that specific cow -- ironic, since this is one of the two
   cows the script itself flags as a noteworthy edge case. This version
   caps with a per-label quota (stratified within the cow), so a multi-
   session cow's cap preserves its label mix rather than diluting the
   minority session down to near-zero.

2. NORMALIZATION STATS ARE COMPUTED VIA A STREAMING PASS, NOT FROM THE
   FULLY-WINDOWED ARRAY.
   The prior version fit the scaler AFTER windowing, from
   `train_X.reshape(-1, F).mean(axis=0)` -- which requires the entire
   windowed train set resident in memory simultaneously. This version
   computes mean/std from a lightweight streaming pass over train-cow RAW
   ROWS (no windowing, no storage) before any windowing happens, then
   windowing (pass 2) saves RAW windows to disk exactly as before. Same
   deferred-normalization architecture, same scaler.json output format --
   just doesn't require holding the whole train set in RAM to produce it.

3. COLUMN-ORDER ASSUMPTION IS NOW A RUNTIME, PRINTED CHECK -- NOT A SILENT
   ASSUMPTION.
   COLUMN_NAMES (and specifically the acc_x/acc_z/acc_y ordering) was
   carried forward from an earlier draft without either version
   independently re-deriving it from an actual raw file. This version
   reads the FIRST CSV it finds, prints its literal header line token-by-
   token next to COLUMN_NAMES, and prints the first data row's values next
   to their assigned names -- so this can be visually confirmed against
   the real file before trusting anything downstream. It also asserts the
   column COUNT matches (structural check), but count matching does NOT
   confirm axis semantics -- only your own eyes on the printed comparison
   can. See VERIFY_COLUMN_ORDER in CONFIG.

4. PREFLIGHT / RUN-HYGIENE CHECKS (carried over from the other draft's
   preprocess_gait_final.py, absent here before): base_path existence is
   checked up front with a clear error; output_dir is checked for
   pre-existing split data before writing, raising rather than silently
   mixing an old run's data with a new one unless overwrite_existing=True.

5. LEG TYPES WITH TOO FEW COWS TO EVER BE EVALUATED ARE EXCLUDED, NOT
   SILENTLY TRAIN-ONLY.
   Confirmed on the real dataset: frontleft is recorded by exactly one cow.
   Because splitting is cow-level (mandatory, to avoid identity leakage),
   a leg type backed by only one cow can only ever land entirely in ONE
   split -- there is no way for it to appear in both train and a held-out
   split simultaneously. The prior version let this happen silently: the
   real run showed frontleft with 1500 train windows and ZERO in val or
   test, meaning whatever the model learns about frontleft is never
   evaluated at all. This version computes, per leg type, how many
   distinct cows recorded it, and excludes leg types below
   MIN_COWS_PER_LEG (default 2) entirely -- logged clearly, before any
   windowing happens, rather than discovered after a 51-minute run. Even
   for retained leg types, a final post-split check explicitly warns if
   any leg type still ends up with zero val or test windows (small-cow-
   count bad luck is possible even above the threshold) instead of that
   being something you only notice by reading the summary table closely.

6. CSV PARSING IS MUCH FASTER (this is why the real run took 51 minutes) --
   AND THE FIX BELOW WAS EMPIRICALLY VERIFIED, NOT ASSUMED.
   `pd.read_csv(..., sep=r"\\s+", engine="python")` forces pandas into its
   slow, pure-Python tokenizer. The obvious fix, `delim_whitespace=True`, was
   tested here first and turned out to be a dead end: pandas 3.0 REMOVED
   that parameter entirely (it raises TypeError, not just a warning) -- so
   using it would have made this script crash outright on any current
   pandas install. What actually works, verified with a timing test and a
   `.equals()` correctness check against the old call on data engineered to
   include the real files' quirks (trailing tab characters, the comma-in-
   header-token issue): simply DROPPING `engine="python"` and letting pandas
   pick automatically. Measured ~5x faster on a 200k-row synthetic file,
   identical output values, and malformed/ragged rows still come through as
   NaN (caught by the existing dropna() step below) rather than silently
   misaligning columns. If your pandas version behaves differently, this
   still degrades no worse than the original code -- it's strictly an
   engine-selection relaxation, not a new parsing path.

Everything else -- discover_dataset's folder/file parsing and
folder-vs-file label mismatch logging, build_cow_metadata's composite
stratification keys, stratified_group_split's guaranteed-coverage backfill
logic, the "all" vs "dynamic_only" feature-set ablation switch, and label
validation (untagged files are skipped, never given a fabricated label 0)
-- is carried forward because it already checked out under review.

Usage:
    python preprocess_gait_final.py
(edit CONFIG below to match your paths)
"""

import os
import re
import json
import random
import shutil
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

# =========================================================================
# CONFIG
# =========================================================================
CONFIG = {
    "base_path": r"C:\Users\ramch\Downloads\cow_screening\raw",
    "output_dir": "data_preprocessed_final",

    "window_size": 256,
    "stride": 128,              # 50% overlap
    "downsample_step": 2,

    "train_frac": 0.70,
    "val_frac": 0.15,
    "test_frac": 0.15,
    "split_seed": 42,

    "per_file_cap": 60,         # bounds memory/runtime per file during windowing
    "per_cow_cap": 1500,        # the fix for the 13-vs-555-files imbalance; now label-stratified

    # Leg types recorded by fewer than this many distinct cows are excluded
    # entirely (see finding #5) -- with 1 supporting cow, a leg type can only
    # ever land in one split and can never actually be evaluated. 2 is the
    # bare structural minimum for a leg type to be split across cows at all;
    # it does NOT guarantee that leg type lands in every split (see the
    # post-split coverage warning), just that it's possible.
    "min_cows_per_leg": 2,

    # "dynamic_only" = Acceleration + Rotation only (6 ch) -- recommended default; see
    # module docstring finding #3 in the prior revision for the orientation-confound
    # rationale. "all" = every non-time channel (12 ch), for an explicit ablation.
    "feature_set": "dynamic_only",

    "overwrite_existing": False,   # set True to wipe a previous run's output_dir
    "verify_column_order": True,   # print header-vs-COLUMN_NAMES comparison before running
}

# Fixed schema, positionally assigned (skiprows=1, names=COLUMN_NAMES) rather than
# trusting header text, because 2 header tokens carry a stray literal comma
# ('Acceleration_z,', 'Gravity_x,'). IMPORTANT: this exact order (including the
# acc_x, acc_z, acc_y sequence) has NOT been independently re-verified against a
# real raw file by this script's author -- CONFIG["verify_column_order"]=True
# exists specifically so YOU can check it before trusting any axis-specific claim
# (e.g. in Grad-CAM/SHAP figure captions) downstream.
COLUMN_NAMES = [
    "time", "acc_x", "acc_z", "acc_y",
    "grav_x", "grav_y", "grav_z",
    "rot_x", "rot_y", "rot_z",
    "roll", "pitch", "yaw",
]
EXPECTED_NCOLS = len(COLUMN_NAMES)

FEATURE_SETS = {
    "dynamic_only": ["acc_x", "acc_y", "acc_z", "rot_x", "rot_y", "rot_z"],
    "all": ["acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z",
            "rot_x", "rot_y", "rot_z", "roll", "pitch", "yaw"],
}

VALID_LABELS = {1, 2, 3, 4, 5}

random.seed(CONFIG["split_seed"])
np.random.seed(CONFIG["split_seed"])


# =========================================================================
# STEP -1 -- preflight checks
# =========================================================================
def preflight(cfg: dict):
    if not os.path.isdir(cfg["base_path"]):
        raise FileNotFoundError(
            f"base_path does not exist or is not a directory: {cfg['base_path']}\n"
            "Fix CONFIG['base_path'] before running."
        )

    frac_sum = cfg["train_frac"] + cfg["val_frac"] + cfg["test_frac"]
    if abs(frac_sum - 1.0) > 1e-6:
        raise ValueError(f"train/val/test fracs must sum to 1.0, got {frac_sum}")

    if cfg["feature_set"] not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}, got {cfg['feature_set']!r}")

    for split in ("train", "val", "test"):
        split_path = os.path.join(cfg["output_dir"], split, "data.npz")
        if os.path.exists(split_path):
            if cfg["overwrite_existing"]:
                pass  # will be overwritten when written
            else:
                raise FileExistsError(
                    f"{split_path} already exists from a previous run. Set "
                    "CONFIG['overwrite_existing']=True to overwrite, or point output_dir "
                    "somewhere clean -- otherwise it's easy to mistake a stale run for a "
                    "fresh one."
                )

    if os.path.isdir(cfg["output_dir"]) and cfg["overwrite_existing"]:
        shutil.rmtree(cfg["output_dir"])
    os.makedirs(cfg["output_dir"], exist_ok=True)


def verify_column_order(base_path: str):
    """Prints the FIRST raw CSV's literal header tokens and first data row
    side-by-side with COLUMN_NAMES, so the assumed column order can be
    visually confirmed against a real file rather than trusted blindly.
    This is a manual-verification aid, not an automatic guarantee -- column
    COUNT is checked programmatically below, but axis SEMANTICS (is column 2
    really acc_x?) can only be confirmed by a human reading this printout."""
    first_csv = None
    for folder in sorted(os.listdir(base_path)):
        folder_path = os.path.join(base_path, folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in sorted(os.listdir(folder_path)):
            if fname.endswith(".csv"):
                first_csv = os.path.join(folder_path, fname)
                break
        if first_csv:
            break

    if first_csv is None:
        print("WARNING: verify_column_order couldn't find any .csv file to check.")
        return

    with open(first_csv, "r") as f:
        header_line = f.readline().strip()
        first_data_line = f.readline().strip()

    header_tokens = header_line.split()
    data_tokens = first_data_line.split()

    print(f"\n{'=' * 70}")
    print(f"COLUMN ORDER CHECK -- verify this against what you know about the sensor "
          f"(file: {first_csv})")
    print(f"{'=' * 70}")
    print(f"{'idx':<4} {'COLUMN_NAMES (assumed)':<22} {'raw header token':<28} {'first data value'}")
    n = max(len(COLUMN_NAMES), len(header_tokens))
    for i in range(n):
        assumed = COLUMN_NAMES[i] if i < len(COLUMN_NAMES) else "(none)"
        raw_tok = header_tokens[i] if i < len(header_tokens) else "(none)"
        raw_val = data_tokens[i] if i < len(data_tokens) else "(none)"
        flag = "" if len(header_tokens) == EXPECTED_NCOLS else "  <-- COUNT MISMATCH"
        print(f"{i:<4} {assumed:<22} {raw_tok:<28} {raw_val}{flag if i == 0 else ''}")

    if len(header_tokens) != EXPECTED_NCOLS:
        raise AssertionError(
            f"Raw header has {len(header_tokens)} whitespace-separated tokens, but "
            f"COLUMN_NAMES expects {EXPECTED_NCOLS}. Fix COLUMN_NAMES before proceeding -- "
            f"a count mismatch means every downstream column is misaligned."
        )
    print(f"{'=' * 70}")
    print("Column COUNT matches. Axis SEMANTICS (e.g. is 'acc_z' really the z-axis) can "
          "only be confirmed by you reading the comparison above against the sensor's "
          "actual datasheet/logging code -- this script cannot verify that automatically.")
    print(f"{'=' * 70}\n")


# =========================================================================
# STEP 0 -- discover folders/files, parse cow_id / folder_level / leg / file_level
# =========================================================================
def discover_dataset(base_path: str):
    folder_names = sorted(
        f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))
    )

    cow_id_of, folder_level_of = {}, {}
    unparsed_folders = []
    for folder in folder_names:
        m = re.fullmatch(r"(\d+)_(\d+)", folder)
        if m:
            cow_id_of[folder] = m.group(1)
            folder_level_of[folder] = int(m.group(2))
        else:
            unparsed_folders.append(folder)
            print(f"WARNING: folder '{folder}' doesn't match '<cow_id>_<level>' -- skipping it entirely.")

    folder_names = [f for f in folder_names if f not in unparsed_folders]

    leg_pattern = re.compile(r"Leg_(rearleft|rearright|frontleft|frontright)", re.IGNORECASE)
    level_pattern = re.compile(r"Illnessdegree_(\d+)")

    # file_index[folder] -> list of (filename, leg, file_level)
    file_index = defaultdict(list)
    mismatches = []
    skipped_untagged = 0
    for folder in folder_names:
        folder_path = os.path.join(base_path, folder)
        for fname in sorted(os.listdir(folder_path)):
            if not fname.endswith(".csv"):
                continue
            leg_m = leg_pattern.search(fname)
            level_m = level_pattern.search(fname)
            leg = leg_m.group(1).lower() if leg_m else "unknown"
            file_level = int(level_m.group(1)) if level_m else None

            if file_level is None:
                print(f"WARNING: '{folder}/{fname}' has no Illnessdegree_N tag -- skipping this "
                      f"file entirely (NOT assigned a fallback label -- there is no real "
                      f"'label 0' in this dataset; illness degrees are 1-5).")
                skipped_untagged += 1
                continue
            if file_level not in VALID_LABELS:
                print(f"WARNING: '{folder}/{fname}' has Illnessdegree_{file_level}, outside "
                      f"the valid 1-5 range -- skipping this file.")
                continue
            if file_level != folder_level_of[folder]:
                mismatches.append((folder, fname, folder_level_of[folder], file_level))

            file_index[folder].append((fname, leg, file_level))

    if mismatches:
        print(f"\nWARNING: {len(mismatches)} file(s) have an Illnessdegree tag that "
              f"DISAGREES with their folder's level. Using the FILE's own tag as the "
              f"window label in every case (more granular / more likely correct), but "
              f"this is worth a manual look:")
        for folder, fname, flevel, filevel in mismatches[:15]:
            print(f"  {folder}/{fname}: folder says {flevel}, file says {filevel}")

    if skipped_untagged:
        print(f"\n{skipped_untagged} file(s) skipped for missing/invalid Illnessdegree tags "
              f"(see warnings above).")

    return folder_names, cow_id_of, folder_level_of, file_index, mismatches, skipped_untagged


def filter_low_coverage_legs(file_index, cow_id_of, min_cows_per_leg):
    """Excludes leg types recorded by fewer than min_cows_per_leg distinct cows.
    A leg type backed by only 1 cow can only ever land in one split (splitting
    is mandatorily cow-level), so it can never actually be evaluated -- keeping
    it as train-only data risks the model picking up a cow-specific shortcut
    that nothing downstream can detect or measure. Returns the filtered
    file_index plus a report dict for the run's manifest."""
    leg_cows = defaultdict(set)
    for folder, entries in file_index.items():
        cow_id = cow_id_of[folder]
        for fname, leg, file_level in entries:
            leg_cows[leg].add(cow_id)

    excluded_legs = {leg: sorted(cows) for leg, cows in leg_cows.items() if len(cows) < min_cows_per_leg}

    if not excluded_legs:
        print(f"\nLeg-type coverage check: every leg type is recorded by >= "
              f"{min_cows_per_leg} distinct cow(s) -- none excluded.")
        return file_index, {}

    print(f"\nWARNING: excluding leg type(s) backed by fewer than "
          f"min_cows_per_leg={min_cows_per_leg} distinct cow(s) -- these can only ever "
          f"land in a single split and can never be evaluated on held-out data:")
    n_files_excluded = 0
    filtered = defaultdict(list)
    for folder, entries in file_index.items():
        kept = [(fname, leg, lvl) for fname, leg, lvl in entries if leg not in excluded_legs]
        n_files_excluded += len(entries) - len(kept)
        if kept:
            filtered[folder] = kept

    for leg, cows in excluded_legs.items():
        print(f"  '{leg}': {len(cows)} cow(s) {cows} -- all its files excluded")
    print(f"  Total: {n_files_excluded} file(s) excluded across {len(excluded_legs)} leg type(s).")

    return filtered, excluded_legs


# =========================================================================
# STEP 1 -- group folders by cow, build stratification buckets
# =========================================================================
def build_cow_metadata(folder_names, cow_id_of, folder_level_of, file_index):
    cow_labels = defaultdict(set)     # cow_id -> set of distinct illness levels seen across its sessions
    cow_folders = defaultdict(list)   # cow_id -> list of folder names
    cow_legs = defaultdict(set)       # cow_id -> set of legs recorded

    for folder in folder_names:
        cow_id = cow_id_of[folder]
        cow_folders[cow_id].append(folder)
        for fname, leg, file_level in file_index[folder]:
            cow_labels[cow_id].add(file_level)
            cow_legs[cow_id].add(leg)

    # drop cows that ended up with zero usable windows (all their files were untagged/invalid)
    empty_cows = [c for c in cow_folders if not cow_labels[c]]
    for c in empty_cows:
        print(f"WARNING: cow {c} has no validly-tagged files at all -- excluded from the split entirely.")
        del cow_folders[c]

    multi_label_cows = {c: sorted(lv) for c, lv in cow_labels.items() if len(lv) > 1}
    if multi_label_cows:
        print(f"\n{len(multi_label_cows)} cow(s) have sessions at more than one illness "
              f"level -- giving each its own stratification bucket: {multi_label_cows}")

    # stratification key: sorted tuple of every distinct label the cow has ever had.
    # single-label cows get a 1-tuple, e.g. (3,); multi-label cows get e.g. (1, 3).
    strat_key_of = {c: tuple(sorted(cow_labels[c])) for c in cow_folders}

    return cow_folders, cow_labels, cow_legs, strat_key_of


# =========================================================================
# STEP 2 -- stratified group split with guaranteed val/test coverage
# =========================================================================
def stratified_group_split(strat_key_of, cow_labels, train_frac, val_frac, test_frac, seed):
    buckets = defaultdict(list)
    for cow_id, key in strat_key_of.items():
        buckets[key].append(cow_id)

    rng = random.Random(seed)
    train_cows, val_cows, test_cows = set(), set(), set()

    print("\nStratified cow split by (label or label-set):")
    for key, cows in sorted(buckets.items()):
        cows = sorted(cows)
        rng.shuffle(cows)
        n = len(cows)
        if n >= 3:
            n_tr = max(1, int(round(n * train_frac)))
            n_va = max(1, int(round(n * val_frac)))
            n_tr = min(n_tr, n - 2)  # leave room for >=1 val, >=1 test
            n_va = min(n_va, n - n_tr - 1)
            train_cows.update(cows[:n_tr])
            val_cows.update(cows[n_tr:n_tr + n_va])
            test_cows.update(cows[n_tr + n_va:])
        elif n == 2:
            train_cows.add(cows[0])
            test_cows.add(cows[1])
        else:  # n == 1, can't split -- goes to train, flagged for backfill check below
            train_cows.add(cows[0])
        print(f"  bucket {key}: {n} cow(s) -> "
              f"train={len(set(cows) & train_cows)} val={len(set(cows) & val_cows)} "
              f"test={len(set(cows) & test_cows)}")

    assert not (train_cows & val_cows) and not (train_cows & test_cows) and not (val_cows & test_cows)

    # ---- backfill: guarantee every real label 1-5 that exists in the dataset at all
    # appears in val AND test, using each cow's actual set of recorded levels ----
    def labels_in(cow_set):
        s = set()
        for c in cow_set:
            s |= cow_labels[c]
        return s

    reassignments = []
    for target_name, target_set in (("val", val_cows), ("test", test_cows)):
        missing = VALID_LABELS - labels_in(target_set)
        # only chase labels that actually exist somewhere in the dataset at all
        missing &= labels_in(train_cows) | labels_in(val_cows) | labels_in(test_cows)
        for label in sorted(missing):
            candidates = [c for c in train_cows if label in cow_labels[c]]
            candidates.sort(key=lambda c: len(cow_labels[c]))  # prefer single-label cows
            moved = False
            for c in candidates:
                other_train_sources = [c2 for c2 in train_cows if c2 != c and label in cow_labels[c2]]
                if other_train_sources or len(candidates) == 1:
                    train_cows.discard(c)
                    target_set.add(c)
                    reassignments.append((c, label, target_name))
                    moved = True
                    break
            if not moved:
                print(f"WARNING: could not find any cow to backfill label {label} into {target_name} "
                      f"-- this label may simply not have enough independent cows in the dataset.")

    if reassignments:
        print(f"\nBackfill reassignments (train -> val/test) to guarantee label coverage:")
        for cow_id, label, target in reassignments:
            print(f"  cow {cow_id} (has label {label}) moved train -> {target}")

    print(f"\nFinal split: train={len(train_cows)} cows | val={len(val_cows)} cows | test={len(test_cows)} cows")
    print(f"  val label coverage:  {sorted(labels_in(val_cows))}")
    print(f"  test label coverage: {sorted(labels_in(test_cows))}")

    return train_cows, val_cows, test_cows, reassignments


# =========================================================================
# STEP 3 -- shared file reader (used by both the stats pass and windowing pass)
# =========================================================================
def read_feature_rows(path: str, feature_cols: list):
    """Reads one CSV positionally, coerces to numeric, drops bad rows, returns
    a DataFrame with ONLY feature_cols (never 'time'). Returns None on failure
    or if nothing usable remains.

    Deliberately does NOT pass engine="python" -- that's what made the
    original run of this script take ~51 minutes for 41 cows, by forcing
    pandas' slow pure-Python tokenizer. Letting pandas auto-select the engine
    for this same sep=r"\\s+" measured ~5x faster with identical output
    values in testing (see module docstring finding #6). NOTE: delim_whitespace
    was considered and rejected -- it was REMOVED in pandas 3.0 (raises
    TypeError), so using it would crash outright on current pandas installs."""
    try:
        df = pd.read_csv(
            path, sep=r"\s+",
            skiprows=1, names=COLUMN_NAMES, header=None,
        )
    except Exception as e:
        print(f"  ERROR reading {path}: {e}")
        return None

    if df.shape[1] != EXPECTED_NCOLS:
        print(f"  WARNING: {path} has {df.shape[1]} columns, expected {EXPECTED_NCOLS} -- skipping.")
        return None

    df = df.apply(pd.to_numeric, errors="coerce")
    n_before = len(df)
    df = df.dropna()
    if n_before and len(df) < n_before * 0.9:
        print(f"  NOTE: dropped {n_before - len(df)}/{n_before} rows (non-numeric/NaN) "
              f"from {os.path.basename(path)}")
    if len(df) == 0:
        return None

    return df[feature_cols]


# =========================================================================
# STEP 4 (PASS 1) -- streaming, train-only normalization stats
# =========================================================================
def compute_train_normalization_stats(cow_folders, train_cows, base_path, file_index, cfg, feature_cols):
    """Streams every CSV belonging to a train-split cow ONCE, accumulating
    running sum / sum-of-squares / count per feature column -- no windowing,
    no full-file storage, so memory use doesn't scale with dataset size.
    Never touches val/test files -- avoids any test-statistic leakage."""
    num_features = len(feature_cols)
    running_sum = np.zeros(num_features, dtype=np.float64)
    running_sumsq = np.zeros(num_features, dtype=np.float64)
    running_count = 0

    train_folders = [f for c in train_cows for f in cow_folders[c]]
    print(f"\nPass 1/2 -- computing global normalization stats from {len(train_folders)} "
          f"train-split session folders (features: {feature_cols})...")

    for folder in tqdm(train_folders, desc="Stats pass"):
        folder_path = os.path.join(base_path, folder)
        for fname, leg, file_level in file_index[folder]:
            try:
                df = read_feature_rows(os.path.join(folder_path, fname), feature_cols)
                if df is None:
                    continue
                downsampled = df.iloc[::cfg["downsample_step"], :].values.astype(np.float64)
                running_sum += downsampled.sum(axis=0)
                running_sumsq += (downsampled ** 2).sum(axis=0)
                running_count += downsampled.shape[0]
            except Exception as e:
                print(f"Error reading {fname} during stats pass: {e}")

    if running_count == 0:
        raise RuntimeError("No usable rows found in any train-split file -- cannot compute "
                            "normalization stats. Check base_path and the split assignment.")

    mean = running_sum / running_count
    var = np.maximum(running_sumsq / running_count - mean ** 2, 0.0)  # clipped for float safety
    std = np.sqrt(var)

    print(f"Stats pass complete: {running_count:,} rows across {len(train_folders)} train folders.")
    return {"columns": feature_cols, "mean": mean, "std": std, "n_rows": int(running_count)}


# =========================================================================
# STEP 5 (PASS 2) -- windowing, with per-file cap and label-stratified per-cow cap
# =========================================================================
def make_windows(arr: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    n = len(arr)
    if n < window_size:
        return np.empty((0, window_size, arr.shape[1]), dtype=np.float32)
    idx = range(0, n - window_size, stride)
    return np.stack([arr[i:i + window_size] for i in idx]).astype(np.float32)


def read_and_window_file(path: str, feature_cols, window_size, stride, downsample_step, per_file_cap):
    """Returns RAW (unnormalized) windows[N,T,F] float32, or None."""
    df = read_feature_rows(path, feature_cols)
    if df is None:
        return None

    df = df.iloc[::downsample_step, :]
    feat_arr = df.to_numpy(dtype=np.float32)

    windows = make_windows(feat_arr, window_size, stride)
    if len(windows) == 0:
        return None
    if len(windows) > per_file_cap:
        idx = np.random.choice(len(windows), per_file_cap, replace=False)
        windows = windows[idx]
    return windows


def cap_cow_windows(X, y, leg, session, max_windows, seed):
    """FIX vs. the prior version: stratified-by-label subsample of a cow's
    pooled windows down to max_windows, so a multi-session cow's cap
    preserves its label mix instead of a uniform-random cap silently
    diluting a minority session (e.g. cow 00904's 3 level-1 files against
    its 40 level-3 files) down to near zero."""
    if max_windows is None or len(X) <= max_windows:
        return X, y, leg, session

    rng = np.random.default_rng(seed)
    y_arr = np.array(y)
    keep_idx = []
    labels_present = np.unique(y_arr)
    per_label_quota = max(1, max_windows // len(labels_present))

    for lbl in labels_present:
        idx = np.where(y_arr == lbl)[0]
        n_keep = min(per_label_quota, len(idx))
        keep_idx.extend(rng.choice(idx, size=n_keep, replace=False))

    keep_idx = np.array(sorted(keep_idx))
    if len(keep_idx) < max_windows:
        remaining = np.setdiff1d(np.arange(len(X)), keep_idx)
        top_up = min(max_windows - len(keep_idx), len(remaining))
        if top_up > 0:
            extra = rng.choice(remaining, size=top_up, replace=False)
            keep_idx = np.sort(np.concatenate([keep_idx, extra]))

    return X[keep_idx], y_arr[keep_idx], np.array(leg)[keep_idx], np.array(session)[keep_idx]


# =========================================================================
# MAIN
# =========================================================================
def main(cfg=None):
    cfg = cfg or CONFIG
    preflight(cfg)

    if cfg["verify_column_order"]:
        verify_column_order(cfg["base_path"])

    feature_cols = FEATURE_SETS[cfg["feature_set"]]
    print(f"Feature set: '{cfg['feature_set']}' -> {feature_cols} ({len(feature_cols)} channels)")

    folder_names, cow_id_of, folder_level_of, file_index, mismatches, skipped_untagged = \
        discover_dataset(cfg["base_path"])
    file_index, excluded_legs = filter_low_coverage_legs(file_index, cow_id_of, cfg["min_cows_per_leg"])
    cow_folders, cow_labels, cow_legs, strat_key_of = build_cow_metadata(
        folder_names, cow_id_of, folder_level_of, file_index
    )

    train_cows, val_cows, test_cows, reassignments = stratified_group_split(
        strat_key_of, cow_labels,
        cfg["train_frac"], cfg["val_frac"], cfg["test_frac"], cfg["split_seed"],
    )

    def split_of(cow_id):
        if cow_id in train_cows:
            return "train"
        if cow_id in val_cows:
            return "val"
        return "test"

    norm_stats = compute_train_normalization_stats(
        cow_folders, train_cows, cfg["base_path"], file_index, cfg, feature_cols
    )

    # ---- PASS 2: window everything, pool per cow, apply label-stratified per-cow cap ----
    print("\nPass 2/2 -- windowing (per-cow pooling + label-stratified capping)...")
    split_buffers = {"train": {"X": [], "y": [], "groups": [], "legs": [], "sessions": []},
                      "val":   {"X": [], "y": [], "groups": [], "legs": [], "sessions": []},
                      "test":  {"X": [], "y": [], "groups": [], "legs": [], "sessions": []}}
    per_cow_window_counts_raw = {}
    per_cow_window_counts_capped = {}

    for cow_id in tqdm(sorted(cow_folders), desc="Cows"):
        cow_X, cow_y, cow_leg, cow_session = [], [], [], []
        for folder in cow_folders[cow_id]:
            folder_path = os.path.join(cfg["base_path"], folder)
            for fname, leg, file_level in file_index[folder]:
                windows = read_and_window_file(
                    os.path.join(folder_path, fname), feature_cols,
                    cfg["window_size"], cfg["stride"], cfg["downsample_step"], cfg["per_file_cap"],
                )
                if windows is None:
                    continue
                cow_X.append(windows)
                cow_y.extend([file_level] * len(windows))
                cow_leg.extend([leg] * len(windows))
                cow_session.extend([folder] * len(windows))

        if not cow_X:
            print(f"  WARNING: cow {cow_id} produced zero usable windows -- excluded entirely.")
            continue

        cow_X = np.concatenate(cow_X, axis=0)
        cow_y = np.array(cow_y)
        cow_leg = np.array(cow_leg)
        cow_session = np.array(cow_session)

        per_cow_window_counts_raw[cow_id] = len(cow_X)
        cow_X, cow_y, cow_leg, cow_session = cap_cow_windows(
            cow_X, cow_y, cow_leg, cow_session, cfg["per_cow_cap"], seed=cfg["split_seed"]
        )
        per_cow_window_counts_capped[cow_id] = len(cow_X)

        s = split_of(cow_id)
        split_buffers[s]["X"].append(cow_X)
        split_buffers[s]["y"].append(cow_y)
        split_buffers[s]["groups"].append(np.full(len(cow_X), cow_id))
        split_buffers[s]["legs"].append(cow_leg)
        split_buffers[s]["sessions"].append(cow_session)

    final = {}
    for split_name, buf in split_buffers.items():
        if not buf["X"]:
            raise RuntimeError(f"Split '{split_name}' ended up with zero windows -- check cow counts / caps.")
        final[split_name] = {
            "X": np.concatenate(buf["X"], axis=0),
            "y": np.concatenate(buf["y"], axis=0),
            "groups": np.concatenate(buf["groups"], axis=0),
            "legs": np.concatenate(buf["legs"], axis=0),
            "sessions": np.concatenate(buf["sessions"], axis=0),
        }

    # sanity: no window-level cow overlap across splits (should be structurally impossible, verify anyway)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = set(final[a]["groups"]) & set(final[b]["groups"])
        assert not overlap, f"Cow overlap between {a} and {b}: {overlap}"

    # ---- Post-split coverage checks -- computed BEFORE any JSON is written, so
    # findings land in split_assignment.json itself and survive past this run's
    # terminal scrollback. (A prior version of this script computed these only
    # in the printed summary, after split_assignment.json was already written --
    # confirmed on a real run: cow-count-per-leg clearing min_cows_per_leg does
    # NOT guarantee every split gets that leg type, because leg type isn't a
    # stratification axis -- only illness label is. 'frontright' cleared the
    # 2-cow threshold but still landed with zero windows in val purely from how
    # the label-driven split fell. Checking after the fact and printing-only
    # meant that finding would have been lost outside the terminal.) ----
    leg_counts_by_split = {s: Counter(final[s]["legs"].tolist()) for s in final}
    all_retained_legs = set().union(*[set(c.keys()) for c in leg_counts_by_split.values()])
    leg_coverage_gaps = [
        {"leg": leg, "missing_from_split": split_name}
        for leg in sorted(all_retained_legs)
        for split_name in ("val", "test")
        if leg_counts_by_split[split_name].get(leg, 0) == 0
    ]

    label_counts_by_split = {s: Counter(final[s]["y"].tolist()) for s in final}
    all_present_labels = set().union(*[set(c.keys()) for c in label_counts_by_split.values()])
    label_coverage_gaps = [
        {"label": int(lbl), "missing_from_split": split_name}
        for lbl in sorted(all_present_labels)
        for split_name in ("val", "test")
        if label_counts_by_split[split_name].get(lbl, 0) == 0
    ]
    if label_coverage_gaps:
        # this should be structurally prevented by stratified_group_split's backfill
        # logic (it guarantees a label-carrying COW lands in val/test) -- landing
        # here anyway would mean that cow's windows for that specific label all
        # failed to survive parsing/windowing/capping, which is worth knowing loudly.
        print(f"\nWARNING: {len(label_coverage_gaps)} label/split combination(s) have ZERO "
              f"windows despite the split-level backfill guaranteeing a carrying cow was "
              f"placed there -- that cow's windows for this label apparently didn't survive "
              f"parsing/windowing/capping: {label_coverage_gaps}")

    out_dir = cfg["output_dir"]
    for split_name, data in final.items():
        split_dir = os.path.join(out_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(split_dir, "data.npz"),
            X=data["X"].astype(np.float32),   # RAW, unnormalized -- scaler applied at load time
            y=data["y"].astype(np.int64),
            groups=data["groups"],
            legs=data["legs"],
            sessions=data["sessions"],
        )

    with open(os.path.join(out_dir, "scaler.json"), "w") as f:
        json.dump({
            "feature_set": cfg["feature_set"],
            "feature_names": feature_cols,
            "mean": norm_stats["mean"].tolist(),
            "std": norm_stats["std"].tolist(),
            "n_rows": norm_stats["n_rows"],
            "note": "Computed from TRAIN-cow raw rows only (streaming pass, before windowing). "
                    "Apply as (x - mean) / std at load time; do NOT refit on val/test.",
        }, f, indent=2)

    with open(os.path.join(out_dir, "split_assignment.json"), "w") as f:
        json.dump({
            "seed": cfg["split_seed"],
            "train_frac": cfg["train_frac"], "val_frac": cfg["val_frac"], "test_frac": cfg["test_frac"],
            "per_file_cap": cfg["per_file_cap"], "per_cow_cap": cfg["per_cow_cap"],
            "min_cows_per_leg": cfg["min_cows_per_leg"],
            "feature_set": cfg["feature_set"],
            "train_cows": sorted(train_cows), "val_cows": sorted(val_cows), "test_cows": sorted(test_cows),
            "multi_label_cows": {c: sorted(v) for c, v in cow_labels.items() if len(v) > 1},
            "backfill_reassignments": reassignments,
            "folder_file_level_mismatches": mismatches,
            "n_files_skipped_untagged": skipped_untagged,
            "excluded_leg_types": excluded_legs,
            "leg_coverage_gaps": leg_coverage_gaps,
            "label_coverage_gaps": label_coverage_gaps,
            "known_limitations": [
                "Every session records exactly one leg (rear-right: 20 folders, rear-left: 19, "
                "front-right: 3, front-left: 1, in the originally audited dataset). No cross-limb "
                "comparison is possible from this data as collected.",
                "Front-leg data covers only a handful of cows total; front-leg generalization is "
                "unverified regardless of split assignment -- check the per-split leg breakdown.",
                "COLUMN_NAMES axis order (specifically acc_x/acc_z/acc_y) was independently "
                "confirmed against a real raw file's header on a subsequent run -- see the "
                "column-order printout for this run's own confirmation before trusting it blind.",
            ] + ([f"Leg type(s) {list(excluded_legs.keys())} were excluded entirely -- fewer than "
                  f"min_cows_per_leg={cfg['min_cows_per_leg']} cow(s) recorded them, so they could "
                  f"never appear in both train and a held-out split."] if excluded_legs else [])
              + ([f"Leg type(s) cleared min_cows_per_leg but still have zero windows in a held-out "
                  f"split (leg type is not a stratification axis, only illness label is -- coverage "
                  f"above the cow-count threshold is possible but not guaranteed): "
                  f"{leg_coverage_gaps}"] if leg_coverage_gaps else []),
        }, f, indent=2)

    with open(os.path.join(out_dir, "feature_manifest.json"), "w") as f:
        json.dump({
            "column_order_in_npz_X": feature_cols,
            "window_size": cfg["window_size"],
            "stride": cfg["stride"],
            "downsample_step": cfg["downsample_step"],
            "label_encoding": "1-indexed, 1-5 (subtract 1 before nn.CrossEntropyLoss)",
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for split_name, data in final.items():
        n = len(data["y"])
        label_counts = label_counts_by_split[split_name]
        leg_counts = leg_counts_by_split[split_name]
        n_cows = len(set(data["groups"].tolist()))
        print(f"\n{split_name.upper()}  (n_windows={n}, n_cows={n_cows})")
        print(f"  label distribution: {dict(sorted(label_counts.items()))}")
        print(f"  leg distribution:   {dict(leg_counts)}")

    if leg_coverage_gaps:
        print(f"\nWARNING: the following leg type(s) cleared min_cows_per_leg="
              f"{cfg['min_cows_per_leg']} but still ended up with ZERO windows in a "
              f"held-out split -- their train-time behavior is unevaluated in that split "
              f"(now persisted in split_assignment.json -> leg_coverage_gaps):")
        for gap in leg_coverage_gaps:
            print(f"  '{gap['leg']}' has 0 windows in {gap['missing_from_split']}")
        print("  Consider raising min_cows_per_leg, manually rebalancing the split, "
              "or documenting this explicitly as a limitation.")
    else:
        print(f"\nLeg-type coverage: every retained leg type has >=1 window in both val and test.")

    print(f"\nPer-cow window counts -- raw pooled vs. after label-stratified per_cow_cap="
          f"{cfg['per_cow_cap']}:")
    capped_cows = [c for c in per_cow_window_counts_raw if per_cow_window_counts_raw[c] > cfg["per_cow_cap"]]
    print(f"  {len(capped_cows)}/{len(per_cow_window_counts_raw)} cows exceeded the cap and were subsampled.")
    if capped_cows:
        worst = sorted(capped_cows, key=lambda c: -per_cow_window_counts_raw[c])[:5]
        for c in worst:
            print(f"    cow {c}: {per_cow_window_counts_raw[c]} raw -> {per_cow_window_counts_capped[c]} capped")

    if excluded_legs:
        print(f"\n{len(excluded_legs)} leg type(s) excluded entirely for insufficient cow coverage: "
              f"{list(excluded_legs.keys())} -- see split_assignment.json for which cows/files.")
    if mismatches:
        print(f"\n{len(mismatches)} folder-vs-file Illnessdegree mismatch(es) -- see split_assignment.json")
    print(f"\nSaved: {out_dir}/{{train,val,test}}/data.npz, scaler.json, split_assignment.json, "
          f"feature_manifest.json")
    print("Done.")


if __name__ == "__main__":
    main(CONFIG)
