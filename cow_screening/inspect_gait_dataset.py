"""
Dataset structure/content inspector for CowScreeningDB (gait sensor CSVs).

WHY THIS EXISTS
----------------
Before writing a "guaranteed optimal" preprocessing script, we need ground
truth on things the current pipeline currently ASSUMES rather than verifies:

  1. Does every session folder contain ONE file, or MULTIPLE files
     (e.g. one per leg/sensor)? This determines whether a "window" can ever
     see synchronized cross-limb signal, or only one limb at a time.
  2. Is the column count/schema identical across every file, or does it
     vary (extra/missing sensor channels, extra label columns)?
  3. What delimiter/encoding does each file actually use?
  4. What is the real range of the "Illnessdegree_N" tag -- 0-indexed or
     1-indexed, and does every file have one?
  5. How many session folders does each cow have, and do illness labels
     ever differ across a single cow's sessions?
  6. Are there any folders/files that don't match the expected
     "<cow_id>_<level>" / "..._Illnessdegree_N..." naming patterns?

Run this locally (same machine as CowScreeningDB), NOT in Colab -- it
doesn't need torch/pandas-heavy processing, just os + csv + re.

OUTPUT
------
Writes a Markdown report to `dataset_report.md` in the current directory
and also prints a condensed version to stdout. The report is the input
Claude (or you) should read before finalizing a preprocessing script --
paste it back in rather than re-describing the dataset in prose.
"""

import os
import re
import csv
import sys
from collections import defaultdict, Counter

# =========================
# CONFIG -- edit this
# =========================
BASE_PATH = r"C:\Users\ramch\Downloads\cow_screening\raw"
REPORT_PATH = "dataset_report.md"
N_PREVIEW_ROWS = 5          # header + first N data rows to show per file type
MAX_SAMPLE_FILES_PER_TYPE = 3  # how many example files to fully preview per "file type"


# =========================
# HELPERS
# =========================
def sniff_delimiter(sample_text: str) -> str:
    """Best-effort delimiter guess, falls back to whitespace."""
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",\t; ")
        return repr(dialect.delimiter)
    except Exception:
        return "whitespace (regex \\s+)"


def read_raw_lines(path: str, n: int = 10, encoding_try=("utf-8", "latin-1")):
    """Read first n raw lines of a file, trying a couple encodings."""
    last_err = None
    for enc in encoding_try:
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                lines = []
                for _ in range(n):
                    line = f.readline()
                    if not line:
                        break
                    lines.append(line.rstrip("\n"))
                return lines, enc
        except Exception as e:
            last_err = e
            continue
    return [f"<< could not read file: {last_err} >>"], None


def classify_file_type(filename: str, folder: str) -> str:
    """
    Derive a "type" label for a file so we can group and sample instead of
    printing every single file. Strategy: strip the folder's cow_id/level
    prefix if present, strip any trailing Illnessdegree_N / .csv, and
    collapse digits so e.g. 'Leg_rearleft_03.csv' and 'Leg_rearleft_11.csv'
    are treated as the same type.
    """
    name = filename
    name = re.sub(r"Illnessdegree_\d+", "Illnessdegree_N", name)
    name = re.sub(r"\d+", "#", name)
    name = re.sub(r"#+", "#", name)
    return name


def parse_cow_id_and_level(folder_name: str):
    m = re.match(r"(\d+)_(\d+)", folder_name)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


def parse_illness_tag(filename: str):
    m = re.search(r"Illnessdegree_(\d+)", filename)
    return int(m.group(1)) if m else None


# =========================
# MAIN SCAN
# =========================
def main():
    if not os.path.isdir(BASE_PATH):
        print(f"ERROR: BASE_PATH does not exist or is not a directory: {BASE_PATH}")
        sys.exit(1)

    folder_names = sorted(
        f for f in os.listdir(BASE_PATH) if os.path.isdir(os.path.join(BASE_PATH, f))
    )

    report = []
    report.append(f"# Dataset structure report\n")
    report.append(f"Base path: `{BASE_PATH}`\n")
    report.append(f"Session folders found: **{len(folder_names)}**\n")

    # --- folder naming pattern check ---
    unparsed_folders = []
    cow_ids = {}
    cow_folder_counts = defaultdict(int)
    cow_levels = defaultdict(list)
    for folder in folder_names:
        cow_id, level = parse_cow_id_and_level(folder)
        if cow_id is None:
            unparsed_folders.append(folder)
        else:
            cow_ids[folder] = cow_id
            cow_folder_counts[cow_id] += 1
            cow_levels[cow_id].append(level)

    unique_cows = sorted(cow_folder_counts)
    report.append(f"Unique cow IDs parsed: **{len(unique_cows)}**\n")
    if unparsed_folders:
        report.append(
            f"\n**WARNING:** {len(unparsed_folders)} folder(s) did not match "
            f"`<cow_id>_<level>` naming: {unparsed_folders[:20]}"
            f"{' ...' if len(unparsed_folders) > 20 else ''}\n"
        )

    # sessions-per-cow distribution
    sessions_per_cow = Counter(cow_folder_counts.values())
    report.append("\n## Sessions per cow\n")
    for n_sessions, n_cows in sorted(sessions_per_cow.items()):
        report.append(f"- {n_cows} cow(s) have {n_sessions} session folder(s)")
    multi_session_cows = {c: n for c, n in cow_folder_counts.items() if n > 1}
    if multi_session_cows:
        report.append(
            f"\n**NOTE:** {len(multi_session_cows)} cow(s) appear in more than one "
            f"session folder -- verify whether their illness level is stable across "
            f"sessions or changes (relevant to whether a cow can legitimately land in "
            f"two different label buckets):\n"
        )
        inconsistent = {c: lv for c, lv in cow_levels.items() if c in multi_session_cows and len(set(lv)) > 1}
        if inconsistent:
            report.append(f"  - **{len(inconsistent)} cow(s) have DIFFERENT levels across sessions:** "
                           f"{dict(list(inconsistent.items())[:15])}")
        else:
            report.append("  - All multi-session cows have a consistent level across sessions.")

    # --- per-folder file inventory ---
    report.append("\n## Files per session folder\n")
    files_per_folder_counts = Counter()
    all_files_by_type = defaultdict(list)  # type_label -> list of (folder, filename, full_path)
    ext_counter = Counter()
    illness_tag_counter = Counter()
    files_without_tag = []
    col_counts_by_type = defaultdict(Counter)  # type_label -> Counter of column counts seen
    header_variants_by_type = defaultdict(set)  # type_label -> set of header tuples seen

    for folder in folder_names:
        folder_path = os.path.join(BASE_PATH, folder)
        try:
            files = sorted(os.listdir(folder_path))
        except Exception as e:
            report.append(f"- **ERROR listing {folder}:** {e}")
            continue
        files = [f for f in files if os.path.isfile(os.path.join(folder_path, f))]
        files_per_folder_counts[len(files)] += 1

        for fname in files:
            ext_counter[os.path.splitext(fname)[1].lower()] += 1
            type_label = classify_file_type(fname, folder)
            full_path = os.path.join(folder_path, fname)
            all_files_by_type[type_label].append((folder, fname, full_path))

            tag = parse_illness_tag(fname)
            if tag is None:
                files_without_tag.append((folder, fname))
            else:
                illness_tag_counter[tag] += 1

    report.append("Files-per-folder distribution (folder count : how many folders have that many files):\n")
    for n_files, n_folders in sorted(files_per_folder_counts.items()):
        report.append(f"- {n_folders} folder(s) contain {n_files} file(s)")

    report.append(f"\nFile extensions seen: {dict(ext_counter)}\n")

    report.append("\n## Illnessdegree_N tag distribution (parsed from filenames)\n")
    for lvl in sorted(illness_tag_counter):
        report.append(f"- level {lvl}: {illness_tag_counter[lvl]} file(s)")
    if files_without_tag:
        report.append(
            f"\n**WARNING:** {len(files_without_tag)} file(s) had NO `Illnessdegree_N` tag "
            f"(these currently silently default to label 0 in preprocess_gait_corrected.py -- "
            f"verify this is intended, since it also collides with a real 'level 0' if one exists):\n"
        )
        for folder, fname in files_without_tag[:20]:
            report.append(f"  - {folder}/{fname}")
        if len(files_without_tag) > 20:
            report.append(f"  - ... and {len(files_without_tag) - 20} more")

    # --- file TYPE inventory + content preview ---
    report.append("\n## Distinct file types found (grouped by normalized filename pattern)\n")
    report.append(
        f"Found **{len(all_files_by_type)}** distinct file-type pattern(s) across the dataset. "
        f"For each, below is: how many instances exist, whether they all share the same folder "
        f"(i.e. is this one-file-per-session or one-file-per-leg/sensor-per-session), column-count "
        f"consistency, and a content preview of up to {MAX_SAMPLE_FILES_PER_TYPE} example instances.\n"
    )

    for type_label, instances in sorted(all_files_by_type.items(), key=lambda kv: -len(kv[1])):
        report.append(f"\n### Type: `{type_label}`  ({len(instances)} instance(s))\n")

        folders_with_this_type = set(inst[0] for inst in instances)
        report.append(f"- Appears in {len(folders_with_this_type)} of {len(folder_names)} session folders")

        # how many instances of this type per folder (1 = one file per session, >1 = multiple per session)
        per_folder_count = Counter()
        for folder, _, _ in instances:
            per_folder_count[folder] += 1
        multiplicity = Counter(per_folder_count.values())
        report.append(f"- Instances-per-folder for this type: {dict(multiplicity)} "
                       f"(count : how many folders have that many)")

        samples = instances[:MAX_SAMPLE_FILES_PER_TYPE]
        for folder, fname, full_path in samples:
            report.append(f"\n**Sample: `{folder}/{fname}`**\n")
            try:
                size_kb = os.path.getsize(full_path) / 1024
                report.append(f"- Size: {size_kb:.1f} KB")
            except Exception:
                pass

            lines, encoding_used = read_raw_lines(full_path, n=N_PREVIEW_ROWS + 1)
            report.append(f"- Encoding used to read: {encoding_used}")
            if lines:
                delim = sniff_delimiter("\n".join(lines[:3]))
                report.append(f"- Detected delimiter: {delim}")

                header = lines[0] if lines else ""
                data_rows = lines[1:N_PREVIEW_ROWS + 1]

                # crude column split for reporting purposes (whitespace-based, matches
                # the current preprocessing script's sep=r"\s+")
                header_cols = re.split(r"\s+", header.strip())
                col_counts_by_type[type_label][len(header_cols)] += 1
                header_variants_by_type[type_label].add(tuple(header_cols))

                report.append(f"- Column count (whitespace-split header): {len(header_cols)}")
                report.append(f"- Header: `{header_cols}`")
                report.append("- First rows:")
                report.append("```")
                report.append(header)
                for row in data_rows:
                    report.append(row)
                report.append("```")
            else:
                report.append("- (file appears empty)")

        # consistency check across ALL instances of this type (not just samples) -- header only, cheap
        report.append(f"\n**Column-count consistency check across all {len(instances)} instance(s) of this type:**")
        all_col_counts = Counter()
        bad_files = []
        for folder, fname, full_path in instances:
            lines, _ = read_raw_lines(full_path, n=1)
            if not lines:
                continue
            cols = re.split(r"\s+", lines[0].strip())
            all_col_counts[len(cols)] += 1
        if len(all_col_counts) == 1:
            report.append(f"- Consistent: every instance has {list(all_col_counts.keys())[0]} columns.")
        else:
            report.append(f"- **INCONSISTENT column counts found: {dict(all_col_counts)}** "
                           f"-- this WILL break naive concatenation into a single X array. "
                           f"Needs explicit handling (pad/drop/align columns by name, not position).")

    # --- summary of open questions the report answers / still leaves open ---
    report.append("\n## Key questions this report should answer\n")
    report.append("- [ ] Is there one file per session, or multiple (e.g. per leg/sensor)? "
                   "See 'Instances-per-folder for this type' above.")
    report.append("- [ ] If multiple files per session: do they share a common timestamp column "
                   "that would allow merging them into one synchronized multi-channel window, "
                   "or are they independent recordings?")
    report.append("- [ ] Is the Illnessdegree tag 0-indexed or 1-indexed, and is it present on every file?")
    report.append("- [ ] Do all files of the same type have the same column count/schema?")
    report.append("- [ ] Do any cows have inconsistent illness levels across sessions?")

    report_text = "\n".join(str(x) for x in report)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\n\nFull report written to: {os.path.abspath(REPORT_PATH)}")


if __name__ == "__main__":
    main()
