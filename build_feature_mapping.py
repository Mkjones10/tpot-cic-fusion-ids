#!/usr/bin/env python3
import os
import json
import numpy as np
import pandas as pd
import glob

# ============================================================
# PATHS
# ============================================================
BASE = os.path.dirname(os.path.abspath(__file__))

DIR_2017 = os.path.join(BASE, "CIC-IDS2017", "MachineLearningCVE")
DIR_2018 = os.path.join(BASE, "CIC-IDS2018")

OUT_DIR = os.path.join(BASE, "models_combined")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_FILE = os.path.join(OUT_DIR, "auto_feature_mapping.json")


# ============================================================
# HELPER — READ CSV SAFELY (numerics only)
# ============================================================
def load_numeric_cols(path):
    try:
        df = pd.read_csv(path, low_memory=False)
        df = df.select_dtypes(include=[np.number])
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        return set(df.columns)
    except Exception as e:
        print(f"[WARN] Failed reading {path}: {e}")
        return set()


# ============================================================
# MAIN BUILD STEP
# ============================================================
def main():
    print("\n==============================")
    print(" BUILDING CIC FEATURE MAPPING")
    print("==============================\n")

    # Find CSVs
    cic2017_paths = glob.glob(os.path.join(DIR_2017, "**", "*.csv"), recursive=True)
    cic2018_paths = glob.glob(os.path.join(DIR_2018, "**", "*.csv"), recursive=True)

    if not cic2017_paths:
        raise SystemExit("ERROR: No CIC-IDS2017 CSVs found.")
    if not cic2018_paths:
        raise SystemExit("ERROR: No CIC-IDS2018 CSVs found.")

    print(f"[FOUND] {len(cic2017_paths)} files in CIC-IDS2017")
    print(f"[FOUND] {len(cic2018_paths)} files in CIC-IDS2018\n")

    # Collect feature sets
    all_2017 = []
    all_2018 = []

    print("[STEP] Scanning 2017…")
    for path in cic2017_paths:
        cols = load_numeric_cols(path)
        if cols:
            all_2017.append(cols)

    print("[STEP] Scanning 2018…")
    for path in cic2018_paths:
        cols = load_numeric_cols(path)
        if cols:
            all_2018.append(cols)

    # intersection across all files
    if not all_2017 or not all_2018:
        raise SystemExit("ERROR: Missing numeric columns in dataset.")

    common_2017 = set.intersection(*all_2017)
    common_2018 = set.intersection(*all_2018)

    # intersection between years
    intersection = sorted(list(common_2017.intersection(common_2018)))

    print(f"[INFO] Total stable features: {len(intersection)}")

    if len(intersection) < 10:
        print("[WARN] Very few intersection features — may indicate bad CSV formats.")
        print("Still generating mapping…")

    # Build mapping dict: original_name -> engineered_name
    mapping = {}
    for col in intersection:
        clean = (
            col.replace(" ", "_")
               .replace("/", "_")
               .replace("-", "_")
               .replace("(", "")
               .replace(")", "")
               .replace(".", "_")
               .strip()
        )
        mapping[col] = clean

    # Save
    with open(OUT_FILE, "w") as f:
        json.dump(mapping, f, indent=4)

    print("\n=======================================")
    print(" FEATURE MAPPING SUCCESSFULLY CREATED ")
    print(f" Saved: {OUT_FILE}")
    print("=======================================\n")


if __name__ == "__main__":
    main()
