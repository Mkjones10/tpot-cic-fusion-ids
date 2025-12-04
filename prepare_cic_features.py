#!/usr/bin/env python3
import os
import json
import pandas as pd
import numpy as np
import glob

BASE = os.path.dirname(os.path.abspath(__file__))
MAPPING_PATH = os.path.join(BASE, "models_combined", "auto_feature_mapping.json")

OUT_BASE = os.path.join(BASE, "cic_aligned")
OUT_2017 = os.path.join(OUT_BASE, "2017")
OUT_2018 = os.path.join(OUT_BASE, "2018")

os.makedirs(OUT_2017, exist_ok=True)
os.makedirs(OUT_2018, exist_ok=True)

def load_mapping():
    if not os.path.exists(MAPPING_PATH):
        raise SystemExit("ERROR: auto_feature_mapping.json not found in models_combined/")
    with open(MAPPING_PATH, "r") as f:
        return json.load(f)

def align_one_csv(csv_path, mapping, out_path):
    print(f"[INFO] Processing: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()

    # Fix Label column if present
    if "Label" in df.columns:
        df["Label"] = (
            df["Label"].astype(str)
            .str.replace("−", "-", regex=False)
            .str.replace("–", "-", regex=False)
            .str.replace("—", "-", regex=False)
            .str.strip()
        )
        df = df[df["Label"].notna()]
        df = df[df["Label"].str.len() > 0]

    # Rename columns using mapping
    df = df.rename(columns=mapping)

    expected = list(mapping.values())

    # Keep only expected features + Label
    keep = expected + (["Label"] if "Label" in df.columns else [])
    df = df[[c for c in df.columns if c in keep]]

    # Add missing engineered features
    for feat in expected:
        if feat not in df.columns:
            df[feat] = 0.0

    # Coerce numerics
    for col in expected:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("float32")

    df.to_csv(out_path, index=False)
    print(f"[OK] Saved → {out_path}\n")

def main():
    print("\n==============================")
    print("  CIC DATASET AUTO-ALIGNMENT")
    print("==============================\n")

    mapping = load_mapping()

    cic2017_paths = glob.glob(
        os.path.join(BASE, "CIC-IDS2017", "MachineLearningCVE", "**", "*.csv"),
        recursive=True
    )
    cic2018_paths = glob.glob(
        os.path.join(BASE, "CIC-IDS2018", "**", "*.csv"),
        recursive=True
    )

    print(f"[FOUND] {len(cic2017_paths)} CSVs in CIC-IDS2017")
    print(f"[FOUND] {len(cic2018_paths)} CSVs in CIC-IDS2018\n")

    for csv_path in cic2017_paths:
        fname = os.path.basename(csv_path)
        out_path = os.path.join(OUT_2017, fname)
        align_one_csv(csv_path, mapping, out_path)

    for csv_path in cic2018_paths:
        fname = os.path.basename(csv_path)
        out_path = os.path.join(OUT_2018, fname)
        align_one_csv(csv_path, mapping, out_path)

    print("\n===================================")
    print(" ALL CIC DATA ALIGNED SUCCESSFULLY ")
    print(" Saved under: cic_aligned/")
    print("===================================\n")

if __name__ == "__main__":
    main()
