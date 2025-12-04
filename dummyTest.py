#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

plt.style.use("ggplot")

OUTDIR = "baseline_results"
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(f"{OUTDIR}/plots", exist_ok=True)
os.makedirs(f"{OUTDIR}/predictions", exist_ok=True)

# ============================================================
#  FIND FILE RECURSIVELY
# ============================================================

def find_file_recursive(keyword):
    for root, dirs, files in os.walk(os.getcwd()):
        for f in files:
            if keyword in f.lower() and f.endswith(".csv"):
                return os.path.join(root, f)
    raise FileNotFoundError(f"Could not find CSV containing: {keyword}")

SOURCE_FILE = find_file_recursive("fusion_output")      # contains FUSION LABEL
HONEYPOT_FILE = find_file_recursive("tpot_final_dataset")

print(f"[+] Using fusion labels: {SOURCE_FILE}")
print(f"[+] Using raw honeypot:  {HONEYPOT_FILE}\n")

# ============================================================
#  LOAD DATASETS
# ============================================================

fusion_df = pd.read_csv(SOURCE_FILE, low_memory=False)
honeypot_df = pd.read_csv(HONEYPOT_FILE, low_memory=False)

# ============================================================
#  ALIGN LENGTHS
# ============================================================

min_len = min(len(fusion_df), len(honeypot_df))
fusion_df = fusion_df.iloc[:min_len].reset_index(drop=True)
honeypot_df = honeypot_df.iloc[:min_len].reset_index(drop=True)

print(f"[+] Aligned rows: {min_len}")

# ============================================================
#  LABELS COME FROM fusion_output.csv
# ============================================================

if "fusion_label" not in fusion_df.columns:
    raise SystemExit("ERROR: fusion_output.csv missing fusion_label column")

honeypot_df["fusion_label"] = fusion_df["fusion_label"]

label_col = "fusion_label"

print("[+] Labels successfully transferred from fusion_output.csv\n")

# ============================================================
#  KEEP ONLY NUMERIC INTERSECTION FEATURES
# ============================================================

def numeric(df):
    return df.select_dtypes(include=[np.number]).fillna(0)

X_train = numeric(fusion_df)
X_test  = numeric(honeypot_df)

common_cols = X_train.columns.intersection(X_test.columns)
X_train = X_train[common_cols]
X_test  = X_test[common_cols]

y_train = fusion_df[label_col]
y_test  = honeypot_df[label_col]

print(f"[+] Training features: {X_train.shape}")
print(f"[+] Testing features:  {X_test.shape}")
print(f"[+] Label column:      {label_col}\n")

# ============================================================
#  SAVE CONFUSION MATRIX HEATMAP
# ============================================================

def save_cm(cm, labels, fname):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='magma',
                xticklabels=labels, yticklabels=labels)
    plt.title(fname)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/plots/{fname}.png")
    plt.close()

# ============================================================
#  BASELINE CLASSIFIERS
# ============================================================

strategies = ["most_frequent", "stratified", "uniform"]
results = {}

for strat in strategies:
    print("=========================================")
    print(f" BASELINE STRATEGY: {strat}")
    print("=========================================\n")

    dummy = DummyClassifier(strategy=strat, random_state=42)
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    bal = balanced_accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro")

    print("Accuracy:          ", acc)
    print("Balanced Accuracy: ", bal)
    print("Macro F1:          ", f1)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm, "\n")

    # Save confusion heatmap
    save_cm(cm, sorted(y_train.unique()), f"cm_{strat}")

    # Save predictions
    pd.DataFrame({"true": y_test, "pred": y_pred}).to_csv(
        f"{OUTDIR}/predictions/{strat}_pred.csv", index=False
    )

    results[strat] = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal),
        "macro_f1": float(f1)
    }

# ============================================================
#  SAVE RESULTS
# ============================================================

pd.DataFrame(results).T.to_csv(f"{OUTDIR}/baseline_metrics.csv")
with open(f"{OUTDIR}/baseline_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n==============================")
print(" BASELINE RESULTS SUMMARY")
print("==============================")
print(pd.DataFrame(results).T)

print(f"\nAll results saved to: {OUTDIR}/")
