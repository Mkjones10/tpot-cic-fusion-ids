#!/usr/bin/env python3
import os
import json
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from difflib import SequenceMatcher
from datetime import datetime

# ============================================================
# LOAD SECRETS
# ============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
SECRETS = json.load(open(os.path.join(BASE, "secrets.json")))

BASE_DIR = SECRETS["BASE_DIR"]
MODEL_DIR = os.path.join(BASE_DIR, "models_per_day_2018")
DATASET_PATH = os.path.join(BASE_DIR, "tpot_final_dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "tpot_evaluation_2018")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_LIST = ["RandomForest", "XGBoost", "GradientBoosting", "DeepLearning"]

print("\n=== CIC-IDS-2018 Evaluation (TPOT Final Dataset) ===\n")

# ============================================================
# ONLY USE HONEYPOTS THAT ACTUALLY HAVE DATA
# ============================================================
def get_active_honeypots():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    return sorted(list(df["honeypot"].unique()))

ACTIVE_HPS = get_active_honeypots()
print("Active honeypots:", ACTIVE_HPS)

# ============================================================
# NORMALIZE PREDICTIONS
# ============================================================
def normalize_preds(preds):
    preds = np.array(preds)
    if preds.ndim == 1:
        return preds
    return np.argmax(preds, axis=1)

# ============================================================
# FUZZY MATCHING FOR MISSING FEATURES
# ============================================================
def fuzzy_match(feature, candidates, threshold=0.55):
    best = None
    best_score = 0
    for cand in candidates:
        s = SequenceMatcher(None, feature.lower(), cand.lower()).ratio()
        if s > best_score:
            best_score = s
            best = cand
    return best if best_score >= threshold else None

# ============================================================
# LOAD TPOT MERGED DATASET
# ============================================================
def load_eval_data():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    hp_list = sorted(df["honeypot"].unique())
    hp_to_id = {hp: i for i, hp in enumerate(hp_list)}
    df["hp_id"] = df["honeypot"].map(hp_to_id)
    y_eval = df["hp_id"].values
    X_eval = df.drop(columns=["honeypot", "hp_id",
                              "family", "family_id",
                              "severity", "severity_id",
                              "eventid", "message", "text"],
                     errors="ignore")
    X_eval = X_eval.select_dtypes(include=[np.number]).fillna(0)
    return X_eval, y_eval, hp_list, hp_to_id

# ============================================================
# ALIGN FEATURES
# ============================================================
def align_features(eval_df, cic_feats):
    eval_cols = list(eval_df.columns)
    out = pd.DataFrame()
    for feat in cic_feats:
        if feat in eval_cols:
            out[feat] = eval_df[feat]
        else:
            fuzzy = fuzzy_match(feat, eval_cols)
            if fuzzy:
                out[feat] = eval_df[fuzzy]
            else:
                out[feat] = 0
    return out.fillna(0)

# ============================================================
# DEEP LEARNING MODEL
# ============================================================
class DeepNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.model(x)

# ============================================================
# CONFUSION MATRIX PLOTTER
# ============================================================
def plot_conf_matrix(cm, classes, title, out_path):
    plt.figure(figsize=(7,6))
    plt.imshow(cm, interpolation='nearest', cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45, ha='right')
    plt.yticks(ticks, classes)
    thr = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i,j], ha="center",
                     color="white" if cm[i,j] > thr else "black")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ============================================================
# EVALUATE A SINGLE DAY
# ============================================================
def evaluate_day(day_dir, X_eval, y_eval):
    meta_path = os.path.join(day_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return None
    meta = json.load(open(meta_path))
    cic_feats = meta["features_used"]
    num_classes = meta["num_classes"]
    X_aligned = align_features(X_eval, cic_feats)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_aligned)
    day_name = os.path.basename(day_dir)
    out_dir = os.path.join(OUTPUT_DIR, day_name)
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for model_name in MODEL_LIST:
        pkl_path = os.path.join(day_dir, model_name, "model.pkl")
        pt_path = os.path.join(day_dir, model_name, "model.pt")
        if os.path.exists(pkl_path):
            m = joblib.load(pkl_path)
            preds = normalize_preds(m.predict(X_scaled))
        elif os.path.exists(pt_path):
            m = DeepNet(X_scaled.shape[1], num_classes)
            m.load_state_dict(torch.load(pt_path, map_location="cpu"))
            m.eval()
            with torch.no_grad():
                out = m(torch.tensor(X_scaled, dtype=torch.float32))
                preds = normalize_preds(torch.argmax(out, 1).numpy())
        else:
            continue
        acc = accuracy_score(y_eval, preds)
        bal_acc = balanced_accuracy_score(y_eval, preds)
        macro_f1 = f1_score(y_eval, preds, average="macro", zero_division=0)
        results[model_name] = float(acc)
        cm = confusion_matrix(y_eval, preds)
        plot_conf_matrix(cm,
                         classes=[str(i) for i in range(num_classes)],
                         title=f"{model_name} - {day_name}",
                         out_path=os.path.join(out_dir, f"{model_name}_cm.png"))
        metrics_json = {
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "macro_f1": float(macro_f1),
            "confusion_matrix": cm.tolist()
        }
        with open(os.path.join(out_dir, f"{model_name}_metrics.json"), "w") as f:
            json.dump(metrics_json, f, indent=4)
    if len(results) == 0:
        return None
    results["macro_avg"] = float(np.mean(list(results.values())))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(results, f, indent=4)
    return results

# ============================================================
# MAIN
# ============================================================
def main():
    X_eval, y_eval, hp_list, hp_map = load_eval_data()
    day_folders = sorted([
        os.path.join(MODEL_DIR, x)
        for x in os.listdir(MODEL_DIR)
        if os.path.isdir(os.path.join(MODEL_DIR, x))
    ])
    all_results = {}
    for d in day_folders:
        print(f"\nEvaluating {os.path.basename(d)}...")
        r = evaluate_day(d, X_eval, y_eval)
        if r:
            all_results[os.path.basename(d)] = r
    macro_scores = [r["macro_avg"] for _, r in all_results.items()]
    if len(macro_scores) == 0:
        print("\n[ERROR] No valid results. Check model folders.")
        return
    threshold = np.percentile(macro_scores, 75)
    best = [d for d, r in all_results.items() if r["macro_avg"] >= threshold]
    summary = {
        "timestamp": datetime.now().isoformat(),
        "threshold": float(threshold),
        "selected_days": best,
        "all_results": all_results
    }
    with open(os.path.join(OUTPUT_DIR, "best_models.json"), "w") as f:
        json.dump(summary, f, indent=4)
    print("\n=== DONE ===")
    print(f"Saved results → {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
