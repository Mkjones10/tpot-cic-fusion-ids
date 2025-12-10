#!/usr/bin/env python3
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy.stats import entropy

# ============================================================
# PATHS
# ============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(BASE, "tpot_final_dataset.csv")

OUT_DIR = os.path.join(BASE, "honeypot_predictions")
os.makedirs(OUT_DIR, exist_ok=True)

OUTPUT_CSV      = os.path.join(OUT_DIR, "predictions.csv")
CONF_MATRIX_IMG = os.path.join(OUT_DIR, "confusion_matrix.png")
DEVICE_DIST_IMG = os.path.join(OUT_DIR, "device_distribution.png")
META_JSON       = os.path.join(OUT_DIR, "metadata.json")

# ============================================================
# AUTO-DISCOVER MODEL DIRECTORY
# ============================================================
def find_model_dir(base_dir="honeypot_models"):
    """Find the first cap directory that contains a RandomForest model."""
    for cap in ["cap_10000", "cap_20000", "cap_50000"]:
        cap_dir = os.path.join(BASE, base_dir, cap)
        model_path = os.path.join(cap_dir, "RandomForest", "model.pkl")
        if os.path.exists(model_path):
            return cap_dir
    raise SystemExit("[FATAL] No trained model directory found under honeypot_models.")

MODEL_DIR = find_model_dir()

MODEL   = os.path.join(MODEL_DIR, "RandomForest", "model.pkl")
SCALER  = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER = os.path.join(MODEL_DIR, "label_encoder.pkl")
TRAIN_META = os.path.join(MODEL_DIR, "metadata.json")

# ============================================================
# LOAD MODEL + SCALER + LABEL ENCODER
# ============================================================
hp_model = joblib.load(MODEL)
hp_scaler = joblib.load(SCALER)
hp_le = joblib.load(ENCODER)
hp_meta = json.load(open(TRAIN_META))

FEATURES = hp_meta.get("selected_features", list(hp_scaler.feature_names_in_))
print(f"[INFO] Model loaded from {MODEL_DIR}. Expecting {len(FEATURES)} features.")

# ============================================================
# PREDICT FUNCTION
# ============================================================
def predict_honeypot(df):
    df_num = df.select_dtypes(include=[np.number]).copy()
    for col in FEATURES:
        if col not in df_num.columns:
            df_num[col] = 0.0
    df_num = df_num[FEATURES].astype("float32").fillna(0)
    Xs = hp_scaler.transform(df_num)
    preds = hp_model.predict(Xs)
    labels = hp_le.inverse_transform(preds)
    return labels

# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("\n===============================")
    print("   HONEYPOT PREDICTION ENGINE")
    print("===============================\n")

    start_time = datetime.now()

    if not os.path.exists(DEFAULT_INPUT):
        raise SystemExit(f"[FATAL] {DEFAULT_INPUT} not found.")

    df = pd.read_csv(DEFAULT_INPUT)
    print(f"[INFO] Loaded {DEFAULT_INPUT} with {len(df):,} rows.")

    # Run predictions
    preds = predict_honeypot(df)
    df["prediction"] = preds

    print("[INFO] Sample predictions:")
    print(df[["prediction"]].head())

    # Save predictions CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] Predictions saved → {OUTPUT_CSV}")

    # Distribution plot
    plt.figure(figsize=(10, 5))
    df["prediction"].value_counts().plot(kind="bar", color="steelblue")
    plt.title("Honeypot Prediction Distribution")
    plt.xlabel("Attack Type / Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(DEVICE_DIST_IMG)
    plt.close()
    print(f"[OK] Distribution plot saved → {DEVICE_DIST_IMG}")

    # Confusion matrix if ground truth exists
    cm_json = None
    if "Label" in df.columns:
        true = df["Label"].astype(str)
        pred = df["prediction"].astype(str)
        cm = pd.crosstab(true, pred)
        plt.figure(figsize=(12, 8))
        sns.heatmap(cm, annot=False, cmap="Blues")
        plt.title("Honeypot Confusion Matrix")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(CONF_MATRIX_IMG)
        plt.close()
        cm_json = cm.to_dict()
        print(f"[OK] Confusion matrix saved → {CONF_MATRIX_IMG}")
    else:
        print("[WARN] No 'Label' column found — skipping confusion matrix.")

    # Metadata enhancements
    dist = df["prediction"].value_counts()
    dominant_class = dist.idxmax()
    dominant_ratio = float(dist.max()) / len(df)
    diversity_score = float(entropy(dist.values, base=2))

    meta_out = {
        "timestamp_start": start_time.isoformat(),
        "timestamp_end": datetime.now().isoformat(),
        "rows_processed": int(len(df)),
        "classes_predicted": dist.to_dict(),
        "dominant_class": dominant_class,
        "dominant_class_ratio": round(dominant_ratio, 4),
        "class_diversity_score": round(diversity_score, 4),
        "features_used": FEATURES,
        "model_path": MODEL,
        "scaler_path": SCALER,
        "encoder_path": ENCODER,
        "prediction_plot_path": DEVICE_DIST_IMG,
        "confusion_matrix_path": CONF_MATRIX_IMG if cm_json else None,
        "confusion_matrix": cm_json
    }

    with open(META_JSON, "w") as f:
        json.dump(meta_out, f, indent=4)

    print(f"[OK] Metadata saved → {META_JSON}")
    print("\n[COMPLETE] Honeypot prediction finished. Outputs in:", OUT_DIR, "\n")
