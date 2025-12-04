#!/usr/bin/env python3
import os, json, time, csv
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import joblib

from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except:
    HAS_XGB = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, "tpot_final_dataset.csv")
OUT = os.path.join(BASE, "honeypot_models")
os.makedirs(OUT, exist_ok=True)

def save_cm(cm, labels, name, out_dir):
    plt.figure(figsize=(11, 8))
    plt.imshow(cm, cmap="Blues")
    plt.title(name)
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45, ha="right")
    plt.yticks(ticks, labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}.png"))
    plt.close()

def train_model(model, name, X_res, y_res, X_test_s, y_test, le, selected_features, out_dir):
    model_dir = os.path.join(out_dir, name)
    os.makedirs(model_dir, exist_ok=True)

    print(f"\nTraining {name}...")
    t0 = time.time()
    model.fit(X_res, y_res)
    t1 = time.time()

    joblib.dump(model, os.path.join(model_dir, "model.pkl"))
    y_pred = model.predict(X_test_s)

    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # ROC-AUC
    try:
        y_proba = model.predict_proba(X_test_s)
        if y_proba.shape[1] == 2:
            roc = roc_auc_score(y_test, y_proba[:,1])
        else:
            roc = roc_auc_score(y_test, y_proba, multi_class="ovr")
    except Exception as e:
        roc = None
        print(f"[WARN] ROC-AUC failed for {name}: {e}")

    cm = confusion_matrix(y_test, y_pred)
    save_cm(cm, list(le.classes_), f"{name}_cm", model_dir)
    report = classification_report(y_test, y_pred, output_dict=True)

    metrics_out = {
        "classification_report": report,
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "roc_auc_macro": float(roc) if roc is not None else None,
        "confusion_matrix": cm.tolist()
    }
    if hasattr(model, "feature_importances_"):
        metrics_out["feature_importance"] = {
            feat: float(val) for feat, val in zip(selected_features, model.feature_importances_)
        }
    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=4)

    return {
        "model": name,
        "train_seconds": round(float(t1 - t0), 2),
        "accuracy": float(report["accuracy"]),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc) if roc is not None else None
    }

def run_experiment(max_size, start_time):
    print(f"\n=== EXPERIMENT: MAX_SIZE={max_size} ===")
    exp_dir = os.path.join(OUT, f"cap_{max_size}")
    os.makedirs(exp_dir, exist_ok=True)

    df = pd.read_csv(DATASET, low_memory=False)
    df["honeypot"] = df["honeypot"].astype(str)
    X_raw = df.select_dtypes(include=[np.number]).copy().fillna(0).astype("float32")
    y_raw = df["honeypot"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)

    mi_scores = mutual_info_classif(X_raw, y_enc, random_state=42)
    mi_sorted = np.argsort(mi_scores)[::-1]
    selected_features = X_raw.columns[mi_sorted][:50].tolist()
    X = X_raw[selected_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    class_counts = np.bincount(y_train)
    rus = RandomUnderSampler(
        sampling_strategy={i: min(class_counts[i], max_size) for i in range(len(class_counts))},
        random_state=42
    )
    X_bal, y_bal = rus.fit_resample(X_train_s, y_train)
    sm_tomek = SMOTETomek(random_state=42, smote=SMOTE(k_neighbors=1))
    X_res, y_res = sm_tomek.fit_resample(X_bal, y_bal)

    with open(os.path.join(exp_dir, "sampling_summary.json"), "w") as f:
        json.dump({
            "original": class_counts.tolist(),
            "undersampled": np.bincount(y_bal).tolist(),
            "final": np.bincount(y_res).tolist(),
            "classes": list(le.classes_)
        }, f, indent=4)

    results = []
    results.append(train_model(
        RandomForestClassifier(n_estimators=250, n_jobs=-1, random_state=42),
        "RandomForest", X_res, y_res, X_test_s, y_test, le, selected_features, exp_dir
    ))
    if HAS_XGB:
        results.append(train_model(
            XGBClassifier(
                n_estimators=350, max_depth=10, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss"
            ),
            "XGBoost", X_res, y_res, X_test_s, y_test, le, selected_features, exp_dir
        ))
    results.append(train_model(
        GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
        ),
        "GradientBoosting", X_res, y_res, X_test_s, y_test, le, selected_features, exp_dir
    ))
    results.append(train_model(
        MLPClassifier(
            hidden_layer_sizes=(256,128,64), batch_size=4096, max_iter=30,
            activation="relu", solver="adam", random_state=42
        ),
        "MLP", X_res, y_res, X_test_s, y_test, le, selected_features, exp_dir
    ))

    joblib.dump(scaler, os.path.join(exp_dir, "scaler.pkl"))
    joblib.dump(le, os.path.join(exp_dir, "label_encoder.pkl"))

    metadata = {
        "timestamp_start": start_time.isoformat(),
        "timestamp_end": datetime.now().isoformat(),
        "duration_minutes": float((datetime.now() - start_time) / timedelta(minutes=1)),
        "models_trained": [r["model"] for r in results],
        "per_model": results,
        "num_classes": len(le.classes_),
        "classes": list(le.classes_),
        "num_features": len(selected_features),
        "selected_features": selected_features,
        "dataset_rows": len(df)
    }
    with open(os.path.join(exp_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n=== SUMMARY FOR CAP", max_size, "===")
    for r in results:
        print(f"{r['model']}: acc={r['accuracy']:.4f}, prec={r['precision']:.4f}, "
              f"rec={r['recall']:.4f}, f1={r['f1']:.4f}, roc_auc={r['roc_auc']}, "
              f"time={r['train_seconds']}s")

    return results

if __name__ == "__main__":
    print("\n=== TRAINING HONEYPOT DEVICE CLASSIFIER (BENCHMARKING CAPS) ===")
    start_time = datetime.now()

    all_results = {}

    # Run experiments for three caps
    for cap in [10000, 20000, 50000]:
        results = run_experiment(cap, start_time)
        all_results[f"cap_{cap}"] = results

    # Save global comparison JSON
    comparison_path = os.path.join(OUT, "global_comparison.json")
    with open(comparison_path, "w") as f:
        json.dump(all_results, f, indent=4)

    # Save global comparison CSV
    csv_path = os.path.join(OUT, "global_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cap", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "train_seconds"])
        for cap, models in all_results.items():
            for m in models:
                writer.writerow([
                    cap, m["model"], m["accuracy"], m["precision"],
                    m["recall"], m["f1"], m["roc_auc"], m["train_seconds"]
                ])

    print("\n=== ALL EXPERIMENTS COMPLETE ===")
    print("Results saved under:", OUT)
    print("Global comparison written to:", comparison_path, "and", csv_path)
