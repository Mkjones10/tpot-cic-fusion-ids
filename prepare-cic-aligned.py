#!/usr/bin/env python3
import os, json, glob, time
import numpy as np, pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score, balanced_accuracy_score)
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except:
    HAS_XGB = False

BASE = os.path.dirname(os.path.abspath(__file__))
ALIGNED_2017 = os.path.join(BASE, "cic_aligned", "2017")
ALIGNED_2018 = os.path.join(BASE, "cic_aligned", "2018")

RT_2017 = os.path.join(BASE, "cic_retrained_models_2017")
RT_2018 = os.path.join(BASE, "cic_retrained_models_2018")
os.makedirs(RT_2017, exist_ok=True)
os.makedirs(RT_2018, exist_ok=True)

GLOBAL_SUMMARY = os.path.join(BASE, "cic_retraining_summary.json")
global_results = []

def save_cm(cm, labels, name, out_dir):
    plt.figure(figsize=(10,7))
    plt.imshow(cm, cmap="Blues")
    plt.title(name)
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45, ha="right")
    plt.yticks(ticks, labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i,j]
            plt.text(j,i,val,ha="center",
                     color="white" if val>cm.max()/2 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir,f"{name}_cm.png"))
    plt.close()

def train_model(model, name, X_train, y_train, X_test, y_test, features, le, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Training {name}...")
    t0 = time.time()
    model.fit(X_train, y_train)
    t1 = time.time()
    joblib.dump(model, os.path.join(out_dir,"model.pkl"))

    y_pred = model.predict(X_test)
    precision = precision_score(y_test,y_pred,average="macro",zero_division=0)
    recall = recall_score(y_test,y_pred,average="macro",zero_division=0)
    f1 = f1_score(y_test,y_pred,average="macro",zero_division=0)
    bacc = balanced_accuracy_score(y_test,y_pred)

    try:
        if len(le.classes_) == 2:
            roc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
        else:
            roc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr")
    except:
        roc = None

    cm = confusion_matrix(y_test,y_pred)
    save_cm(cm,list(le.classes_),name,out_dir)

    report = classification_report(y_test,y_pred,output_dict=True)
    metrics = {
        "classification_report": report,
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "balanced_accuracy": float(bacc),
        "roc_auc_macro": float(roc) if roc is not None else None,
        "confusion_matrix": cm.tolist(),
        "top_features": features
    }
    if hasattr(model,"feature_importances_"):
        metrics["feature_importance"] = {feat:float(val) for feat,val in zip(features,model.feature_importances_)}

    with open(os.path.join(out_dir,"metrics.json"),"w") as f:
        json.dump(metrics,f,indent=4)

    return {
        "model": name,
        "train_seconds": round(t1-t0,2),
        "accuracy": float(report["accuracy"]),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(bacc),
        "roc_auc": float(roc) if roc is not None else None
    }

def retrain_file(path, out_root):
    print(f"[START] {os.path.basename(path)}")
    df = pd.read_csv(path, low_memory=False)
    if "Label" not in df.columns:
        print(f"[SKIP] No Label column in {path}")
        return

    df["Label"] = df["Label"].astype(str).str.strip()
    X_raw = df.drop(columns=["Label"]).copy().fillna(0).astype("float32")
    y_raw = df["Label"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)

    mi_scores = mutual_info_classif(X_raw,y_enc,random_state=42)
    top_feats = X_raw.columns[np.argsort(mi_scores)[::-1][:50]].tolist()
    X = X_raw[top_feats]

    X_train,X_test,y_train,y_test = train_test_split(
        X,y_enc,test_size=0.25,random_state=42,stratify=y_enc
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    class_counts = np.bincount(y_train)
    MAX_SIZE = 20000
    rus = RandomUnderSampler(
        sampling_strategy={i:min(class_counts[i],MAX_SIZE) for i in range(len(class_counts))},
        random_state=42
    )
    X_bal,y_bal = rus.fit_resample(X_train_s,y_train)
    smt = SMOTETomek(random_state=42)
    X_res,y_res = smt.fit_resample(X_bal,y_bal)

    results = []
    day_name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(out_root,day_name)
    os.makedirs(out_dir,exist_ok=True)

    joblib.dump(scaler, os.path.join(out_dir,"scaler.pkl"))
    joblib.dump(le, os.path.join(out_dir,"label_encoder.pkl"))

    metadata = {
        "timestamp_start": datetime.now().isoformat(),
        "num_classes": len(le.classes_),
        "classes": list(le.classes_),
        "selected_features": top_feats,
        "original_class_counts": class_counts.tolist(),
        "dataset_rows": int(len(df))
    }

    for model,name in [
        (RandomForestClassifier(n_estimators=250,n_jobs=-1,random_state=42),"RandomForest"),
        (GradientBoostingClassifier(n_estimators=300,learning_rate=0.05,max_depth=3,random_state=42),"GradientBoosting"),
        (MLPClassifier(hidden_layer_sizes=(256,128,64),batch_size=4096,max_iter=50,
                       activation="relu",solver="adam",random_state=42),"MLP")
    ]:
        results.append(train_model(model,name,X_res,y_res,X_test_s,y_test,top_feats,le,os.path.join(out_dir,name)))

    if HAS_XGB:
        results.append(train_model(
            XGBClassifier(
                n_estimators=350, max_depth=10, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                random_state=42
            ),
            "XGBoost",
            X_res, y_res,
            X_test_s, y_test,
            top_feats, le,
            os.path.join(out_dir, "XGBoost")
        ))

    metadata["timestamp_end"] = datetime.now().isoformat()
    metadata["duration_minutes"] = float(
        (datetime.now() - datetime.fromisoformat(metadata["timestamp_start"])) / timedelta(minutes=1)
    )
    metadata["models_trained"] = [r["model"] for r in results]
    metadata["per_model"] = results

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"[DONE] Saved models → {out_dir}")

    global_results.append({
        "day": day_name,
        "results": results
    })

def main():
    print("\n==============================")
    print("  CIC PER-DAY RETRAINING (aligned files)")
    print("==============================\n")

    cic2017_paths = glob.glob(os.path.join(ALIGNED_2017, "*.csv"))
    cic2018_paths = glob.glob(os.path.join(ALIGNED_2018, "*.csv"))

    print(f"[FOUND] {len(cic2017_paths)} aligned CSVs in CIC-IDS2017")
    print(f"[FOUND] {len(cic2018_paths)} aligned CSVs in CIC-IDS2018\n")

    for csv_path in cic2017_paths:
        retrain_file(csv_path, RT_2017)

    for csv_path in cic2018_paths:
        retrain_file(csv_path, RT_2018)

    # ===== Global summary =====
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_days_processed": len(global_results),
        "overall_models": []
    }
    for day_block in global_results:
        day_name = day_block["day"]
        for model_result in day_block["results"]:
            summary["overall_models"].append({
                "day": day_name,
                "model": model_result["model"],
                "train_seconds": model_result["train_seconds"],
                "accuracy": model_result["accuracy"],
                "precision": model_result["precision"],
                "recall": model_result["recall"],
                "f1": model_result["f1"],
                "balanced_accuracy": model_result.get("balanced_accuracy"),
                "roc_auc": model_result["roc_auc"]
            })

    with open(GLOBAL_SUMMARY, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n===================================")
    print(" ALL CIC ALIGNED FILES RETRAINED PER-DAY SUCCESSFULLY ")
    print(f" Global summary saved → {GLOBAL_SUMMARY}")
    print("===================================\n")


if __name__ == "__main__":
    main()
