# ============================================================
# train_day.py — Hybrid Feature Strategy + Mixed-Dtype Rescue
# Optimized for Faster Training + ROC-AUC Metrics
# ============================================================

import os
import json
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Matplotlib (server safe)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier
import joblib

# ------------------------------
# PyTorch Deep Learning
# ------------------------------
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# PATHS — Load from secrets.json
# ============================================================

with open("secrets.json", "r") as f:
    secrets = json.load(f)

BASE_DIR = secrets["BASE_DIR"]
DIR_2017 = secrets["DIR_2017"]
DIR_2018 = secrets["DIR_2018"]
SCHEMA_INTERSECTION_PATH = secrets["SCHEMA_INTERSECTION_PATH"]

INVALID_NAMES = [
    "combined", "full", "merge", "aligned", "clean",
    "all", "complete", "master", "aggregate", "joined"
]


# ============================================================
# Stable 25 Feature Schema
# ============================================================

STABLE_25_FEATURES = [
    "Init_Win_bytes_forward", "Flow IAT Max", "Packet Length Mean",
    "Average Packet Size", "Avg Bwd Segment Size", "Max Packet Length",
    "Bwd Packet Length Mean", "Flow Duration", "Flow IAT Mean",
    "Subflow Bwd Bytes", "Total Length of Bwd Packets", "Flow Packets/s",
    "Fwd Packets/s", "Fwd IAT Max", "Packet Length Std",
    "Packet Length Variance", "Bwd Packet Length Max", "Fwd IAT Mean",
    "Fwd IAT Total", "Fwd Packet Length Max", "Bwd Packets/s",
    "Flow Bytes/s", "Destination Port", "Total Length of Fwd Packets",
    "Subflow Fwd Bytes"
]


# ============================================================
# DeepNet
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
# Valid File Scan
# ============================================================

def get_valid_files(directory):
    return sorted([
        f for f in os.listdir(directory)
        if f.lower().endswith(".csv")
        and not any(bad in f.lower() for bad in INVALID_NAMES)
    ])


# ============================================================
# Mixed-Dtype Rescue
# ============================================================

def normalize_numeric(df):
    for col in df.columns:
        if col == "Label":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)

    cleaned_cols = []
    for col in df.columns:
        if col == "Label":
            continue
        s = df[col]
        if len(s) != len(df):
            continue
        if s.isna().all():
            continue
        if s.nunique(dropna=True) <= 1:
            continue
        cleaned_cols.append(col)

    if len(cleaned_cols) == 0:
        cleaned_cols = [c for c in df.columns if c != "Label"]

    imputer = SimpleImputer(strategy="median")
    df[cleaned_cols] = imputer.fit_transform(df[cleaned_cols])

    return df


# ============================================================
# Hybrid Feature Selection
# ============================================================

def select_features_hybrid(df):
    numeric_cols = [c for c in df.columns if c != "Label" and pd.api.types.is_numeric_dtype(df[c])]

    if len(numeric_cols) >= 20:
        try:
            mi = mutual_info_classif(df[numeric_cols], df["Label"], random_state=42)
            mi_sorted = pd.Series(mi, index=numeric_cols).sort_values(ascending=False)
            return mi_sorted.head(15).index.tolist()
        except:
            pass

    try:
        with open(SCHEMA_INTERSECTION_PATH, "r") as f:
            schema = json.load(f)
        common = [c for c in schema if c in df.columns]
        if len(common) >= 5:
            return common
    except:
        pass

    stable = [c for c in STABLE_25_FEATURES if c in df.columns]
    if len(stable) >= 5:
        return stable

    return numeric_cols[:15]


# ============================================================
# Train One Daily File
# ============================================================

def train_daily_file(filename, year):
    is_2017 = (year == "2017")
    data_path = os.path.join(DIR_2017 if is_2017 else DIR_2018, filename)

    output_root = os.path.join(BASE_DIR, f"models_per_day_{year}")
    day_name = filename.replace(".csv", "")
    day_folder = os.path.join(output_root, day_name)

    if os.path.exists(day_folder):
        print(f"[SKIPPED] {year} - {day_name} already trained.")
        return

    os.makedirs(day_folder)
    logs_folder = os.path.join(day_folder, "logs")
    os.makedirs(logs_folder)

    print(f"\n===== TRAINING {year} → {day_name} =====")

    df = pd.read_csv(data_path, low_memory=False)
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        print(f"[ERROR] {day_name}: no Label column")
        return

    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(str).str.replace(r"[^\x00-\x7F]+", "", regex=True)

    df = normalize_numeric(df)

    feature_list = select_features_hybrid(df)

    if len(feature_list) < 5:
        numeric_cols = [c for c in df.columns if c != "Label"]
        feature_list = numeric_cols[:15]

    df = df[feature_list + ["Label"]]

    if df.shape[0] < 50:
        print(f"[WARNING] {day_name}: extremely small dataset — still training.")

    le = LabelEncoder()
    y = le.fit_transform(df["Label"])
    X = df.drop(columns=["Label"])

    joblib.dump(le, os.path.join(day_folder, "label_encoder.pkl"))

    num_classes = len(np.unique(y))

    with open(os.path.join(day_folder, "label_mapping.txt"), "w") as f:
        for cls, enc in zip(le.classes_, le.transform(le.classes_)):
            f.write(f"{cls}: {enc}\n")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(day_folder, "scaler.pkl"))

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.25, random_state=42, stratify=y
        )
    except:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.25, random_state=42
        )

    results_acc = {}
    results_time = {}

    # ============================================================
    # Random Forest
    # ============================================================
    rf_folder = os.path.join(day_folder, "RandomForest")
    os.makedirs(rf_folder)

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    t1 = time.time()

    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)
    results_acc["RandomForest"] = accuracy_score(y_test, rf_pred)
    try:
        if rf_proba.shape[1] == 2:
            results_acc["RandomForest_ROC_AUC"] = roc_auc_score(y_test, rf_proba[:,1])
        else:
            results_acc["RandomForest_ROC_AUC"] = roc_auc_score(y_test, rf_proba, multi_class="ovr")
    except Exception as e:
        results_acc["RandomForest_ROC_AUC"] = None
        print(f"[WARN] RF ROC-AUC failed: {e}")
    results_time["RandomForest"] = round(t1 - t0, 3)

    with open(os.path.join(rf_folder, "RandomForest_report.txt"), "w") as f:
        f.write(classification_report(y_test, rf_pred, zero_division=0))

    cm = confusion_matrix(y_test, rf_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("RF CM")
    plt.savefig(os.path.join(rf_folder, "RF_cm.png"))
    plt.close()
    joblib.dump(rf, os.path.join(rf_folder, "model.pkl"))

    # ============================================================
    # XGBoost
    # ============================================================
    if num_classes > 1:
        xgb_folder = os.path.join(day_folder, "XGBoost")
        os.makedirs(xgb_folder)

        t0 = time.time()
        xgb = XGBClassifier(
            objective="multi:softprob",
            num_class=num_classes,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.15,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            eval_metric="mlogloss"
        )
        xgb.fit(X_train, y_train)
        t1 = time.time()

        xgb_proba = xgb.predict_proba(X_test)
        xgb_pred = np.argmax(xgb_proba, axis=1)

        results_acc["XGBoost"] = accuracy_score(y_test, xgb_pred)
        try:
            if xgb_proba.shape[1] == 2:
                results_acc["XGBoost_ROC_AUC"] = roc_auc_score(y_test, xgb_proba[:,1])
            else:
                results_acc["XGBoost_ROC_AUC"] = roc_auc_score(y_test, xgb_proba, multi_class="ovr")
        except Exception as e:
            results_acc["XGBoost_ROC_AUC"] = None
            print(f"[WARN] XGB ROC-AUC failed: {e}")
        results_time["XGBoost"] = round(t1 - t0, 3)

        with open(os.path.join(xgb_folder, "XGBoost_report.txt"), "w") as f:
            f.write(classification_report(y_test, xgb_pred, zero_division=0))

        cm = confusion_matrix(y_test, xgb_pred)
        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title("XGB CM")
        plt.savefig(os.path.join(xgb_folder, "XGB_cm.png"))
        plt.close()
        joblib.dump(xgb, os.path.join(xgb_folder, "model.pkl"))

    # ============================================================
    # Gradient Boosting
    # ============================================================
    if num_classes > 1:
        gbc_folder = os.path.join(day_folder, "GradientBoosting")
        os.makedirs(gbc_folder)

        t0 = time.time()
        gbc = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        gbc.fit(X_train, y_train)
        t1 = time.time()

        gbc_pred = gbc.predict(X_test)
        gbc_proba = gbc.predict_proba(X_test)

        results_acc["GradientBoosting"] = accuracy_score(y_test, gbc_pred)
        try:
            if gbc_proba.shape[1] == 2:
                results_acc["GradientBoosting_ROC_AUC"] = roc_auc_score(y_test, gbc_proba[:,1])
            else:
                results_acc["GradientBoosting_ROC_AUC"] = roc_auc_score(y_test, gbc_proba, multi_class="ovr")
        except Exception as e:
            results_acc["GradientBoosting_ROC_AUC"] = None
            print(f"[WARN] GBC ROC-AUC failed: {e}")
        results_time["GradientBoosting"] = round(t1 - t0, 3)

        with open(os.path.join(gbc_folder, "GradientBoosting_report.txt"), "w") as f:
            f.write(classification_report(y_test, gbc_pred, zero_division=0))

        cm = confusion_matrix(y_test, gbc_pred)
        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title("Gradient Boosting CM")
        plt.savefig(os.path.join(gbc_folder, "GBC_cm.png"))
        plt.close()
        joblib.dump(gbc, os.path.join(gbc_folder, "model.pkl"))

    # ============================================================
    # Deep Learning
    # ============================================================
    if num_classes > 1:
        dl_folder = os.path.join(day_folder, "DeepLearning")
        os.makedirs(dl_folder)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        y_test_t = torch.tensor(y_test, dtype=torch.long)

        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                                  batch_size=512, shuffle=True)

        model = DeepNet(X_train.shape[1], num_classes)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        epochs = 20
        acc_history = []

        t0 = time.time()
        for epoch in range(epochs):
            model.train()
            correct = 0
            total = 0
            for bx, by in train_loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

                _, preds = torch.max(out, 1)
                correct += (preds == by).sum().item()
                total += by.size(0)

            acc_history.append(correct / total)
        t1 = time.time()

        model.eval()
        with torch.no_grad():
            out = model(X_test_t)
            preds = torch.argmax(out, 1).numpy()
            proba = torch.softmax(out, dim=1).numpy()

        results_acc["DeepLearning"] = accuracy_score(y_test, preds)
        try:
            if proba.shape[1] == 2:
                results_acc["DeepLearning_ROC_AUC"] = roc_auc_score(y_test, proba[:,1])
            else:
                results_acc["DeepLearning_ROC_AUC"] = roc_auc_score(y_test, proba, multi_class="ovr")
        except Exception as e:
            results_acc["DeepLearning_ROC_AUC"] = None
            print(f"[WARN] DL ROC-AUC failed: {e}")
        results_time["DeepLearning"] = round(t1 - t0, 3)

        with open(os.path.join(dl_folder, "DeepLearning_report.txt"), "w") as f:
            f.write(classification_report(y_test, preds, zero_division=0))

        cm = confusion_matrix(y_test, preds)
        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title("DL CM")
        plt.savefig(os.path.join(dl_folder, "DL_cm.png"))
        plt.close()

        plt.figure()
        plt.plot(acc_history)
        plt.title("DL Training Accuracy")
        plt.savefig(os.path.join(dl_folder, "DL_train_curve.png"))
        plt.close()

        torch.save(model.state_dict(), os.path.join(dl_folder, "model.pt"))

    # ============================================================
    # Save Metadata
    # ============================================================
    metadata = {
        "day": day_name,
        "year": year,
        "samples": int(df.shape[0]),
        "num_classes": int(num_classes),
        "features_used": feature_list,
        "label_encoder_classes": le.classes_.tolist(),
        "scaler_feature_order": feature_list,
        "accuracy": results_acc,
        "time_seconds": results_time
    }

    with open(os.path.join(day_folder, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"[DONE] {year} → {day_name}")


# ============================================================
# MAIN LOOP
# ============================================================

print("\n==============================")
print(" AUTO TRAINING DAILY MODELS")
print("==============================\n")

datasets = {
    "2017": DIR_2017,
    "2018": DIR_2018
}

for year, directory in datasets.items():
    print(f"\n=== Processing CIC-IDS{year} ===")
    for fname in get_valid_files(directory):
        train_daily_file(fname, year)

print("\nAll models trained.\n")
