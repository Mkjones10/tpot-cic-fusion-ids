#!/usr/bin/env python3
import os
import json
import glob
import shutil
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ============================================================
# CLEAN + ALIGN HELPERS
# ============================================================
def clean_df(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_df = pd.DataFrame()
    for col in df.columns:
        try:
            numeric_df[col] = pd.to_numeric(df[col])
        except:
            pass
    return numeric_df.fillna(0).astype("float32")

def align_features(df, features):
    if len(df) == 0:
        return pd.DataFrame(columns=features).astype("float32")
    aligned = pd.DataFrame(index=df.index)
    for col in features:
        if col in df:
            aligned[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            aligned[col] = 0.0
    aligned = aligned.replace([np.inf, -np.inf], 0)
    return aligned.astype("float32")

# ============================================================
# OUTPUT FOLDERS (clean + init)
# ============================================================
def init_output_folders():
    base = "fusion_outputs"
    if os.path.exists(base):
        shutil.rmtree(base)
    folders = [base, f"{base}/plots", f"{base}/reports", f"{base}/metrics"]
    for f in folders:
        os.makedirs(f, exist_ok=True)
    return {
        "base": base,
        "plots": f"{base}/plots",
        "reports": f"{base}/reports",
        "metrics": f"{base}/metrics"
    }

# ============================================================
# AUTO DISCOVER HONEYPOT CSV
# ============================================================
def auto_find_honeypot_csv():
    for f in os.listdir(os.getcwd()):
        if f.endswith(".csv") and ("tpot" in f.lower() or "honeypot" in f.lower()):
            return os.path.abspath(f)
    raise SystemExit("ERROR: No honeypot dataset found.")

# ============================================================
# CIC + HONEYPOT MODEL LOADING
# ============================================================
def load_aligned_cic():
    base = os.path.join(os.getcwd(), "cic_aligned")
    paths = []
    for year in ["2017", "2018"]:
        folder = os.path.join(base, year)
        if os.path.exists(folder):
            paths.extend(glob.glob(os.path.join(folder, "*.csv")))
    if not paths:
        raise SystemExit("ERROR: No aligned CIC files found.")
    print(f"[OK] Found {len(paths)} aligned CIC files")
    return paths

def load_honeypot_cap(cap_dir):
    meta_path = os.path.join(cap_dir, "metadata.json")
    scaler_path = os.path.join(cap_dir, "scaler.pkl")
    label_path = os.path.join(cap_dir, "label_encoder.pkl")
    if not (os.path.exists(meta_path) and os.path.exists(scaler_path) and os.path.exists(label_path)):
        raise SystemExit(f"ERROR: Missing metadata/scaler/label_encoder in {cap_dir}")
    meta = json.load(open(meta_path))
    features = meta.get("selected_features", meta.get("features_used", []))
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(label_path)
    models = {}
    for model_name in ["RandomForest", "XGBoost", "GradientBoosting", "MLP"]:
        mp = os.path.join(cap_dir, model_name, "model.pkl")
        if os.path.exists(mp):
            models[model_name] = joblib.load(mp)
            print(f"[Loaded] Honeypot model: {model_name} from {os.path.basename(cap_dir)}")
    if not models:
        raise SystemExit(f"ERROR: No models found in {cap_dir}")
    return {"models": models, "features": features, "scaler": scaler, "encoder": encoder, "cap_dir": cap_dir}

def load_honeypot_ensembles():
    base = "honeypot_models"
    wanted_caps = ["cap_10000", "cap_20000", "cap_50000"]
    packs = {}
    for cap in wanted_caps:
        cap_path = os.path.join(base, cap)
        if os.path.isdir(cap_path):
            packs[cap] = load_honeypot_cap(cap_path)
        else:
            print(f"[WARN] Missing {cap_path}; skipping.")
    if not packs:
        raise SystemExit("ERROR: No honeypot cap directories found among 10k/20k/50k.")
    return packs

def load_cic_models():
    models = {}
    for root in ["models_per_day_2017", "models_per_day_2018"]:
        if not os.path.exists(root):
            continue
        for day in os.listdir(root):
            p = os.path.join(root, day)
            meta_path = os.path.join(p, "metadata.json")
            scaler_path = os.path.join(p, "scaler.pkl")
            label_path = os.path.join(p, "label_encoder.pkl")
            if not (os.path.exists(meta_path) and os.path.exists(scaler_path) and os.path.exists(label_path)):
                continue
            meta = json.load(open(meta_path))
            features = meta["features_used"]
            scaler = joblib.load(scaler_path)
            encoder = joblib.load(label_path)
            for model_name in ["RandomForest", "XGBoost", "GradientBoosting"]:
                mp = os.path.join(p, model_name, "model.pkl")
                if os.path.exists(mp):
                    models[f"{day}/{model_name}"] = {
                        "model": joblib.load(mp),
                        "features": features,
                        "scaler": scaler,
                        "encoder": encoder
                    }
                    print(f"[Loaded] CIC: {day}/{model_name}")
    print(f"[OK] Loaded {len(models)} CIC models")
    return models

# ============================================================
# FRAMEWORK MAPPINGS
# ============================================================
HARM = {
    "adbhoney": "brute",
    "cowrie": "brute",
    "conpot": "device",
    "dionaea": "malware",
    "elasticpot": "ddos",
    "p0f": "normal",
    "suricata": "ddos",
    "redishoneypot": "dos",
    "tanner": "malware",
    "heralding": "brute",
    "mailoney": "webattack",
    "miniprint": "device",
    "ipphoney": "device"
}

MITRE = {
    "ddos": "Impact – T1498 (Network Denial of Service)",
    "dos": "Impact – T1498 (Network Denial of Service)",
    "brute": "Credential Access – T1110 (Brute Force)",
    "webattack": "Initial Access – T1190 (Exploit Public-Facing Application)",
    "malware": "Execution – T1059 (Command and Scripting Interpreter)",
    "device": "Reconnaissance – T1595 (Active Scanning)",
    "normal": "Baseline – Not mapped"
}

NIST_CSF = {
    "ddos": "Detect, Respond",
    "dos": "Detect, Respond",
    "brute": "Detect, Protect, Respond",
    "webattack": "Detect, Protect, Respond",
    "malware": "Detect, Respond, Recover",
    "device": "Identify, Detect",
    "normal": "Identify"
}

SEV = {
    "normal": "Low",
    "device": "Low",
    "brute": "Moderate",
    "webattack": "Moderate",
    "dos": "High",
    "ddos": "High",
    "malware": "High"
}

RISK_SCORE = {
    "normal": 10,
    "device": 15,
    "brute": 55,
    "webattack": 60,
    "dos": 80,
    "ddos": 90,
    "malware": 95
}

def risk_category(v):
    if v <= 25: return "Informational"
    if v <= 50: return "Low"
    if v <= 70: return "Medium"
    if v <= 85: return "High"
    return "Critical"

def harmonize(l):
    l = str(l).lower()
    for k, v in HARM.items():
        if k in l:
            return v
    return "normal"

# ============================================================
# PLOTTING HELPERS FOR ERROR ANALYSIS
# ============================================================
def plot_confusion_matrix(cm, classes, title, out_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_fp_fn_bar(fp, fn, classes, title, out_path):
    idx = np.arange(len(classes))
    width = 0.4
    plt.figure(figsize=(12, 6))
    plt.bar(idx - width/2, fp, width, label="False Positives", color="#d62728")
    plt.bar(idx + width/2, fn, width, label="False Negatives", color="#1f77b4")
    plt.xticks(idx, classes, rotation=45, ha="right")
    plt.title(title)
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_pred_vs_true_counts(y_true, y_pred, title, out_path):
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    true_counts = df["true"].value_counts().rename("true_count")
    pred_counts = df["pred"].value_counts().rename("pred_count")
    merged = pd.concat([true_counts, pred_counts], axis=1).fillna(0).astype(int)
    merged = merged.sort_values("true_count", ascending=False)
    merged.plot(kind="bar", figsize=(12, 6), color=["#2ca02c", "#9467bd"])
    plt.title(title)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ============================================================
# PREDICT HELPERS
# ============================================================
def predict_honeypot_ensemble(df, ensemble_pack):
    features = ensemble_pack["features"]
    scaler = ensemble_pack["scaler"]
    encoder = ensemble_pack["encoder"]
    models = ensemble_pack["models"]

    aligned = align_features(clean_df(df), features)
    if len(aligned) == 0:
        return np.array([])

    Xs = scaler.transform(aligned)
    preds = []
    for name, model in models.items():
        raw = model.predict(Xs)
        preds.append(raw if raw.ndim == 1 else np.argmax(raw, axis=1))

    stacked = np.vstack(preds)
    voted = np.apply_along_axis(lambda row: np.bincount(row).argmax(), 0, stacked)
    labels = encoder.inverse_transform(voted)
    return labels

def predict_cic_per_day(paths, cic_models):
    final_preds = []
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        df = df.replace([np.inf, -np.inf], 0)
        if len(df) == 0:
            print(f"[SKIP] Empty {path}")
            continue
        day = os.path.basename(path).replace(".csv", "")
        day_models = {k: v for k, v in cic_models.items() if k.startswith(day)}
        if not day_models:
            print(f"[SKIP] No models for {day}")
            continue
        preds = []
        for key, pack in day_models.items():
            aligned = align_features(df, pack["features"])
            if len(aligned) == 0:
                continue
            try:
                scaled = pack["scaler"].transform(aligned)
                raw_pred = pack["model"].predict(scaled)
                if raw_pred.ndim > 1:
                    raw_pred = np.argmax(raw_pred, axis=1)
                pred_labels = pack["encoder"].inverse_transform(raw_pred)
                preds.append(pred_labels)
            except Exception as e:
                print(f"[ERROR] CIC prediction failed for {key}: {e}")
        if len(preds) == 0:
            print(f"[SKIP] No valid predictions for {day}")
            continue
        try:
            stacked = np.vstack(preds)
            voted = np.apply_along_axis(lambda row: np.bincount(row).argmax(), 0, stacked)
        except Exception:
            voted = preds[0]
        final_preds.extend(voted)
        print(f"[OK] Processed {day}: {len(voted)} samples")
    return np.array(final_preds)

# ============================================================
# EVALUATION HELPERS
# ============================================================
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

def write_eval_outputs(base_dirs, eval_group, eval_key, cm, y_true, y_pred, metrics_dict):
    plots_dir = os.path.join(base_dirs["plots"], eval_group, eval_key)
    reports_dir = os.path.join(base_dirs["reports"], eval_group, eval_key)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    classes = list(pd.Index(np.unique(y_true)).astype(str))

    plot_confusion_matrix(
        cm, classes,
        title=f"{eval_group}/{eval_key} Confusion Matrix",
        out_path=os.path.join(plots_dir, "confusion_matrix.png")
    )

    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    plot_fp_fn_bar(
        fp, fn, classes,
        title=f"{eval_group}/{eval_key} False Positives vs False Negatives",
        out_path=os.path.join(plots_dir, "fp_fn_bar.png")
    )

    plot_pred_vs_true_counts(
        y_true, y_pred,
        title=f"{eval_group}/{eval_key} Predicted vs True Counts",
        out_path=os.path.join(plots_dir, "pred_vs_true_counts.png")
    )

    summary = dict(metrics_dict)
    summary.update({
        "classes": classes,
        "false_positives": fp.tolist(),
        "false_negatives": fn.tolist(),
        "true_positives": np.diag(cm).tolist(),
        "true_negatives": (cm.sum() - (fp + fn + np.diag(cm))).tolist()
    })
    with open(os.path.join(reports_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

def evaluate_block(base_dirs, eval_group, eval_key, name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report_text = classification_report(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print("\n", "="*40)
    print(f" MODEL EVALUATION — {name} ")
    print("="*40)
    print("Overall Accuracy       :", acc)
    print("Balanced Accuracy      :", bal_acc)
    print("Macro-F1 Score         :", macro_f1)
    print("\n--- Classification Report ---")
    print(report_text)
    print("--- Confusion Matrix ---")
    print(cm)

    metrics_dict = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "report_text": report_text,
        "confusion_matrix": cm.tolist()
    }

    write_eval_outputs(base_dirs, eval_group, eval_key, cm, y_true, y_pred, metrics_dict)
    return metrics_dict

# ============================================================
# DYNAMIC RISK SCORING
# ============================================================
def dynamic_risk_score(row, counts_total, counts_by_label):
    base = RISK_SCORE.get(row["fusion_label"], 10)
    # Prevalence scaling: labels with more presence in this batch get slightly higher risk
    prevalence = counts_by_label.get(row["fusion_label"], 0) / max(1, counts_total)
    prevalence_boost = int(prevalence * 20)  # up to +20 based on share
    # Small jitter for realism (±3)
    jitter = np.random.randint(-3, 4)
    score = base + prevalence_boost + jitter
    return max(0, min(100, score))

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    folders = init_output_folders()
    hp_csv = auto_find_honeypot_csv()
    cic_paths = load_aligned_cic()
    hp_df = pd.read_csv(hp_csv, low_memory=False)

    # Load honeypot ensembles for 10k, 20k, 50k caps
    hp_ensembles = load_honeypot_ensembles()
    cic_models = load_cic_models()

    print("\n[Processing CIC Models]...")
    cic_pred_raw = predict_cic_per_day(cic_paths, cic_models)

    global_eval = {}
    fusion_runs = {}

    for cap_key, hp_pack in hp_ensembles.items():
        print(f"\n[Processing Honeypot Ensemble — {cap_key}]...")
        hp_pred_raw = predict_honeypot_ensemble(hp_df, hp_pack)

        L = min(len(hp_pred_raw), len(cic_pred_raw))
        fusion_df = pd.DataFrame({
            "honeypot_prediction": [harmonize(x) for x in hp_pred_raw[:L]],
            "cic_prediction": [harmonize(x) for x in cic_pred_raw[:L]]
        })

        def fusion_priority(hp, cic):
            if hp != "normal":
                return hp
            if cic != "normal":
                return cic
            return "normal"

        fusion_df["fusion_label"] = [
            fusion_priority(hp, cic) for hp, cic in zip(fusion_df["honeypot_prediction"], fusion_df["cic_prediction"])
        ]

        # Dual frameworks
        fusion_df["mitre_attack"] = fusion_df["fusion_label"].apply(lambda x: MITRE.get(x, "Unmapped"))
        fusion_df["nist_csf"] = fusion_df["fusion_label"].apply(lambda x: NIST_CSF.get(x, "Identify"))
        fusion_df["nist_severity"] = fusion_df["fusion_label"].apply(lambda x: SEV.get(x, "Low"))

        # Dynamic risk scoring per sample
        counts_by_label = fusion_df["fusion_label"].value_counts().to_dict()
        counts_total = int(fusion_df.shape[0])
        fusion_df["risk_score"] = fusion_df.apply(lambda r: dynamic_risk_score(r, counts_total, counts_by_label), axis=1)
        fusion_df["risk_category"] = fusion_df["risk_score"].apply(risk_category)

        fusion_df["_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Save per-cap outputs
        cap_metrics_dir = os.path.join(folders["metrics"], cap_key)
        cap_plots_dir = os.path.join(folders["plots"], cap_key)
        cap_reports_dir = os.path.join(folders["reports"], cap_key)
        os.makedirs(cap_metrics_dir, exist_ok=True)
        os.makedirs(cap_plots_dir, exist_ok=True)
        os.makedirs(cap_reports_dir, exist_ok=True)

        fusion_out_path = os.path.join(cap_metrics_dir, "fusion_output.csv")
        fusion_df.to_csv(fusion_out_path, index=False)

        # Global plots per cap
        plt.figure(figsize=(12, 5))
        sns.countplot(x="risk_category", hue="risk_category", data=fusion_df, palette="magma", legend=False)
        plt.title(f"{cap_key} Risk Category Distribution (Dynamic)")
        plt.savefig(os.path.join(cap_plots_dir, "risk_categories_dynamic.png"))
        plt.close()

        plt.figure(figsize=(12, 6))
        sns.countplot(
            x="fusion_label", hue="fusion_label",
            data=fusion_df,
            order=fusion_df["fusion_label"].value_counts().index,
            palette="coolwarm", legend=False
        )
        plt.title(f"{cap_key} Fusion Label Distribution")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(cap_plots_dir, "fusion_labels.png"))
        plt.close()

        # Decision tree per cap
        le = LabelEncoder()
        y = le.fit_transform(fusion_df["risk_category"])
        X = pd.DataFrame({
            "hp": LabelEncoder().fit_transform(fusion_df["honeypot_prediction"]),
            "cic": LabelEncoder().fit_transform(fusion_df["cic_prediction"])
        })
        tree = DecisionTreeClassifier(max_depth=5)
        tree.fit(X, y)
        plt.figure(figsize=(20, 10))
        plot_tree(tree, filled=True, feature_names=X.columns, class_names=list(le.classes_), fontsize=8)
        plt.savefig(os.path.join(cap_plots_dir, "decision_tree_risk.png"))
        plt.close()

        print("\n==============================")
        print(f"Fusion pipeline complete for {cap_key}!")
        print("==============================")
        print(f"Samples: {len(fusion_df)}")
        print(f"Outputs: {cap_metrics_dir}/")

        # Per-cap evaluations
        eval_group = cap_key
        eval_results = {}

        eval_results["CIC_vs_Honeypot"] = evaluate_block(
            folders, eval_group, "CIC_vs_Honeypot",
            name=f"{cap_key}: CIC vs Honeypot",
            y_true=fusion_df["honeypot_prediction"].values,
            y_pred=fusion_df["cic_prediction"].values
        )
        eval_results["Fusion_vs_Honeypot"] = evaluate_block(
            folders, eval_group, "Fusion_vs_Honeypot",
            name=f"{cap_key}: Fusion vs Honeypot",
            y_true=fusion_df["honeypot_prediction"].values,
            y_pred=fusion_df["fusion_label"].values
        )
        eval_results["Fusion_vs_CIC"] = evaluate_block(
            folders, eval_group, "Fusion_vs_CIC",
            name=f"{cap_key}: Fusion vs CIC",
            y_true=fusion_df["cic_prediction"].values,
            y_pred=fusion_df["fusion_label"].values
        )
        eval_results["Fusion_vs_Baseline"] = evaluate_block(
            folders, eval_group, "Fusion_vs_Baseline",
            name=f"{cap_key}: Fusion vs Baseline (Honeypot)",
            y_true=fusion_df["honeypot_prediction"].values,
            y_pred=fusion_df["fusion_label"].values
        )

        meta_path = os.path.join(cap_metrics_dir, "evaluation_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(eval_results, f, indent=4)
        print(f"[OK] Saved {cap_key} evaluation metadata to {meta_path}")

        # Per-attack summaries and charts (per cap)
        attack_types = sorted(fusion_df["fusion_label"].unique())
        for attack in attack_types:
            subfolder = os.path.join(cap_reports_dir, attack)
            os.makedirs(subfolder, exist_ok=True)
            subset = fusion_df[fusion_df["fusion_label"] == attack]
            summary = subset["risk_category"].value_counts().to_dict()
            for cat in ["Informational", "Low", "Medium", "High", "Critical"]:
                summary.setdefault(cat, 0)
            summary["total"] = int(len(subset))
            with open(os.path.join(subfolder, "risk_summary.json"), "w") as f:
                json.dump(summary, f, indent=4)

            plt.figure(figsize=(8, 4))
            sns.countplot(
                x="risk_category", hue="risk_category",
                data=subset, palette="viridis", legend=False,
                order=["Informational", "Low", "Medium", "High", "Critical"]
            )
            plt.title(f"{cap_key} {attack.capitalize()} Risk Category Distribution (Dynamic)")
            plt.xlabel("Risk Category")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(os.path.join(subfolder, "risk_distribution_dynamic.png"))
            plt.close()

        print(f"[OK] Saved per-attack summaries for {cap_key} to {cap_reports_dir}/")

        # Splunk ingestion metadata per cap
        splunk_metadata = []
        for label in sorted(fusion_df["fusion_label"].unique()):
            subset = fusion_df[fusion_df["fusion_label"] == label]
            mitre = subset["mitre_attack"].iloc[0] if len(subset) > 0 else "Unmapped"
            nist_csf = subset["nist_csf"].iloc[0] if len(subset) > 0 else "Identify"
            risk_counts = subset["risk_category"].value_counts().to_dict()
            splunk_metadata.append({
                "fusion_label": label,
                "total_samples": int(len(subset)),
                "risk_distribution": risk_counts,
                "mitre_attack": mitre,
                "nist_csf_functions": nist_csf,
                "suggested_sourcetype": "json",
                "suggested_index": "soc_fusion"
            })
        with open(os.path.join(cap_reports_dir, "splunk_ingestion_metadata.json"), "w") as f:
            json.dump(splunk_metadata, f, indent=4)
        print(f"[OK] Saved Splunk ingestion metadata for {cap_key}.")

        fusion_runs[cap_key] = fusion_df
        global_eval[cap_key] = {
            "CIC_vs_Honeypot": eval_results["CIC_vs_Honeypot"],
            "Fusion_vs_Honeypot": eval_results["Fusion_vs_Honeypot"],
            "Fusion_vs_CIC": eval_results["Fusion_vs_CIC"],
            "Fusion_vs_Baseline": eval_results["Fusion_vs_Baseline"]
        }

    # ====== GLOBAL COMPARISON ACROSS CAPS ======
    global_summary = {"per_cap": {}}
    for cap_key, df in fusion_runs.items():
        cap_entry = {}
        cap_entry["fusion_distribution"] = df["fusion_label"].value_counts().to_dict()
        cap_entry["total_samples"] = int(len(df))
        cap_entry["agreement_rate_hp_cic"] = float((df["honeypot_prediction"] == df["cic_prediction"]).mean())
        cap_entry["risk_distribution_global"] = df["risk_category"].value_counts().to_dict()
        global_summary["per_cap"][cap_key] = cap_entry

    global_summary["evaluations"] = global_eval

    with open(os.path.join(folders["reports"], "global_comparison_summary.json"), "w") as f:
        json.dump(global_summary, f, indent=4)
    print("[OK] Saved global comparison summary across caps.")

    # Executive plot comparing cap distributions
    plt.figure(figsize=(12, 6))
    dist_df = []
    for cap_key, df in fusion_runs.items():
        counts = df["fusion_label"].value_counts()
        for label, cnt in counts.items():
            dist_df.append({"cap": cap_key, "label": label, "count": cnt})
    dist_df = pd.DataFrame(dist_df)
    if not dist_df.empty:
        sns.barplot(x="cap", y="count", hue="label", data=dist_df, palette="tab10")
        plt.title("Fusion label distribution per cap")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["plots"], "fusion_label_distribution_per_cap.png"))
        plt.close()

    print("\nAll outputs written under fusion_outputs/")

if __name__ == "__main__":
    main()
