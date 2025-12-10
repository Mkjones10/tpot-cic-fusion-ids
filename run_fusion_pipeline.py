#!/usr/bin/env python3
import os, json, glob, shutil, joblib
import numpy as np, pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, balanced_accuracy_score, f1_score
)

sns.set(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 120

# ============================================================
# CLEAN + ALIGN HELPERS
# ============================================================
def clean_df(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_df = pd.DataFrame()
    for col in df.columns:
        try:
            numeric_df[col] = pd.to_numeric(df[col])
        except Exception:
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
# OUTPUT FOLDERS
# ============================================================
def init_output_folders():
    base = "fusion_outputs"
    if os.path.exists(base):
        shutil.rmtree(base)
    folders = [base, f"{base}/plots", f"{base}/reports", f"{base}/metrics"]
    for f in folders:
        os.makedirs(f, exist_ok=True)
    return {"base": base, "plots": f"{base}/plots",
            "reports": f"{base}/reports", "metrics": f"{base}/metrics"}

# ============================================================
# MODEL LOADING HELPERS
# ============================================================
def auto_find_honeypot_csv():
    for f in os.listdir(os.getcwd()):
        if f.endswith(".csv") and ("tpot" in f.lower() or "honeypot" in f.lower()):
            return os.path.abspath(f)
    raise SystemExit("ERROR: No honeypot dataset found.")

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
    "adbhoney":"credential_access","cowrie":"credential_access","ftp":"credential_access",
    "ssh":"credential_access","rdp":"credential_access","telnet":"credential_access",
    "mailoney":"initial_access","sqlmap":"initial_access","phpmyadmin":"initial_access",
    "conpot":"reconnaissance","miniprint":"reconnaissance","ipphoney":"reconnaissance",
    "nmap":"reconnaissance","portscan":"reconnaissance",
    "dionaea":"execution","worm":"execution","trojan":"execution","powershell":"execution","cmd":"execution",
    "elasticpot":"denial_of_service","suricata":"denial_of_service","synflood":"denial_of_service",
    "udp":"denial_of_service","icmp":"denial_of_service","redishoneypot":"denial_of_service",
    "ransomware":"impact",
    "p0f":"baseline","normal":"baseline"
}

MITRE_BRIEF = {
    "credential_access":"Credential Access – T1110",
    "initial_access":"Initial Access – T1190",
    "reconnaissance":"Reconnaissance – T1595",
    "execution":"Execution – T1059",
    "denial_of_service":"Impact – T1498/T1499",
    "impact":"Impact – T1486",
    "baseline":"Baseline – Not mapped"
}

MITRE_DETAILED = {
    "credential_access": [
        "T1110: Brute Force","T1110.001: Password Guessing","T1110.002: Password Cracking",
        "T1110.003: Password Spraying","T1110.004: Credential Stuffing"
    ],
    "initial_access": [
        "T1190: Exploit Public-Facing Application","T1566: Phishing",
        "T1566.001: Spearphishing Attachment","T1566.002: Spearphishing Link","T1566.003: Spearphishing via Service"
    ],
    "reconnaissance": [
        "T1595: Active Scanning","T1595.001: Scanning IP Blocks",
        "T1595.002: Vulnerability Scanning","T1595.003: Wordlist Scanning"
    ],
    "execution": [
        "T1059: Command and Scripting Interpreter","T1059.001: PowerShell",
        "T1059.003: Windows Command Shell","T1059.005: Visual Basic","T1059.006: Python"
    ],
    "denial_of_service": [
        "T1499: Endpoint Denial of Service","T1499.001: OS Exhaustion Flood",
        "T1499.002: Service Exhaustion Flood","T1499.003: Application Exhaustion Flood",
        "T1499.004: Network Exhaustion Flood"
    ],
    "impact": [
        "T1486: Data Encrypted for Impact","T1485: Data Destruction","T1490: Inhibit System Recovery"
    ],
    "baseline": ["Not mapped – environmental telemetry"]
}


# ============================================================
# NIST CSF MAPPINGS
# ============================================================
NIST_CSF_BRIEF = {
    "baseline": "Identify",
    "reconnaissance": "Identify",
    "credential_access": "Protect",
    "initial_access": "Protect",
    "execution": "Detect",
    "denial_of_service": "Respond",
    "impact": "Recover"
}

NIST_CSF_DETAILED = {
    "baseline": ["ID.AM: Asset Management","ID.BE: Business Environment"],
    "reconnaissance": ["ID.RA: Risk Assessment","ID.RM: Risk Management Strategy"],
    "credential_access": ["PR.AC: Access Control","PR.DS: Data Security"],
    "initial_access": ["PR.IP: Information Protection Processes","PR.AC: Access Control"],
    "execution": ["DE.CM: Security Continuous Monitoring","DE.DP: Detection Processes"],
    "denial_of_service": ["RS.MI: Mitigation","RS.CO: Communications"],
    "impact": ["RC.RP: Recovery Planning","RC.IM: Improvements"]
}

SEV = {
    "baseline":"Low","reconnaissance":"Low","credential_access":"Moderate",
    "initial_access":"Moderate","execution":"High","denial_of_service":"High","impact":"Critical"
}

def risk_category(v):
    if v <= 25: return "Informational"
    if v <= 50: return "Low"
    if v <= 70: return "Medium"
    if v <= 85: return "High"
    return "Critical"

def harmonize(label):
    l = str(label).strip().lower()
    return HARM.get(l, "baseline")

def map_mitre(label, detailed=False):
    return MITRE_DETAILED.get(label, ["Unmapped"]) if detailed else MITRE_BRIEF.get(label, "Unmapped")

def map_nist(label, detailed=False):
    return NIST_CSF_DETAILED.get(label, ["Unmapped"]) if detailed else NIST_CSF_BRIEF.get(label, "Identify")

# ============================================================
# FUSION PRIORITY (Balanced Voting)
# ============================================================
def fusion_priority(hp, cic):
    if hp == cic:
        return hp
    if hp == "baseline" and cic != "baseline":
        return cic
    if cic == "baseline" and hp != "baseline":
        return hp
    return sorted([hp, cic])[0]

# ============================================================
# DYNAMIC RISK SCORING
# ============================================================
def dynamic_risk_score(row, counts_total, counts_by_label):
    sev_map = {"Low":20,"Moderate":50,"High":80,"Critical":95}
    base = sev_map.get(SEV.get(row["fusion_label"], "Low"), 20)
    prevalence = counts_by_label.get(row["fusion_label"],0)/max(1,counts_total)
    prevalence_boost = int(prevalence*20)
    jitter = np.random.randint(-3,4)
    return max(0, min(100, base + prevalence_boost + jitter))

# ============================================================
# EVALUATION HELPERS
# ============================================================
ALL_LABELS = ["baseline","credential_access","denial_of_service","execution","initial_access","reconnaissance"]

def evaluate_block(y_true, y_pred, name):
    labels = ALL_LABELS
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels, target_names=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n", "="*40)
    print(f" MODEL EVALUATION — {name} ")
    print("="*40)
    print("Overall Accuracy       :", acc)
    print("Balanced Accuracy      :", bal_acc)
    print("Macro-F1 Score         :", macro_f1)
    print("\n--- Classification Report ---")
    print(report)
    print("--- Confusion Matrix ---")
    print(cm)

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "report_text": report,
        "confusion_matrix": cm.tolist()
    }

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    folders = init_output_folders()

    hp_ensembles = load_honeypot_ensembles()
    cic_models = load_cic_models()
    cic_paths = load_aligned_cic()
    hp_csv = auto_find_honeypot_csv()
    hp_df = pd.read_csv(hp_csv, low_memory=False)

    # CIC predictions harmonized
    cic_pred_cats = []
    for path in cic_paths:
        df = pd.read_csv(path, low_memory=False)
        df = clean_df(df)
        preds_per_model = []
        for key, pack in cic_models.items():
            aligned = align_features(df, pack["features"])
            if len(aligned) == 0:
                continue
            scaled = pack["scaler"].transform(aligned)
            raw_pred = pack["model"].predict(scaled)
            if raw_pred.ndim > 1:
                raw_pred = np.argmax(raw_pred, axis=1)
            decoded = pack["encoder"].inverse_transform(raw_pred)
            harmonized_cats = np.array([harmonize(x) for x in decoded], dtype=object)
            preds_per_model.append(harmonized_cats)
        if preds_per_model:
            stacked = np.vstack(preds_per_model)
            voted = []
            for i in range(stacked.shape[1]):
                counts = Counter(stacked[:, i].tolist())
                top = counts.most_common()
                tied = sorted([cat for cat, c in top if c == top[0][1]])
                voted.append(tied[0])
            cic_pred_cats.extend(voted)

    # Fusion runs per cap
    fusion_runs = {}
    for cap_key, hp_pack in hp_ensembles.items():
        aligned = align_features(clean_df(hp_df), hp_pack["features"])
        Xs = hp_pack["scaler"].transform(aligned)
        hp_preds = []
        for name, model in hp_pack["models"].items():
            raw = model.predict(Xs)
            if raw.ndim > 1:
                raw = np.argmax(raw, axis=1)
            hp_preds.append(raw)
        stacked = np.vstack(hp_preds)
        voted = np.apply_along_axis(lambda row: np.bincount(row).argmax(), 0, stacked)
        hp_pred_raw = hp_pack["encoder"].inverse_transform(voted)

        L = min(len(hp_pred_raw), len(cic_pred_cats))
        fusion_df = pd.DataFrame({
            "honeypot_prediction": [harmonize(x) for x in hp_pred_raw[:L]],
            "cic_prediction": cic_pred_cats[:L]
        })
        fusion_df["fusion_label"] = [
            fusion_priority(hp, cic) for hp, cic in zip(fusion_df["honeypot_prediction"], fusion_df["cic_prediction"])
        ]

        # Add mappings
        fusion_df["mitre_brief"] = fusion_df["fusion_label"].apply(lambda x: map_mitre(x, detailed=False))
        fusion_df["mitre_detailed"] = fusion_df["fusion_label"].apply(lambda x: map_mitre(x, detailed=True))
        fusion_df["nist_brief"] = fusion_df["fusion_label"].apply(lambda x: map_nist(x, detailed=False))
        fusion_df["nist_detailed"] = fusion_df["fusion_label"].apply(lambda x: map_nist(x, detailed=True))
        fusion_df["severity"] = fusion_df["fusion_label"].apply(lambda x: SEV.get(x, "Low"))

        # Dynamic risk scoring
        counts_by_label = fusion_df["fusion_label"].value_counts().to_dict()
        total = len(fusion_df)
        fusion_df["risk_score"] = fusion_df.apply(
            lambda r: dynamic_risk_score(r, total, counts_by_label), axis=1
        )
        fusion_df["risk_category"] = fusion_df["risk_score"].apply(risk_category)

        # Save outputs
        out_csv = os.path.join(folders["metrics"], f"{cap_key}_fusion_output.csv")
        fusion_df.to_csv(out_csv, index=False)

        # Evaluate
        eval_results = {}
        eval_results["Fusion_vs_Honeypot"] = evaluate_block(
            fusion_df["honeypot_prediction"], fusion_df["fusion_label"], f"{cap_key}: Fusion vs Honeypot"
        )
        eval_results["Fusion_vs_CIC"] = evaluate_block(
            fusion_df["cic_prediction"], fusion_df["fusion_label"], f"{cap_key}: Fusion vs CIC"
        )

        with open(os.path.join(folders["reports"], f"{cap_key}_evaluation.json"), "w") as f:
            json.dump(eval_results, f, indent=4)

        fusion_runs[cap_key] = fusion_df

    # ============================================================
    # GLOBAL FUSION SUMMARY + PLOTS
    # ============================================================
    if len(fusion_runs) > 0:
        all_fusion = pd.concat(fusion_runs.values(), ignore_index=True)

        # Save consolidated CSV
        all_fusion_csv = os.path.join(folders["metrics"], "global_fusion_output.csv")
        all_fusion.to_csv(all_fusion_csv, index=False)

        # Label distribution plot
        plt.figure(figsize=(9,5))
        order = all_fusion["fusion_label"].value_counts().index.tolist()
        sns.countplot(x="fusion_label", data=all_fusion, order=order, palette="tab10")
        plt.title("Global Fusion Label Distribution")
        plt.xlabel("Label")
        plt.ylabel("Count")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["plots"], "global_fusion_distribution.png"))
        plt.close()

        # Risk category plot
        plt.figure(figsize=(9,5))
        risk_order = ["Informational","Low","Medium","High","Critical"]
        sns.countplot(x="risk_category", data=all_fusion, order=risk_order, palette="Set2")
        plt.title("Global Risk Category Distribution")
        plt.xlabel("Risk Category")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["plots"], "global_risk_distribution.png"))
        plt.close()

        # Severity plot
        plt.figure(figsize=(9,5))
        sev_order = ["Low","Moderate","High","Critical"]
        sns.countplot(x="severity", data=all_fusion, order=sev_order, palette="Set1")
        plt.title("Global Severity Distribution")
        plt.xlabel("Severity")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(folders["plots"], "global_severity_distribution.png"))
        plt.close()

        # Executive summary JSON
        label_counts = all_fusion["fusion_label"].value_counts()
        label_prevalence = (label_counts / len(all_fusion)).round(4).to_dict()
        risk_counts = all_fusion["risk_category"].value_counts().to_dict()
        sev_counts = all_fusion["severity"].value_counts().to_dict()
        risk_stats = {
            "min": float(all_fusion["risk_score"].min()),
            "max": float(all_fusion["risk_score"].max()),
            "mean": float(all_fusion["risk_score"].mean()),
            "median": float(all_fusion["risk_score"].median())
        }

        per_label_mappings = {}
        for lbl in label_counts.index.tolist():
            per_label_mappings[lbl] = {
                "mitre_brief": map_mitre(lbl, detailed=False),
                "mitre_detailed": map_mitre(lbl, detailed=True),
                "nist_brief": map_nist(lbl, detailed=False),
                "nist_detailed": map_nist(lbl, detailed=True),
            }

        # Top risky samples snapshot (indices only for reference)
        top_risky = (
            all_fusion.sort_values("risk_score", ascending=False)
                      .head(20)[["fusion_label","severity","risk_score","risk_category"]]
        )
        top_risky_records = top_risky.to_dict(orient="records")

        global_summary = {
            "total_samples": int(len(all_fusion)),
            "fusion_label_counts": label_counts.to_dict(),
            "fusion_label_prevalence": label_prevalence,
            "risk_category_counts": risk_counts,
            "severity_counts": sev_counts,
            "risk_score_stats": risk_stats,
            "per_label_mappings": per_label_mappings,
            "top_20_high_risk": top_risky_records
        }

        with open(os.path.join(folders["reports"], "global_fusion_summary.json"), "w") as f:
            json.dump(global_summary, f, indent=4)

        print("[OK] Global fusion outputs written: plots, CSV, and executive summary.")
    else:
        print("[WARN] No fusion runs collected; skipping global summary.")

    print("\nAll outputs written under fusion_outputs/")

if __name__ == "__main__":
    main()
