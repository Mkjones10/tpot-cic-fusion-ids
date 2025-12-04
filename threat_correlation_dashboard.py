#!/usr/bin/env python3
"""
Threat Correlation Dashboard (Aligned with Fusion Pipeline)
Author: Maxine Jones (Team Lead)
Purpose: Generate per-cap and global SOC-grade visualizations and metadata from fusion outputs.
Inputs: fusion_outputs/metrics/<cap_key>/fusion_output.csv (cap_10000, cap_20000, cap_50000)
Outputs:
  - fusion_outputs/correlation_dashboard/<cap_key>/{plots, reports, csv}
  - fusion_outputs/correlation_dashboard/global/{plots, reports, csv}
Figures include:
  - Timelines (minute/hour/day)
  - MITRE technique frequency
  - NIST severity breakdowns (stacked bars)
  - Attack-type correlation heatmap
  - Burst detection plots
  - Per-attack stacked severity charts
  - Executive combined figures across caps
Metadata:
  - JSON summaries, CSV exports, and a Figure Index per cap and for global aggregation
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ----------------------------
# Matplotlib default styling
# ----------------------------
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
sns.set_context("notebook")
sns.set_style("whitegrid")


# ============================================================
# CONFIG
# ============================================================
CAP_KEYS = ["cap_10000", "cap_20000", "cap_50000"]
FUSION_BASE = "fusion_outputs/metrics"
DASHBOARD_BASE = "fusion_outputs/correlation_dashboard"

# Ensure base dirs
os.makedirs(DASHBOARD_BASE, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================
def ensure_dirs(base):
    paths = {
        "base": base,
        "plots": os.path.join(base, "plots"),
        "reports": os.path.join(base, "reports"),
        "csv": os.path.join(base, "csv")
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def load_fusion_csv(cap_key):
    path = os.path.join(FUSION_BASE, cap_key, "fusion_output.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing fusion CSV for {cap_key}: {path}")
    df = pd.read_csv(path, low_memory=False)
    # timestamp normalization
    if "_time" in df.columns:
        df["timestamp"] = pd.to_datetime(df["_time"], errors="coerce")
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(datetime.now())  # fallback
    # enforce expected columns if present
    expected_cols = [
        "fusion_label", "honeypot_prediction", "cic_prediction",
        "mitre_attack", "nist_csf", "nist_severity",
        "risk_score", "risk_category", "timestamp"
    ]
    for c in expected_cols:
        if c not in df.columns:
            # create sensible defaults
            if c in ["mitre_attack", "nist_csf", "nist_severity", "risk_category"]:
                df[c] = "Unmapped"
            elif c == "risk_score":
                df[c] = 0
    return df


def safe_value_counts(series):
    try:
        return series.value_counts()
    except Exception:
        return pd.Series(dtype=int)


def export_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)


def export_csv(path, df_or_series):
    if isinstance(df_or_series, pd.Series):
        df_or_series.to_csv(path, header=True)
    else:
        df_or_series.to_csv(path, index=True)


def figure_save(fig_path):
    plt.tight_layout()
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()


# ============================================================
# PLOTTING
# ============================================================
def plot_timeline(df, label, out_path):
    ax = df.plot(linewidth=1.2)
    ax.set_title(label)
    ax.set_xlabel("Time")
    ax.set_ylabel("Event Count")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    figure_save(out_path)


def plot_mitre_frequency(df, out_path):
    counts = safe_value_counts(df["mitre_attack"])
    plt.figure(figsize=(10, 6))
    sns.barplot(x=counts.values, y=counts.index, orient="h", palette="tab10")
    plt.title("MITRE Technique Frequency")
    plt.xlabel("Count")
    plt.ylabel("MITRE Technique")
    figure_save(out_path)


def plot_nist_severity_stacked(df, out_path):
    pivot = df.pivot_table(index="fusion_label", columns="nist_severity", values="risk_score", aggfunc="count").fillna(0)
    pivot = pivot.sort_values(by=list(pivot.columns), ascending=False)
    pivot.plot(kind="bar", stacked=True, figsize=(12, 6), colormap="viridis")
    plt.title("NIST Severity Breakdown by Attack Type (Stacked)")
    plt.xlabel("Attack Type (fusion_label)")
    plt.ylabel("Event Count")
    plt.xticks(rotation=45, ha="right")
    figure_save(out_path)


def plot_attack_correlation(per_min, out_path):
    corr = per_min.corr(method="pearson")
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, cmap="magma", annot=True, fmt=".2f")
    plt.title("Attack-Type Correlation Matrix (Per-Minute)")
    figure_save(out_path)
    export_csv(out_path.replace(".png", ".csv"), corr)


def plot_bursts(per_min, out_path):
    total = per_min.sum(axis=1)
    thr = total.mean() + 3 * total.std()
    bursts = total[total >= thr]
    plt.figure(figsize=(12, 5))
    plt.plot(total.index, total.values, label="Total events", linewidth=1.2)
    plt.axhline(thr, color="red", linestyle="--", label="Burst threshold")
    plt.scatter(bursts.index, bursts.values, color="red", s=20, label="Burst")
    plt.title("Attack Burst Detection (Per-Minute)")
    plt.xlabel("Time")
    plt.ylabel("Event Count")
    plt.legend()
    plt.grid(alpha=0.3)
    figure_save(out_path)
    export_csv(out_path.replace(".png", ".csv"), bursts.to_frame(name="burst_total"))


def plot_per_attack_severity(df, out_dir):
    labels = sorted(df["fusion_label"].dropna().unique())
    for label in labels:
        subset = df[df["fusion_label"] == label]
        sev_counts = subset["nist_severity"].value_counts().reindex(
            ["Low", "Moderate", "High", "Critical", "Informational"], fill_value=0
        )
        plt.figure(figsize=(8, 4))
        sns.barplot(x=sev_counts.index, y=sev_counts.values, palette="magma")
        plt.title(f"{label.capitalize()} – NIST Severity Distribution")
        plt.xlabel("NIST Severity")
        plt.ylabel("Count")
        plt.xticks(rotation=30)
        figure_save(os.path.join(out_dir, f"severity_{label}.png"))
        export_csv(os.path.join(out_dir, f"severity_{label}.csv"), sev_counts)


# ============================================================
# TIME SERIES
# ============================================================
def build_timelines(df, csv_dir, plots_dir):
    base = df.copy()
    base = base.dropna(subset=["timestamp"])
    base["timestamp"] = pd.to_datetime(base["timestamp"], errors="coerce")
    base.set_index("timestamp", inplace=True)

    # Counts per fusion_label at different granularities
    per_min = base.resample("1T").fusion_label.value_counts().unstack().fillna(0)
    per_hour = base.resample("1H").fusion_label.value_counts().unstack().fillna(0)
    per_day = base.resample("1D").fusion_label.value_counts().unstack().fillna(0)

    export_csv(os.path.join(csv_dir, "timeline_per_minute.csv"), per_min)
    export_csv(os.path.join(csv_dir, "timeline_per_hour.csv"), per_hour)
    export_csv(os.path.join(csv_dir, "timeline_per_day.csv"), per_day)

    # Plot multi-line timelines
    plt.figure(figsize=(16, 6))
    plot_timeline(per_min, "Fusion Timeline (1‑minute resolution)", os.path.join(plots_dir, "timeline_min.png"))
    plt.figure(figsize=(16, 6))
    plot_timeline(per_hour, "Fusion Timeline (hourly)", os.path.join(plots_dir, "timeline_hour.png"))
    plt.figure(figsize=(16, 6))
    plot_timeline(per_day, "Fusion Timeline (daily)", os.path.join(plots_dir, "timeline_day.png"))

    return per_min, per_hour, per_day


# ============================================================
# METADATA + FIGURE INDEX
# ============================================================
def build_metadata(df, paths):
    meta = {
        "total_rows": int(len(df)),
        "timestamp_min": str(pd.to_datetime(df["timestamp"]).min()),
        "timestamp_max": str(pd.to_datetime(df["timestamp"]).max()),
        "missing_values_total": int(df.isna().sum().sum()),
        "fusion_label_counts": safe_value_counts(df["fusion_label"]).to_dict(),
        "honeypot_prediction_counts": safe_value_counts(df.get("honeypot_prediction", pd.Series())).to_dict(),
        "cic_prediction_counts": safe_value_counts(df.get("cic_prediction", pd.Series())).to_dict(),
        "nist_severity_counts": safe_value_counts(df.get("nist_severity", pd.Series())).to_dict(),
        "risk_category_counts": safe_value_counts(df.get("risk_category", pd.Series())).to_dict(),
        "mitre_attack_counts": safe_value_counts(df.get("mitre_attack", pd.Series())).to_dict(),
    }
    export_json(os.path.join(paths["reports"], "metadata_summary.json"), meta)
    export_csv(os.path.join(paths["csv"], "fusion_label_counts.csv"), pd.Series(meta["fusion_label_counts"]))
    return meta


def figure_index(paths):
    # enumerate plots
    figures = []
    for root, _, files in os.walk(paths["plots"]):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
                rel = os.path.relpath(os.path.join(root, f), paths["base"])
                figures.append(rel)
    index = {"generated_figures": sorted(figures)}
    export_json(os.path.join(paths["reports"], "figure_index.json"), index)
    return index


# ============================================================
# PER-CAP DASHBOARD
# ============================================================
def process_cap(cap_key):
    cap_dir = os.path.join(DASHBOARD_BASE, cap_key)
    paths = ensure_dirs(cap_dir)

    # Load fusion outputs for this cap
    df = load_fusion_csv(cap_key)

    # Build timelines
    per_min, per_hour, per_day = build_timelines(df, paths["csv"], paths["plots"])

    # MITRE frequency
    plt.figure(figsize=(12, 6))
    plot_mitre_frequency(df, os.path.join(paths["plots"], "mitre_frequency.png"))

    # NIST severity stacked by attack type
    plt.figure(figsize=(12, 6))
    plot_nist_severity_stacked(df, os.path.join(paths["plots"], "nist_severity_stacked.png"))

    # Correlation heatmap across attack types (per-minute)
    plt.figure(figsize=(10, 7))
    plot_attack_correlation(per_min, os.path.join(paths["plots"], "correlation_matrix.png"))

    # Burst detection
    plt.figure(figsize=(12, 5))
    plot_bursts(per_min, os.path.join(paths["plots"], "attack_bursts.png"))

    # Per-attack severity bars
    per_attack_dir = os.path.join(paths["plots"], "per_attack_severity")
    os.makedirs(per_attack_dir, exist_ok=True)
    plot_per_attack_severity(df, per_attack_dir)

    # Metadata + figure index
    meta = build_metadata(df, paths)
    idx = figure_index(paths)

    print(f"[OK] Correlation dashboard generated for {cap_key}: {paths['base']}")
    return {"cap_key": cap_key, "paths": paths, "meta": meta, "figures": idx}


# ============================================================
# GLOBAL DASHBOARD (COMBINED CAPS)
# ============================================================
def process_global():
    global_dir = os.path.join(DASHBOARD_BASE, "global")
    paths = ensure_dirs(global_dir)

    # Load and combine all caps
    frames = []
    caps_loaded = []
    for cap in CAP_KEYS:
        try:
            df = load_fusion_csv(cap)
            df["cap"] = cap
            frames.append(df)
            caps_loaded.append(cap)
        except FileNotFoundError:
            print(f"[WARN] Skipping missing cap: {cap}")
    if not frames:
        raise SystemExit("No caps were loaded; cannot build global dashboard.")
    all_df = pd.concat(frames, ignore_index=True)

    # Build timelines (global)
    per_min, per_hour, per_day = build_timelines(all_df, paths["csv"], paths["plots"])

    # Executive figure: fusion label distribution per cap (stacked)
    label_cap_counts = all_df.groupby(["cap", "fusion_label"]).size().reset_index(name="count")
    plt.figure(figsize=(12, 6))
    sns.barplot(data=label_cap_counts, x="cap", y="count", hue="fusion_label", palette="tab10")
    plt.title("Fusion Label Distribution per Cap (Global)")
    plt.xlabel("Cap")
    plt.ylabel("Count")
    figure_save(os.path.join(paths["plots"], "fusion_label_distribution_per_cap.png"))
    export_csv(os.path.join(paths["csv"], "fusion_label_distribution_per_cap.csv"), label_cap_counts)

    # Executive figure: NIST severity distribution per cap (stacked)
    sev_cap_counts = all_df.groupby(["cap", "nist_severity"]).size().reset_index(name="count")
    plt.figure(figsize=(12, 6))
    sns.barplot(data=sev_cap_counts, x="cap", y="count", hue="nist_severity", palette="viridis")
    plt.title("NIST Severity Distribution per Cap (Global)")
    plt.xlabel("Cap")
    plt.ylabel("Count")
    figure_save(os.path.join(paths["plots"], "nist_severity_distribution_per_cap.png"))
    export_csv(os.path.join(paths["csv"], "nist_severity_distribution_per_cap.csv"), sev_cap_counts)

    # Global MITRE frequency
    mitre_counts = all_df["mitre_attack"].value_counts()
    plt.figure(figsize=(12, 6))
    sns.barplot(x=mitre_counts.values, y=mitre_counts.index, orient="h", palette="tab10")
    plt.title("Global MITRE Technique Frequency")
    plt.xlabel("Count")
    plt.ylabel("MITRE Technique")
    figure_save(os.path.join(paths["plots"], "global_mitre_frequency.png"))
    export_csv(os.path.join(paths["csv"], "global_mitre_frequency.csv"), mitre_counts)

    # Correlation matrix (per-minute, global)
    plt.figure(figsize=(10, 7))
    plot_attack_correlation(per_min, os.path.join(paths["plots"], "global_correlation_matrix.png"))

    # Burst detection (global)
    plt.figure(figsize=(12, 5))
    plot_bursts(per_min, os.path.join(paths["plots"], "global_attack_bursts.png"))

    # Metadata + figure index
    meta = build_metadata(all_df, paths)
    meta.update({"caps_included": caps_loaded})
    export_json(os.path.join(paths["reports"], "metadata_summary.json"), meta)
    idx = figure_index(paths)

    print(f"[OK] Global correlation dashboard generated: {paths['base']}")
    return {"paths": paths, "meta": meta, "figures": idx}


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n==============================")
    print(" THREAT CORRELATION DASHBOARD ")
    print("==============================\n")

    # Per-cap dashboards
    per_cap_artifacts = []
    for cap in CAP_KEYS:
        try:
            artifacts = process_cap(cap)
            per_cap_artifacts.append(artifacts)
        except FileNotFoundError as e:
            print(f"[WARN] {e}")

    # Global dashboard
    global_artifacts = process_global()

    # Executive index across all
    executive_index = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "per_cap": [
            {
                "cap": a["cap_key"],
                "plots_dir": a["paths"]["plots"],
                "reports_dir": a["paths"]["reports"],
                "csv_dir": a["paths"]["csv"],
                "figure_index": a["figures"]["generated_figures"],
                "key_counts": {
                    "fusion_label_counts": a["meta"]["fusion_label_counts"],
                    "nist_severity_counts": a["meta"]["nist_severity_counts"],
                    "risk_category_counts": a["meta"]["risk_category_counts"],
                    "mitre_attack_counts": a["meta"]["mitre_attack_counts"]
                }
            } for a in per_cap_artifacts
        ],
        "global": {
            "plots_dir": global_artifacts["paths"]["plots"],
            "reports_dir": global_artifacts["paths"]["reports"],
            "csv_dir": global_artifacts["paths"]["csv"],
            "figure_index": global_artifacts["figures"]["generated_figures"],
            "caps_included": global_artifacts["meta"].get("caps_included", [])
        }
    }
    export_json(os.path.join(DASHBOARD_BASE, "executive_figure_index.json"), executive_index)

    print("\nDashboard Generated:")
    print(f"- Base: {DASHBOARD_BASE}")
    print("- Per-cap and global plots, CSVs, and JSON metadata created.")
    print("- See executive_figure_index.json for a single reference to all figures.")
    print("Done.\n")


if __name__ == "__main__":
    main()
