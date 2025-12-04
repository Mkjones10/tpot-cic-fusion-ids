#!/usr/bin/env python3
import os
import json
import pandas as pd

LOG_BASE = r"C:\Users\Dell\Desktop\CYBR 520\honeypot-telemetry-lab\tpot_logs"
OUTPUT_FILE = "tpot_final_dataset.csv"
STATS_FILE = "honeypot_stats.json"

HONEYPOTS = [
    "adbhoney","conpot","cowrie","dicompot","dionaea","elasticpot",
    "fatt","h0neytr4p","heralding","honeyaml","honeytrap","ipphoney",
    "mailoney","miniprint","p0f","redishoneypot","sentrypeer",
    "suricata","tanner","wordpot"
]

def is_csv(path):
    return path.lower().endswith(".csv")

def detect_hp(path):
    parts = path.lower().replace("\\","/").split("/")
    for p in parts:
        if p in HONEYPOTS:
            return p
    return "unknown"

def main():
    print("\nMerge started")

    new_rows = []
    stats = {}

    for root, dirs, files in os.walk(LOG_BASE):
        for f in files:
            if not is_csv(f):
                continue

            full = os.path.join(root, f)
            hp = detect_hp(full)

            try:
                df = pd.read_csv(full, low_memory=False)
            except:
                continue

            df["honeypot"] = hp
            new_rows.append(df)
            stats[hp] = stats.get(hp, 0) + len(df)

            print(f"[MERGED] {hp:<15} +{len(df)} rows")

    if not new_rows:
        print("No new CSV logs found.")
        return

    merged_new = pd.concat(new_rows, ignore_index=True)

    if os.path.exists(OUTPUT_FILE):
        old = pd.read_csv(OUTPUT_FILE, low_memory=False)
        combined = pd.concat([old, merged_new], ignore_index=True)
        combined.drop_duplicates(inplace=True)
        combined.to_csv(OUTPUT_FILE, index=False)
    else:
        merged_new.to_csv(OUTPUT_FILE, index=False)

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=4)

    print("Merge complete")
    print(f"Total rows added this run: {len(merged_new)}")
    print("Final CSV updated")

if __name__ == "__main__":
    main()
