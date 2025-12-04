# Hybrid Machine Learning Intrusion Detection System

**CYBR 520 Final Project - Fall 2025**  
**West Virginia University**

## Disclaimer

This repository contains code and procedures for collecting, processing, and analyzing real-world attacker telemetry using the T-Pot Community Honeypot, as well as training and evaluating machine learning models on public intrusion detection datasets (CIC-IDS2017 and CIC-IDS2018). The T-Pot honeypot is intentionally exposed to unsolicited global network traffic and actively collects actual malicious payloads, exploit attempts, command-and-control communications, malware samples, adversarial behavior patterns, and attacker IP addresses from real threat actors worldwide.

The data collected from the honeypot contains genuine attacker information including but not limited to: source IP addresses, geographic locations, attack vectors, malicious commands, credential stuffing attempts, scanning patterns, botnet activity, and downloaded malware binaries. This information is used solely for academic research and cybersecurity analysis purposes.

Use of this repository must comply with all applicable laws, university policies, and cloud provider terms of service. The authors do not assume responsibility for misuse of this code, deployment instructions, or collected attacker data. All analysis must be performed in controlled research environments with appropriate security measures. Do not deploy T-Pot or process honeypot data on systems that contain sensitive information or are not properly isolated and protected. The code provided processes attacker-generated content but does not execute it; however, improper handling of logs, payloads, or traffic could pose security risks.

By using this repository, you acknowledge that you understand these risks, the nature of the data being collected from real attackers, and agree to deploy and analyze data responsibly, ethically, and in compliance with all applicable regulations.

## Team Members
- Maxine Jones
- Sean Plaisted  
- LaShondra Edwards
- Sophia Walker

## Overview
This project implements a hybrid ML intrusion detection pipeline that integrates:
- CIC-IDS2017 and CIC-IDS2018 datasets
- Real-world AWS T-Pot honeypot telemetry
- Fusion-based risk scoring with MITRE ATT&CK mappings and NIST severity classifications

## Key Features
- Ensemble ML models (Random Forest, XGBoost, Gradient Boosting)
- Real-time honeypot telemetry collection from AWS
- Automated fusion engine combining predictions
- MITRE ATT&CK technique mappings
- NIST 800-30 risk scoring
- Splunk dashboard integration

## Documentation
- Step-by-Step Guide: Deploying T-Pot Honeypot Sensor on AWS - AWS T-Pot deployment instructions
- Project Readme:  Detailed implementation guide and technical specifications
- CYBR 520 Project Proposal: Original project scope and research questions
- Project Update 1: Week 1-2 progress report
- Project Update 2: Week 3-4 progress report

## Quick Start
See Project Readme.docx for complete setup instructions.

## Key Scripts
- `train_day.py` - Train CIC models per day
- `train_honeypot_model.py` - Train honeypot classifier  
- `run_fusion_pipeline.py` - Execute fusion engine
- `evaluate_tpot_models_2017.py` / `2018.py` - Model evaluation
- `pull_tpot_logs.py` - Extract honeypot telemetry from AWS
- `merge_tpot_logs.py` - Consolidate logs into unified dataset

## Results
- Greater than 99% accuracy achieved on CIC-IDS2017/2018 datasets
- Strong generalization to real-world honeypot telemetry
- Ensemble models consistently outperformed deep learning
- Fusion engine successfully prioritized threats into actionable severity classes

## Tech Stack
- **Languages:** Python 3.10+
- **ML Libraries:** scikit-learn, XGBoost, PyTorch
- **Cloud:** AWS EC2 (T-Pot honeypot)
- **Visualization:** Splunk, Matplotlib
- **Frameworks:** MITRE ATT&CK, NIST 800-30