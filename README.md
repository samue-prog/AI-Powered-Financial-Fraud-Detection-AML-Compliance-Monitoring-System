# 🛡️ AI-Powered Financial Fraud Detection & AML Compliance Monitoring System (FRAML)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Real--Time%20API-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20IsolationForest-orange)
![SHAP](https://img.shields.io/badge/XAI-TreeSHAP-blueviolet)
![NetworkX](https://img.shields.io/badge/Graph-NetworkX-yellow)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white)

An end-to-end, real-time **FRAML (Fraud + Anti-Money Laundering)** intelligence and compliance platform that unifies **Machine Learning fraud scoring**, **YAML-driven AML typology detection**, **NetworkX mule-ring graph analytics**, **Explainable AI (SHAP)**, **tamper-evident SHA-256 audit logging**, **automated SAR generation**, and **closed-loop continuous learning**.

---

## 📑 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [System Objectives](#-system-objectives)
3. [Architecture & Data Flow](#-architecture--data-flow)
4. [Objective-to-Module Traceability](#-objective-to-module-traceability)
5. [Repository Structure](#-repository-structure)
6. [Dashboard Showcase](#-dashboard-showcase)
7. [Verified Performance & 300K Stress Benchmark](#-verified-performance--300k-stress-benchmark)
8. [Configurable AML & FRAML Rules](#-configurable-aml--framl-rules)
9. [Quick Start (Codespaces / Local / Docker)](#-quick-start-codespaces--local--docker)
10. [API Reference](#-api-reference)
11. [Testing, CI/CD & Continuous Learning](#-testing-cicd--continuous-learning)

---

## 🚨 Problem Statement

Financial institutions, fintech platforms, and payment processors face severe operational and regulatory challenges with legacy monitoring tools:

* **Static Rule Limitations:** Fixed thresholds (e.g., flagging single transfers over a set limit) are easily bypassed via *structuring/smurfing*, round-amount splitting, and rapidly evolving fraud schemes.
* **High False-Positive Rates & Alert Fatigue:** Rigid binary rules overwhelm compliance analysts with false alarms, obscuring genuine financial crimes.
* **Siloed Fraud & AML Operations:** Separating immediate fraud detection from AML monitoring prevents organizations from spotting overlapping mule networks and multi-channel abuse.
* **Batch Processing Latency:** Nightly or weekly AML batch jobs detect suspicious fund flows only after illicit funds have already been layered and withdrawn.
* **Lack of Explainability:** Black-box alerts make regulatory audits and Suspicious Activity Report (SAR) justifications slow and hard to defend.
* **Regulatory Compliance Risk:** Gaps in KYC/CDD monitoring, sanctions screening, and immutable audit trails expose institutions to heavy regulatory penalties.

---

## 🎯 System Objectives

### Primary Objective
Build a unified, real-time, adaptive financial crime monitoring platform that accurately detects fraud, uncovers money laundering patterns and networks, minimizes false positives, explains every alert transparently, and automates regulatory compliance workflows.

### Specific Objectives
1. **Real-Time Fraud Detection:** Continuously ingest and score transactions pre-settlement using supervised ML (**XGBoost**), unsupervised anomaly detection (**Isolation Forest**), and **Account Takeover (ATO)** behavioral rules.
2. **Intelligent AML Pattern & Network Identification:** Detect structuring/smurfing, rapid pass-through layering, dormant surges, scatter-gather dispersion, round-amount splitting, cross-border hopping, and circular mule rings via **NetworkX** graph analysis.
3. **False-Positive Reduction & Smart Alert Prioritization:** Replace rigid binary rules with context-aware suppression, cooling-window deduplication, and `LOW / MEDIUM / HIGH / CRITICAL` severity ranking.
4. **Unified Risk Intelligence (FRAML):** Fuse Fraud, AML, Graph, Sanctions, and KYC signals into a 360-degree customer behavioral profile.
5. **Explainable AI (XAI) for Regulatory Transparency:** Generate local **TreeSHAP** feature attributions and plain-English compliance narratives for every escalated alert.
6. **Automated Compliance Workflow & Reporting:** Automate dynamic KYC/CDD/EDD risk ratings, fuzzy `rapidfuzz` sanctions/PEP screening, SQLAlchemy case triage, SHA-256 hash-chained audit trails, and 5-part **SAR** drafts.
7. **Continuous Learning & Adaptability:** Capture investigator alert dispositions (`CONFIRMED_FRAUD`, `CONFIRMED_AML`, `FALSE_POSITIVE`), detect PSI/KS distribution drift, and run gated Champion-Challenger retraining.

---

## 🏗️ Architecture & Data Flow

```text
Incoming Transaction (POST /api/v1/transactions/score)
        │
        ▼
[Phase 1: Ingestion & Real-Time Fraud Engine]
  ├── Pydantic v2 Schema Validation (schema_validator.py)
  ├── Zero-Skew Sliding-Window Feature Store (18 velocity, z-score & geo features)
  └── Ensemble Scoring: XGBoost + Isolation Forest + Account Takeover (ATO)
        │
        ▼
[Phase 2: AML Pattern & Graph Intelligence]
  ├── Behavioral Typologies: Structuring, Layering, Scatter-Gather, Round-Splitting, Cross-Border
  ├── NetworkX Graph Analyzer: O(1) window pruning + bounded BFS circular-ring & mule-hub detection
  └── Fuzzy Watchlist Screening: rapidfuzz PEP / Sanctions / Shell-Entity matching
        │
        ▼
[Phase 3: Unified FRAML Engine]
  ├── 360° Entity Profile Store (rolling risk EMA & tenure context)
  ├── Hybrid Risk Aggregator (weighted fusion + severe-trigger floors + cross-domain synergy)
  └── Alert Prioritizer (trusted-customer discount + cooling-window deduplication)
        │
        ├── (If Alert Escalated) ──► [Phase 4: Explainable AI]
        │                             └── TreeSHAP Top Risk Drivers + Audit Narrative
        │
        └──► [Phase 5: Compliance & SAR] ◄──► [Phase 6: Continuous Learning]
              ├── SQLAlchemy Case Manager       ├── Feedback Collector (TP vs. FP labels)
              ├── Dynamic KYC/CDD/EDD           ├── PSI & KS Drift Detector
              ├── 5-Part SAR Draft Generator    └── Champion-Challenger Retrain Pipeline
              └── SHA-256 Hash-Chained Audit Log
```

---

## 🧭 Objective-to-Module Traceability

| Specific Objective | Implementing Modules | Key Mechanisms |
| :--- | :--- | :--- |
| **1. Real-Time Fraud Detection** | `src/ingestion/`, `src/fraud_detection/` | Pydantic validation, 18 rolling behavioral features, XGBoost, Isolation Forest, ATO heuristics |
| **2. AML Pattern & Network ID** | `src/aml_monitoring/` | YAML-configured typologies, O(1) NetworkX cycle & mule-hub detection, `rapidfuzz` screening |
| **3. False-Positive Reduction** | `src/framl_engine/alert_prioritizer.py` | Tenure/KYC context suppression, duplicate cooling windows, severity tiers |
| **4. Unified FRAML Intelligence** | `src/framl_engine/risk_aggregator.py`, `entity_profile.py` | Multi-domain weighted fusion, escalation floors, cross-domain synergy, 360° profile |
| **5. Explainable AI (XAI)** | `src/explainability/` | TreeSHAP local attributions, global governance rankings, plain-English audit narratives |
| **6. Compliance & SAR Workflow** | `src/compliance/`, `dashboard/pages/4_compliance_sar.py` | Dynamic SDD/CDD/EDD, SQLAlchemy case lifecycle, 5-part SAR drafts, SHA-256 hash chain |
| **7. Continuous Learning** | `src/continuous_learning/`, `.github/workflows/model-retrain.yml` | Feedback store, PSI/KS drift checks, PR-AUC & Recall promotion gate |

---

## 📁 Repository Structure

```text
AI-Powered-Financial-Fraud-Detection-AML-Compliance-Monitoring-System/
├── .github/workflows/
│   ├── ci.yml                          # Automated pytest CI pipeline
│   └── model-retrain.yml               # Scheduled drift check & Champion-Challenger retraining
├── config/
│   ├── settings.py                     # Pydantic-settings environment & path config
│   ├── aml_rules.yaml                  # Tunable AML typology thresholds & jurisdictions
│   └── risk_weights.yaml               # Unified FRAML fusion weights & suppression rules
├── dashboard/
│   ├── app.py                          # Executive KPI & Model Governance console
│   └── pages/
│       ├── 1_live_monitoring.py        # Real-time scorer & prioritized alert queue
│       ├── 2_network_graph.py          # Interactive Plotly/NetworkX entity subgraph
│       ├── 3_case_investigation.py     # SHAP driver breakdown & analyst disposition form
│       └── 4_compliance_sar.py         # SAR draft generator, KYC/sanctions & audit trail
├── data/
│   ├── synthetic/                      # Default labeled Fraud & AML datasets
│   └── watchlists/                     # Sample sanctions, PEP & shell-entity watchlist JSON
├── docs/
│   ├── architecture.md                 # End-to-end technical architecture
│   ├── compliance_guidelines.md        # KYC/CDD/EDD & SAR governance standards
│   └── screenshots/                    # Portfolio UI screenshots
├── models/
│   ├── artifacts/                      # Saved XGBoost & IsolationForest artifacts
│   └── registry.json                   # Champion model versioning & metrics registry
├── notebooks/
│   ├── 01_eda_fraud_aml.ipynb          # Exploratory data analysis
│   └── 02_model_training_xai.ipynb     # Model calibration & SHAP verification
├── scripts/
│   ├── generate_synthetic_data.py      # Vectorized Fraud & AML data generator (15K–300K+)
│   ├── train_initial_models.py         # Chronological trainer & latency benchmarker
│   ├── run_stream_simulation.py        # Live HTTP transaction stream simulator
│   └── benchmark_300k.py               # 300,000-transaction stress test suite
├── src/
│   ├── ingestion/                      # schema_validator.py, feature_store.py, stream_consumer.py
│   ├── fraud_detection/                # classifier.py, anomaly_detector.py, account_takeover.py
│   ├── aml_monitoring/                 # typology_detector.py, graph_analyzer.py, sanctions_screening.py
│   ├── framl_engine/                   # entity_profile.py, risk_aggregator.py, alert_prioritizer.py
│   ├── explainability/                 # shap_explainer.py, narrative_generator.py
│   ├── compliance/                     # audit_logger.py, kyc_cdd.py, case_manager.py, sar_generator.py
│   ├── continuous_learning/            # feedback_collector.py, drift_detector.py, retrain_pipeline.py
│   └── api/                            # FastAPI entrypoint & transactions/alerts/compliance routes
├── tests/
│   ├── unit/                           # AML, FRAML, XAI & Continuous Learning unit tests
│   ├── integration/                    # Full FastAPI E2E lifecycle tests
│   └── test_compliance_rules.py        # Audit hash-chain, KYC & SAR tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## 📸 Dashboard Showcase

> Save your 5 Streamlit screenshots inside `docs/screenshots/` using the filenames below so they render automatically on GitHub.

### 1. FRAML Executive Console & Model Governance
![FRAML Console Overview](docs/screenshots/01_overview.png)

### 2. Live Transaction Monitoring & Prioritized Alert Queue
![Live Monitoring](docs/screenshots/02_live_monitoring.png)

### 3. Interactive AML Entity & Mule Network Explorer
![Network Graph](docs/screenshots/03_network_graph.png)

### 4. Case Investigation, Local SHAP Drivers & Continuous Learning Feedback
![Case Investigation XAI](docs/screenshots/04_case_xai.png)

### 5. KYC/CDD Screening, SAR Draft Generator & Tamper-Evident Audit Trail
![Compliance & SAR](docs/screenshots/05_compliance_sar.png)

---

## ⚡ Verified Performance & 300K Stress Benchmark

### Champion Model & Live API Metrics (`models/registry.json`)
* **Champion Classifier (`fraud_xgboost v1.0.0`):** `ROC-AUC = 0.9998` | `PR-AUC = 0.9925` | `Precision = 0.9925` | `Recall = 1.000` | `F1 = 0.9962`
* **Single-Event Real-Time Scoring Latency:** **`25.24 ms`** average end-to-end API response time

### 300,000-Transaction Stress Benchmark (`python scripts/benchmark_300k.py`)

| Pipeline Stage | Volume | Elapsed Time | Throughput | Verified Output |
| :--- | :---: | :---: | :---: | :--- |
| **Vectorized Data Generation** | 300,000 txs | `9.92s` | `30,257 tx/s` | 3,000 customers, 10 threat patterns |
| **18-Feature Rolling Extraction** | 300,000 txs | `15.96s` | `18,800 tx/s` | Zero train-serve skew |
| **XGBoost + Isolation Forest** | 300,000 txs | `3.00s` | `99,836 tx/s` | `ROC-AUC 0.9999` \| `PR-AUC 0.9969` \| `Recall 1.0` \| `F1 0.9984` |
| **AML + O(1) Graph + Sanctions** | 300,000 txs | `38.10s` | `7,874 tx/s` | Structuring, Layering, Circular Rings, Watchlist Hits |

---

## ⚙️ Configurable AML & FRAML Rules

All compliance thresholds live in **`config/aml_rules.yaml`** and **`config/risk_weights.yaml`** so rules can be tuned without modifying application code:

* **Structuring / Smurfing:** `>= 3` outbound transfers between `$8,000–$9,999.99` within `48h`.
* **Rapid Pass-Through Layering:** Outbound transfer `>= 80%` of recent inbound funds (`>= $3,000`) within `90m`.
* **Circular Mule Rings:** Directed cycle detection up to `5` hops within `72h` via bounded high-value BFS.
* **Scatter-Gather Dispersion:** Transfers to `>= 5` unique counterparties totaling `>= $12,000` within `6h`.
* **Round-Amount Splitting:** `>= 3` exact `$500`-multiple transfers (`>= $2,000`) within `24h`.
* **Cross-Border Velocity:** Activity across `>= 3` distinct countries within `12h`.
* **Dormant Account Surge:** Account inactive `>= 60` days with sudden spend `>= 5x` baseline.
* **Sanctions & High-Risk Jurisdictions:** `rapidfuzz` similarity `>= 85%` against PEP/OFAC-style watchlists + high-risk corridor flagging.

---

## 🚀 Quick Start (Codespaces / Local / Docker)

### Option A: Run Locally or in GitHub Codespaces

```bash
# 1. Clone the repository
git clone https://github.com/samue-prog/AI-Powered-Financial-Fraud-Detection-AML-Compliance-Monitoring-System.git
cd AI-Powered-Financial-Fraud-Detection-AML-Compliance-Monitoring-System

# 2. Install dependencies & local package
pip install -r requirements.txt
pip install -e . --no-deps

# 3. Generate synthetic data & train baseline models
python scripts/generate_synthetic_data.py
python scripts/train_initial_models.py

# 4. Terminal 1 — Start FastAPI Scoring Engine
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 5. Terminal 2 — Stream live synthetic transactions
python scripts/run_stream_simulation.py --limit 120 --delay 0.03

# 6. Terminal 3 — Launch 4-Page Streamlit Investigator Console
streamlit run dashboard/app.py --server.port 8501
```

* API interactive docs (Swagger): `http://localhost:8000/docs`
* Streamlit Investigator Console: `http://localhost:8501`

### Option B: Run with Docker Compose

```bash
docker compose up --build
```

Then stream sample traffic into the running container from another terminal:

```bash
python scripts/run_stream_simulation.py --limit 120 --delay 0.03
```

---

## 🔗 API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Service health check |
| `/api/v1/transactions/score` | `POST` | Real-time Fraud + AML + FRAML scoring, XAI & case persistence |
| `/api/v1/transactions/stats` | `GET` | Live screening, alert suppression, and graph telemetry |
| `/api/v1/transactions/network/{entity_id}` | `GET` | Export k-hop NetworkX money-flow subgraph (`radius=1..4`) |
| `/api/v1/alerts` | `GET` | List compliance cases filtered by `status` and `priority` |
| `/api/v1/alerts/{case_id}` | `GET` | Retrieve full case details, SHAP drivers, and audit narrative |
| `/api/v1/alerts/{case_id}/feedback` | `POST` | Submit analyst disposition & record continuous-learning feedback |
| `/api/v1/compliance/screen` | `POST` | Dynamic KYC/CDD/EDD & fuzzy sanctions screening |
| `/api/v1/compliance/sar/{case_id}` | `POST` | Generate 5-part SAR draft (JSON + downloadable Markdown) |
| `/api/v1/compliance/audit` | `GET` | Query audit logs and verify SHA-256 hash-chain integrity |
| `/api/v1/compliance/governance` | `GET` | View champion model registry metrics & feedback loop stats |

### Example Scoring Request
```bash
curl -X POST http://localhost:8000/api/v1/transactions/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TX-DEMO-001",
    "timestamp": "2026-12-30T10:15:00+00:00",
    "sender_id": "CUST-0001",
    "receiver_id": "WL-001",
    "receiver_name": "Viktor P. Volkov",
    "amount": 9400.0,
    "currency": "USD",
    "channel": "wire",
    "merchant_category": "wire_transfer",
    "country": "KY",
    "device_id": "DEV-NEW-99",
    "ip_address": "102.44.18.9",
    "lat": 19.313,
    "lon": -81.254,
    "is_new_device": true,
    "password_reset_recently": true
  }'
```

---

## 🧪 Testing, CI/CD & Continuous Learning

Run the full automated suite (**14 unit, compliance, and end-to-end API integration tests**):

```bash
pytest -v
```

Run the **300,000-transaction stress test**:

```bash
PYTHONPATH=. python scripts/benchmark_300k.py
```

Run **Champion-Challenger model retraining** using collected investigator feedback:

```bash
python -m src.continuous_learning.retrain_pipeline
```

### Automated Workflows (`.github/workflows/`)
* **`ci.yml`:** Executes `pytest -v` on every push and pull request to `main`.
* **`model-retrain.yml`:** Runs weekly (`cron: "0 2 * * 0"`) or manually (`workflow_dispatch`) to check PSI/KS drift, retrain candidate models, and validate promotion gates.

---

## 📄 License & Disclaimer

Built for research, RegTech engineering demonstrations, and portfolio showcasing. All customer profiles, transaction streams, and watchlist entries in `data/` are 100% synthetic.