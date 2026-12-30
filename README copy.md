# AI-Powered Financial Fraud Detection & AML Compliance Monitoring System (FRAML)

An end-to-end, real-time **Fraud and Anti-Money Laundering (FRAML)** platform powered by Machine Learning, Graph Analytics, Explainable AI (XAI), and automated compliance workflows.

---

## 1. Problem Statement

Traditional financial crime and compliance systems fail to keep pace with modern threats due to:

1. **Static Rule Limitations:** Fixed thresholds are easily bypassed through structuring (*smurfing*), synthetic identities, and adaptive fraud tactics.
2. **High False-Positive Rates:** Legacy rule engines generate overwhelming alert volumes, causing analyst fatigue and high operational overhead.
3. **Siloed Fraud & AML Workflows:** Separating immediate fraud prevention from AML monitoring prevents institutions from detecting overlapping mule networks and multi-channel abuse.
4. **Delayed Batch Processing:** Nightly or weekly batch checks detect illicit activity only after funds have already been layered and withdrawn.
5. **Lack of Explainability:** Black-box alerts make regulatory audits and Suspicious Activity Report (SAR) justifications slow and error-prone.
6. **Regulatory Non-Compliance Risk:** Gaps in KYC/CDD monitoring, sanctions screening, and audit trails expose institutions to severe fines and reputational damage.

---

## 2. System Objectives

### Primary Objective
Design and build a unified, real-time, adaptive financial monitoring system that accurately detects fraudulent transactions, uncovers money laundering networks, minimizes false positives, explains every decision transparently, and automates regulatory compliance workflows.

### Specific Objectives
1. **Real-Time Fraud Detection:** Continuously ingest and score transactions before settlement using supervised ML, unsupervised anomaly detection, and Account Takeover (ATO) behavioral checks.
2. **Intelligent AML Pattern & Network Identification:** Detect structuring/smurfing, rapid pass-through layering, circular transfers, and hidden mule rings using behavioral rules and graph analytics.
3. **False-Positive Reduction & Smart Alert Prioritization:** Replace rigid binary rules with dynamic risk scoring, context-aware suppression, and alert deduplication.
4. **Unified Risk Intelligence (FRAML):** Merge Fraud, AML, Graph, and KYC signals into a single 360-degree entity risk profile.
5. **Explainable AI (XAI) for Regulatory Transparency:** Provide SHAP feature attributions and human-readable compliance narratives for every flagged alert.
6. **Automated Compliance Workflow & Reporting:** Automate KYC/CDD scoring, fuzzy sanctions/PEP screening, case lifecycle management, immutable audit logging, and SAR draft generation.
7. **Continuous Learning & Adaptability:** Capture investigator alert dispositions (confirmed threat vs. false positive), detect data/concept drift, and retrain models safely.

---

## 3. Repository Structure & Objective Traceability

```text
AI-Powered-Financial-Fraud-Detection-AML-Compliance-Monitoring-System/
├── .github/workflows/          # CI/CD & scheduled model retraining workflows
├── config/                     # App settings, AML rules & FRAML risk weights
├── data/                       # Raw, processed, synthetic datasets & watchlists
├── docs/                       # Architecture, compliance & objective documentation
├── models/                     # Trained model artifacts & version registry
├── notebooks/                  # EDA, experimentation & XAI validation
├── scripts/                    # Synthetic data generator, trainer & stream simulator
├── src/
│   ├── ingestion/              # Obj 1: Validation, stream consumption & feature store
│   ├── fraud_detection/        # Obj 1: XGBoost, Isolation Forest & ATO detection
│   ├── aml_monitoring/         # Obj 2 & 6: AML typologies, NetworkX graphs & sanctions
│   ├── framl_engine/           # Obj 3 & 4: Unified risk fusion & alert prioritization
│   ├── explainability/         # Obj 5: SHAP explainer & plain-English narratives
│   ├── compliance/             # Obj 6: KYC/CDD, case manager, SAR & audit logs
│   ├── continuous_learning/    # Obj 7: Feedback loop, drift detection & retraining
│   └── api/                    # FastAPI REST endpoints
├── dashboard/                  # 4-page Streamlit analyst & compliance console
└── tests/                      # Unit, integration & compliance rule tests
```

### Objective-to-Module Matrix

| Objective | Primary Modules | Core Techniques |
| :--- | :--- | :--- |
| **1. Real-Time Fraud Detection** | `src/ingestion/`, `src/fraud_detection/` | Pydantic validation, rolling velocity features, XGBoost, Isolation Forest, ATO heuristics |
| **2. AML Pattern & Network ID** | `src/aml_monitoring/` | Typology rules (YAML), NetworkX cycle & centrality analysis, `rapidfuzz` screening |
| **3. False-Positive Reduction** | `src/framl_engine/alert_prioritizer.py` | Dynamic thresholding, context suppression, alert deduplication & severity ranking |
| **4. Unified FRAML Intelligence** | `src/framl_engine/risk_aggregator.py`, `entity_profile.py` | Weighted multi-signal risk fusion & 360° entity behavioral profiling |
| **5. Explainable AI (XAI)** | `src/explainability/` | SHAP `TreeExplainer` feature attributions + automated narrative generation |
| **6. Compliance & SAR Workflow** | `src/compliance/`, `dashboard/pages/4_compliance_sar.py` | Dynamic KYC/CDD, SQLAlchemy case triage, SAR drafts, immutable audit logs |
| **7. Continuous Learning** | `src/continuous_learning/`, `.github/workflows/model-retrain.yml` | Analyst feedback store, PSI/KS drift monitoring, champion-challenger retraining |

---

## 4. Objective-Oriented Implementation Plan

### Phase 0: Foundation, Configuration & Synthetic Data
* **Target Files:** `pyproject.toml`, `config/settings.py`, `config/aml_rules.yaml`, `config/risk_weights.yaml`, `data/watchlists/`, `scripts/generate_synthetic_data.py`, `notebooks/01_eda_fraud_aml.ipynb`, `docs/architecture.md`
* **Deliverables:**
  * Centralize environment variables, AML rule thresholds, and FRAML fusion weights.
  * Build a synthetic transaction generator producing normal traffic, card/payment fraud, ATO bursts, smurfing/structuring splits, circular mule rings, and watchlist hits.
  * Validate distributions and class ratios in Jupyter (`01_eda_fraud_aml.ipynb`).

### Phase 1: Real-Time Ingestion & Fraud Detection *(Objective 1)*
* **Target Files:** `src/ingestion/{schema_validator.py,feature_store.py,stream_consumer.py}`, `src/fraud_detection/{anomaly_detector.py,classifier.py,account_takeover.py}`, `scripts/train_initial_models.py`, `models/registry.json`, `notebooks/02_model_training_xai.ipynb`
* **Deliverables:**
  * Enforce strict event schemas via Pydantic.
  * Compute real-time rolling features (1h/24h velocity, amount z-score, geo-velocity jump, unseen device/IP).
  * Train and register Isolation Forest + XGBoost models and ATO behavioral rules.

### Phase 2: AML Typology & Graph Network Intelligence *(Objective 2)*
* **Target Files:** `src/aml_monitoring/{typology_detector.py,graph_analyzer.py,sanctions_screening.py}`
* **Deliverables:**
  * Detect structuring/smurfing, rapid pass-through layering, and dormant account surges using `config/aml_rules.yaml`.
  * Build a directed transaction graph in NetworkX to uncover circular flows and high-centrality mule hubs.
  * Implement fuzzy PEP and sanctions watchlist screening using `rapidfuzz`.

### Phase 3: Unified FRAML Scoring & False-Positive Reduction *(Objectives 3 & 4)*
* **Target Files:** `src/framl_engine/{entity_profile.py,risk_aggregator.py,alert_prioritizer.py}`
* **Deliverables:**
  * Maintain 360-degree customer baselines across channels.
  * Aggregate Fraud, AML, Graph, and KYC scores into a unified FRAML risk score (`0.00–1.00`).
  * Suppress redundant/contextual false alarms and prioritize cases (`INFO`, `MEDIUM`, `HIGH`, `CRITICAL`).

### Phase 4: Explainable AI (XAI) & Transparency *(Objective 5)*
* **Target Files:** `src/explainability/{shap_explainer.py,narrative_generator.py}`
* **Deliverables:**
  * Extract top local SHAP drivers for every model prediction.
  * Combine SHAP drivers with triggered AML/Graph/Sanctions rules into audit-ready plain-English narratives.

### Phase 5: Automated Compliance Workflow & SAR Reporting *(Objective 6)*
* **Target Files:** `src/compliance/{kyc_cdd.py,case_manager.py,sar_generator.py,audit_logger.py}`, `docs/compliance_guidelines.md`, `tests/test_compliance_rules.py`
* **Deliverables:**
  * Compute dynamic KYC/CDD risk ratings.
  * Manage case lifecycles (`OPEN` → `INVESTIGATING` → `SAR_FILED` / `FALSE_POSITIVE` / `CLOSED`).
  * Auto-generate SAR drafts pre-populated with transaction timelines, network links, and XAI narratives.
  * Record immutable, timestamped audit logs for every system and analyst decision.

### Phase 6: Continuous Learning & Drift Adaptation *(Objective 7)*
* **Target Files:** `src/continuous_learning/{feedback_collector.py,drift_detector.py,retrain_pipeline.py}`, `.github/workflows/model-retrain.yml`
* **Deliverables:**
  * Store verified investigator alert outcomes (`CONFIRMED_FRAUD`, `CONFIRMED_AML`, `FALSE_POSITIVE`).
  * Monitor feature and prediction drift (PSI / KS-test).
  * Retrain models automatically on verified feedback and promote new versions in `models/registry.json` only when validation metrics outperform the current champion.

### Phase 7: API, Investigator Dashboard, Testing & Deployment *(All Objectives)*
* **Target Files:** `src/api/main.py`, `src/api/routes/{transactions.py,alerts.py,compliance.py}`, `dashboard/app.py`, `dashboard/pages/*.py`, `scripts/run_stream_simulation.py`, `tests/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
* **Deliverables:**
  * Expose FastAPI endpoints (`/score`, `/alerts`, `/compliance`).
  * Build the 4-page Streamlit investigator console (Live Monitoring, Network Graph, XAI Case Investigation + Feedback, Compliance & SAR).
  * Simulate real-time traffic, run automated unit/integration tests in CI, and containerize via Docker Compose.

---

## 5. System Validation & KPI Scorecard

| Objective | Success Metric | Target |
| :--- | :--- | :--- |
| **1. Real-Time Fraud Detection** | End-to-end scoring latency & Fraud Recall | `< 100 ms` latency; `≥ 85%` Recall |
| **2. AML Pattern & Network ID** | Typology & circular ring detection rate | `100%` test-ring & smurfing coverage |
| **3. False-Positive Reduction** | False alerts vs. static rule-only baseline | `40%–60%` reduction in false positives |
| **4. Unified FRAML Intelligence** | Cross-signal risk coverage | Single FRAML score + 360° profile per entity |
| **5. Explainable AI (XAI)** | Explanation completeness on alerts | `100%` of escalated alerts include SHAP + narrative |
| **6. Compliance & SAR Workflow** | Audit coverage & SAR readiness | `100%` immutable audit logging & automated SAR drafts |
| **7. Continuous Learning** | Drift detection & post-feedback tuning | Automated drift checks + safe champion promotion |

---

## 6. Quick Start (Codespaces / Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env

# 3. Generate synthetic Fraud & AML dataset
python scripts/generate_synthetic_data.py

# 4. Train baseline models
python scripts/train_initial_models.py

# 5. Start the FastAPI scoring service
uvicorn src.api.main:app --reload --port 8000

# 6. Start the Streamlit Analyst Dashboard (in a second terminal)
streamlit run dashboard/app.py

# 7. Run automated tests
pytest
```