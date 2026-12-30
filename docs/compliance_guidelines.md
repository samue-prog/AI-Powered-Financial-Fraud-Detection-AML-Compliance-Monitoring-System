# AML / Fraud Compliance & Governance Guidelines

## 1. Know Your Customer (KYC) & Due Diligence Tiers
* **SDD (Simplified Due Diligence):** Low-risk verified customers (`score < 0.35`); annual review (`365 days`).
* **CDD (Standard Due Diligence):** Medium-risk profiles (`0.35 <= score < 0.65`); semi-annual review (`180 days`).
* **EDD (Enhanced Due Diligence):** High-risk profiles (`score >= 0.65`), Politically Exposed Persons (PEPs), or high-risk jurisdictions; monthly review (`30 days`) with Source of Funds / Wealth verification.
* **PROHIBITED:** Confirmed sanctions matches require immediate transaction blocking and escalation to the Money Laundering Reporting Officer (MLRO).

## 2. Case Triage & Disposition Standards
* **CRITICAL (`>= 0.85`):** Immediate hold/block and priority compliance review.
* **HIGH (`0.70–0.84`):** Hold for analyst investigation and XAI review.
* **MEDIUM (`0.45–0.69`):** Step-up authentication / monitoring queue.
* Every analyst disposition (`CONFIRMED_FRAUD`, `CONFIRMED_AML`, `FALSE_POSITIVE`, `SAR_FILED`) is written to the hash-chained audit trail and feeds the Phase 6 continuous learning loop.

## 3. Explainability & SAR Auditability
* Every escalated case must retain local SHAP attributions and plain-English rule triggers.
* Suspicious Activity Reports (SARs) include Subject KYC details, activity typologies, financial amounts, network graph context, and full XAI justification.
