import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
from pathlib import Path

import pandas as pd

from config.settings import settings
from scripts.generate_synthetic_data import generate_customers, generate_transactions
from src.aml_monitoring.graph_analyzer import AMLGraphAnalyzer
from src.aml_monitoring.sanctions_screening import SanctionsScreener
from src.aml_monitoring.typology_detector import AMLTypologyDetector
from src.fraud_detection.anomaly_detector import FraudAnomalyDetector
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import build_feature_matrix
from src.ingestion.schema_validator import CustomerContext, TransactionEvent


def main() -> None:
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== FRAML 300,000-Transaction Stress Benchmark ===\n")

    # 1. Generate 300,000 transactions
    t0 = time.perf_counter()
    cust_df = generate_customers(n_customers=3000)
    tx_df = generate_transactions(cust_df, total_target=300000)
    gen_sec = time.perf_counter() - t0
    tx_df.to_csv(out_dir / "transactions_300k.csv", index=False)
    cust_df.to_csv(out_dir / "customers_300k.csv", index=False)
    print(f"[1/4] Generated {len(tx_df):,} transactions in {gen_sec:.2f}s ({len(tx_df) / gen_sec:,.0f} tx/s)")

    # 2. Zero-leakage rolling feature extraction
    t1 = time.perf_counter()
    X_300k = build_feature_matrix(tx_df, cust_df)
    feat_sec = time.perf_counter() - t1
    print(f"[2/4] Extracted 18 rolling features for {len(X_300k):,} rows in {feat_sec:.2f}s ({len(X_300k) / feat_sec:,.0f} tx/s)")

    # 3. ML Fraud Scoring + Metrics
    t2 = time.perf_counter()
    clf = FraudClassifier.load(settings.MODELS_ARTIFACTS_DIR / "fraud_xgboost.joblib")
    anom = FraudAnomalyDetector.load(settings.MODELS_ARTIFACTS_DIR / "fraud_isoforest.joblib")
    metrics = clf.evaluate(X_300k, tx_df["is_fraud"].astype(int), threshold=0.50)
    _ = anom.score_batch(X_300k)
    ml_sec = time.perf_counter() - t2
    print(f"[3/4] XGBoost + IsolationForest scored {len(X_300k):,} rows in {ml_sec:.2f}s ({len(X_300k) / ml_sec:,.0f} tx/s)")
    print(f"      300K Fraud Metrics: {metrics}")

    # 4. Streaming AML Typology + O(1) Graph + Cached Sanctions
    t3 = time.perf_counter()
    cust_map = {r["customer_id"]: CustomerContext(**r) for r in cust_df.to_dict("records")}
    typ_det = AMLTypologyDetector()
    graph_an = AMLGraphAnalyzer()
    screener = SanctionsScreener()

    counts = {
        "STRUCTURING": 0,
        "RAPID_LAYERING": 0,
        "SCATTER_GATHER": 0,
        "ROUND_AMOUNT_SPLITTING": 0,
        "CROSS_BORDER_VELOCITY": 0,
        "CIRCULAR_MULE_RINGS": 0,
        "SANCTIONS_HITS": 0,
    }

    for row in tx_df.to_dict("records"):
        tx = TransactionEvent.model_validate(row)
        t_res = typ_det.evaluate_and_update(tx, cust_map.get(tx.sender_id))
        g_res = graph_an.analyze_transaction(tx)
        s_res = screener.screen_entity(tx.receiver_name, tx.receiver_id, tx.country)

        for tag in t_res.triggered_typologies:
            if tag in counts:
                counts[tag] += 1
        if g_res.cycle_detected:
            counts["CIRCULAR_MULE_RINGS"] += 1
        if s_res.is_hit:
            counts["SANCTIONS_HITS"] += 1

    aml_sec = time.perf_counter() - t3
    print(f"[4/4] AML Typology + Graph + Sanctions screened {len(tx_df):,} rows in {aml_sec:.2f}s ({len(tx_df) / aml_sec:,.0f} tx/s)")
    print(f"      AML Detection Counts: {counts}")


if __name__ == "__main__":
    main()
