import json
import time
from datetime import datetime, timezone

import pandas as pd

from config.settings import settings
from src.fraud_detection.anomaly_detector import FraudAnomalyDetector
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import FEATURE_COLUMNS, build_feature_matrix
from src.ingestion.stream_consumer import RealTimeFraudPipeline


def main() -> None:
    tx_path = settings.DATA_SYNTHETIC_DIR / "transactions.csv"
    cust_path = settings.DATA_SYNTHETIC_DIR / "customers.csv"

    print("Loading synthetic datasets...")
    tx_df = pd.read_csv(tx_path).sort_values("timestamp").reset_index(drop=True)
    cust_df = pd.read_csv(cust_path)

    print("Building zero-leakage feature matrix...")
    X_all = build_feature_matrix(tx_df, cust_df)
    y_fraud = tx_df["is_fraud"].astype(int)

    # Chronological 75% / 10% / 15% split
    n = len(tx_df)
    i_train = int(0.75 * n)
    i_val = int(0.85 * n)

    X_train, y_train = X_all.iloc[:i_train], y_fraud.iloc[:i_train]
    X_val, y_val = X_all.iloc[i_train:i_val], y_fraud.iloc[i_train:i_val]
    X_test, y_test = X_all.iloc[i_val:], y_fraud.iloc[i_val:]

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 1. Train Supervised Fraud Classifier (XGBoost)
    print("Training XGBoost Fraud Classifier...")
    clf = FraudClassifier()
    clf.fit(X_train, y_train, X_val, y_val)
    xgb_metrics = clf.evaluate(X_test, y_test, threshold=0.50)
    print("XGBoost Test Metrics:", xgb_metrics)

    # 2. Train Unsupervised Anomaly Detector (Isolation Forest on normal rows)
    print("Training Isolation Forest Anomaly Detector...")
    normal_mask = (tx_df.iloc[:i_train]["is_fraud"] == 0) & (tx_df.iloc[:i_train]["is_aml"] == 0)
    anom = FraudAnomalyDetector(contamination=0.04)
    anom.fit(X_train[normal_mask.values])

    # Save artifacts
    xgb_path = settings.MODELS_ARTIFACTS_DIR / "fraud_xgboost.joblib"
    iso_path = settings.MODELS_ARTIFACTS_DIR / "fraud_isoforest.joblib"
    clf.save(xgb_path)
    anom.save(iso_path)

    # Benchmark real-time single-event latency on 100 test rows
    pipeline = RealTimeFraudPipeline(classifier=clf, anomaly_detector=anom)
    sample_records = tx_df.iloc[i_val : i_val + 100].to_dict("records")
    t0 = time.perf_counter()
    results = [pipeline.score_event(rec) for rec in sample_records]
    avg_latency_ms = round(((time.perf_counter() - t0) * 1000.0) / len(results), 2)
    print(f"Real-time scoring latency (avg over 100 events): {avg_latency_ms} ms")

    # Update Model Registry
    registry = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "fraud_xgboost": {
                "version": "v1.0.0",
                "artifact_path": str(xgb_path.relative_to(settings.MODELS_ARTIFACTS_DIR.parent.parent)),
                "features": FEATURE_COLUMNS,
                "metrics": xgb_metrics,
                "avg_realtime_latency_ms": avg_latency_ms,
                "status": "champion",
            },
            "fraud_isoforest": {
                "version": "v1.0.0",
                "artifact_path": str(iso_path.relative_to(settings.MODELS_ARTIFACTS_DIR.parent.parent)),
                "features": FEATURE_COLUMNS,
                "status": "champion",
            },
        },
    }
    settings.MODEL_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.MODEL_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    print(f"Updated model registry -> {settings.MODEL_REGISTRY_PATH}")


if __name__ == "__main__":
    main()
