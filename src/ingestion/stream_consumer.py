import time
from typing import AsyncIterator, Dict, Optional

import pandas as pd

from config.settings import settings
from src.fraud_detection.account_takeover import AccountTakeoverDetector
from src.fraud_detection.anomaly_detector import FraudAnomalyDetector
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import InMemoryFeatureStore
from src.ingestion.schema_validator import (
    CustomerContext,
    FraudDetectionResult,
    validate_transaction_dict,
)


class RealTimeFraudPipeline:
    """Real-time ingestion + feature engineering + ensemble fraud scoring pipeline."""

    def __init__(
        self,
        classifier: Optional[FraudClassifier] = None,
        anomaly_detector: Optional[FraudAnomalyDetector] = None,
        customers_map: Optional[Dict[str, CustomerContext]] = None,
    ) -> None:
        self.feature_store = InMemoryFeatureStore()
        self.ato_detector = AccountTakeoverDetector()
        self.classifier = classifier or FraudClassifier.load(
            settings.MODELS_ARTIFACTS_DIR / "fraud_xgboost.joblib"
        )
        self.anomaly_detector = anomaly_detector or FraudAnomalyDetector.load(
            settings.MODELS_ARTIFACTS_DIR / "fraud_isoforest.joblib"
        )
        self.customers_map: Dict[str, CustomerContext] = customers_map or self._load_customers()

    @staticmethod
    def _load_customers() -> Dict[str, CustomerContext]:
        cust_path = settings.DATA_SYNTHETIC_DIR / "customers.csv"
        if not cust_path.exists():
            return {}
        df = pd.read_csv(cust_path)
        return {
            row["customer_id"]: CustomerContext(**row)
            for row in df.to_dict("records")
        }

    def score_event(self, payload: Dict) -> FraudDetectionResult:
        t_start = time.perf_counter()
        tx = validate_transaction_dict(payload)
        customer = self.customers_map.get(tx.sender_id)

        features = self.feature_store.extract_and_update(tx, customer)
        ml_score = self.classifier.predict_single(features)
        anom_score = self.anomaly_detector.score_single(features)
        ato_score, ato_reasons = self.ato_detector.evaluate(features)

        combined = min(
            1.0,
            round(0.55 * ml_score + 0.20 * anom_score + 0.25 * ato_score, 4),
        )
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return FraudDetectionResult(
            transaction_id=tx.transaction_id,
            sender_id=tx.sender_id,
            fraud_ml_score=ml_score,
            anomaly_score=anom_score,
            account_takeover_score=ato_score,
            combined_fraud_score=combined,
            is_fraud_flagged=combined >= settings.FRAUD_THRESHOLD,
            ato_reasons=ato_reasons,
            latency_ms=latency_ms,
            features=features,
        )

    async def consume_stream(
        self, events: AsyncIterator[Dict]
    ) -> AsyncIterator[FraudDetectionResult]:
        async for payload in events:
            yield self.score_event(payload)
