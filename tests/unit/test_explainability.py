from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.aml_monitoring.graph_analyzer import GraphRiskResult
from src.aml_monitoring.sanctions_screening import SanctionsScreeningResult
from src.aml_monitoring.typology_detector import AMLTypologyResult
from src.explainability.narrative_generator import NarrativeGenerator
from src.explainability.shap_explainer import SHAPExplainer
from src.framl_engine.alert_prioritizer import AlertPrioritizer
from src.framl_engine.entity_profile import EntityProfileStore
from src.framl_engine.risk_aggregator import FRAMLRiskAggregator
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import FEATURE_COLUMNS
from src.ingestion.schema_validator import FraudDetectionResult, TransactionEvent


def _build_dummy_classifier() -> FraudClassifier:
    rng = np.random.default_rng(7)
    n = 80
    X = pd.DataFrame(rng.uniform(0, 1, size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    # Create clear fraud signal on high amount + new device + password reset
    y = pd.Series(0, index=X.index)
    fraud_idx = X.index[:20]
    X.loc[fraud_idx, "amount"] = 8500.0
    X.loc[fraud_idx, "amount_to_baseline_ratio"] = 7.5
    X.loc[fraud_idx, "is_new_device"] = 1.0
    X.loc[fraud_idx, "password_reset_recently"] = 1.0
    y.loc[fraud_idx] = 1

    clf = FraudClassifier()
    clf.fit(X, y)
    return clf


def test_shap_explainer_and_narrative_generation():
    clf = _build_dummy_classifier()
    explainer = SHAPExplainer(classifier=clf)

    suspicious_features = {col: 0.1 for col in FEATURE_COLUMNS}
    suspicious_features.update(
        {
            "amount": 9200.0,
            "log_amount": 9.12,
            "amount_to_baseline_ratio": 8.0,
            "is_new_device": 1.0,
            "password_reset_recently": 1.0,
            "tx_count_1h": 3.0,
            "account_age_days": 900.0,
        }
    )

    shap_exp = explainer.explain_single("TX-XAI-01", suspicious_features, top_k=4)
    assert len(shap_exp.top_risk_drivers) >= 1
    assert len(shap_exp.all_contributions) == len(FEATURE_COLUMNS)

    # Global feature importance check
    batch_df = pd.DataFrame([suspicious_features] * 10, columns=FEATURE_COLUMNS)
    global_imp = explainer.global_feature_importance(batch_df)
    assert len(global_imp) == len(FEATURE_COLUMNS)
    assert global_imp[0]["mean_abs_shap"] >= global_imp[-1]["mean_abs_shap"]

    # Narrative generation check
    tx = TransactionEvent(
        transaction_id="TX-XAI-01",
        timestamp=datetime(2026, 2, 1, 14, 0, tzinfo=timezone.utc),
        sender_id="CUST-0010",
        receiver_id="CUST-0020",
        receiver_name="Offshore Shell Ltd",
        amount=9200.0,
        currency="USD",
        channel="wire",
        merchant_category="wire_transfer",
        country="VG",
        device_id="DEV-UNK-99",
        lat=18.42,
        lon=-64.64,
        is_new_device=True,
        password_reset_recently=True,
    )
    store = EntityProfileStore()
    agg = FRAMLRiskAggregator(profile_store=store)
    prioritizer = AlertPrioritizer(profile_store=store)

    fraud_res = FraudDetectionResult(
        transaction_id="TX-XAI-01",
        sender_id="CUST-0010",
        fraud_ml_score=shap_exp.predicted_probability,
        anomaly_score=0.78,
        account_takeover_score=0.70,
        combined_fraud_score=0.80,
        is_fraud_flagged=True,
        ato_reasons=["Recent password reset paired with unrecognized device"],
        latency_ms=5.0,
        features=suspicious_features,
    )
    aml_res = AMLTypologyResult(
        transaction_id="TX-XAI-01",
        aml_typology_score=0.55,
        triggered_typologies=["STRUCTURING"],
        reasons=["Structuring/smurfing pattern detected"],
    )
    graph_res = GraphRiskResult(transaction_id="TX-XAI-01", graph_network_score=0.0)
    sanctions_res = SanctionsScreeningResult(
        is_hit=False,
        sanctions_score=0.25,
        high_risk_jurisdiction=True,
        reasons=["Transfer in high-risk jurisdiction (VG)"],
    )

    assessment = agg.aggregate(tx, fraud_res, aml_res, graph_res, sanctions_res)
    alert = prioritizer.prioritize(assessment)

    narrative = NarrativeGenerator().generate(alert, shap_exp)
    assert "TX-XAI-01" in narrative.executive_summary
    assert any("[ML Risk Driver]" in b for b in narrative.risk_drivers_bullets)
    assert any("[Rule / Network Signal]" in b for b in narrative.risk_drivers_bullets)
    assert "FRAML score" in narrative.audit_justification
