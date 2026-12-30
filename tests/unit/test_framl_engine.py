from datetime import datetime, timedelta, timezone

from src.aml_monitoring.graph_analyzer import GraphRiskResult
from src.aml_monitoring.sanctions_screening import SanctionsScreeningResult
from src.aml_monitoring.typology_detector import AMLTypologyResult
from src.framl_engine.alert_prioritizer import AlertPrioritizer
from src.framl_engine.entity_profile import EntityProfileStore
from src.framl_engine.risk_aggregator import FRAMLRiskAggregator
from src.ingestion.schema_validator import (
    CustomerContext,
    FraudDetectionResult,
    TransactionEvent,
)


def _sample_tx(tx_id: str, sender: str, ts: datetime, amount: float = 500.0) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=tx_id,
        timestamp=ts,
        sender_id=sender,
        receiver_id="CUST-9999",
        receiver_name="Bob Receiver",
        amount=amount,
        currency="USD",
        channel="web",
        merchant_category="wire_transfer",
        country="US",
        device_id="DEV-100",
        lat=40.71,
        lon=-74.00,
    )


def test_false_positive_suppression_for_trusted_customer():
    cust = CustomerContext(
        customer_id="CUST-TRUST",
        kyc_tier="LOW",
        is_pep=False,
        account_age_days=900,
        avg_monthly_spend=5000.0,
    )
    store = EntityProfileStore({"CUST-TRUST": cust})
    agg = FRAMLRiskAggregator(profile_store=store)
    prioritizer = AlertPrioritizer(profile_store=store)

    t0 = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    tx = _sample_tx("TX-FP1", "CUST-TRUST", t0, amount=400.0)

    # Borderline mild noise just around medium threshold before discount
    fraud_res = FraudDetectionResult(
        transaction_id="TX-FP1",
        sender_id="CUST-TRUST",
        fraud_ml_score=0.65,
        anomaly_score=0.70,
        account_takeover_score=0.0,
        combined_fraud_score=0.50,
        is_fraud_flagged=False,
        latency_ms=4.0,
        features={"amount_to_baseline_ratio": 1.2},
    )
    aml_res = AMLTypologyResult(transaction_id="TX-FP1", aml_typology_score=0.40)
    graph_res = GraphRiskResult(transaction_id="TX-FP1", graph_network_score=0.40)
    sanctions_res = SanctionsScreeningResult(is_hit=False, sanctions_score=0.0)

    assessment = agg.aggregate(tx, fraud_res, aml_res, graph_res, sanctions_res, cust)
    alert = prioritizer.prioritize(assessment)

    assert alert.fp_suppression_applied is True
    assert alert.adjusted_framl_score < assessment.framl_score


def test_cross_domain_synergy_and_sanctions_escalation():
    store = EntityProfileStore()
    agg = FRAMLRiskAggregator(profile_store=store)
    prioritizer = AlertPrioritizer(profile_store=store)

    t0 = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    tx = _sample_tx("TX-CRIT", "CUST-BAD", t0, amount=9500.0)

    fraud_res = FraudDetectionResult(
        transaction_id="TX-CRIT",
        sender_id="CUST-BAD",
        fraud_ml_score=0.80,
        anomaly_score=0.75,
        account_takeover_score=0.55,
        combined_fraud_score=0.73,
        is_fraud_flagged=True,
        ato_reasons=["New device + password reset"],
        latency_ms=3.5,
        features={"amount_to_baseline_ratio": 8.0},
    )
    aml_res = AMLTypologyResult(
        transaction_id="TX-CRIT",
        aml_typology_score=0.55,
        triggered_typologies=["STRUCTURING"],
        reasons=["Structuring detected"],
    )
    graph_res = GraphRiskResult(
        transaction_id="TX-CRIT",
        graph_network_score=0.65,
        cycle_detected=True,
        reasons=["Circular ring detected"],
    )
    sanctions_res = SanctionsScreeningResult(
        is_hit=True,
        sanctions_score=0.92,
        matched_entity_id="WL-001",
        reasons=["Watchlist SANCTIONS hit"],
    )

    assessment = agg.aggregate(tx, fraud_res, aml_res, graph_res, sanctions_res)
    alert = prioritizer.prioritize(assessment)

    assert assessment.cross_domain_synergy is True
    assert alert.priority == "CRITICAL"
    assert alert.should_alert is True
    assert alert.recommended_action == "BLOCK_AND_ESCALATE"


def test_alert_deduplication_cooling_window():
    store = EntityProfileStore()
    agg = FRAMLRiskAggregator(profile_store=store)
    prioritizer = AlertPrioritizer(profile_store=store)

    t0 = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    for idx, mins in enumerate([0, 10]):
        tx = _sample_tx(f"TX-D{idx}", "CUST-DUP", t0 + timedelta(minutes=mins), amount=8500.0)
        fraud_res = FraudDetectionResult(
            transaction_id=tx.transaction_id,
            sender_id="CUST-DUP",
            fraud_ml_score=0.75,
            anomaly_score=0.60,
            account_takeover_score=0.0,
            combined_fraud_score=0.53,
            is_fraud_flagged=False,
            latency_ms=2.0,
            features={"amount_to_baseline_ratio": 4.0},
        )
        aml_res = AMLTypologyResult(
            transaction_id=tx.transaction_id,
            aml_typology_score=0.50,
            triggered_typologies=["STRUCTURING"],
            reasons=["Structuring"],
        )
        graph_res = GraphRiskResult(transaction_id=tx.transaction_id, graph_network_score=0.0)
        sanctions_res = SanctionsScreeningResult(is_hit=False, sanctions_score=0.0)

        assessment = agg.aggregate(tx, fraud_res, aml_res, graph_res, sanctions_res)
        alert = prioritizer.prioritize(assessment)
        if idx == 0:
            assert alert.should_alert is True
        else:
            assert alert.should_alert is False
            assert alert.suppressed_reason is not None
