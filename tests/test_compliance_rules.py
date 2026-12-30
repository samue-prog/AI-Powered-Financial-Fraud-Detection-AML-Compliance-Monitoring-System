from datetime import datetime, timezone

from sqlalchemy import text

from src.aml_monitoring.graph_analyzer import GraphRiskResult
from src.aml_monitoring.sanctions_screening import SanctionsScreeningResult
from src.aml_monitoring.typology_detector import AMLTypologyResult
from src.compliance.audit_logger import AuditLogger, create_compliance_engine
from src.compliance.case_manager import CaseManager
from src.compliance.kyc_cdd import KYCCDDAssessor
from src.compliance.sar_generator import SARGenerator
from src.explainability.narrative_generator import NarrativeGenerator
from src.framl_engine.alert_prioritizer import AlertPrioritizer
from src.framl_engine.entity_profile import EntityProfileStore
from src.framl_engine.risk_aggregator import FRAMLRiskAggregator
from src.ingestion.schema_validator import (
    CustomerContext,
    FraudDetectionResult,
    TransactionEvent,
)


def test_audit_logger_chain_and_tamper_detection(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'audit_test.db'}"
    engine = create_compliance_engine(db_url)
    logger = AuditLogger(engine=engine)

    logger.log_event("SYSTEM", "ALERT_CREATED", "ALT-001", {"score": 0.91})
    logger.log_event("ANALYST:alice", "CASE_REVIEWED", "CASE-001", {"status": "OPEN"})

    assert logger.verify_chain_integrity() is True
    assert len(logger.get_logs(entity_id="ALT-001")) == 1

    # Simulate unauthorized DB tampering
    with engine.begin() as conn:
        conn.execute(text("UPDATE audit_logs SET actor = 'TAMPERED' WHERE id = 1"))

    assert logger.verify_chain_integrity() is False


def test_kyc_cdd_tiers_and_prohibited_sanctions(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'kyc_test.db'}"
    logger = AuditLogger(db_url=db_url)
    assessor = KYCCDDAssessor(audit_logger=logger)

    low_cust = CustomerContext(
        customer_id="CUST-LOW",
        full_name="Grace Wanjiku",
        country="KE",
        account_age_days=500,
        kyc_tier="LOW",
        is_pep=False,
    )
    low_res = assessor.assess_customer(low_cust)
    assert low_res.due_diligence_level == "SDD"
    assert low_res.kyc_risk_rating == "LOW"

    pep_cust = CustomerContext(
        customer_id="CUST-PEP",
        full_name="Tariq Al-Mansoor",
        country="AE",
        account_age_days=40,
        kyc_tier="HIGH",
        is_pep=True,
    )
    pep_res = assessor.assess_customer(pep_cust)
    assert pep_res.due_diligence_level == "EDD"
    assert pep_res.kyc_risk_rating in ("HIGH", "PROHIBITED")

    sanctioned_cust = CustomerContext(
        customer_id="WL-001",
        full_name="Viktor P. Volkov",
        country="KY",
        account_age_days=30,
        kyc_tier="HIGH",
    )
    sanc_res = assessor.assess_customer(sanctioned_cust)
    assert sanc_res.sanctions_hit is True
    assert sanc_res.kyc_risk_rating == "PROHIBITED"


def test_case_lifecycle_and_sar_generation(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'cases_test.db'}"
    engine = create_compliance_engine(db_url)
    logger = AuditLogger(engine=engine)
    case_mgr = CaseManager(engine=engine, audit_logger=logger)
    sar_gen = SARGenerator(case_manager=case_mgr, audit_logger=logger)
    kyc_assessor = KYCCDDAssessor(audit_logger=logger)

    cust = CustomerContext(
        customer_id="CUST-0777",
        full_name="Amina Hassan",
        country="VG",
        account_age_days=45,
        avg_monthly_spend=1000.0,
        kyc_tier="HIGH",
        is_pep=False,
    )
    tx = TransactionEvent(
        transaction_id="TX-COMP-01",
        timestamp=datetime(2026, 3, 1, 9, 30, tzinfo=timezone.utc),
        sender_id=cust.customer_id,
        receiver_id="WL-002",
        receiver_name="Aurelia Offshore Holding",
        amount=9600.0,
        currency="USD",
        channel="wire",
        merchant_category="wire_transfer",
        country="VG",
        device_id="DEV-999",
        lat=18.42,
        lon=-64.64,
    )

    store = EntityProfileStore({cust.customer_id: cust})
    agg = FRAMLRiskAggregator(profile_store=store)
    prioritizer = AlertPrioritizer(profile_store=store)

    fraud_res = FraudDetectionResult(
        transaction_id=tx.transaction_id,
        sender_id=tx.sender_id,
        fraud_ml_score=0.45,
        anomaly_score=0.60,
        account_takeover_score=0.0,
        combined_fraud_score=0.35,
        is_fraud_flagged=False,
        latency_ms=3.1,
        features={"amount_to_baseline_ratio": 9.6},
    )
    aml_res = AMLTypologyResult(
        transaction_id=tx.transaction_id,
        aml_typology_score=0.55,
        triggered_typologies=["STRUCTURING", "HIGH_RISK_JURISDICTION"],
        reasons=["Structuring detected", "High-risk jurisdiction (VG)"],
    )
    graph_res = GraphRiskResult(
        transaction_id=tx.transaction_id,
        graph_network_score=0.65,
        cycle_detected=True,
        reasons=["Circular mule ring detected"],
    )
    sanctions_res = SanctionsScreeningResult(
        is_hit=True,
        sanctions_score=0.90,
        matched_entity_id="WL-002",
        matched_category="SHELL_ENTITY",
        reasons=["Watchlist SHELL_ENTITY hit"],
    )

    assessment = agg.aggregate(tx, fraud_res, aml_res, graph_res, sanctions_res, cust)
    alert = prioritizer.prioritize(assessment)
    narrative = NarrativeGenerator().generate(alert)

    # Create case -> update disposition -> generate SAR -> verify audit chain
    case = case_mgr.create_case_from_alert(alert, narrative)
    assert case.status == "OPEN"

    updated = case_mgr.update_disposition(
        case.case_id,
        new_status="CONFIRMED_AML",
        analyst_id="officer.kamau",
        notes="Confirmed offshore shell structuring ring.",
    )
    assert updated.status == "CONFIRMED_AML"

    kyc_res = kyc_assessor.assess_customer(cust)
    sar = sar_gen.generate_draft(
        case=updated,
        customer=cust,
        kyc_assessment=kyc_res,
        graph_summary={"nodes": [{"id": "CUST-0777"}], "edges": [{"source": "CUST-0777"}]},
        analyst_id="officer.kamau",
        mark_filed=True,
    )
    assert sar.status == "FILED"
    md = sar_gen.render_markdown(sar)
    assert "Part I: Subject Information" in md
    assert "Part IV: Investigation & Explainable AI (XAI) Narrative" in md

    final_case = case_mgr.get_case(case.case_id)
    assert final_case is not None and final_case.status == "SAR_FILED"
    assert logger.verify_chain_integrity() is True
