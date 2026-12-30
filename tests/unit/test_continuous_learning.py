import numpy as np
import pandas as pd

from src.compliance.audit_logger import AuditLogger, create_compliance_engine
from src.compliance.case_manager import ComplianceCase
from src.continuous_learning.drift_detector import DriftDetector
from src.continuous_learning.feedback_collector import FeedbackCollector
from src.continuous_learning.retrain_pipeline import RetrainPipeline
from src.ingestion.feature_store import FEATURE_COLUMNS


def test_feedback_collector_and_export(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'fb_test.db'}"
    engine = create_compliance_engine(db_url)
    logger = AuditLogger(engine=engine)
    collector = FeedbackCollector(engine=engine, audit_logger=logger)

    feats = {col: 0.2 for col in FEATURE_COLUMNS}
    feats["amount"] = 950.0

    mock_case = ComplianceCase(
        case_id="CASE-FB01",
        alert_id="ALT-FB01",
        transaction_id="TX-FB01",
        sender_id="CUST-0001",
        receiver_id="CUST-0002",
        amount=950.0,
        priority="MEDIUM",
        adjusted_framl_score=0.55,
        recommended_action="STEP_UP_AUTH",
        triggered_domains=["FRAUD"],
        executive_summary="Test alert",
        audit_justification="Test justification",
        xai_payload={"features": feats},
        status="OPEN",
        created_at="2026-03-01T00:00:00+00:00",
        updated_at="2026-03-01T00:00:00+00:00",
    )

    rec = collector.collect_from_case(
        mock_case,
        disposition="FALSE_POSITIVE",
        analyst_id="analyst.amina",
        notes="Verified legitimate tuition wire.",
    )
    assert rec.fraud_label == 0
    assert rec.aml_label == 0

    X_fb, y_fb = collector.export_fraud_training_feedback()
    assert len(X_fb) == 1
    assert int(y_fb.iloc[0]) == 0
    assert collector.get_feedback_stats()["total_feedback"] == 1


def test_drift_detector_stable_vs_shifted():
    rng = np.random.default_rng(123)
    base_df = pd.DataFrame(
        {
            "amount": rng.normal(200, 50, size=300),
            "tx_count_1h": rng.integers(0, 3, size=300),
        }
    )
    same_df = pd.DataFrame(
        {
            "amount": rng.normal(202, 52, size=300),
            "tx_count_1h": rng.integers(0, 3, size=300),
        }
    )
    shifted_df = pd.DataFrame(
        {
            "amount": rng.normal(2500, 400, size=300),
            "tx_count_1h": rng.integers(4, 12, size=300),
        }
    )

    detector = DriftDetector()
    stable_rep = detector.evaluate(base_df, same_df, features=["amount", "tx_count_1h"])
    assert stable_rep.overall_drift_detected is False
    assert stable_rep.recommended_action == "NO_ACTION"

    drift_rep = detector.evaluate(base_df, shifted_df, features=["amount", "tx_count_1h"])
    assert drift_rep.overall_drift_detected is True
    assert drift_rep.recommended_action == "RETRAIN_RECOMMENDED"
    assert "amount" in drift_rep.drifted_features


def test_retrain_pipeline_champion_promotion(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'retrain_test.db'}"
    engine = create_compliance_engine(db_url)
    logger = AuditLogger(engine=engine)
    collector = FeedbackCollector(engine=engine, audit_logger=logger)

    rng = np.random.default_rng(99)
    n = 160
    X = pd.DataFrame(rng.uniform(0, 1, size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = pd.Series(0, index=X.index)
    fraud_rows = X.index[::4]
    X.loc[fraud_rows, "amount"] = 7500.0
    X.loc[fraud_rows, "is_new_device"] = 1.0
    X.loc[fraud_rows, "password_reset_recently"] = 1.0
    y.loc[fraud_rows] = 1

    # Add false-positive feedback row
    fp_feats = {col: 0.1 for col in FEATURE_COLUMNS}
    fp_feats["amount"] = 1200.0
    collector.record_feedback(
        case_id="CASE-R1",
        transaction_id="TX-R1",
        sender_id="CUST-R1",
        disposition="FALSE_POSITIVE",
        framl_score_at_alert=0.52,
        features=fp_feats,
        analyst_id="analyst.john",
    )

    pipeline = RetrainPipeline(
        feedback_collector=collector,
        audit_logger=logger,
        artifacts_dir=tmp_path / "artifacts",
        registry_path=tmp_path / "registry.json",
    )
    outcome = pipeline.run(X_base=X, y_base=y, min_recall=0.70)

    assert outcome.promoted is True
    assert outcome.feedback_rows_used == 1
    assert (tmp_path / "artifacts" / "fraud_xgboost.joblib").exists()
    assert (tmp_path / "registry.json").exists()
