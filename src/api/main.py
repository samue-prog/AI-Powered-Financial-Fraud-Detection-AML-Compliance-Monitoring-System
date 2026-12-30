import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI

from config.settings import settings
from src.aml_monitoring.graph_analyzer import AMLGraphAnalyzer
from src.aml_monitoring.sanctions_screening import SanctionsScreener
from src.aml_monitoring.typology_detector import AMLTypologyDetector
from src.compliance.audit_logger import AuditLogger, create_compliance_engine
from src.compliance.case_manager import CaseManager
from src.compliance.kyc_cdd import KYCCDDAssessor
from src.compliance.sar_generator import SARGenerator
from src.continuous_learning.feedback_collector import FeedbackCollector
from src.explainability.narrative_generator import NarrativeGenerator
from src.explainability.shap_explainer import SHAPExplainer
from src.framl_engine.alert_prioritizer import AlertPrioritizer
from src.framl_engine.entity_profile import EntityProfileStore
from src.framl_engine.risk_aggregator import FRAMLRiskAggregator
from src.fraud_detection.anomaly_detector import FraudAnomalyDetector
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import FEATURE_COLUMNS
from src.ingestion.schema_validator import validate_transaction_dict
from src.ingestion.stream_consumer import RealTimeFraudPipeline

from src.api.routes.alerts import router as alerts_router
from src.api.routes.compliance import router as compliance_router
from src.api.routes.transactions import router as transactions_router


def _bootstrap_fallback_models() -> tuple[FraudClassifier, FraudAnomalyDetector]:
    """Fallback tiny models if artifacts are absent (e.g., fresh CI environments)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.uniform(0, 1, size=(80, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = pd.Series(0, index=X.index)
    X.loc[:15, "amount"] = 8500.0
    X.loc[:15, "is_new_device"] = 1.0
    X.loc[:15, "password_reset_recently"] = 1.0
    y.loc[:15] = 1
    clf = FraudClassifier().fit(X, y)
    anom = FraudAnomalyDetector().fit(X.loc[16:])
    return clf, anom


class FRAMLOrchestrator:
    """Unified real-time orchestrator connecting Phases 1 through 6."""

    def __init__(
        self,
        db_url: Optional[str] = None,
        classifier: Optional[FraudClassifier] = None,
        anomaly_detector: Optional[FraudAnomalyDetector] = None,
    ) -> None:
        xgb_path = settings.MODELS_ARTIFACTS_DIR / "fraud_xgboost.joblib"
        iso_path = settings.MODELS_ARTIFACTS_DIR / "fraud_isoforest.joblib"

        if classifier is None or anomaly_detector is None:
            if xgb_path.exists() and iso_path.exists():
                classifier = classifier or FraudClassifier.load(xgb_path)
                anomaly_detector = anomaly_detector or FraudAnomalyDetector.load(iso_path)
            else:
                fb_clf, fb_iso = _bootstrap_fallback_models()
                classifier = classifier or fb_clf
                anomaly_detector = anomaly_detector or fb_iso

        self.fraud_pipeline = RealTimeFraudPipeline(
            classifier=classifier,
            anomaly_detector=anomaly_detector,
        )
        self.typology_detector = AMLTypologyDetector()
        self.graph_analyzer = AMLGraphAnalyzer()
        self.sanctions_screener = SanctionsScreener()

        self.profile_store = EntityProfileStore(self.fraud_pipeline.customers_map)
        self.risk_aggregator = FRAMLRiskAggregator(profile_store=self.profile_store)
        self.alert_prioritizer = AlertPrioritizer(profile_store=self.profile_store)

        self.shap_explainer = SHAPExplainer(classifier=self.fraud_pipeline.classifier)
        self.narrative_generator = NarrativeGenerator()

        engine = create_compliance_engine(db_url or settings.DATABASE_URL)
        self.audit_logger = AuditLogger(engine=engine)
        self.case_manager = CaseManager(engine=engine, audit_logger=self.audit_logger)
        self.kyc_assessor = KYCCDDAssessor(
            screener=self.sanctions_screener,
            audit_logger=self.audit_logger,
        )
        self.sar_generator = SARGenerator(
            case_manager=self.case_manager,
            audit_logger=self.audit_logger,
        )
        self.feedback_collector = FeedbackCollector(
            engine=engine,
            audit_logger=self.audit_logger,
        )

        # Runtime telemetry
        self.total_screened: int = 0
        self.total_alerts_created: int = 0
        self.total_suppressed: int = 0
        self.priority_counts: Dict[str, int] = {
            "LOW": 0,
            "MEDIUM": 0,
            "HIGH": 0,
            "CRITICAL": 0,
        }

    def score_transaction(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        tx = validate_transaction_dict(payload)
        customer = self.fraud_pipeline.customers_map.get(tx.sender_id)

        fraud_res = self.fraud_pipeline.score_event(payload)
        aml_res = self.typology_detector.evaluate_and_update(tx, customer)
        graph_res = self.graph_analyzer.analyze_transaction(tx)
        sanctions_res = self.sanctions_screener.screen_entity(
            entity_name=tx.receiver_name,
            entity_id=tx.receiver_id,
            country=tx.country,
        )

        assessment = self.risk_aggregator.aggregate(
            tx=tx,
            fraud_res=fraud_res,
            aml_res=aml_res,
            graph_res=graph_res,
            sanctions_res=sanctions_res,
            customer_ctx=customer,
        )
        alert = self.alert_prioritizer.prioritize(assessment)

        self.total_screened += 1
        self.priority_counts[alert.priority] = self.priority_counts.get(alert.priority, 0) + 1
        if alert.fp_suppression_applied:
            self.total_suppressed += 1

        case_id: Optional[str] = None
        narrative_dict: Optional[Dict[str, Any]] = None

        if alert.should_alert:
            shap_exp = self.shap_explainer.explain_single(
                transaction_id=tx.transaction_id,
                features=fraud_res.features,
                top_k=5,
            )
            narrative = self.narrative_generator.generate(alert, shap_exp)
            case = self.case_manager.create_case_from_alert(alert, narrative)
            case_id = case.case_id
            narrative_dict = narrative.model_dump()
            self.total_alerts_created += 1

        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "transaction_id": tx.transaction_id,
            "alert_id": alert.alert_id,
            "case_id": case_id,
            "sender_id": tx.sender_id,
            "receiver_id": tx.receiver_id,
            "amount": tx.amount,
            "priority": alert.priority,
            "should_alert": alert.should_alert,
            "adjusted_framl_score": alert.adjusted_framl_score,
            "recommended_action": alert.recommended_action,
            "fp_suppression_applied": alert.fp_suppression_applied,
            "suppressed_reason": alert.suppressed_reason,
            "triggered_domains": assessment.triggered_domains,
            "component_scores": {
                "fraud_ml_score": assessment.fraud_ml_score,
                "anomaly_score": assessment.anomaly_score,
                "account_takeover_score": assessment.account_takeover_score,
                "aml_typology_score": assessment.aml_typology_score,
                "graph_network_score": assessment.graph_network_score,
                "kyc_sanctions_score": assessment.kyc_sanctions_score,
            },
            "narrative": narrative_dict,
            "latency_ms": total_latency_ms,
        }

    def get_stats(self) -> Dict[str, Any]:
        cases = self.case_manager.list_cases(limit=500)
        open_cases = sum(1 for c in cases if c.status in ("OPEN", "INVESTIGATING"))
        return {
            "total_screened": self.total_screened,
            "total_alerts_created": self.total_alerts_created,
            "total_suppressed": self.total_suppressed,
            "open_cases": open_cases,
            "priority_counts": self.priority_counts,
            "graph_nodes": self.graph_analyzer.graph.number_of_nodes(),
            "graph_edges": self.graph_analyzer.graph.number_of_edges(),
            "feedback_stats": self.feedback_collector.get_feedback_stats(),
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "framl"):
        app.state.framl = FRAMLOrchestrator()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Real-Time AI-Powered Financial Fraud Detection & AML Compliance Monitoring API",
    lifespan=lifespan,
)

app.include_router(transactions_router)
app.include_router(alerts_router)
app.include_router(compliance_router)


@app.get("/health", tags=["System"])
def health_check() -> Dict[str, str]:
    return {"status": "healthy", "service": "framl-api"}
