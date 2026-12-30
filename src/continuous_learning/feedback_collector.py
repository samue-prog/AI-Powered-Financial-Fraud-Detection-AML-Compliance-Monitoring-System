import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import Engine, Float, Integer, String, Text, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from src.compliance.audit_logger import (
    AuditLogger,
    ComplianceBase,
    create_compliance_engine,
)
from src.compliance.case_manager import ComplianceCase
from src.ingestion.feature_store import FEATURE_COLUMNS

DispositionLabel = Literal[
    "CONFIRMED_FRAUD",
    "CONFIRMED_AML",
    "FALSE_POSITIVE",
    "SAR_FILED",
]


class FeedbackEventORM(ComplianceBase):
    __tablename__ = "feedback_events"

    feedback_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    case_id: Mapped[str] = mapped_column(String(40), index=True)
    transaction_id: Mapped[str] = mapped_column(String(40), index=True)
    sender_id: Mapped[str] = mapped_column(String(40), index=True)
    disposition: Mapped[str] = mapped_column(String(40), index=True)
    fraud_label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    aml_label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    framl_score_at_alert: Mapped[float] = mapped_column(Float)
    features_json: Mapped[str] = mapped_column(Text)
    analyst_id: Mapped[str] = mapped_column(String(100))
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(64))


class FeedbackRecord(BaseModel):
    feedback_id: str
    case_id: str
    transaction_id: str
    sender_id: str
    disposition: DispositionLabel
    fraud_label: Optional[int] = None
    aml_label: Optional[int] = None
    framl_score_at_alert: float
    features: Dict[str, float] = Field(default_factory=dict)
    analyst_id: str
    notes: str = ""
    created_at: str


class FeedbackCollector:
    """Captures investigator alert outcomes to drive continuous model retraining."""

    def __init__(
        self,
        db_url: Optional[str] = None,
        engine: Optional[Engine] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.engine = engine or create_compliance_engine(db_url)
        ComplianceBase.metadata.create_all(self.engine)
        self.audit_logger = audit_logger or AuditLogger(engine=self.engine)

    @staticmethod
    def _derive_labels(
        disposition: DispositionLabel,
        triggered_domains: Optional[List[str]] = None,
    ) -> tuple[Optional[int], Optional[int]]:
        domains = set(triggered_domains or [])
        if disposition == "CONFIRMED_FRAUD":
            return 1, (1 if "AML_TYPOLOGY" in domains or "GRAPH_NETWORK" in domains else 0)
        if disposition == "FALSE_POSITIVE":
            return 0, 0
        if disposition in ("CONFIRMED_AML", "SAR_FILED"):
            return (1 if "FRAUD" in domains else None), 1
        return None, None

    def record_feedback(
        self,
        case_id: str,
        transaction_id: str,
        sender_id: str,
        disposition: DispositionLabel,
        framl_score_at_alert: float,
        features: Dict[str, float],
        analyst_id: str,
        triggered_domains: Optional[List[str]] = None,
        notes: str = "",
    ) -> FeedbackRecord:
        feedback_id = f"FBK-{uuid.uuid4().hex[:10].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        fraud_lbl, aml_lbl = self._derive_labels(disposition, triggered_domains)

        orm_obj = FeedbackEventORM(
            feedback_id=feedback_id,
            case_id=case_id,
            transaction_id=transaction_id,
            sender_id=sender_id,
            disposition=disposition,
            fraud_label=fraud_lbl,
            aml_label=aml_lbl,
            framl_score_at_alert=framl_score_at_alert,
            features_json=json.dumps(features),
            analyst_id=analyst_id,
            notes=notes,
            created_at=now,
        )
        with Session(self.engine) as session:
            session.add(orm_obj)
            session.commit()

        self.audit_logger.log_event(
            actor=f"ANALYST:{analyst_id}",
            event_type="FEEDBACK_RECORDED",
            entity_id=feedback_id,
            details={
                "case_id": case_id,
                "disposition": disposition,
                "fraud_label": fraud_lbl,
                "aml_label": aml_lbl,
            },
        )

        return FeedbackRecord(
            feedback_id=feedback_id,
            case_id=case_id,
            transaction_id=transaction_id,
            sender_id=sender_id,
            disposition=disposition,
            fraud_label=fraud_lbl,
            aml_label=aml_lbl,
            framl_score_at_alert=framl_score_at_alert,
            features=features,
            analyst_id=analyst_id,
            notes=notes,
            created_at=now,
        )

    def collect_from_case(
        self,
        case: ComplianceCase,
        disposition: DispositionLabel,
        analyst_id: str,
        notes: str = "",
    ) -> FeedbackRecord:
        raw_feats = case.xai_payload.get("features", {})
        clean_feats = {col: float(raw_feats.get(col, 0.0)) for col in FEATURE_COLUMNS}
        return self.record_feedback(
            case_id=case.case_id,
            transaction_id=case.transaction_id,
            sender_id=case.sender_id,
            disposition=disposition,
            framl_score_at_alert=case.adjusted_framl_score,
            features=clean_feats,
            analyst_id=analyst_id,
            triggered_domains=case.triggered_domains,
            notes=notes,
        )

    def export_fraud_training_feedback(self) -> tuple[pd.DataFrame, pd.Series]:
        with Session(self.engine) as session:
            rows = session.execute(
                select(FeedbackEventORM).where(FeedbackEventORM.fraud_label.is_not(None))
            ).scalars().all()

        if not rows:
            return pd.DataFrame(columns=FEATURE_COLUMNS), pd.Series(dtype=int)

        feat_rows: List[Dict[str, float]] = []
        labels: List[int] = []
        for r in rows:
            parsed = json.loads(r.features_json)
            feat_rows.append({col: float(parsed.get(col, 0.0)) for col in FEATURE_COLUMNS})
            labels.append(int(r.fraud_label))  # type: ignore[arg-type]

        return pd.DataFrame(feat_rows, columns=FEATURE_COLUMNS), pd.Series(labels, dtype=int)

    def get_feedback_stats(self) -> Dict[str, Any]:
        with Session(self.engine) as session:
            rows = session.execute(select(FeedbackEventORM)).scalars().all()

        counts: Dict[str, int] = {}
        for r in rows:
            counts[r.disposition] = counts.get(r.disposition, 0) + 1

        return {
            "total_feedback": len(rows),
            "by_disposition": counts,
        }
