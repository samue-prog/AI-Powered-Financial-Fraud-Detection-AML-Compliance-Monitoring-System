import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from sqlalchemy import Engine, Float, String, Text, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from src.compliance.audit_logger import (
    AuditLogger,
    ComplianceBase,
    create_compliance_engine,
)
from src.explainability.narrative_generator import ExplainableAlertNarrative
from src.framl_engine.alert_prioritizer import PrioritizedAlert

CaseStatus = Literal[
    "OPEN",
    "INVESTIGATING",
    "CONFIRMED_FRAUD",
    "CONFIRMED_AML",
    "FALSE_POSITIVE",
    "SAR_FILED",
    "CLOSED",
]


class ComplianceCaseORM(ComplianceBase):
    __tablename__ = "compliance_cases"

    case_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    alert_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    transaction_id: Mapped[str] = mapped_column(String(40), index=True)
    sender_id: Mapped[str] = mapped_column(String(40), index=True)
    receiver_id: Mapped[str] = mapped_column(String(40))
    amount: Mapped[float] = mapped_column(Float)
    priority: Mapped[str] = mapped_column(String(20), index=True)
    adjusted_framl_score: Mapped[float] = mapped_column(Float)
    recommended_action: Mapped[str] = mapped_column(String(40))
    triggered_domains_json: Mapped[str] = mapped_column(Text)
    executive_summary: Mapped[str] = mapped_column(Text)
    audit_justification: Mapped[str] = mapped_column(Text)
    xai_payload_json: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), index=True, default="OPEN")
    assigned_to: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    disposition_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[str] = mapped_column(String(64))


class ComplianceCase(BaseModel):
    case_id: str
    alert_id: str
    transaction_id: str
    sender_id: str
    receiver_id: str
    amount: float
    priority: str
    adjusted_framl_score: float
    recommended_action: str
    triggered_domains: List[str] = Field(default_factory=list)
    executive_summary: str
    audit_justification: str
    xai_payload: Dict[str, Any] = Field(default_factory=dict)
    status: CaseStatus = "OPEN"
    assigned_to: Optional[str] = None
    disposition_notes: Optional[str] = None
    created_at: str
    updated_at: str


class CaseManager:
    """Manages alert triage, investigation lifecycle, and compliance dispositions."""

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
    def _to_model(row: ComplianceCaseORM) -> ComplianceCase:
        return ComplianceCase(
            case_id=row.case_id,
            alert_id=row.alert_id,
            transaction_id=row.transaction_id,
            sender_id=row.sender_id,
            receiver_id=row.receiver_id,
            amount=row.amount,
            priority=row.priority,
            adjusted_framl_score=row.adjusted_framl_score,
            recommended_action=row.recommended_action,
            triggered_domains=json.loads(row.triggered_domains_json),
            executive_summary=row.executive_summary,
            audit_justification=row.audit_justification,
            xai_payload=json.loads(row.xai_payload_json),
            status=row.status,  # type: ignore[arg-type]
            assigned_to=row.assigned_to,
            disposition_notes=row.disposition_notes,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def create_case_from_alert(
        self,
        alert: PrioritizedAlert,
        narrative: Optional[ExplainableAlertNarrative] = None,
        assigned_to: Optional[str] = None,
    ) -> ComplianceCase:
        now = datetime.now(timezone.utc).isoformat()
        case_id = f"CASE-{uuid.uuid4().hex[:10].upper()}"
        a = alert.assessment

        exec_summary = (
            narrative.executive_summary
            if narrative
            else f"Alert {alert.alert_id} [{alert.priority}] for {a.transaction_id} (${a.amount:,.2f})"
        )
        audit_just = (
            narrative.audit_justification
            if narrative
            else "; ".join(a.all_reasons) or "Elevated composite FRAML risk."
        )
        xai_payload: Dict[str, Any] = {
            "component_scores": {
                "fraud_ml_score": a.fraud_ml_score,
                "anomaly_score": a.anomaly_score,
                "account_takeover_score": a.account_takeover_score,
                "aml_typology_score": a.aml_typology_score,
                "graph_network_score": a.graph_network_score,
                "kyc_sanctions_score": a.kyc_sanctions_score,
            },
            "reasons": a.all_reasons,
            "features": a.features,
            "risk_drivers_bullets": narrative.risk_drivers_bullets if narrative else [],
            "mitigating_factors_bullets": narrative.mitigating_factors_bullets if narrative else [],
            "shap_top_drivers": (
                [d.model_dump() for d in narrative.shap_explanation.top_risk_drivers]
                if narrative and narrative.shap_explanation
                else []
            ),
        }

        orm_obj = ComplianceCaseORM(
            case_id=case_id,
            alert_id=alert.alert_id,
            transaction_id=a.transaction_id,
            sender_id=a.sender_id,
            receiver_id=a.receiver_id,
            amount=a.amount,
            priority=alert.priority,
            adjusted_framl_score=alert.adjusted_framl_score,
            recommended_action=alert.recommended_action,
            triggered_domains_json=json.dumps(a.triggered_domains),
            executive_summary=exec_summary,
            audit_justification=audit_just,
            xai_payload_json=json.dumps(xai_payload, default=str),
            status="OPEN",
            assigned_to=assigned_to,
            created_at=now,
            updated_at=now,
        )

        with Session(self.engine, expire_on_commit=False) as session:
            session.add(orm_obj)
            session.commit()
            created_case = self._to_model(orm_obj)

        self.audit_logger.log_event(
            actor="SYSTEM_FRAML",
            event_type="CASE_CREATED",
            entity_id=case_id,
            details={
                "alert_id": alert.alert_id,
                "transaction_id": a.transaction_id,
                "priority": alert.priority,
                "adjusted_framl_score": alert.adjusted_framl_score,
            },
        )
        return created_case

    def get_case(self, case_id: str) -> Optional[ComplianceCase]:
        with Session(self.engine, expire_on_commit=False) as session:
            row = session.execute(
                select(ComplianceCaseORM).where(ComplianceCaseORM.case_id == case_id)
            ).scalar_one_or_none()
        return self._to_model(row) if row else None

    def list_cases(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        limit: int = 100,
    ) -> List[ComplianceCase]:
        with Session(self.engine, expire_on_commit=False) as session:
            stmt = select(ComplianceCaseORM).order_by(ComplianceCaseORM.created_at.desc()).limit(limit)
            if status:
                stmt = stmt.where(ComplianceCaseORM.status == status)
            if priority:
                stmt = stmt.where(ComplianceCaseORM.priority == priority)
            rows = session.execute(stmt).scalars().all()
        return [self._to_model(r) for r in rows]

    def update_disposition(
        self,
        case_id: str,
        new_status: CaseStatus,
        analyst_id: str,
        notes: str = "",
    ) -> ComplianceCase:
        now = datetime.now(timezone.utc).isoformat()
        with Session(self.engine, expire_on_commit=False) as session:
            row = session.execute(
                select(ComplianceCaseORM).where(ComplianceCaseORM.case_id == case_id)
            ).scalar_one_or_none()
            if row is None:
                raise ValueError(f"Compliance case not found: {case_id}")

            prev_status = row.status
            row.status = new_status
            row.assigned_to = analyst_id
            row.disposition_notes = notes
            row.updated_at = now
            session.commit()
            updated = self._to_model(row)

        self.audit_logger.log_event(
            actor=f"ANALYST:{analyst_id}",
            event_type="CASE_DISPOSITION_UPDATED",
            entity_id=case_id,
            details={
                "previous_status": prev_status,
                "new_status": new_status,
                "notes": notes,
            },
        )
        return updated
