import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.compliance.audit_logger import AuditLogger
from src.compliance.case_manager import CaseManager, ComplianceCase
from src.compliance.kyc_cdd import KYCCDDAssessment
from src.ingestion.schema_validator import CustomerContext


class SARDraft(BaseModel):
    sar_id: str
    case_id: str
    generated_at: str
    filing_institution: str = "FRAML Regulated Financial Institution"
    subject_customer_id: str
    subject_name: str
    subject_country: str
    kyc_risk_rating: str
    due_diligence_level: str
    transaction_id: str
    counterparty_id: str
    suspicious_amount_usd: float
    suspicious_activity_types: List[str] = Field(default_factory=list)
    framl_score: float
    priority: str
    narrative_section: str
    evidence_summary: Dict[str, Any] = Field(default_factory=dict)
    status: str = "DRAFT"


class SARGenerator:
    """Automated Suspicious Activity Report (SAR) draft builder with XAI evidence."""

    def __init__(
        self,
        case_manager: Optional[CaseManager] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.case_manager = case_manager
        self.audit_logger = audit_logger or (case_manager.audit_logger if case_manager else None)

    def generate_draft(
        self,
        case: ComplianceCase,
        customer: Optional[CustomerContext] = None,
        kyc_assessment: Optional[KYCCDDAssessment] = None,
        graph_summary: Optional[Dict[str, Any]] = None,
        analyst_id: str = "COMPLIANCE_SYSTEM",
        mark_filed: bool = False,
    ) -> SARDraft:
        sar_id = f"SAR-{uuid.uuid4().hex[:10].upper()}"
        now = datetime.now(timezone.utc).isoformat()

        subject_name = customer.full_name if customer else "Unknown Subject"
        subject_country = customer.country if customer else "Unknown"
        kyc_rating = kyc_assessment.kyc_risk_rating if kyc_assessment else (
            customer.kyc_tier if customer else "UNKNOWN"
        )
        dd_level = kyc_assessment.due_diligence_level if kyc_assessment else "EDD"

        evidence: Dict[str, Any] = {
            "component_scores": case.xai_payload.get("component_scores", {}),
            "risk_drivers": case.xai_payload.get("risk_drivers_bullets", []),
            "shap_top_drivers": case.xai_payload.get("shap_top_drivers", []),
            "analyst_notes": case.disposition_notes or "",
        }
        if graph_summary:
            evidence["network_summary"] = {
                "connected_nodes": len(graph_summary.get("nodes", [])),
                "connected_edges": len(graph_summary.get("edges", [])),
            }

        narrative_parts = [
            case.audit_justification,
        ]
        if case.disposition_notes:
            narrative_parts.append(f"Investigator Findings: {case.disposition_notes}")
        if graph_summary and graph_summary.get("edges"):
            narrative_parts.append(
                f"Network Analysis: Subject entity connected across {len(graph_summary.get('nodes', []))} "
                f"accounts and {len(graph_summary.get('edges', []))} directed fund flows."
            )

        sar = SARDraft(
            sar_id=sar_id,
            case_id=case.case_id,
            generated_at=now,
            subject_customer_id=case.sender_id,
            subject_name=subject_name,
            subject_country=subject_country,
            kyc_risk_rating=kyc_rating,
            due_diligence_level=dd_level,
            transaction_id=case.transaction_id,
            counterparty_id=case.receiver_id,
            suspicious_amount_usd=case.amount,
            suspicious_activity_types=case.triggered_domains or ["SUSPICIOUS_ACTIVITY"],
            framl_score=case.adjusted_framl_score,
            priority=case.priority,
            narrative_section=" ".join(narrative_parts),
            evidence_summary=evidence,
            status="FILED" if mark_filed else "DRAFT",
        )

        if mark_filed and self.case_manager is not None:
            self.case_manager.update_disposition(
                case_id=case.case_id,
                new_status="SAR_FILED",
                analyst_id=analyst_id,
                notes=f"SAR filed under reference {sar_id}",
            )

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                actor=analyst_id,
                event_type="SAR_GENERATED",
                entity_id=sar_id,
                details={
                    "case_id": case.case_id,
                    "subject_customer_id": case.sender_id,
                    "amount_usd": case.amount,
                    "status": sar.status,
                },
            )

        return sar

    @staticmethod
    def render_markdown(sar: SARDraft) -> str:
        drivers_md = "\n".join(
            f"- {item}" for item in sar.evidence_summary.get("risk_drivers", [])
        ) or "- Refer to quantitative component scores below."
        scores = sar.evidence_summary.get("component_scores", {})
        scores_md = "\n".join(f"- **{k}**: `{v}`" for k, v in scores.items())

        return f"""# Suspicious Activity Report (SAR) — {sar.sar_id}

**Status:** `{sar.status}` | **Generated:** {sar.generated_at}  
**Case Reference:** `{sar.case_id}` | **Filing Institution:** {sar.filing_institution}

---

## Part I: Subject Information (KYC / CDD)
* **Customer ID:** `{sar.subject_customer_id}`
* **Subject Name:** {sar.subject_name}
* **Jurisdiction:** {sar.subject_country}
* **KYC Risk Rating:** `{sar.kyc_risk_rating}`
* **Due Diligence Level:** `{sar.due_diligence_level}`

## Part II: Suspicious Activity Classification
* **Activity Categories:** {", ".join(sar.suspicious_activity_types)}
* **FRAML Composite Risk Score:** `{sar.framl_score:.2f}` (`{sar.priority}`)

## Part III: Financial Transaction Details
* **Transaction ID:** `{sar.transaction_id}`
* **Counterparty / Beneficiary ID:** `{sar.counterparty_id}`
* **Total Suspicious Amount:** `${sar.suspicious_amount_usd:,.2f} USD`

## Part IV: Investigation & Explainable AI (XAI) Narrative
{sar.narrative_section}

### Supporting Risk Drivers
{drivers_md}

### Quantitative Model & Rule Sub-Scores
{scores_md}

## Part V: Regulatory Audit Reference
This report was automatically compiled from tamper-evident compliance logs and explainable AI attributions for regulatory submission.
"""
