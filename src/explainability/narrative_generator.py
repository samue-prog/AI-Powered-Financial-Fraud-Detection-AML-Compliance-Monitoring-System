from typing import List, Optional

from pydantic import BaseModel, Field

from src.explainability.shap_explainer import SHAPExplanation
from src.framl_engine.alert_prioritizer import PrioritizedAlert


class ExplainableAlertNarrative(BaseModel):
    alert_id: str
    transaction_id: str
    priority: str
    adjusted_framl_score: float
    recommended_action: str
    executive_summary: str
    risk_drivers_bullets: List[str] = Field(default_factory=list)
    mitigating_factors_bullets: List[str] = Field(default_factory=list)
    audit_justification: str
    shap_explanation: Optional[SHAPExplanation] = None


class NarrativeGenerator:
    """Translates FRAML sub-scores, AML/Graph triggers, and SHAP drivers into audit narratives."""

    def generate(
        self,
        alert: PrioritizedAlert,
        shap_exp: Optional[SHAPExplanation] = None,
    ) -> ExplainableAlertNarrative:
        a = alert.assessment
        domains_str = ", ".join(a.triggered_domains) if a.triggered_domains else "GENERAL_MONITORING"

        executive_summary = (
            f"Alert {alert.alert_id} [{alert.priority}] for transaction {a.transaction_id} "
            f"(${a.amount:,.2f}, {a.sender_id} -> {a.receiver_id}): "
            f"Unified FRAML Score = {alert.adjusted_framl_score:.2f} | "
            f"Triggered Domains = {domains_str} | Action = {alert.recommended_action}."
        )

        risk_bullets: List[str] = []
        # 1. Domain & rule-based reasons (ATO, AML Typologies, Graph Rings, Sanctions)
        for reason in a.all_reasons:
            risk_bullets.append(f"[Rule / Network Signal] {reason}")

        # 2. Local SHAP feature attributions
        if shap_exp is not None:
            for drv in shap_exp.top_risk_drivers[:4]:
                risk_bullets.append(
                    f"[ML Risk Driver] {drv.label} = {drv.value:g} "
                    f"(SHAP +{drv.shap_value:.3f} log-odds)"
                )

        if not risk_bullets:
            risk_bullets.append(
                "Elevated composite baseline risk across behavioral and KYC dimensions."
            )

        mitigating_bullets: List[str] = []
        if shap_exp is not None:
            for mit in shap_exp.top_mitigating_factors[:3]:
                mitigating_bullets.append(
                    f"[Mitigating Factor] {mit.label} = {mit.value:g} "
                    f"(SHAP {mit.shap_value:.3f} log-odds)"
                )

        if alert.fp_suppression_applied and alert.suppressed_reason:
            mitigating_bullets.append(f"[Suppression Context] {alert.suppressed_reason}")

        # 3. Audit-ready paragraph for regulators & SAR drafting
        synergy_note = (
            " Concurrent cross-domain Fraud and AML indicators elevated overall risk."
            if a.cross_domain_synergy
            else ""
        )
        top_drivers_inline = "; ".join(risk_bullets[:3])
        audit_justification = (
            f"Transaction {a.transaction_id} initiated by {a.sender_id} to {a.receiver_id} "
            f"for ${a.amount:,.2f} received an adjusted FRAML score of {alert.adjusted_framl_score:.2f} "
            f"(ML Fraud={a.fraud_ml_score:.2f}, Anomaly={a.anomaly_score:.2f}, "
            f"ATO={a.account_takeover_score:.2f}, AML Typology={a.aml_typology_score:.2f}, "
            f"Graph={a.graph_network_score:.2f}, KYC/Sanctions={a.kyc_sanctions_score:.2f})."
            f"{synergy_note} Primary risk factors: {top_drivers_inline}. "
            f"System disposition: {alert.recommended_action}."
        )

        return ExplainableAlertNarrative(
            alert_id=alert.alert_id,
            transaction_id=a.transaction_id,
            priority=alert.priority,
            adjusted_framl_score=alert.adjusted_framl_score,
            recommended_action=alert.recommended_action,
            executive_summary=executive_summary,
            risk_drivers_bullets=risk_bullets,
            mitigating_factors_bullets=mitigating_bullets,
            audit_justification=audit_justification,
            shap_explanation=shap_exp,
        )
