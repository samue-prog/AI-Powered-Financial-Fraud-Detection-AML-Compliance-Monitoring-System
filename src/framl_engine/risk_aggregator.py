from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from config.settings import get_risk_weights
from src.aml_monitoring.graph_analyzer import GraphRiskResult
from src.aml_monitoring.sanctions_screening import SanctionsScreeningResult
from src.aml_monitoring.typology_detector import AMLTypologyResult
from src.framl_engine.entity_profile import EntityProfileStore
from src.ingestion.schema_validator import CustomerContext, FraudDetectionResult, TransactionEvent


class FRAMLAssessment(BaseModel):
    transaction_id: str
    timestamp: datetime
    sender_id: str
    receiver_id: str
    amount: float

    # Component scores
    fraud_ml_score: float = Field(..., ge=0.0, le=1.0)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    account_takeover_score: float = Field(..., ge=0.0, le=1.0)
    aml_typology_score: float = Field(..., ge=0.0, le=1.0)
    graph_network_score: float = Field(..., ge=0.0, le=1.0)
    kyc_sanctions_score: float = Field(..., ge=0.0, le=1.0)

    # Unified scores
    raw_weighted_score: float = Field(..., ge=0.0, le=1.0)
    framl_score: float = Field(..., ge=0.0, le=1.0)
    cross_domain_synergy: bool = False
    triggered_domains: List[str] = Field(default_factory=list)
    all_reasons: List[str] = Field(default_factory=list)

    # Flags preserved for prioritization & downstream compliance
    sanctions_hit: bool = False
    cycle_detected: bool = False
    features: Dict[str, float] = Field(default_factory=dict)


class FRAMLRiskAggregator:
    """Fuses Fraud, AML Typologies, Graph Networks, Sanctions, and KYC into one FRAML score."""

    def __init__(
        self,
        profile_store: Optional[EntityProfileStore] = None,
        weights_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.profile_store = profile_store or EntityProfileStore()
        self.weights_cfg = weights_cfg or get_risk_weights()
        self.weights = self.weights_cfg.get("framl_weights", {})

    def aggregate(
        self,
        tx: TransactionEvent,
        fraud_res: FraudDetectionResult,
        aml_res: AMLTypologyResult,
        graph_res: GraphRiskResult,
        sanctions_res: SanctionsScreeningResult,
        customer_ctx: Optional[CustomerContext] = None,
    ) -> FRAMLAssessment:
        profile = self.profile_store.get_or_create(tx.sender_id, customer_ctx)
        kyc_sanctions_score = max(profile.kyc_baseline_score, sanctions_res.sanctions_score)

        # 1. Weighted linear fusion
        raw_weighted = (
            float(self.weights.get("fraud_ml_score", 0.30)) * fraud_res.fraud_ml_score
            + float(self.weights.get("anomaly_score", 0.15)) * fraud_res.anomaly_score
            + float(self.weights.get("account_takeover_score", 0.15)) * fraud_res.account_takeover_score
            + float(self.weights.get("aml_typology_score", 0.20)) * aml_res.aml_typology_score
            + float(self.weights.get("graph_network_score", 0.12)) * graph_res.graph_network_score
            + float(self.weights.get("kyc_sanctions_score", 0.08)) * kyc_sanctions_score
        )

        # 2. Identify active threat domains & collect human-readable reasons
        triggered_domains: List[str] = []
        reasons: List[str] = []

        if fraud_res.combined_fraud_score >= 0.50 or fraud_res.account_takeover_score >= 0.35:
            triggered_domains.append("FRAUD")
            if fraud_res.ato_reasons:
                reasons.extend(fraud_res.ato_reasons)
            elif fraud_res.fraud_ml_score >= 0.50:
                reasons.append(
                    f"High ML fraud probability ({fraud_res.fraud_ml_score:.2f})"
                )

        if aml_res.aml_typology_score >= 0.25:
            triggered_domains.append("AML_TYPOLOGY")
            reasons.extend(aml_res.reasons)

        if graph_res.graph_network_score >= 0.30:
            triggered_domains.append("GRAPH_NETWORK")
            reasons.extend(graph_res.reasons)

        if sanctions_res.is_hit or sanctions_res.high_risk_jurisdiction:
            triggered_domains.append("SANCTIONS_KYC")
            reasons.extend(sanctions_res.reasons)

        # 3. Domain-aware escalation floors (prevent single-domain severe threats from dilution)
        framl_score = raw_weighted

        if sanctions_res.is_hit:
            framl_score = max(framl_score, 0.88)

        if graph_res.cycle_detected:
            framl_score = max(framl_score, 0.76)

        if aml_res.aml_typology_score >= 0.50:
            framl_score = max(framl_score, 0.72)

        if fraud_res.combined_fraud_score >= 0.70 or fraud_res.account_takeover_score >= 0.55:
            framl_score = max(framl_score, fraud_res.combined_fraud_score)

        # 4. Cross-domain FRAML synergy boost (Fraud + AML/Graph occurring together)
        has_fraud = "FRAUD" in triggered_domains
        has_aml_or_graph = ("AML_TYPOLOGY" in triggered_domains) or ("GRAPH_NETWORK" in triggered_domains)
        cross_synergy = has_fraud and has_aml_or_graph
        if cross_synergy:
            framl_score += 0.10
            reasons.append("Cross-domain FRAML synergy: concurrent fraud & AML signals detected")

        framl_score = min(1.0, round(framl_score, 4))

        # Update 360-degree entity profile
        self.profile_store.update_activity(
            customer_id=tx.sender_id,
            amount=tx.amount,
            timestamp=tx.timestamp,
            framl_score=framl_score,
            domains=triggered_domains,
        )

        # Deduplicate reasons while preserving order
        unique_reasons = list(dict.fromkeys(reasons))

        return FRAMLAssessment(
            transaction_id=tx.transaction_id,
            timestamp=tx.timestamp,
            sender_id=tx.sender_id,
            receiver_id=tx.receiver_id,
            amount=tx.amount,
            fraud_ml_score=fraud_res.fraud_ml_score,
            anomaly_score=fraud_res.anomaly_score,
            account_takeover_score=fraud_res.account_takeover_score,
            aml_typology_score=aml_res.aml_typology_score,
            graph_network_score=graph_res.graph_network_score,
            kyc_sanctions_score=kyc_sanctions_score,
            raw_weighted_score=min(1.0, round(raw_weighted, 4)),
            framl_score=framl_score,
            cross_domain_synergy=cross_synergy,
            triggered_domains=triggered_domains,
            all_reasons=unique_reasons,
            sanctions_hit=sanctions_res.is_hit,
            cycle_detected=graph_res.cycle_detected,
            features=fraud_res.features,
        )
