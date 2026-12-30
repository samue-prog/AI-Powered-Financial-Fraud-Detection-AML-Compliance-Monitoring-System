from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from config.settings import get_aml_rules
from src.aml_monitoring.sanctions_screening import SanctionsScreener
from src.compliance.audit_logger import AuditLogger
from src.framl_engine.entity_profile import EntityProfile
from src.ingestion.schema_validator import CustomerContext

DueDiligenceLevel = Literal["SDD", "CDD", "EDD"]
KYCRiskRating = Literal["LOW", "MEDIUM", "HIGH", "PROHIBITED"]


class KYCCDDAssessment(BaseModel):
    customer_id: str
    full_name: str
    country: str
    kyc_risk_rating: KYCRiskRating
    due_diligence_level: DueDiligenceLevel
    kyc_risk_score: float = Field(..., ge=0.0, le=1.0)
    review_frequency_days: int
    sanctions_hit: bool = False
    is_pep: bool = False
    required_documents: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class KYCCDDAssessor:
    """Dynamic Know Your Customer (KYC) & Customer Due Diligence (CDD/EDD) engine."""

    def __init__(
        self,
        screener: Optional[SanctionsScreener] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.screener = screener or SanctionsScreener()
        self.audit_logger = audit_logger
        rules = get_aml_rules()
        self.high_risk_countries = set(rules.get("high_risk_jurisdictions", []))

    def assess_customer(
        self,
        customer: CustomerContext,
        profile: Optional[EntityProfile] = None,
    ) -> KYCCDDAssessment:
        score = {"LOW": 0.15, "MEDIUM": 0.40, "HIGH": 0.65}.get(customer.kyc_tier, 0.20)
        reasons: List[str] = [f"Onboarding KYC tier: {customer.kyc_tier}"]

        # 1. Watchlist & Sanctions Screening
        scr = self.screener.screen_entity(
            entity_name=customer.full_name,
            entity_id=customer.customer_id,
            country=customer.country,
        )
        if scr.is_hit:
            score = 1.0
            reasons.extend(scr.reasons)

        # 2. PEP status
        if customer.is_pep:
            score = max(score, 0.72)
            reasons.append("Customer flagged as Politically Exposed Person (PEP)")

        # 3. High-risk jurisdiction
        if customer.country.upper() in self.high_risk_countries:
            score = min(1.0, score + 0.25)
            reasons.append(f"Customer domiciled in high-risk jurisdiction ({customer.country})")

        # 4. New account onboarding window (<60 days)
        if customer.account_age_days < 60:
            score = min(1.0, score + 0.12)
            reasons.append(f"Recently opened account ({customer.account_age_days} days old)")

        # 5. Dynamic behavioral risk elevation from 360° profile
        if profile is not None and profile.rolling_risk_ema >= 0.55:
            score = min(1.0, max(score, profile.rolling_risk_ema + 0.10))
            reasons.append(
                f"Elevated behavioral FRAML risk EMA ({profile.rolling_risk_ema:.2f})"
            )

        score = round(min(1.0, score), 4)

        if scr.is_hit and scr.matched_category == "SANCTIONS":
            rating: KYCRiskRating = "PROHIBITED"
            dd_level: DueDiligenceLevel = "EDD"
            review_days = 0
            docs = [
                "Immediate Freeze & Compliance Officer Escalation",
                "Sanctions False-Positive Clearance Affidavit (if applicable)",
            ]
        elif score >= 0.65 or customer.is_pep or scr.is_hit:
            rating = "HIGH"
            dd_level = "EDD"
            review_days = 30
            docs = [
                "Government-Issued Photo ID & Address Proof",
                "Source of Funds & Source of Wealth Declaration",
                "Senior Compliance Approval Sign-Off",
            ]
        elif score >= 0.35:
            rating = "MEDIUM"
            dd_level = "CDD"
            review_days = 180
            docs = ["Government-Issued Photo ID", "Proof of Address"]
        else:
            rating = "LOW"
            dd_level = "SDD"
            review_days = 365
            docs = ["Standard Identity Verification"]

        result = KYCCDDAssessment(
            customer_id=customer.customer_id,
            full_name=customer.full_name,
            country=customer.country,
            kyc_risk_rating=rating,
            due_diligence_level=dd_level,
            kyc_risk_score=score,
            review_frequency_days=review_days,
            sanctions_hit=scr.is_hit,
            is_pep=customer.is_pep,
            required_documents=docs,
            reasons=list(dict.fromkeys(reasons)),
        )

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                actor="SYSTEM_KYC",
                event_type="KYC_REVIEWED",
                entity_id=customer.customer_id,
                details={
                    "kyc_risk_rating": rating,
                    "due_diligence_level": dd_level,
                    "kyc_risk_score": score,
                },
            )

        return result
