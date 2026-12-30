from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.ingestion.schema_validator import CustomerContext


class EntityProfile(BaseModel):
    customer_id: str
    full_name: str = "Unknown"
    country: str = "US"
    kyc_tier: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    is_pep: bool = False
    account_age_days: int = 180
    avg_monthly_spend: float = 1500.0

    # Dynamic 360-degree monitoring state
    total_tx_count: int = 0
    total_volume: float = 0.0
    rolling_risk_ema: float = 0.0
    last_tx_timestamp: Optional[datetime] = None
    recent_alert_timestamps: Dict[str, datetime] = Field(default_factory=dict)
    triggered_domains_history: List[str] = Field(default_factory=list)

    @property
    def kyc_baseline_score(self) -> float:
        tier_scores = {"LOW": 0.10, "MEDIUM": 0.35, "HIGH": 0.65}
        base = tier_scores.get(self.kyc_tier, 0.10)
        if self.is_pep:
            base += 0.25
        return min(1.0, round(base, 4))


class EntityProfileStore:
    """Maintains holistic 360-degree risk profiles across Fraud, AML, and KYC."""

    def __init__(self, customers_map: Optional[Dict[str, CustomerContext]] = None) -> None:
        self._profiles: Dict[str, EntityProfile] = {}
        if customers_map:
            for cid, ctx in customers_map.items():
                self._profiles[cid] = EntityProfile(
                    customer_id=ctx.customer_id,
                    full_name=ctx.full_name,
                    country=ctx.country,
                    kyc_tier=ctx.kyc_tier,
                    is_pep=ctx.is_pep,
                    account_age_days=ctx.account_age_days,
                    avg_monthly_spend=ctx.avg_monthly_spend,
                )

    def get_or_create(
        self,
        customer_id: str,
        customer_ctx: Optional[CustomerContext] = None,
    ) -> EntityProfile:
        if customer_id not in self._profiles:
            if customer_ctx is not None:
                self._profiles[customer_id] = EntityProfile(
                    customer_id=customer_ctx.customer_id,
                    full_name=customer_ctx.full_name,
                    country=customer_ctx.country,
                    kyc_tier=customer_ctx.kyc_tier,
                    is_pep=customer_ctx.is_pep,
                    account_age_days=customer_ctx.account_age_days,
                    avg_monthly_spend=customer_ctx.avg_monthly_spend,
                )
            else:
                self._profiles[customer_id] = EntityProfile(customer_id=customer_id)
        return self._profiles[customer_id]

    def update_activity(
        self,
        customer_id: str,
        amount: float,
        timestamp: datetime,
        framl_score: float,
        domains: List[str],
    ) -> EntityProfile:
        profile = self.get_or_create(customer_id)
        profile.total_tx_count += 1
        profile.total_volume = round(profile.total_volume + amount, 2)
        profile.last_tx_timestamp = timestamp
        # Exponential moving average of risk (alpha=0.25)
        alpha = 0.25
        profile.rolling_risk_ema = round(
            (1.0 - alpha) * profile.rolling_risk_ema + alpha * framl_score, 4
        )
        for d in domains:
            if d not in profile.triggered_domains_history:
                profile.triggered_domains_history.append(d)
        return profile
