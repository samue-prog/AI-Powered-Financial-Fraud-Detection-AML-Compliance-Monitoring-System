from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TransactionEvent(BaseModel):
    transaction_id: str = Field(..., min_length=3)
    timestamp: datetime
    sender_id: str = Field(..., min_length=2)
    receiver_id: str = Field(..., min_length=2)
    receiver_name: str = Field(default="Unknown")
    amount: float = Field(..., gt=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    channel: Literal["mobile_app", "web", "card_pos", "wire"]
    merchant_category: str = Field(..., min_length=2)
    country: str = Field(..., min_length=2, max_length=3)
    device_id: str = Field(..., min_length=2)
    ip_address: str = Field(default="0.0.0.0")
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    is_new_device: bool = False
    password_reset_recently: bool = False

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)


class CustomerContext(BaseModel):
    customer_id: str
    full_name: str = "Unknown"
    country: str = "US"
    account_age_days: int = 180
    avg_monthly_spend: float = 1500.0
    kyc_tier: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    is_pep: bool = False
    registered_device_id: Optional[str] = None
    home_lat: float = 0.0
    home_lon: float = 0.0


class FraudDetectionResult(BaseModel):
    transaction_id: str
    sender_id: str
    fraud_ml_score: float = Field(..., ge=0.0, le=1.0)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    account_takeover_score: float = Field(..., ge=0.0, le=1.0)
    combined_fraud_score: float = Field(..., ge=0.0, le=1.0)
    is_fraud_flagged: bool
    ato_reasons: List[str] = Field(default_factory=list)
    latency_ms: float
    features: Dict[str, float]


def validate_transaction_dict(payload: Dict) -> TransactionEvent:
    return TransactionEvent.model_validate(payload)
