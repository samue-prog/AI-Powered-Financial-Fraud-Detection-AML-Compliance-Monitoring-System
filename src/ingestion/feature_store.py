import math
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.schema_validator import CustomerContext, TransactionEvent

FEATURE_COLUMNS: List[str] = [
    "amount",
    "log_amount",
    "amount_to_baseline_ratio",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_24h",
    "amount_zscore_sender",
    "time_since_last_tx_mins",
    "distance_from_home_km",
    "geo_velocity_kmh",
    "is_new_device",
    "password_reset_recently",
    "is_foreign_country",
    "is_high_risk_channel",
    "is_high_risk_merchant",
    "hour_of_day",
    "is_night_tx",
    "account_age_days",
]

HIGH_RISK_CHANNELS = {"web", "wire"}
HIGH_RISK_MERCHANTS = {"crypto_exchange", "electronics", "gaming", "wire_transfer"}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


class InMemoryFeatureStore:
    """Computes real-time rolling behavioral & velocity features per sender."""

    def __init__(self) -> None:
        # Each item: (timestamp, amount, lat, lon)
        self._history_24h: Dict[str, Deque[Tuple[datetime, float, float, float]]] = defaultdict(deque)
        # Running Welford stats per sender for amount z-score
        self._count: Dict[str, int] = defaultdict(int)
        self._mean: Dict[str, float] = defaultdict(float)
        self._m2: Dict[str, float] = defaultdict(float)

    def _prune_old(self, dq: Deque[Tuple[datetime, float, float, float]], now: datetime) -> None:
        cutoff_24h = now - timedelta(hours=24)
        while dq and dq[0][0] < cutoff_24h:
            dq.popleft()

    def extract_and_update(
        self,
        tx: TransactionEvent,
        customer: Optional[CustomerContext] = None,
    ) -> Dict[str, float]:
        sender_id = tx.sender_id
        now = tx.timestamp
        dq = self._history_24h[sender_id]
        self._prune_old(dq, now)

        cutoff_1h = now - timedelta(hours=1)
        tx_count_1h = 0
        tx_count_24h = len(dq)
        amount_sum_24h = 0.0

        for ts, amt, _, _ in dq:
            amount_sum_24h += amt
            if ts >= cutoff_1h:
                tx_count_1h += 1

        # Time and geo-velocity relative to most recent transaction
        if dq:
            last_ts, _, last_lat, last_lon = dq[-1]
            delta_secs = max(1.0, (now - last_ts).total_seconds())
            time_since_last_mins = delta_secs / 60.0
            step_km = haversine_km(last_lat, last_lon, tx.lat, tx.lon)
            geo_velocity_kmh = min(2000.0, step_km / (delta_secs / 3600.0))
        else:
            time_since_last_mins = 1440.0
            geo_velocity_kmh = 0.0

        # Sender historical amount z-score (computed BEFORE updating stats with current tx)
        n = self._count[sender_id]
        if n >= 2:
            variance = self._m2[sender_id] / (n - 1)
            std = max(10.0, math.sqrt(max(0.0, variance)))
            amount_zscore = (tx.amount - self._mean[sender_id]) / std
        else:
            amount_zscore = 0.0

        # Customer profile features
        if customer is not None:
            baseline_tx = max(25.0, customer.avg_monthly_spend / 25.0)
            home_lat, home_lon = customer.home_lat, customer.home_lon
            is_foreign = 1.0 if tx.country != customer.country else 0.0
            account_age = float(customer.account_age_days)
        else:
            baseline_tx = 100.0
            home_lat, home_lon = tx.lat, tx.lon
            is_foreign = 0.0
            account_age = 180.0

        distance_from_home_km = haversine_km(home_lat, home_lon, tx.lat, tx.lon)
        hour_of_day = float(now.hour)

        features: Dict[str, float] = {
            "amount": float(tx.amount),
            "log_amount": float(math.log1p(tx.amount)),
            "amount_to_baseline_ratio": float(tx.amount / baseline_tx),
            "tx_count_1h": float(tx_count_1h),
            "tx_count_24h": float(tx_count_24h),
            "amount_sum_24h": float(amount_sum_24h),
            "amount_zscore_sender": float(amount_zscore),
            "time_since_last_tx_mins": float(time_since_last_mins),
            "distance_from_home_km": float(distance_from_home_km),
            "geo_velocity_kmh": float(geo_velocity_kmh),
            "is_new_device": 1.0 if tx.is_new_device else 0.0,
            "password_reset_recently": 1.0 if tx.password_reset_recently else 0.0,
            "is_foreign_country": is_foreign,
            "is_high_risk_channel": 1.0 if tx.channel in HIGH_RISK_CHANNELS else 0.0,
            "is_high_risk_merchant": 1.0 if tx.merchant_category in HIGH_RISK_MERCHANTS else 0.0,
            "hour_of_day": hour_of_day,
            "is_night_tx": 1.0 if 0 <= now.hour <= 5 else 0.0,
            "account_age_days": account_age,
        }

        # Update state with current transaction
        dq.append((now, tx.amount, tx.lat, tx.lon))
        self._count[sender_id] += 1
        delta = tx.amount - self._mean[sender_id]
        self._mean[sender_id] += delta / self._count[sender_id]
        delta2 = tx.amount - self._mean[sender_id]
        self._m2[sender_id] += delta * delta2

        return features


def build_feature_matrix(
    transactions_df: pd.DataFrame,
    customers_df: pd.DataFrame,
) -> pd.DataFrame:
    """Chronologically builds zero-leakage feature rows matching live inference."""
    cust_map: Dict[str, CustomerContext] = {
        row["customer_id"]: CustomerContext(**row)
        for row in customers_df.to_dict("records")
    }

    df = transactions_df.sort_values("timestamp").reset_index(drop=True)
    store = InMemoryFeatureStore()
    feature_rows: List[Dict[str, float]] = []

    for row in df.to_dict("records"):
        tx = TransactionEvent.model_validate(row)
        customer = cust_map.get(tx.sender_id)
        feats = store.extract_and_update(tx, customer)
        feature_rows.append(feats)

    return pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
