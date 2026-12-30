from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from config.settings import get_aml_rules
from src.ingestion.schema_validator import CustomerContext, TransactionEvent


class AMLTypologyResult(BaseModel):
    transaction_id: str
    aml_typology_score: float = Field(..., ge=0.0, le=1.0)
    triggered_typologies: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)


class AMLTypologyDetector:
    """Real-time behavioral AML typology detector driven by config/aml_rules.yaml."""

    def __init__(self, rules: Optional[Dict[str, Any]] = None) -> None:
        self.rules = rules or get_aml_rules()
        # Account histories: (timestamp, amount)
        self._outbound_history: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)
        self._inbound_history: Dict[str, Deque[Tuple[datetime, float]]] = defaultdict(deque)
        self._last_activity: Dict[str, datetime] = {}

    @staticmethod
    def _prune(dq: Deque[Tuple[datetime, float]], cutoff: datetime) -> None:
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def evaluate_and_update(
        self,
        tx: TransactionEvent,
        customer: Optional[CustomerContext] = None,
    ) -> AMLTypologyResult:
        score = 0.0
        triggered: List[str] = []
        reasons: List[str] = []
        evidence: Dict[str, Any] = {}

        now = tx.timestamp
        sender = tx.sender_id
        receiver = tx.receiver_id

        # 1. Structuring / Smurfing detection
        struct_cfg = self.rules.get("structuring", {})
        if struct_cfg.get("enabled", True):
            win_hours = float(struct_cfg.get("window_hours", 48))
            near_min = float(struct_cfg.get("near_threshold_min", 8000.0))
            near_max = float(struct_cfg.get("near_threshold_max", 9999.99))
            min_count = int(struct_cfg.get("min_transaction_count", 3))

            out_dq = self._outbound_history[sender]
            self._prune(out_dq, now - timedelta(hours=max(win_hours, 72.0)))

            if near_min <= tx.amount <= near_max:
                cutoff_struct = now - timedelta(hours=win_hours)
                near_amounts = [
                    amt for ts, amt in out_dq
                    if ts >= cutoff_struct and near_min <= amt <= near_max
                ]
                total_near_count = len(near_amounts) + 1
                if total_near_count >= min_count:
                    total_near_sum = sum(near_amounts) + tx.amount
                    triggered.append("STRUCTURING")
                    score += 0.55
                    reasons.append(
                        f"Structuring/smurfing pattern: {total_near_count} near-threshold "
                        f"transfers totaling ${total_near_sum:,.2f} within {win_hours:.0f}h"
                    )
                    evidence["structuring_count"] = total_near_count
                    evidence["structuring_sum"] = round(total_near_sum, 2)

        # 2. Rapid Pass-Through Layering detection
        layer_cfg = self.rules.get("layering_rapid_movement", {})
        if layer_cfg.get("enabled", True):
            win_mins = float(layer_cfg.get("window_minutes", 90))
            min_in = float(layer_cfg.get("min_inbound_amount", 3000.0))
            ratio_thresh = float(layer_cfg.get("outbound_ratio_threshold", 0.80))

            in_dq = self._inbound_history[sender]
            self._prune(in_dq, now - timedelta(hours=24))
            cutoff_layer = now - timedelta(minutes=win_mins)
            recent_inbound = sum(amt for ts, amt in in_dq if ts >= cutoff_layer)

            if recent_inbound >= min_in:
                pass_through_ratio = tx.amount / recent_inbound
                if pass_through_ratio >= ratio_thresh:
                    triggered.append("RAPID_LAYERING")
                    score += 0.50
                    reasons.append(
                        f"Rapid pass-through layering: ${tx.amount:,.2f} moved out "
                        f"({pass_through_ratio * 100:.0f}% of ${recent_inbound:,.2f} received within {win_mins:.0f}m)"
                    )
                    evidence["recent_inbound"] = round(recent_inbound, 2)
                    evidence["pass_through_ratio"] = round(pass_through_ratio, 3)

        # 3. Dormant Account Surge detection
        dormant_cfg = self.rules.get("dormant_surge", {})
        if dormant_cfg.get("enabled", True):
            dormant_days = float(dormant_cfg.get("dormant_days_threshold", 60))
            surge_mult = float(dormant_cfg.get("surge_multiplier", 5.0))
            last_seen = self._last_activity.get(sender)
            if last_seen is not None:
                inactive_days = (now - last_seen).total_seconds() / 86400.0
                baseline = max(100.0, (customer.avg_monthly_spend / 25.0) if customer else 200.0)
                if inactive_days >= dormant_days and tx.amount >= baseline * surge_mult:
                    triggered.append("DORMANT_SURGE")
                    score += 0.35
                    reasons.append(
                        f"Dormant account surge: inactive {inactive_days:.0f} days, "
                        f"tx ${tx.amount:,.2f} ({tx.amount / baseline:.1f}x baseline)"
                    )
                    evidence["inactive_days"] = round(inactive_days, 1)

        # 4. High-Risk Jurisdiction Corridor
        high_risk_geos = set(self.rules.get("high_risk_jurisdictions", []))
        if tx.country.upper() in high_risk_geos:
            triggered.append("HIGH_RISK_JURISDICTION")
            score += 0.25
            reasons.append(f"Transfer routed through high-risk AML jurisdiction ({tx.country})")

        # Update state after evaluation
        self._outbound_history[sender].append((now, tx.amount))
        self._inbound_history[receiver].append((now, tx.amount))
        self._last_activity[sender] = now

        return AMLTypologyResult(
            transaction_id=tx.transaction_id,
            aml_typology_score=min(1.0, round(score, 4)),
            triggered_typologies=triggered,
            reasons=reasons,
            evidence=evidence,
        )
