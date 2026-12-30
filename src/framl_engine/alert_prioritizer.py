import uuid
from datetime import timedelta
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel

from config.settings import get_risk_weights
from src.framl_engine.entity_profile import EntityProfileStore
from src.framl_engine.risk_aggregator import FRAMLAssessment

PriorityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RecommendedAction = Literal[
    "ALLOW",
    "MONITOR",
    "STEP_UP_AUTH",
    "HOLD_AND_REVIEW",
    "BLOCK_AND_ESCALATE",
]


class PrioritizedAlert(BaseModel):
    alert_id: str
    assessment: FRAMLAssessment
    priority: PriorityLevel
    adjusted_framl_score: float
    should_alert: bool
    fp_suppression_applied: bool = False
    suppressed_reason: Optional[str] = None
    recommended_action: RecommendedAction


class AlertPrioritizer:
    """Applies false-positive suppression, deduplication, and severity ranking."""

    def __init__(
        self,
        profile_store: EntityProfileStore,
        weights_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.profile_store = profile_store
        cfg = weights_cfg or get_risk_weights()
        self.tiers = cfg.get("priority_tiers", {})
        self.fp_cfg = cfg.get("false_positive_suppression", {})

        self.critical_cut = float(self.tiers.get("critical", 0.85))
        self.high_cut = float(self.tiers.get("high", 0.70))
        self.medium_cut = float(self.tiers.get("medium", 0.45))

        self.trusted_tenure_days = int(self.fp_cfg.get("trusted_tenure_days", 365))
        self.low_risk_discount = float(self.fp_cfg.get("low_risk_kyc_discount", 0.08))
        self.dedup_window_mins = int(self.fp_cfg.get("dedup_window_minutes", 30))

    def _classify_priority(self, score: float) -> PriorityLevel:
        if score >= self.critical_cut:
            return "CRITICAL"
        if score >= self.high_cut:
            return "HIGH"
        if score >= self.medium_cut:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _recommend_action(priority: PriorityLevel, sanctions_hit: bool) -> RecommendedAction:
        if sanctions_hit or priority == "CRITICAL":
            return "BLOCK_AND_ESCALATE"
        if priority == "HIGH":
            return "HOLD_AND_REVIEW"
        if priority == "MEDIUM":
            return "STEP_UP_AUTH"
        return "ALLOW"

    def prioritize(self, assessment: FRAMLAssessment) -> PrioritizedAlert:
        profile = self.profile_store.get_or_create(assessment.sender_id)
        score = assessment.framl_score
        fp_applied = False
        suppressed_reason: Optional[str] = None

        # 1. Context-aware false-positive discount for long-tenured, low-risk customers
        # Never discount hard hits (sanctions, circular rings, or high-confidence ATO)
        has_hard_hit = (
            assessment.sanctions_hit
            or assessment.cycle_detected
            or assessment.account_takeover_score >= 0.50
        )
        baseline_ratio = assessment.features.get("amount_to_baseline_ratio", 1.0)
        if (
            not has_hard_hit
            and profile.kyc_tier == "LOW"
            and not profile.is_pep
            and profile.account_age_days >= self.trusted_tenure_days
            and baseline_ratio < 3.0
            and score < self.high_cut
        ):
            score = max(0.0, round(score - self.low_risk_discount, 4))
            fp_applied = True

        priority = self._classify_priority(score)
        should_alert = priority in ("MEDIUM", "HIGH", "CRITICAL")

        # 2. Deduplication window for repeated alerts from the same sender & primary domain
        if should_alert and priority != "CRITICAL":
            primary_key = "+".join(sorted(assessment.triggered_domains)) or "GENERAL"
            last_alert_ts = profile.recent_alert_timestamps.get(primary_key)
            if last_alert_ts is not None:
                elapsed = assessment.timestamp - last_alert_ts
                if elapsed <= timedelta(minutes=self.dedup_window_mins):
                    should_alert = False
                    fp_applied = True
                    suppressed_reason = (
                        f"Deduplicated repeat '{primary_key}' alert within "
                        f"{self.dedup_window_mins}m cooling window"
                    )

            if should_alert:
                profile.recent_alert_timestamps[primary_key] = assessment.timestamp
        elif should_alert:
            primary_key = "+".join(sorted(assessment.triggered_domains)) or "CRITICAL"
            profile.recent_alert_timestamps[primary_key] = assessment.timestamp

        action = self._recommend_action(priority, assessment.sanctions_hit)
        if suppressed_reason:
            action = "MONITOR"

        return PrioritizedAlert(
            alert_id=f"ALT-{uuid.uuid4().hex[:10].upper()}",
            assessment=assessment,
            priority=priority,
            adjusted_framl_score=score,
            should_alert=should_alert,
            fp_suppression_applied=fp_applied,
            suppressed_reason=suppressed_reason,
            recommended_action=action,
        )
