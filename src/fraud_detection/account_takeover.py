from typing import Dict, List, Tuple


class AccountTakeoverDetector:
    """Detects account takeover (ATO) via device, credential reset, and impossible travel signals."""

    def evaluate(self, features: Dict[str, float]) -> Tuple[float, List[str]]:
        score = 0.0
        reasons: List[str] = []

        new_device = features.get("is_new_device", 0.0) == 1.0
        pwd_reset = features.get("password_reset_recently", 0.0) == 1.0
        foreign = features.get("is_foreign_country", 0.0) == 1.0
        ratio = features.get("amount_to_baseline_ratio", 1.0)
        geo_vel = features.get("geo_velocity_kmh", 0.0)
        dist_home = features.get("distance_from_home_km", 0.0)
        tx_1h = features.get("tx_count_1h", 0.0)

        if pwd_reset and new_device:
            score += 0.55
            reasons.append("Recent password reset paired with unrecognized device")
        elif pwd_reset:
            score += 0.30
            reasons.append("Transaction shortly after password reset")

        if new_device and ratio >= 3.0:
            score += 0.25
            reasons.append(f"Unrecognized device with spend {ratio:.1f}x above customer baseline")

        if geo_vel >= 800.0 and dist_home >= 200.0:
            score += 0.35
            reasons.append(f"Impossible travel velocity ({geo_vel:.0f} km/h)")

        if new_device and foreign:
            score += 0.20
            reasons.append("Unrecognized device from foreign jurisdiction")

        if pwd_reset and tx_1h >= 2.0:
            score += 0.15
            reasons.append("Rapid multi-transaction drain after credential change")

        return min(1.0, round(score, 4)), reasons
