from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_MONITORED_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "amount_to_baseline_ratio",
    "tx_count_1h",
    "tx_count_24h",
    "distance_from_home_km",
    "geo_velocity_kmh",
]


class FeatureDriftMetric(BaseModel):
    feature: str
    psi: float
    ks_statistic: float
    baseline_mean: float
    current_mean: float
    drift_status: Literal["STABLE", "MODERATE_DRIFT", "SEVERE_DRIFT"]


class DriftReport(BaseModel):
    timestamp: str
    sample_size_baseline: int
    sample_size_current: int
    overall_drift_detected: bool
    drifted_features: List[str] = Field(default_factory=list)
    recommended_action: Literal["NO_ACTION", "MONITOR", "RETRAIN_RECOMMENDED"]
    feature_metrics: List[FeatureDriftMetric] = Field(default_factory=list)


class DriftDetector:
    """Monitors feature and score distribution drift using PSI and KS statistics."""

    def __init__(
        self,
        psi_moderate_cutoff: float = 0.10,
        psi_severe_cutoff: float = 0.25,
        ks_cutoff: float = 0.20,
    ) -> None:
        self.psi_moderate_cutoff = psi_moderate_cutoff
        self.psi_severe_cutoff = psi_severe_cutoff
        self.ks_cutoff = ks_cutoff

    @staticmethod
    def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        expected = np.asarray(expected, dtype=float)
        actual = np.asarray(actual, dtype=float)
        if len(expected) == 0 or len(actual) == 0:
            return 0.0

        quantiles = np.linspace(0, 100, bins + 1)
        breakpoints = np.unique(np.percentile(expected, quantiles))
        if len(breakpoints) < 2:
            return 0.0

        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

        exp_counts, _ = np.histogram(expected, bins=breakpoints)
        act_counts, _ = np.histogram(actual, bins=breakpoints)

        eps = 1e-4
        exp_pct = np.clip(exp_counts / max(1, len(expected)), eps, 1.0)
        act_pct = np.clip(act_counts / max(1, len(actual)), eps, 1.0)

        psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
        return round(float(max(0.0, psi_val)), 4)

    @staticmethod
    def compute_ks_statistic(expected: np.ndarray, actual: np.ndarray) -> float:
        expected = np.sort(np.asarray(expected, dtype=float))
        actual = np.sort(np.asarray(actual, dtype=float))
        if len(expected) == 0 or len(actual) == 0:
            return 0.0

        combined = np.concatenate([expected, actual])
        cdf_exp = np.searchsorted(expected, combined, side="right") / len(expected)
        cdf_act = np.searchsorted(actual, combined, side="right") / len(actual)
        return round(float(np.max(np.abs(cdf_exp - cdf_act))), 4)

    def evaluate(
        self,
        baseline_df: pd.DataFrame,
        current_df: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> DriftReport:
        cols = features or [
            c for c in DEFAULT_MONITORED_FEATURES
            if c in baseline_df.columns and c in current_df.columns
        ]

        metrics: List[FeatureDriftMetric] = []
        drifted: List[str] = []
        severe_count = 0
        moderate_count = 0

        for col in cols:
            exp_arr = baseline_df[col].dropna().to_numpy(dtype=float)
            act_arr = current_df[col].dropna().to_numpy(dtype=float)

            psi = self.compute_psi(exp_arr, act_arr)
            ks = self.compute_ks_statistic(exp_arr, act_arr)

            if psi >= self.psi_severe_cutoff or ks >= self.ks_cutoff:
                status: Literal["STABLE", "MODERATE_DRIFT", "SEVERE_DRIFT"] = "SEVERE_DRIFT"
                severe_count += 1
                drifted.append(col)
            elif psi >= self.psi_moderate_cutoff:
                status = "MODERATE_DRIFT"
                moderate_count += 1
                drifted.append(col)
            else:
                status = "STABLE"

            metrics.append(
                FeatureDriftMetric(
                    feature=col,
                    psi=psi,
                    ks_statistic=ks,
                    baseline_mean=round(float(np.mean(exp_arr)) if len(exp_arr) else 0.0, 4),
                    current_mean=round(float(np.mean(act_arr)) if len(act_arr) else 0.0, 4),
                    drift_status=status,
                )
            )

        if severe_count >= 1 or moderate_count >= 3:
            rec_action: Literal["NO_ACTION", "MONITOR", "RETRAIN_RECOMMENDED"] = "RETRAIN_RECOMMENDED"
            overall = True
        elif moderate_count >= 1:
            rec_action = "MONITOR"
            overall = True
        else:
            rec_action = "NO_ACTION"
            overall = False

        return DriftReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            sample_size_baseline=len(baseline_df),
            sample_size_current=len(current_df),
            overall_drift_detected=overall,
            drifted_features=drifted,
            recommended_action=rec_action,
            feature_metrics=metrics,
        )
