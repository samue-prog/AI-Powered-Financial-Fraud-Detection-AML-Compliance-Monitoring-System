from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from pydantic import BaseModel, Field

from config.settings import settings
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import FEATURE_COLUMNS

FEATURE_LABELS: Dict[str, str] = {
    "amount": "Transaction Amount (USD)",
    "log_amount": "Log Transaction Amount",
    "amount_to_baseline_ratio": "Spend Ratio vs. Customer Baseline",
    "tx_count_1h": "1-Hour Transaction Velocity",
    "tx_count_24h": "24-Hour Transaction Velocity",
    "amount_sum_24h": "24-Hour Cumulative Outflow (USD)",
    "amount_zscore_sender": "Amount Z-Score vs. Sender History",
    "time_since_last_tx_mins": "Minutes Since Previous Transaction",
    "distance_from_home_km": "Distance From Home Location (km)",
    "geo_velocity_kmh": "Implied Travel Velocity (km/h)",
    "is_new_device": "Unrecognized Device Flag",
    "password_reset_recently": "Recent Password Reset Flag",
    "is_foreign_country": "Foreign Jurisdiction Flag",
    "is_high_risk_channel": "High-Risk Channel (Web/Wire)",
    "is_high_risk_merchant": "High-Risk Category Flag",
    "hour_of_day": "Transaction Hour (UTC)",
    "is_night_tx": "Off-Hours Nighttime Flag",
    "account_age_days": "Customer Account Tenure (Days)",
}


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    impact_direction: Literal["INCREASES_RISK", "DECREASES_RISK"]
    abs_impact: float


class SHAPExplanation(BaseModel):
    transaction_id: str
    base_value: float
    predicted_probability: float = Field(..., ge=0.0, le=1.0)
    top_risk_drivers: List[FeatureContribution] = Field(default_factory=list)
    top_mitigating_factors: List[FeatureContribution] = Field(default_factory=list)
    all_contributions: List[FeatureContribution] = Field(default_factory=list)


class SHAPExplainer:
    """Provides local and global SHAP attributions for the XGBoost fraud classifier."""

    def __init__(self, classifier: Optional[FraudClassifier] = None) -> None:
        self.classifier = classifier or FraudClassifier.load(
            settings.MODELS_ARTIFACTS_DIR / "fraud_xgboost.joblib"
        )
        self._tree_explainer: Optional[shap.TreeExplainer] = None
        try:
            self._tree_explainer = shap.TreeExplainer(self.classifier.model)
        except Exception:
            self._tree_explainer = None

    def _compute_shap_row(self, row_df: pd.DataFrame) -> tuple[float, np.ndarray]:
        if self._tree_explainer is not None:
            try:
                raw_vals = self._tree_explainer.shap_values(row_df)
                if isinstance(raw_vals, list):
                    shap_arr = np.asarray(raw_vals[-1], dtype=float).reshape(-1)
                else:
                    arr = np.asarray(raw_vals, dtype=float)
                    if arr.ndim == 3:
                        shap_arr = arr[0, :, -1]
                    else:
                        shap_arr = arr.reshape(-1)

                expected = self._tree_explainer.expected_value
                if isinstance(expected, (list, np.ndarray)):
                    base_val = float(np.asarray(expected, dtype=float).reshape(-1)[-1])
                else:
                    base_val = float(expected)
                return base_val, shap_arr
            except Exception:
                pass

        # Native XGBoost C++ TreeSHAP fallback (immune to version string quirks)
        booster = self.classifier.model.get_booster()
        dmatrix = xgb.DMatrix(row_df, feature_names=FEATURE_COLUMNS)
        contribs = booster.predict(dmatrix, pred_contribs=True)[0]
        return float(contribs[-1]), np.asarray(contribs[:-1], dtype=float)

    def explain_single(
        self,
        transaction_id: str,
        features: Dict[str, float],
        top_k: int = 5,
    ) -> SHAPExplanation:
        row_values = [float(features.get(col, 0.0)) for col in FEATURE_COLUMNS]
        row_df = pd.DataFrame([row_values], columns=FEATURE_COLUMNS)

        prob = float(self.classifier.model.predict_proba(row_df)[0, 1])
        base_val, shap_arr = self._compute_shap_row(row_df)

        contributions: List[FeatureContribution] = []
        for idx, col in enumerate(FEATURE_COLUMNS):
            sv = float(shap_arr[idx])
            contributions.append(
                FeatureContribution(
                    feature=col,
                    label=FEATURE_LABELS.get(col, col),
                    value=round(row_values[idx], 4),
                    shap_value=round(sv, 4),
                    impact_direction="INCREASES_RISK" if sv >= 0 else "DECREASES_RISK",
                    abs_impact=round(abs(sv), 4),
                )
            )

        risk_drivers = sorted(
            [c for c in contributions if c.shap_value > 0],
            key=lambda c: c.shap_value,
            reverse=True,
        )[:top_k]

        mitigating = sorted(
            [c for c in contributions if c.shap_value < 0],
            key=lambda c: c.shap_value,
        )[:3]

        return SHAPExplanation(
            transaction_id=transaction_id,
            base_value=round(base_val, 4),
            predicted_probability=round(prob, 4),
            top_risk_drivers=risk_drivers,
            top_mitigating_factors=mitigating,
            all_contributions=sorted(contributions, key=lambda c: c.abs_impact, reverse=True),
        )

    def global_feature_importance(self, X_sample: pd.DataFrame) -> List[Dict[str, Any]]:
        """Computes mean |SHAP| importance across a batch for regulatory model governance."""
        sample_df = X_sample[FEATURE_COLUMNS]
        if self._tree_explainer is not None:
            try:
                raw_vals = self._tree_explainer.shap_values(sample_df)
                if isinstance(raw_vals, list):
                    arr = np.asarray(raw_vals[-1], dtype=float)
                else:
                    arr = np.asarray(raw_vals, dtype=float)
                    if arr.ndim == 3:
                        arr = arr[:, :, -1]
                mean_abs = np.mean(np.abs(arr), axis=0)
            except Exception:
                booster = self.classifier.model.get_booster()
                contribs = booster.predict(
                    xgb.DMatrix(sample_df, feature_names=FEATURE_COLUMNS),
                    pred_contribs=True,
                )
                mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)
        else:
            booster = self.classifier.model.get_booster()
            contribs = booster.predict(
                xgb.DMatrix(sample_df, feature_names=FEATURE_COLUMNS),
                pred_contribs=True,
            )
            mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)

        ranking = [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "mean_abs_shap": round(float(mean_abs[i]), 4),
            }
            for i, col in enumerate(FEATURE_COLUMNS)
        ]
        return sorted(ranking, key=lambda r: r["mean_abs_shap"], reverse=True)
