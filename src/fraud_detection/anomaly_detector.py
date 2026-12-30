from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.ingestion.feature_store import FEATURE_COLUMNS


class FraudAnomalyDetector:
    """Unsupervised Isolation Forest anomaly detector calibrated to [0, 1]."""

    def __init__(self, contamination: float = 0.04, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.score_low_: float = -0.25
        self.score_high_: float = 0.25

    def fit(self, X_normal: pd.DataFrame) -> "FraudAnomalyDetector":
        arr = X_normal[FEATURE_COLUMNS].to_numpy(dtype=float)
        scaled = self.scaler.fit_transform(arr)
        self.model.fit(scaled)

        # Anchor calibration bounds on training decision_function distribution
        raw_scores = self.model.decision_function(scaled)
        self.score_low_ = float(np.percentile(raw_scores, 1))
        self.score_high_ = float(np.percentile(raw_scores, 99))
        return self

    def _calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        # Lower decision_function => more anomalous => higher risk score
        span = max(1e-6, self.score_high_ - self.score_low_)
        normalized = (self.score_high_ - raw_scores) / span
        return np.clip(normalized, 0.0, 1.0)

    def score_batch(self, X: pd.DataFrame) -> np.ndarray:
        arr = X[FEATURE_COLUMNS].to_numpy(dtype=float)
        scaled = self.scaler.transform(arr)
        raw_scores = self.model.decision_function(scaled)
        return self._calibrate(raw_scores)

    def score_single(self, features: Dict[str, float]) -> float:
        arr = np.array([[features[col] for col in FEATURE_COLUMNS]], dtype=float)
        scaled = self.scaler.transform(arr)
        raw = self.model.decision_function(scaled)
        return float(round(self._calibrate(raw)[0], 4))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "FraudAnomalyDetector":
        return joblib.load(path)
