from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.ingestion.feature_store import FEATURE_COLUMNS


class FraudClassifier:
    """Supervised XGBoost classifier for real-time financial fraud probability."""

    def __init__(self, scale_pos_weight: float = 10.0, random_state: int = 42) -> None:
        self.model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=25,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "FraudClassifier":
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        self.model.set_params(scale_pos_weight=n_neg / max(1, n_pos))

        X_tr = X_train[FEATURE_COLUMNS]
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_tr,
                y_train,
                eval_set=[(X_val[FEATURE_COLUMNS], y_val)],
                verbose=False,
            )
        else:
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_tr, y_train, verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[FEATURE_COLUMNS])[:, 1]

    def predict_single(self, features: Dict[str, float]) -> float:
        row_df = pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        prob = float(self.model.predict_proba(row_df)[0, 1])
        return round(prob, 4)

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float = 0.50,
    ) -> Dict[str, float]:
        probs = self.predict_proba(X_test)
        preds = (probs >= threshold).astype(int)
        return {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "FraudClassifier":
        return joblib.load(path)
