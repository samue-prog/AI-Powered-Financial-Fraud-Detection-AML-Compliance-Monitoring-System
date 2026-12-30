import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from pydantic import BaseModel

from config.settings import settings
from src.compliance.audit_logger import AuditLogger
from src.continuous_learning.drift_detector import DriftDetector, DriftReport
from src.continuous_learning.feedback_collector import FeedbackCollector
from src.fraud_detection.classifier import FraudClassifier
from src.ingestion.feature_store import FEATURE_COLUMNS, build_feature_matrix


class RetrainOutcome(BaseModel):
    timestamp: str
    promoted: bool
    new_version: str
    feedback_rows_used: int
    champion_metrics: Dict[str, float]
    challenger_metrics: Dict[str, float]
    drift_report: Optional[DriftReport] = None
    reason: str


class RetrainPipeline:
    """Champion-challenger retraining pipeline incorporating verified analyst feedback."""

    def __init__(
        self,
        feedback_collector: Optional[FeedbackCollector] = None,
        drift_detector: Optional[DriftDetector] = None,
        audit_logger: Optional[AuditLogger] = None,
        artifacts_dir: Optional[Path] = None,
        registry_path: Optional[Path] = None,
    ) -> None:
        self.feedback_collector = feedback_collector or FeedbackCollector()
        self.drift_detector = drift_detector or DriftDetector()
        self.audit_logger = audit_logger or self.feedback_collector.audit_logger
        self.artifacts_dir = artifacts_dir or settings.MODELS_ARTIFACTS_DIR
        self.registry_path = registry_path or settings.MODEL_REGISTRY_PATH

    def _load_registry(self) -> Dict[str, Any]:
        if self.registry_path.exists():
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"models": {}}

    @staticmethod
    def _bump_patch_version(current_version: str) -> str:
        clean = current_version.lstrip("v")
        parts = clean.split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            return f"v{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"
        return "v1.0.1"

    def run(
        self,
        X_base: Optional[pd.DataFrame] = None,
        y_base: Optional[pd.Series] = None,
        min_recall: float = 0.75,
        pr_auc_tolerance: float = 0.005,
        feedback_weight_repeat: int = 3,
    ) -> RetrainOutcome:
        if X_base is None or y_base is None:
            tx_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "transactions.csv").sort_values("timestamp")
            cust_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "customers.csv")
            X_base = build_feature_matrix(tx_df, cust_df)
            y_base = tx_df["is_fraud"].astype(int).reset_index(drop=True)

        # Chronological split on base dataset
        n = len(X_base)
        i_train = int(0.75 * n)
        i_val = int(0.85 * n)

        X_train = X_base.iloc[:i_train].reset_index(drop=True)
        y_train = y_base.iloc[:i_train].reset_index(drop=True)
        X_val = X_base.iloc[i_train:i_val].reset_index(drop=True)
        y_val = y_base.iloc[i_train:i_val].reset_index(drop=True)
        X_test = X_base.iloc[i_val:].reset_index(drop=True)
        y_test = y_base.iloc[i_val:].reset_index(drop=True)

        # Run drift check between training window and latest window
        drift_report = self.drift_detector.evaluate(X_train, X_test)

        # Incorporate investigator feedback into training set
        X_fb, y_fb = self.feedback_collector.export_fraud_training_feedback()
        fb_count = len(X_fb)
        if fb_count > 0:
            X_fb_rep = pd.concat([X_fb] * feedback_weight_repeat, ignore_index=True)
            y_fb_rep = pd.concat([y_fb] * feedback_weight_repeat, ignore_index=True)
            X_train = pd.concat([X_train, X_fb_rep], ignore_index=True)
            y_train = pd.concat([y_train, y_fb_rep], ignore_index=True)

        # Train Challenger
        challenger = FraudClassifier()
        challenger.fit(X_train, y_train, X_val, y_val)
        challenger_metrics = challenger.evaluate(X_test, y_test, threshold=0.50)

        # Evaluate current Champion if present
        champ_path = self.artifacts_dir / "fraud_xgboost.joblib"
        registry = self._load_registry()
        current_ver = registry.get("models", {}).get("fraud_xgboost", {}).get("version", "v1.0.0")

        if champ_path.exists():
            champion = FraudClassifier.load(champ_path)
            champion_metrics = champion.evaluate(X_test, y_test, threshold=0.50)
            passes_pr = challenger_metrics["pr_auc"] >= (champion_metrics["pr_auc"] - pr_auc_tolerance)
            passes_recall = challenger_metrics["recall"] >= min_recall
            promoted = passes_pr and passes_recall
            reason = (
                "Challenger met PR-AUC and recall gates; promoted to champion."
                if promoted
                else (
                    f"Challenger rejected (PR-AUC {challenger_metrics['pr_auc']} vs "
                    f"Champion {champion_metrics['pr_auc']}, Recall {challenger_metrics['recall']})."
                )
            )
        else:
            champion_metrics = {}
            promoted = challenger_metrics["recall"] >= min_recall
            reason = (
                "No existing champion found; challenger promoted."
                if promoted
                else f"Challenger below minimum recall ({challenger_metrics['recall']} < {min_recall})."
            )

        now = datetime.now(timezone.utc).isoformat()
        new_version = self._bump_patch_version(current_ver) if promoted else current_ver

        if promoted:
            challenger.save(champ_path)
            registry.setdefault("models", {})
            registry["updated_at"] = now
            registry["models"]["fraud_xgboost"] = {
                "version": new_version,
                "artifact_path": str(champ_path),
                "features": FEATURE_COLUMNS,
                "metrics": challenger_metrics,
                "feedback_rows_used": fb_count,
                "status": "champion",
            }
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump(registry, f, indent=2)

        self.audit_logger.log_event(
            actor="SYSTEM_RETRAIN",
            event_type="MODEL_PROMOTED" if promoted else "MODEL_RETRAIN_EVALUATED",
            entity_id=f"fraud_xgboost:{new_version}",
            details={
                "promoted": promoted,
                "feedback_rows_used": fb_count,
                "challenger_metrics": challenger_metrics,
                "champion_metrics": champion_metrics,
                "drift_recommended_action": drift_report.recommended_action,
            },
        )

        return RetrainOutcome(
            timestamp=now,
            promoted=promoted,
            new_version=new_version,
            feedback_rows_used=fb_count,
            champion_metrics=champion_metrics,
            challenger_metrics=challenger_metrics,
            drift_report=drift_report,
            reason=reason,
        )


if __name__ == "__main__":
    outcome = RetrainPipeline().run()
    print(outcome.model_dump_json(indent=2))
