from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "FRAML Financial Fraud & AML Compliance System"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'framl_local.db'}"
    REDIS_URL: str = "redis://localhost:6379/0"

    # Risk thresholds
    FRAUD_THRESHOLD: float = 0.70
    AML_THRESHOLD: float = 0.65
    FRAML_HIGH_RISK_CUTOFF: float = 0.70

    # Key directories
    DATA_SYNTHETIC_DIR: Path = BASE_DIR / "data" / "synthetic"
    WATCHLIST_PATH: Path = BASE_DIR / "data" / "watchlists" / "sanctions_pep_list.json"
    MODELS_ARTIFACTS_DIR: Path = BASE_DIR / "models" / "artifacts"
    MODEL_REGISTRY_PATH: Path = BASE_DIR / "models" / "registry.json"
    AML_RULES_PATH: Path = BASE_DIR / "config" / "aml_rules.yaml"
    RISK_WEIGHTS_PATH: Path = BASE_DIR / "config" / "risk_weights.yaml"


settings = Settings()


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_aml_rules() -> Dict[str, Any]:
    return load_yaml_config(settings.AML_RULES_PATH)


def get_risk_weights() -> Dict[str, Any]:
    return load_yaml_config(settings.RISK_WEIGHTS_PATH)
