import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from config.settings import get_aml_rules, settings


class SanctionsScreeningResult(BaseModel):
    is_hit: bool
    sanctions_score: float = Field(..., ge=0.0, le=1.0)
    matched_entity_id: Optional[str] = None
    matched_name: Optional[str] = None
    matched_category: Optional[str] = None
    similarity_score: float = 0.0
    high_risk_jurisdiction: bool = False
    reasons: List[str] = Field(default_factory=list)


class SanctionsScreener:
    """Fuzzy sanctions, PEP, and shell-entity screener with lookup caching."""

    def __init__(self, watchlist_path: Optional[Path] = None) -> None:
        self.watchlist_path = watchlist_path or settings.WATCHLIST_PATH
        self.rules = get_aml_rules()
        screening_cfg = self.rules.get("sanctions_screening", {})
        self.enabled: bool = bool(screening_cfg.get("enabled", True))
        self.threshold: float = float(screening_cfg.get("fuzzy_match_threshold", 85))
        self.high_risk_jurisdictions = set(self.rules.get("high_risk_jurisdictions", []))
        self.watchlist: List[Dict[str, Any]] = self._load_watchlist()
        self._cache: Dict[Tuple[str, Optional[str], Optional[str]], SanctionsScreeningResult] = {}

    def _load_watchlist(self) -> List[Dict[str, Any]]:
        if not self.watchlist_path.exists():
            return []
        with open(self.watchlist_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().replace("-", " ").replace(".", " ").split())

    def screen_entity(
        self,
        entity_name: str,
        entity_id: Optional[str] = None,
        country: Optional[str] = None,
    ) -> SanctionsScreeningResult:
        norm_query = self._normalize(entity_name or "")
        country_key = country.upper() if country else None
        cache_key = (norm_query, entity_id, country_key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        reasons: List[str] = []
        high_risk_geo = bool(country_key and country_key in self.high_risk_jurisdictions)
        if high_risk_geo:
            reasons.append(f"Counterparty/transaction in high-risk jurisdiction ({country})")

        if not self.enabled or not self.watchlist:
            res = SanctionsScreeningResult(
                is_hit=False,
                sanctions_score=0.25 if high_risk_geo else 0.0,
                high_risk_jurisdiction=high_risk_geo,
                reasons=reasons,
            )
            return res

        best_sim = 0.0
        best_entry: Optional[Dict[str, Any]] = None
        best_matched_label: Optional[str] = None

        for entry in self.watchlist:
            if entity_id and entry.get("entity_id") == entity_id:
                best_sim = 100.0
                best_entry = entry
                best_matched_label = entry.get("name")
                break

            if len(norm_query) < 3 or norm_query == "unknown":
                continue

            candidates = [entry.get("name", "")] + list(entry.get("aliases", []))
            for cand in candidates:
                norm_cand = self._normalize(cand)
                if not norm_cand:
                    continue
                sim = max(
                    fuzz.token_sort_ratio(norm_query, norm_cand),
                    fuzz.ratio(norm_query, norm_cand),
                )
                if sim > best_sim:
                    best_sim = float(sim)
                    best_entry = entry
                    best_matched_label = cand

        is_hit = best_entry is not None and best_sim >= self.threshold
        score = 0.0

        if is_hit and best_entry is not None:
            entry_risk = float(best_entry.get("risk_score", 0.9))
            score = min(1.0, round(entry_risk * (best_sim / 100.0), 4))
            reasons.insert(
                0,
                f"Watchlist {best_entry.get('category', 'MATCH')} hit: "
                f"'{entity_name}' matched '{best_matched_label}' ({best_sim:.1f}% similarity)",
            )
        elif high_risk_geo:
            score = 0.25

        result = SanctionsScreeningResult(
            is_hit=is_hit,
            sanctions_score=score,
            matched_entity_id=best_entry.get("entity_id") if is_hit and best_entry else None,
            matched_name=best_entry.get("name") if is_hit and best_entry else None,
            matched_category=best_entry.get("category") if is_hit and best_entry else None,
            similarity_score=round(best_sim, 2),
            high_risk_jurisdiction=high_risk_geo,
            reasons=reasons,
        )
        if len(self._cache) < 10000:
            self._cache[cache_key] = result
        return result
