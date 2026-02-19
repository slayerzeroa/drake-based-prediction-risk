from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import DrakeFactor, ProbabilityEstimate, RiskInput


class ProbabilityDataSource(Protocol):
    def get_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate | None:
        ...


class LocalKnowledgeBaseDataSource:
    """
    JSON schema:
    {
      "global": { "<factor_key>": 0.3 | {"value": 0.3, "confidence": 0.8, "note": "..."} },
      "risks": {
        "<risk_id>": { "<factor_key>": ... },
        "<risk_name>": { "<factor_key>": ... }
      }
    }
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = str(path)
        raw_text = Path(path).read_text(encoding="utf-8")
        payload = json.loads(raw_text)
        self.global_values = payload.get("global", {})
        self.risk_values = payload.get("risks", {})

    def _to_estimate(self, raw: object, source: str) -> ProbabilityEstimate | None:
        if isinstance(raw, (int, float)):
            return ProbabilityEstimate(value=float(raw), source=source, confidence=0.7)
        if isinstance(raw, dict):
            if "value" not in raw:
                return None
            return ProbabilityEstimate(
                value=float(raw["value"]),
                source=source,
                confidence=float(raw.get("confidence", 0.7)),
                note=str(raw.get("note", "")),
            )
        return None

    def get_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate | None:
        source = f"data:local:{self.path}"
        risk_bucket = self.risk_values.get(risk.id) or self.risk_values.get(risk.name)
        if isinstance(risk_bucket, dict) and factor.key in risk_bucket:
            return self._to_estimate(risk_bucket[factor.key], source)
        if factor.key in self.global_values:
            return self._to_estimate(self.global_values[factor.key], source)
        return None


@dataclass
class HTTPProbabilityDataSource:
    """
    Calls endpoint:
      GET {base_url}?risk_id=...&risk_name=...&factor_key=...
    Expected response JSON:
      {"value": 0.2, "confidence": 0.8, "note": "..."} or {"value": null}
    """

    base_url: str
    timeout_seconds: float = 5.0

    def get_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate | None:
        query = urllib.parse.urlencode(
            {
                "risk_id": risk.id,
                "risk_name": risk.name,
                "factor_key": factor.key,
            }
        )
        url = f"{self.base_url}?{query}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return None
        if payload.get("value") is None:
            return None
        return ProbabilityEstimate(
            value=float(payload["value"]),
            source=f"data:http:{self.base_url}",
            confidence=float(payload.get("confidence", 0.6)),
            note=str(payload.get("note", "")),
        )


class CompositeDataSource:
    def __init__(self, sources: list[ProbabilityDataSource]) -> None:
        self.sources = sources

    def get_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate | None:
        for source in self.sources:
            hit = source.get_probability(risk, factor)
            if hit is not None:
                return hit
        return None
