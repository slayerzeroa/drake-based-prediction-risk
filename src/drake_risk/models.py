from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def clamp_probability(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


@dataclass
class RiskInput:
    id: str
    name: str
    description: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RiskInput":
        return cls(
            id=str(raw["id"]),
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
        }


@dataclass
class DrakeFactor:
    key: str
    name: str
    description: str
    rationale: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DrakeFactor":
        return cls(
            key=str(raw["key"]),
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            rationale=str(raw.get("rationale", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "rationale": self.rationale,
        }


@dataclass
class ProbabilityEstimate:
    value: float
    source: str
    confidence: float = 0.5
    note: str = ""

    def __post_init__(self) -> None:
        self.value = clamp_probability(float(self.value))
        self.confidence = clamp_probability(float(self.confidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "confidence": self.confidence,
            "note": self.note,
        }


@dataclass
class FactorEvaluation:
    factor: DrakeFactor
    estimate: ProbabilityEstimate

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor.to_dict(),
            "estimate": self.estimate.to_dict(),
        }


@dataclass
class RiskEvaluation:
    risk: RiskInput
    factor_evaluations: list[FactorEvaluation] = field(default_factory=list)
    final_probability: float = 0.0
    equation: str = "product"

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk": self.risk.to_dict(),
            "equation": self.equation,
            "factors": [item.to_dict() for item in self.factor_evaluations],
            "final_probability": self.final_probability,
        }


@dataclass
class ScenarioTopRiskResult:
    scenario: str
    top_risk: RiskEvaluation
    evaluations: list[RiskEvaluation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "top_risk": self.top_risk.to_dict(),
            "evaluations": [item.to_dict() for item in self.evaluations],
        }
