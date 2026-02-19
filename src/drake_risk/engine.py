from __future__ import annotations

from .data_sources import ProbabilityDataSource
from .llm import LLMProvider
from .models import (
    FactorEvaluation,
    RiskEvaluation,
    RiskInput,
    ScenarioTopRiskResult,
)


class DrakeRiskEngine:
    def __init__(
        self,
        llm_provider: LLMProvider,
        data_source: ProbabilityDataSource | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.data_source = data_source

    def _contextual_risk(self, risk: RiskInput, scenario_context: str | None) -> RiskInput:
        if not scenario_context:
            return risk
        return RiskInput(
            id=risk.id,
            name=risk.name,
            description=(
                f"{risk.description}\n"
                f"Scenario context: {scenario_context}"
            ),
        )

    def evaluate_risk(
        self, risk: RiskInput, scenario_context: str | None = None
    ) -> RiskEvaluation:
        contextual_risk = self._contextual_risk(risk, scenario_context)
        factors = self.llm_provider.define_factors(contextual_risk)
        if not factors:
            raise RuntimeError(f"No factors were generated for risk '{risk.id}'.")

        factor_evaluations: list[FactorEvaluation] = []
        probability = 1.0
        for factor in factors:
            estimate = None
            if self.data_source is not None:
                estimate = self.data_source.get_probability(contextual_risk, factor)
            if estimate is None:
                estimate = self.llm_provider.estimate_factor_probability(
                    contextual_risk, factor
                )
            probability *= estimate.value
            factor_evaluations.append(FactorEvaluation(factor=factor, estimate=estimate))

        return RiskEvaluation(
            risk=risk,
            factor_evaluations=factor_evaluations,
            final_probability=probability,
            equation="product",
        )

    def evaluate_many(
        self, risks: list[RiskInput], scenario_context: str | None = None
    ) -> list[RiskEvaluation]:
        return [
            self.evaluate_risk(risk, scenario_context=scenario_context) for risk in risks
        ]

    def evaluate_top_risk_for_scenario(
        self, scenario: str, candidate_risks: list[RiskInput]
    ) -> ScenarioTopRiskResult:
        if not candidate_risks:
            raise RuntimeError("No candidate risks were provided for scenario mode.")
        evaluations = self.evaluate_many(candidate_risks, scenario_context=scenario)
        top_risk = max(evaluations, key=lambda item: item.final_probability)
        return ScenarioTopRiskResult(
            scenario=scenario,
            top_risk=top_risk,
            evaluations=evaluations,
        )
