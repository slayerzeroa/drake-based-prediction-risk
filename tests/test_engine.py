from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from drake_risk.data_sources import LocalKnowledgeBaseDataSource
from drake_risk.engine import DrakeRiskEngine
from drake_risk.llm import MockLLMProvider
from drake_risk.models import DrakeFactor, ProbabilityEstimate, RiskInput


class FixedLLMProvider:
    def define_factors(self, risk: RiskInput):
        _ = risk
        return [
            DrakeFactor(
                key="f1",
                name="Factor 1",
                description="f1",
            ),
            DrakeFactor(
                key="f2",
                name="Factor 2",
                description="f2",
            ),
        ]

    def estimate_factor_probability(self, risk: RiskInput, factor: DrakeFactor):
        _ = risk
        _ = factor
        return ProbabilityEstimate(
            value=0.5,
            source="llm:test",
            confidence=0.2,
            note="fallback",
        )


class DrakeRiskEngineTests(unittest.TestCase):
    def test_product_equation_with_fallback(self):
        risk = RiskInput(id="r1", name="Risk One", description="desc")
        engine = DrakeRiskEngine(llm_provider=FixedLLMProvider(), data_source=None)

        result = engine.evaluate_risk(risk)
        self.assertAlmostEqual(result.final_probability, 0.25, places=9)
        self.assertEqual(len(result.factor_evaluations), 2)
        self.assertEqual(result.factor_evaluations[0].estimate.source, "llm:test")

    def test_local_data_source_priority_over_fallback(self):
        risk = RiskInput(id="r2", name="Risk Two", description="desc")
        kb = """
        {
          "global": {"f1": 0.2},
          "risks": {"r2": {"f2": 0.4}}
        }
        """
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "kb.json"
            path.write_text(kb, encoding="utf-8")
            data_source = LocalKnowledgeBaseDataSource(path)
            engine = DrakeRiskEngine(llm_provider=FixedLLMProvider(), data_source=data_source)

            result = engine.evaluate_risk(risk)
            self.assertAlmostEqual(result.final_probability, 0.08, places=9)
            sources = [item.estimate.source for item in result.factor_evaluations]
            self.assertTrue(all(src.startswith("data:local:") for src in sources))

    def test_mock_provider_generates_factors(self):
        provider = MockLLMProvider()
        risk = RiskInput(id="risk3", name="Risk Three", description="desc")
        factors = provider.define_factors(risk)
        self.assertGreaterEqual(len(factors), 4)
        estimate = provider.estimate_factor_probability(risk, factors[0])
        self.assertGreaterEqual(estimate.value, 0.0)
        self.assertLessEqual(estimate.value, 1.0)

    def test_top_risk_for_scenario(self):
        provider = MockLLMProvider()
        engine = DrakeRiskEngine(llm_provider=provider, data_source=None)
        candidates = provider.identify_risks_from_scenario(
            "내가 로켓으로 화성 여행을 갈 거야 날씨는 비가 올거야",
            max_candidates=4,
        )
        result = engine.evaluate_top_risk_for_scenario(
            scenario="내가 로켓으로 화성 여행을 갈 거야 날씨는 비가 올거야",
            candidate_risks=candidates,
        )
        self.assertEqual(result.scenario, "내가 로켓으로 화성 여행을 갈 거야 날씨는 비가 올거야")
        self.assertGreaterEqual(len(result.evaluations), 1)
        self.assertIn(
            result.top_risk.risk.id,
            {risk.id for risk in candidates},
        )


if __name__ == "__main__":
    unittest.main()
