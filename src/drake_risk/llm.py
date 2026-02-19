from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

from .models import DrakeFactor, ProbabilityEstimate, RiskInput, clamp_probability


class LLMProvider(Protocol):
    def define_factors(self, risk: RiskInput) -> list[DrakeFactor]:
        ...

    def estimate_factor_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate:
        ...

    def identify_risks_from_scenario(
        self, scenario: str, max_candidates: int = 5
    ) -> list[RiskInput]:
        ...


class MockLLMProvider:
    """Deterministic local fallback provider for offline development/testing."""

    def define_factors(self, risk: RiskInput) -> list[DrakeFactor]:
        _ = risk
        return [
            DrakeFactor(
                key="exposure_rate",
                name="Exposure Rate",
                description="How frequently the system is exposed to the risk condition.",
                rationale="Higher exposure increases opportunities for failure.",
            ),
            DrakeFactor(
                key="trigger_probability",
                name="Trigger Probability",
                description="Likelihood that a triggering event occurs in the evaluation period.",
                rationale="The risk cannot occur without a trigger.",
            ),
            DrakeFactor(
                key="vulnerability_level",
                name="Vulnerability Level",
                description="Conditional probability that the trigger exploits existing weaknesses.",
                rationale="Weak controls raise conversion from trigger to incident.",
            ),
            DrakeFactor(
                key="detection_failure_rate",
                name="Detection Failure Rate",
                description="Probability that controls fail to detect or block the issue in time.",
                rationale="Late detection increases realized incident probability.",
            ),
        ]

    def estimate_factor_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate:
        digest = hashlib.sha256(f"{risk.id}:{factor.key}".encode("utf-8")).hexdigest()
        scaled = int(digest[:8], 16) / 0xFFFFFFFF
        value = clamp_probability(0.05 + 0.75 * scaled)

        # Lightweight keyword heuristic so mock mode reflects scenario semantics better.
        risk_text = f"{risk.id} {risk.name}".lower()
        if "weather" in risk_text and factor.key in {
            "trigger_probability",
            "vulnerability_level",
        }:
            value = clamp_probability(value + 0.25)
        if "propulsion" in risk_text and factor.key == "vulnerability_level":
            value = clamp_probability(value + 0.1)
        if "life_support" in risk_text and factor.key == "detection_failure_rate":
            value = clamp_probability(value + 0.05)

        return ProbabilityEstimate(
            value=value,
            source="llm:mock",
            confidence=0.35,
            note="Heuristic estimate used because no external probability was found.",
        )

    def identify_risks_from_scenario(
        self, scenario: str, max_candidates: int = 5
    ) -> list[RiskInput]:
        text = scenario.lower()
        risks: list[RiskInput] = []

        if any(token in text for token in ["weather", "rain", "storm", "날씨", "비"]):
            risks.append(
                RiskInput(
                    id="launch_weather_violation",
                    name="Launch Weather Violation",
                    description="Unsafe weather conditions block or endanger mission launch.",
                )
            )
        if any(token in text for token in ["rocket", "launch", "mars", "로켓", "화성"]):
            risks.extend(
                [
                    RiskInput(
                        id="propulsion_system_failure",
                        name="Propulsion System Failure",
                        description="Critical propulsion malfunction during ascent or transfer burn.",
                    ),
                    RiskInput(
                        id="life_support_degradation",
                        name="Life Support Degradation",
                        description="Life support capacity drops below safe crew threshold.",
                    ),
                    RiskInput(
                        id="navigation_guidance_error",
                        name="Navigation and Guidance Error",
                        description="Trajectory guidance error causes mission deviation or abort.",
                    ),
                ]
            )
        if not risks:
            risks = [
                RiskInput(
                    id="operational_execution_risk",
                    name="Operational Execution Risk",
                    description="Complex operations fail due to process or control gaps.",
                ),
                RiskInput(
                    id="resource_shortage_risk",
                    name="Resource Shortage Risk",
                    description="Required resources are insufficient at critical stages.",
                ),
                RiskInput(
                    id="external_environment_risk",
                    name="External Environment Risk",
                    description="External conditions force delay, degradation, or failure.",
                ),
            ]

        deduped: list[RiskInput] = []
        seen_ids: set[str] = set()
        for risk in risks:
            if risk.id in seen_ids:
                continue
            seen_ids.add(risk.id)
            deduped.append(risk)
            if len(deduped) >= max_candidates:
                break
        return deduped


class GeminiLLMProvider:
    """Gemini-backed provider. Requires `google-genai` package and API key."""

    def __init__(self, api_key: str, model: str = "gemma-3-27b-it") -> None:
        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "google-genai package is not installed. Install dependencies with: pip install -e ."
            ) from exc
        self._client = genai.Client(api_key=api_key)
        self.model = model

    def _extract_json(self, content: str) -> dict:
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
        match = re.search(r"\{[\s\S]*\}", stripped)
        if not match:
            raise RuntimeError("Model response did not contain JSON.")
        return json.loads(match.group(0))

    def _complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        prompt = (
            f"System instructions:\n{system_prompt}\n\n"
            f"User request:\n{user_prompt}\n\n"
            "Return valid JSON only."
        )
        config = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            message = str(exc).lower()
            if "json mode is not enabled" not in message:
                raise
            # Some models (for example gemma variants) reject response_mime_type.
            # Retry without JSON mode and parse JSON payload from plain text.
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"temperature": 0.1},
            )
        content = response.text or ""
        return self._extract_json(content)

    def define_factors(self, risk: RiskInput) -> list[DrakeFactor]:
        system_prompt = (
            "You design multiplicative Drake-style risk factors. "
            "Return JSON only."
        )
        user_prompt = (
            "For the given risk, propose 3-6 multiplicative factors in [0,1]. "
            "Use keys in snake_case.\n"
            "Return JSON with this shape:\n"
            "{"
            '"factors": [{"key":"...", "name":"...", "description":"...", "rationale":"..."}]'
            "}\n"
            f"Risk id: {risk.id}\n"
            f"Risk name: {risk.name}\n"
            f"Risk description: {risk.description}"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        raw_factors = payload.get("factors", [])
        factors: list[DrakeFactor] = []
        for raw in raw_factors:
            factors.append(DrakeFactor.from_dict(raw))
        if not factors:
            raise RuntimeError("Gemini returned no factors.")
        return factors

    def estimate_factor_probability(
        self, risk: RiskInput, factor: DrakeFactor
    ) -> ProbabilityEstimate:
        system_prompt = (
            "Estimate probabilities conservatively. "
            "Return JSON only with fields value, confidence, note."
        )
        user_prompt = (
            "Estimate the probability for one risk factor.\n"
            "value must be in [0,1]. confidence must be in [0,1].\n"
            "Return JSON with this shape:\n"
            '{"value": 0.0, "confidence": 0.0, "note": "..."}\n'
            f"Risk id: {risk.id}\n"
            f"Risk name: {risk.name}\n"
            f"Risk description: {risk.description}\n"
            f"Factor key: {factor.key}\n"
            f"Factor name: {factor.name}\n"
            f"Factor description: {factor.description}\n"
            f"Factor rationale: {factor.rationale}"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        return ProbabilityEstimate(
            value=float(payload.get("value", 0.0)),
            source=f"llm:gemini:{self.model}",
            confidence=float(payload.get("confidence", 0.3)),
            note=str(payload.get("note", "")),
        )

    def identify_risks_from_scenario(
        self, scenario: str, max_candidates: int = 5
    ) -> list[RiskInput]:
        system_prompt = (
            "You identify mission/operation risks from a scenario. "
            "Return JSON only."
        )
        user_prompt = (
            "Extract the most relevant risk candidates from the scenario.\n"
            f"Return up to {max_candidates} risks.\n"
            "Each risk must have fields: id, name, description.\n"
            "id must be snake_case in English.\n"
            "Return JSON with this shape:\n"
            '{"risks": [{"id":"...", "name":"...", "description":"..."}]}\n'
            f"Scenario: {scenario}"
        )
        payload = self._complete_json(system_prompt, user_prompt)
        raw_risks = payload.get("risks", [])
        risks: list[RiskInput] = []
        for raw in raw_risks:
            risks.append(RiskInput.from_dict(raw))
            if len(risks) >= max_candidates:
                break
        if not risks:
            raise RuntimeError("Gemini returned no scenario risks.")
        return risks
