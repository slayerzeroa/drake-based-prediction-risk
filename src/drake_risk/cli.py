from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .data_sources import (
    CompositeDataSource,
    HTTPProbabilityDataSource,
    LocalKnowledgeBaseDataSource,
)
from .engine import DrakeRiskEngine
from .llm import GeminiLLMProvider, MockLLMProvider
from .models import RiskInput


def load_dotenv_file(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {'"', "'"}
        ):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate risk probabilities with Drake-style multiplicative factors. "
            "Flow: data-source lookup first, then LLM fallback."
        )
    )
    parser.add_argument("--input", help="Path to risk input JSON list.")
    parser.add_argument("--output", help="Optional output file path for result JSON.")
    parser.add_argument(
        "--scenario",
        help="Natural-language scenario text. In scenario mode, returns the top risk.",
    )
    parser.add_argument(
        "--max-scenario-risks",
        type=int,
        default=5,
        help="Maximum risk candidates generated from scenario when --input is omitted.",
    )
    parser.add_argument(
        "--knowledge-base",
        help="Optional local probability knowledge base JSON file.",
    )
    parser.add_argument(
        "--http-source",
        help="Optional HTTP endpoint for factor probability lookup.",
    )
    parser.add_argument(
        "--llm",
        choices=["mock", "gemini"],
        default="gemini",
        help="LLM backend used for factor generation and fallback estimation.",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.getenv("GEMINI_MODEL", "gemma-3-27b-it"),
        help="Gemini model name (used when --llm gemini).",
    )
    parser.add_argument(
        "--gemini-api-key-env",
        default="GEMINI_API_KEY",
        help="Environment variable containing Gemini API key.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser


def load_risks(path: str) -> list[RiskInput]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError("Input JSON must be a list.")
    return [RiskInput.from_dict(item) for item in payload]


def build_llm_provider(args: argparse.Namespace):
    if args.llm == "mock":
        return MockLLMProvider()
    api_key = os.getenv(args.gemini_api_key_env)
    if not api_key and args.gemini_api_key_env == "GEMINI_API_KEY":
        api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Environment variable '{args.gemini_api_key_env}' is not set. "
            "Or set GOOGLE_API_KEY."
        )
    return GeminiLLMProvider(api_key=api_key, model=args.gemini_model)


def build_data_source(args: argparse.Namespace):
    sources = []
    if args.knowledge_base:
        sources.append(LocalKnowledgeBaseDataSource(args.knowledge_base))
    if args.http_source:
        sources.append(HTTPProbabilityDataSource(base_url=args.http_source))
    if not sources:
        return None
    return CompositeDataSource(sources)


def serialize_results(results) -> dict:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "count": len(results),
        "results": [item.to_dict() for item in results],
    }


def main() -> None:
    load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args()

    if not args.input and not args.scenario:
        parser.error("Provide either --input or --scenario.")

    llm_provider = build_llm_provider(args)
    data_source = build_data_source(args)
    engine = DrakeRiskEngine(llm_provider=llm_provider, data_source=data_source)

    if args.scenario:
        if args.input:
            candidate_risks = load_risks(args.input)
        else:
            candidate_risks = llm_provider.identify_risks_from_scenario(
                args.scenario,
                max_candidates=max(1, args.max_scenario_risks),
            )
        scenario_result = engine.evaluate_top_risk_for_scenario(
            scenario=args.scenario,
            candidate_risks=candidate_risks,
        )
        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "scenario_top_risk",
            "candidate_count": len(candidate_risks),
            "result": scenario_result.to_dict(),
        }
    else:
        risks = load_risks(args.input)
        evaluations = engine.evaluate_many(risks)
        payload = serialize_results(evaluations)

    text = json.dumps(payload, indent=2 if args.pretty else None, ensure_ascii=False)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + ("\n" if args.pretty else ""), encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
