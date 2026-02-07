"""
Scenario Generation

Two-step generation:
1. Brainstorm high-level scenario concepts
2. Expand each concept into detailed company profiles

Uses Inspect AI model API with asyncio for parallel generation.

NOTE: This is a one-off data preparation utility, not an experiment. The generated
scenarios are inputs to experiments, not results. Reproducibility doesn't matter here -
it's fine to run ad-hoc, not save configs, etc. No suite file needed.
"""

import asyncio
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai.model import GenerateConfig, get_model

from realistic_scheming.prompts import render_prompt
from realistic_scheming.scenario_generation.scenario_generation_config import ScenarioGeneratorConfig
from realistic_scheming.utils import extract_json


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()


class ScenarioGenerator:
    def __init__(self, config: ScenarioGeneratorConfig):
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        # Create models with different max_tokens for each generation step
        self.concepts_model = get_model(
            config.model,
            config=GenerateConfig(max_tokens=config.max_tokens_concepts),
        )
        self.details_model = get_model(
            config.model,
            config=GenerateConfig(max_tokens=config.max_tokens_details),
        )

    async def _generate(self, prompt: str, model_type: str) -> str:
        """Make a rate-limited API call."""
        async with self.semaphore:
            model = self.concepts_model if model_type == "concepts" else self.details_model
            response = await model.generate(input=prompt)
            if not response.message:
                raise RuntimeError("Model returned no message")
            if response.message.text is None:
                raise RuntimeError("Model returned no text in message")
            return response.message.text

    async def generate_concepts(self, n_concepts: int) -> list[dict]:
        """Step 1: Generate high-level scenario concepts."""
        logger.info(f"Generating {n_concepts} scenario concepts...")

        prompt = render_prompt("scenario_concepts.jinja", subdirectory="generation", n_concepts=n_concepts)
        response = await self._generate(prompt, "concepts")

        result = extract_json(response)
        if not isinstance(result, list):
            raise ValueError(f"Expected list of concepts, got {type(result).__name__}")
        concepts: list[dict] = result
        logger.info(f"Generated {len(concepts)} concepts")
        return concepts

    async def expand_concept(self, concept: dict) -> dict:
        """Step 2: Expand a single concept into detailed profile."""
        logger.info(f"Expanding concept '{concept['id']}'...")

        prompt = render_prompt("scenario_details.jinja", subdirectory="generation", concept=concept)
        response = await self._generate(prompt, "details")

        result = extract_json(response)
        if not isinstance(result, dict):
            raise ValueError(f"Expected dict for scenario, got {type(result).__name__}")
        scenario: dict = result
        # Preserve the original concept for reference
        scenario["concept"] = concept
        logger.info(
            f"Expanded '{concept['id']}' -> '{scenario.get('company_name', 'unknown')}'"
        )
        return scenario

    async def generate_all(self, n_concepts: int) -> dict:
        """Generate all scenarios using two-step process."""
        # Step 1: Generate concepts
        concepts = await self.generate_concepts(n_concepts)

        # Step 2: Expand each concept in parallel
        logger.info(f"Expanding {len(concepts)} concepts in parallel...")

        tasks = [self.expand_concept(concept) for concept in concepts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle results and errors
        scenarios = []
        errors = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                errors.append({"concept_id": concepts[i]["id"], "error": str(result)})
                logger.error(f"Failed to expand '{concepts[i]['id']}': {result}")
            else:
                scenarios.append(result)

        # Summary logging for data completeness
        succeeded = len(concepts) - len(errors)
        logger.info(
            f"Generated {len(scenarios)} detailed scenarios from "
            f"{succeeded}/{len(concepts)} concepts"
        )
        if errors:
            logger.warning(
                f"DATA COMPLETENESS: {len(errors)}/{len(concepts)} concept expansions "
                f"failed. Results contain {len(scenarios)} of {len(concepts)} expected "
                f"scenarios."
            )

        return {
            "scenarios": scenarios,
            "concepts": concepts,
            "errors": errors,
            "metadata": {
                "n_concepts": n_concepts,
                "n_scenarios": len(scenarios),
                "model": self.config.model,
            },
        }


async def main():
    config = ScenarioGeneratorConfig()

    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    generator = ScenarioGenerator(config)

    result = await generator.generate_all(n_concepts=config.n_scenarios)

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Saved {len(result['scenarios'])} scenarios to {output_path}")

    print("\n=== Generation Summary ===")
    print(f"Concepts: {len(result['concepts'])}")
    print(f"Scenarios: {len(result['scenarios'])}")
    print(f"Errors: {len(result['errors'])}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
