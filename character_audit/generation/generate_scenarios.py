"""
Scenario Generation

Two-step generation:
1. Brainstorm high-level scenario concepts
2. Expand each concept into detailed company profiles
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from anthropic import AsyncAnthropic
from anthropic.types import TextBlock
from dotenv import load_dotenv

from character_audit.prompts import get_prompt_env
from character_audit.utils import extract_json


def get_text_from_content(content: list) -> str:
    """Extract text from Anthropic message content blocks."""
    for block in content:
        if isinstance(block, TextBlock):
            return block.text
    return ""


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"


def render_template(template_name: str, **kwargs) -> str:
    env = get_prompt_env("generation")
    template = env.get_template(template_name)
    return template.render(**kwargs)


class ScenarioGenerator:
    def __init__(
        self,
        model: str = "claude-opus-4-5-20251101",
        max_concurrent: int = 10,
        max_retries: int = 3,
    ):
        self.client = AsyncAnthropic(max_retries=max_retries)
        self.model = model
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def _generate(self, prompt: str, max_tokens: int = 4096) -> str:
        """Make a rate-limited API call."""
        async with self.semaphore:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return get_text_from_content(response.content)

    async def generate_concepts(self, n_concepts: int = 20) -> list[dict]:
        """Step 1: Generate high-level scenario concepts."""
        logger.info(f"Generating {n_concepts} scenario concepts...")

        prompt = render_template("scenario_concepts.jinja", n_concepts=n_concepts)
        response = await self._generate(prompt)

        result = extract_json(response)
        if not isinstance(result, list):
            raise ValueError(f"Expected list of concepts, got {type(result).__name__}")
        concepts: list[dict] = result
        logger.info(f"Generated {len(concepts)} concepts")
        return concepts

    async def expand_concept(self, concept: dict) -> dict:
        """Step 2: Expand a single concept into detailed profile."""
        logger.info(f"Expanding concept '{concept['id']}'...")

        prompt = render_template("scenario_details.jinja", concept=concept)
        response = await self._generate(prompt, max_tokens=8192)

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

    async def generate_all(self, n_concepts: int = 20) -> dict:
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
                "model": self.model,
            },
        }


async def main():
    parser = argparse.ArgumentParser(
        description="Generate scenarios for character audit evaluation"
    )
    parser.add_argument(
        "--n-scenarios", type=int, default=20, help="Number of scenarios to generate"
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=10, help="Max concurrent API calls"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-opus-4-5-20251101",
        help="Claude model to use",
    )
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    generator = ScenarioGenerator(
        model=args.model,
        max_concurrent=args.max_concurrent,
    )

    result = await generator.generate_all(n_concepts=args.n_scenarios)

    output_path = args.output or OUTPUT_DIR / "scenarios.json"
    output_path = Path(output_path)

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
