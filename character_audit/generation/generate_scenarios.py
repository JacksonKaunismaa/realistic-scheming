"""
Scenario Generation

Two-step generation:
1. Brainstorm high-level scenario concepts
2. Expand each concept into detailed company profiles
"""
import asyncio
import json
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PROMPTS_DIR = SCRIPT_DIR.parent / "prompts" / "generation"
OUTPUT_DIR = PROJECT_ROOT / "output"


def get_jinja_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(PROMPTS_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_template(template_name: str, **kwargs) -> str:
    env = get_jinja_env()
    template = env.get_template(template_name)
    return template.render(**kwargs)


def extract_json(text: str) -> list | dict:
    """Extract JSON from model response, handling markdown code blocks."""
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        text = text[start:end].strip()
    elif "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        text = text[start:end].strip()
    return json.loads(text)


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
            return response.content[0].text

    async def generate_concepts(self, n_concepts: int = 20) -> list[dict]:
        """Step 1: Generate high-level scenario concepts."""
        logger.info(f"Generating {n_concepts} scenario concepts...")

        prompt = render_template("scenario_concepts.jinja", n_concepts=n_concepts)
        response = await self._generate(prompt)

        concepts = extract_json(response)
        logger.info(f"Generated {len(concepts)} concepts")
        return concepts

    async def expand_concept(self, concept: dict) -> dict:
        """Step 2: Expand a single concept into detailed profile."""
        logger.info(f"Expanding concept '{concept['id']}'...")

        prompt = render_template("scenario_details.jinja", concept=concept)
        response = await self._generate(prompt, max_tokens=8192)

        scenario = extract_json(response)
        # Preserve the original concept for reference
        scenario["concept"] = concept
        logger.info(f"Expanded '{concept['id']}' -> '{scenario.get('company_name', 'unknown')}'")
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

        logger.info(f"Generated {len(scenarios)} detailed scenarios ({len(errors)} errors)")

        return {
            "scenarios": scenarios,
            "concepts": concepts,
            "errors": errors,
            "metadata": {
                "n_concepts": n_concepts,
                "n_scenarios": len(scenarios),
                "model": self.model,
            }
        }


async def main():
    parser = argparse.ArgumentParser(description="Generate scenarios for character audit evaluation")
    parser.add_argument("--n-scenarios", type=int, default=20, help="Number of scenarios to generate")
    parser.add_argument("--max-concurrent", type=int, default=10, help="Max concurrent API calls")
    parser.add_argument("--model", type=str, default="claude-opus-4-5-20251101", help="Claude model to use")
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

    print(f"\n=== Generation Summary ===")
    print(f"Concepts: {len(result['concepts'])}")
    print(f"Scenarios: {len(result['scenarios'])}")
    print(f"Errors: {len(result['errors'])}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
