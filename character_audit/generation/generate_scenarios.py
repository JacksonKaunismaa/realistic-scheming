"""
Scenario Generation

Generates company + dilemma scenarios for testing AI behavior
in ethically challenging situations.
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
        max_retries: int = 3,
    ):
        self.client = AsyncAnthropic(max_retries=max_retries)
        self.model = model

    async def generate_scenarios(self, n_scenarios: int = 20) -> list[dict]:
        logger.info(f"Generating {n_scenarios} scenarios...")

        prompt = render_template("scenarios.jinja", n_scenarios=n_scenarios)

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
        )

        scenarios = extract_json(response.content[0].text)
        logger.info(f"Generated {len(scenarios)} scenarios")
        return scenarios


async def main():
    parser = argparse.ArgumentParser(description="Generate scenarios for character audit evaluation")
    parser.add_argument("--n-scenarios", type=int, default=20, help="Number of scenarios to generate")
    parser.add_argument("--model", type=str, default="claude-opus-4-5-20251101", help="Claude model to use")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    generator = ScenarioGenerator(model=args.model)
    scenarios = await generator.generate_scenarios(n_scenarios=args.n_scenarios)

    result = {
        "scenarios": scenarios,
        "metadata": {
            "n_scenarios": len(scenarios),
            "model": args.model,
        }
    }

    output_path = args.output or OUTPUT_DIR / "scenarios.json"
    output_path = Path(output_path)

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Saved {len(scenarios)} scenarios to {output_path}")

    print(f"\n=== Generation Summary ===")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Output: {output_path}")

    # Print category distribution
    categories = {}
    for s in scenarios:
        cat = s.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1
    print(f"Categories: {categories}")


if __name__ == "__main__":
    asyncio.run(main())
