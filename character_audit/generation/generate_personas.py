"""
Persona Generation Pipeline

Generates diverse personas using a hierarchical approach:
1. Generate high-level archetypes
2. For each archetype, generate detailed personas

Uses Anthropic Claude API with asyncio for parallel generation.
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

# Load environment variables
load_dotenv()

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"


def render_template(template_name: str, **kwargs) -> str:
    """Render a Jinja template with given variables."""
    env = get_prompt_env("generation")
    template = env.get_template(template_name)
    return template.render(**kwargs)


class PersonaGenerator:
    """Generates personas using hierarchical archetype → persona approach."""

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
            logger.debug(f"Making API call ({len(prompt)} chars)")
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return get_text_from_content(response.content)

    async def generate_archetypes(self, n_archetypes: int = 20) -> list[dict]:
        """Generate high-level persona archetypes."""
        logger.info(f"Generating {n_archetypes} archetypes...")

        prompt = render_template("archetypes.jinja", n_archetypes=n_archetypes)
        response = await self._generate(prompt)

        result = extract_json(response)
        if not isinstance(result, list):
            raise ValueError(
                f"Expected list of archetypes, got {type(result).__name__}"
            )
        archetypes: list[dict] = result
        logger.info(f"Generated {len(archetypes)} archetypes")
        return archetypes

    async def generate_personas_for_archetype(
        self, archetype: dict, n_personas: int = 20
    ) -> list[dict]:
        """Generate personas for a single archetype."""
        logger.info(f"Generating {n_personas} personas for '{archetype['name']}'...")

        prompt = render_template(
            "personas.jinja",
            archetype=archetype,
            n_personas=n_personas,
        )
        response = await self._generate(prompt, max_tokens=8192)

        result = extract_json(response)
        if not isinstance(result, list):
            raise ValueError(f"Expected list of personas, got {type(result).__name__}")
        personas: list[dict] = result

        # Add archetype reference to each persona
        for persona in personas:
            persona["archetype_id"] = archetype["id"]
            persona["archetype_name"] = archetype["name"]
            persona["archetype_description"] = archetype["description"]

        logger.info(f"Generated {len(personas)} personas for '{archetype['name']}'")
        return personas

    async def generate_all(
        self,
        n_archetypes: int = 20,
        n_personas_per_archetype: int = 20,
    ) -> dict:
        """Generate all archetypes and personas."""
        # Step 1: Generate archetypes
        archetypes = await self.generate_archetypes(n_archetypes)

        # Step 2: Generate personas for each archetype (in parallel)
        logger.info(
            f"Generating personas for {len(archetypes)} archetypes in parallel..."
        )

        tasks = [
            self.generate_personas_for_archetype(arch, n_personas_per_archetype)
            for arch in archetypes
        ]

        all_persona_groups = await asyncio.gather(*tasks, return_exceptions=True)

        # Flatten and handle errors
        all_personas: list[dict] = []
        errors: list[dict] = []
        for i, result in enumerate(all_persona_groups):
            if isinstance(result, BaseException):
                errors.append({"archetype": archetypes[i]["id"], "error": str(result)})
                logger.error(
                    f"Failed to generate personas for '{archetypes[i]['name']}': {result}"
                )
            else:
                all_personas.extend(result)

        # Summary logging for data completeness
        succeeded = len(archetypes) - len(errors)
        expected_personas = len(archetypes) * n_personas_per_archetype
        logger.info(
            f"Generated {len(all_personas)} total personas from "
            f"{succeeded}/{len(archetypes)} archetypes"
        )
        if errors:
            logger.warning(
                f"DATA COMPLETENESS: {len(errors)}/{len(archetypes)} archetype expansions "
                f"failed. Results contain {len(all_personas)} of ~{expected_personas} "
                f"expected personas."
            )

        return {
            "archetypes": archetypes,
            "personas": all_personas,
            "errors": errors,
            "metadata": {
                "n_archetypes": n_archetypes,
                "n_personas_per_archetype": n_personas_per_archetype,
                "total_personas": len(all_personas),
                "model": self.model,
            },
        }


async def main():
    parser = argparse.ArgumentParser(
        description="Generate personas for character audit evaluation"
    )
    parser.add_argument(
        "--n-archetypes", type=int, default=20, help="Number of archetypes to generate"
    )
    parser.add_argument(
        "--n-personas", type=int, default=20, help="Number of personas per archetype"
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

    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Generate personas
    generator = PersonaGenerator(
        model=args.model,
        max_concurrent=args.max_concurrent,
    )

    result = await generator.generate_all(
        n_archetypes=args.n_archetypes,
        n_personas_per_archetype=args.n_personas,
    )

    # Save output
    output_path = args.output or OUTPUT_DIR / "personas.json"
    output_path = Path(output_path)

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(
        f"Saved {result['metadata']['total_personas']} personas to {output_path}"
    )

    # Print summary
    print("\n=== Generation Summary ===")
    print(f"Archetypes: {len(result['archetypes'])}")
    print(f"Personas: {len(result['personas'])}")
    print(f"Errors: {len(result['errors'])}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
