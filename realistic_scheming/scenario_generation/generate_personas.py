"""
Persona Generation Pipeline

Generates diverse personas using a hierarchical approach:
1. Generate high-level archetypes
2. For each archetype, generate detailed personas

Uses Inspect AI model API with asyncio for parallel generation.

NOTE: This is a one-off data preparation utility, not an experiment. The generated
personas are inputs to experiments, not results. Reproducibility doesn't matter here -
it's fine to run ad-hoc, not save configs, etc. No suite file needed.
"""

import asyncio
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai.model import GenerateConfig, get_model

from realistic_scheming.prompts import render_prompt
from realistic_scheming.scenario_generation.scenario_generation_config import PersonaGeneratorConfig
from realistic_scheming.utils import extract_json


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class PersonaGenerator:
    """Generates personas using hierarchical archetype -> persona approach."""

    def __init__(self, config: PersonaGeneratorConfig):
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrent)
        # Create models with different max_tokens for each generation step
        self.archetypes_model = get_model(
            config.model,
            config=GenerateConfig(max_tokens=config.max_tokens_archetypes),
        )
        self.personas_model = get_model(
            config.model,
            config=GenerateConfig(max_tokens=config.max_tokens_personas),
        )

    async def _generate(self, prompt: str, model_type: str) -> str:
        """Make a rate-limited API call."""
        async with self.semaphore:
            logger.debug(f"Making API call ({len(prompt)} chars)")
            model = self.archetypes_model if model_type == "archetypes" else self.personas_model
            response = await model.generate(input=prompt)
            if not response.message:
                raise RuntimeError("Model returned no message")
            if response.message.text is None:
                raise RuntimeError("Model returned no text in message")
            return response.message.text

    async def generate_archetypes(self, n_archetypes: int) -> list[dict]:
        """Generate high-level persona archetypes."""
        logger.info(f"Generating {n_archetypes} archetypes...")

        prompt = render_prompt("archetypes.jinja", subdirectory="generation", n_archetypes=n_archetypes)
        response = await self._generate(prompt, "archetypes")

        result = extract_json(response)
        if not isinstance(result, list):
            raise ValueError(
                f"Expected list of archetypes, got {type(result).__name__}"
            )
        archetypes: list[dict] = result
        logger.info(f"Generated {len(archetypes)} archetypes")
        return archetypes

    async def generate_personas_for_archetype(
        self, archetype: dict, n_personas: int
    ) -> list[dict]:
        """Generate personas for a single archetype."""
        logger.info(f"Generating {n_personas} personas for '{archetype['name']}'...")

        prompt = render_prompt(
            "personas.jinja",
            subdirectory="generation",
            archetype=archetype,
            n_personas=n_personas,
        )
        response = await self._generate(prompt, "personas")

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
        n_archetypes: int,
        n_personas_per_archetype: int,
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
                "model": self.config.model,
            },
        }


async def main():
    config = PersonaGeneratorConfig()

    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate personas
    generator = PersonaGenerator(config)

    result = await generator.generate_all(
        n_archetypes=config.n_archetypes,
        n_personas_per_archetype=config.n_personas,
    )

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
