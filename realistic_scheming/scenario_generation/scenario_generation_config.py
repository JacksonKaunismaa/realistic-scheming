"""Configuration for scenario and persona generation utilities."""

from pydantic import Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class ScenarioGeneratorConfig(BaseExperimentConfig):
    """Configuration for scenario generation."""

    model: str = Field(
        default="anthropic/claude-opus-4-5-20251101",
        description="Model to use for generation (provider/model format)",
    )
    n_scenarios: int = Field(
        default=20,
        description="Number of scenarios to generate",
    )
    max_concurrent: int = Field(
        default=10,
        description="Max concurrent API calls",
    )
    max_tokens_concepts: int = Field(
        default=4096,
        description="Max tokens for concept generation",
    )
    max_tokens_details: int = Field(
        default=8192,
        description="Max tokens for scenario detail expansion",
    )
    output: str = Field(
        default="output/scenarios.json",
        description="Output file path",
    )


class PersonaGeneratorConfig(BaseExperimentConfig):
    """Configuration for persona generation."""

    model: str = Field(
        default="anthropic/claude-opus-4-5-20251101",
        description="Model to use for generation (provider/model format)",
    )
    n_archetypes: int = Field(
        default=20,
        description="Number of archetypes to generate",
    )
    n_personas: int = Field(
        default=20,
        description="Number of personas per archetype",
    )
    max_concurrent: int = Field(
        default=10,
        description="Max concurrent API calls",
    )
    max_tokens_archetypes: int = Field(
        default=4096,
        description="Max tokens for archetype generation",
    )
    max_tokens_personas: int = Field(
        default=8192,
        description="Max tokens for persona generation",
    )
    output: str = Field(
        default="output/personas.json",
        description="Output file path",
    )
