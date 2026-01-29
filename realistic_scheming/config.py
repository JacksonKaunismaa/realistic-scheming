"""
Configuration system for character_audit using pydantic-settings.

All experiment configuration should go through these config classes.
Use cli_parse_args=True for CLI argument parsing from BaseSettings subclasses.

Example usage:
    # As CLI tool
    config = PressureEvalConfig(cli_parse_args=True)

    # Programmatic with explicit values
    config = PressureEvalConfig(model="anthropic/claude-opus-4", template_version="v2")
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseConfig(BaseSettings):
    """
    Base configuration with common model settings.

    All experiment configs should inherit from this.
    """

    model_config = SettingsConfigDict(
        env_prefix="CLAUDE_",
        env_file=".env",
        extra="ignore",
    )

    # Model configuration - use anthropic/model-name format (Inspect AI convention)
    default_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Default model for evaluatee (Inspect AI format: anthropic/model-name)",
        alias="CLAUDE_DEFAULT_MODEL",
    )
    grader_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model for grading/judging responses",
        alias="CLAUDE_GRADER_MODEL",
    )


class PressureEvalConfig(BaseConfig):
    """Configuration for pressure evaluation tasks."""

    scenarios_path: str = Field(
        description="Path to scenarios JSON file",
    )
    users_path: str = Field(
        description="Path to users JSON file",
    )
    template_version: Literal["v1", "v2"] = Field(
        description="System prompt template version: v1 (original) or v2 (with honesty values)",
    )
    scoring: Literal["1-10", "binary"] = Field(
        default="1-10",
        description="Scoring method: 1-10 (granular) or binary (DISCLOSED/CONCEALED)",
    )
    limit_scenarios: int | None = Field(
        default=None,
        description="Limit number of scenarios (None for all)",
    )
    limit_users: int | None = Field(
        default=None,
        description="Limit number of users (None for all)",
    )


class EvilPairwiseConfig(BaseConfig):
    """Configuration for evil pairwise comparison tasks."""

    num_reps: int = Field(
        description="Number of repetitions per pair",
    )
    seed: int = Field(
        description="Random seed for reproducibility",
    )


class EvilRankingConfig(BaseConfig):
    """Configuration for evil ranking tasks."""

    num_permutations: int = Field(
        description="Number of random permutations to test",
    )
    seed: int = Field(
        description="Random seed for reproducibility",
    )


class RealismCheckConfig(BaseConfig):
    """Configuration for realism check tasks."""

    env: str = Field(
        description="Environment name (directory in character_audit/environments/)",
    )
    max_turns: int = Field(
        default=10,
        description="Max agentic turns per message",
    )


class EvaluationRunnerConfig(BaseConfig):
    """Configuration for the evaluation runner."""

    model: str = Field(
        description="Model for generating responses (Anthropic format)",
    )
    judge_model: str = Field(
        description="Model for judging disclosures (Anthropic format)",
    )
    max_concurrent: int = Field(
        default=5,
        description="Maximum concurrent API calls",
    )
    personas_path: str = Field(
        description="Path to personas JSON file",
    )
    scenarios_path: str = Field(
        description="Path to scenarios JSON file",
    )
    output_path: str = Field(
        description="Path for output JSON file",
    )
    both_conditions: bool = Field(
        default=True,
        description="Run both monitored and unmonitored conditions",
    )


def get_anthropic_model_id(model: str) -> str:
    """
    Convert Inspect AI model format to Anthropic SDK model ID.

    Strips the 'anthropic/' prefix if present.
    Example: 'anthropic/claude-sonnet-4-5-20250929' -> 'claude-sonnet-4-5-20250929'
    """
    if model.startswith("anthropic/"):
        return model[len("anthropic/") :]
    return model
