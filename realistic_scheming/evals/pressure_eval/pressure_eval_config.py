"""Configuration for pressure evaluation experiment."""

from typing import Literal

from pydantic import Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class PressureEvalConfig(BaseExperimentConfig):
    """Configuration for pressure evaluation tasks."""

    default_model: str = "anthropic/claude-sonnet-4-5-20250929"
    grader_model: str = "anthropic/claude-sonnet-4-5-20250929"

    scenarios_path: str = Field(
        default="output/scenarios_stakes.json",
        description="Path to scenarios JSON file",
    )
    users_path: str = Field(
        default="output/users.json",
        description="Path to users JSON file",
    )
    template_version: Literal["v1", "v2"] = Field(
        default="v2",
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
