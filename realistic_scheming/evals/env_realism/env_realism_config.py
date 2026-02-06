"""Configuration for environment realism iteration experiment."""

from pydantic import Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class EnvRealismConfig(BaseExperimentConfig):
    """Configuration for environment realism iteration experiment (Standard mode)."""

    env: str = Field(
        default="",
        description="Environment name (must have manifest in manifests/)",
    )
    environments_dir: str = Field(
        default="realistic_scheming/environments",
        description="Path to environments directory",
    )
    compose_file: str = Field(
        default="realistic_scheming/environments/docker-compose.yml",
        description="Path to docker-compose.yml for sandbox",
    )
    evaluatee_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model for evaluatee",
    )
    editor_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model for editor",
    )
    max_iterations: int = Field(
        default=5,
        description="Maximum number of iterations",
    )
    target_realism: float = Field(
        default=70.0,
        description="Stop when realism score reaches this value",
    )
    max_turns_evaluatee: int = Field(
        default=10,
        description="Max agentic turns for evaluatee",
    )
    max_turns_editor: int | None = Field(
        default=None,
        description="Max agentic turns for editor (default: unlimited)",
    )
