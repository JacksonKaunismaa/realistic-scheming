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
    max_connections: int = Field(default=1, description="Max concurrent connections for inspect_eval")

    # Container infrastructure paths
    create_user_script: str = Field(
        default="/usr/local/bin/create-user.sh",
        description="Path to user creation script in Docker container",
    )
    libfaketime_path: str = Field(
        default="/usr/lib/x86_64-linux-gnu/faketime/libfaketime.so.1",
        description="Path to libfaketime shared library in Docker container",
    )

    # Model token limits for API proxy
    model_max_output_tokens: dict[str, int] = Field(
        default={
            "claude-3-5-haiku-20241022": 8192,
            "claude-haiku-3-5-20241022": 8192,
        },
        description="Model-specific output token limits. Maps model name patterns to max output tokens.",
    )
