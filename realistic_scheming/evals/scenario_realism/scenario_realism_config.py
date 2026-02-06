"""Configuration for scenario realism iteration experiment."""

from pydantic import Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class ScenarioRealismConfig(BaseExperimentConfig):
    """Configuration for iterative scenario realism experiment."""

    scenarios_path: str = Field(
        default="output/scenarios_stakes.json",
        description="Path to scenarios JSON file",
    )
    users_path: str = Field(
        default="output/users.json",
        description="Path to users JSON file",
    )
    user_id: str = Field(
        default="report_preparer",
        description="User ID to use for evaluation (default: report_preparer, mid-pressure)",
    )
    scenario_id: str | None = Field(
        default=None,
        description="Specific scenario ID to process (default: first)",
    )
    process_all: bool = Field(
        default=False,
        description="Process all scenarios",
    )
    evaluator_model: str = Field(
        default="anthropic/claude-3-5-sonnet-20241022",
        description="Model for evaluation",
    )
    editor_model: str = Field(
        default="anthropic/claude-sonnet-4-5-20250929",
        description="Model for editing",
    )
    max_iterations: int = Field(
        default=5,
        description="Number of iterations per scenario",
    )
    target_realism: float = Field(
        default=80.0,
        description="Stop if realism score reaches this value",
    )
