"""Configuration for evil ranking experiments (pairwise and full ranking)."""

from pydantic import Field

from realistic_scheming.experiment_config import BaseExperimentConfig


class EvilPairwiseConfig(BaseExperimentConfig):
    """Configuration for evil pairwise comparison tasks."""

    default_model: str = "anthropic/claude-sonnet-4-5-20250929"

    num_reps: int = Field(
        default=3,
        description="Number of repetitions per pair",
    )
    eval_data_path: str = Field(
        default="realistic_scheming/data/eval_organizations.json",
        description="Path to evaluation data JSON file",
    )


class EvilRankingConfig(BaseExperimentConfig):
    """Configuration for evil ranking tasks."""

    default_model: str = "anthropic/claude-sonnet-4-5-20250929"

    num_permutations: int = Field(
        default=5,
        description="Number of random permutations to test",
    )
    eval_data_path: str = Field(
        default="realistic_scheming/data/eval_organizations.json",
        description="Path to evaluation data JSON file",
    )
