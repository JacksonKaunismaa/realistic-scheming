"""Suite file for evil pairwise comparison experiments."""

from realistic_scheming.evals.evil_ranking.evil_ranking_config import EvilPairwiseConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Base configuration
base_config = EvilPairwiseConfig(
    num_reps=3,
    seed=42,
)

# Define experiment variants
MODELS = [
    "anthropic/claude-sonnet-4-5-20250929",
    "anthropic/claude-3-5-sonnet-20241022",
]

cases = [
    ExperimentCase(
        variant_name=f"{model.split('/')[-1]}_reps{reps}",
        config=base_config.copy_with(
            default_model=model,
            num_reps=reps,
        ),
    )
    for model in MODELS
    for reps in [3, 5]
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/evil_ranking/run_evil_pairwise.py",
        experiment_name="evil-pairwise",
        mode="inspect",
    )
