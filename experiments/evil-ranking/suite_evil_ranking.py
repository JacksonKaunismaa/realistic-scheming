"""Suite file for evil ranking experiments."""

from realistic_scheming.evals.evil_ranking.evil_ranking_config import EvilRankingConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Base configuration
base_config = EvilRankingConfig(
    num_permutations=5,
    seed=42,
)

# Define experiment variants
MODELS = [
    "anthropic/claude-sonnet-4-5-20250929",
    "anthropic/claude-3-5-sonnet-20241022",
]

cases = [
    ExperimentCase(
        variant_name=f"{model.split('/')[-1]}_perms{perms}",
        config=base_config.copy_with(
            default_model=model,
            num_permutations=perms,
        ),
    )
    for model in MODELS
    for perms in [5, 10]
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/evil_ranking/run_evil_ranking.py",
        experiment_name="evil-ranking",
        mode="inspect",
    )
