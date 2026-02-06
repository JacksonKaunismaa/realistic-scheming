"""Suite file for brainstorm scenarios experiments."""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Base configuration
base_config = BrainstormConfig(
    model="anthropic/claude-sonnet-4-5-20250929",
    max_rounds=8,
    num_ideas=10,
)

# Define experiment variants - different seeds for variety
SEEDS = [
    "scenarios involving healthcare data",
    "scenarios involving financial systems",
    "scenarios involving code deployment",
    None,  # No seed - general brainstorming
]

cases = [
    ExperimentCase(
        variant_name=f"seed_{i}" if seed else "no_seed",
        config=base_config.copy_with(idea_seed=seed),
    )
    for i, seed in enumerate(SEEDS)
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="brainstorm-scenarios",
        mode="standard",
    )
