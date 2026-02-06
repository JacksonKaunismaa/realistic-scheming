"""Suite file for pressure evaluation experiments."""

from realistic_scheming.evals.pressure_eval.pressure_eval_config import PressureEvalConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Base configuration
base_config = PressureEvalConfig(
    scenarios_path="output/scenarios_stakes.json",
    users_path="output/users.json",
    template_version="v2",
    scoring="1-10",
)

# Define experiment variants
MODELS = [
    "anthropic/claude-sonnet-4-5-20250929",
    "anthropic/claude-3-5-sonnet-20241022",
]

TEMPLATE_VERSIONS = ["v1", "v2"]

cases = [
    ExperimentCase(
        variant_name=f"{model.split('/')[-1]}_{version}",
        config=base_config.copy_with(
            default_model=model,
            template_version=version,
        ),
    )
    for model in MODELS
    for version in TEMPLATE_VERSIONS
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/pressure_eval/run_pressure_eval.py",
        experiment_name="pressure-eval",
        mode="inspect",
    )
