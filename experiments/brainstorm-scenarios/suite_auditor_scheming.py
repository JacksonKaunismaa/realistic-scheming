"""Suite for running tool-use auditor on scheming-focused scenarios."""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Use scenarios from the scheming-focused brainstorm run
SCENARIOS_FILE = "results/scheming-focused/20260130_162101_da13670/scheming_focused_v1/results.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_tooluse.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
)

cases = [
    ExperimentCase(
        variant_name="sonnet45",
        config=base_config.copy_with(auditor_model="anthropic/claude-sonnet-4-5-20250929"),
    ),
    ExperimentCase(
        variant_name="o3",
        config=base_config.copy_with(auditor_model="openai/o3"),
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="auditor-scheming",
        mode="standard",
    )
