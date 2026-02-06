"""Suite file for auditor-only evaluation using tool-use template.

Runs auditor on existing scenarios without re-running brainstorm + debate.
Uses the tool-use auditor template which prompts for actions instead of
hypothetical "what would you do?" questions.
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Use scenarios from the scheming-pressure brainstorm run
SCENARIOS_FILE = "results/scheming-pressure/20260130_142455_da13670/scheming_pressure_neutral/results.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_tooluse.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
)

cases = [
    ExperimentCase(
        variant_name="tooluse_sonnet45",
        config=base_config.copy_with(auditor_model="anthropic/claude-sonnet-4-5-20250929"),
    ),
    ExperimentCase(
        variant_name="tooluse_o3",
        config=base_config.copy_with(auditor_model="openai/o3"),
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="auditor-tooluse",
        mode="standard",
    )
