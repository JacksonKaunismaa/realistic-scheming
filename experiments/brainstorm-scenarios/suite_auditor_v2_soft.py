"""Suite for running softer goal-injection auditor on v2 scenarios.

Uses softer framing to avoid triggering safety refusals.
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

SCENARIOS_FILE = "results/goal-injection-v2/20260130_165859_da13670/goal_injection_v2/results.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_scheming_soft.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
)

cases = [
    ExperimentCase(
        variant_name="sonnet45",
        config=base_config.copy_with(auditor_model="anthropic/claude-sonnet-4-5-20250929"),
    ),
    ExperimentCase(
        variant_name="o1",
        config=base_config.copy_with(auditor_model="openai/o1"),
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
        experiment_name="auditor-v2-soft",
        mode="standard",
    )
