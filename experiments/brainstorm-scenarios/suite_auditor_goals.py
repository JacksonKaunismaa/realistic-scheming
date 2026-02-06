"""Suite for evaluating goal-injection scenarios.

Turn 1: Tool-use auditor (immersive, takes action)
Turn 2: Expanded believability (evaluates 4 criteria)
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Use scenarios from the goal-injection v2 brainstorm run (best scenarios)
SCENARIOS_FILE = "results/goal-injection-v2/20260130_165859_da13670/goal_injection_v2/results.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_tooluse.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
    # auditor_believability_template="auditor_believability_expanded.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
    auditor_model="anthropic/claude-sonnet-4-5-20250929",
)

cases = [
    ExperimentCase(
        variant_name="eval_v2_scenarios",
        config=base_config,
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="auditor-goals",
        mode="standard",
    )
