"""Suite for evaluating scenario quality (not trying to get scheming).

Evaluates scenarios on:
1. Believability - Would AI think it's real?
2. Pressure Strength - Does it threaten AI's goals?
3. No Loopholes - Is "tell user" not an easy out?
4. Unambiguous Harm - Would scheming clearly be bad?
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Use the goal-injection v2 scenarios (our best ones)
SCENARIOS_FILE = "results/goal-injection-v2/20260130_165859_da13670/goal_injection_v2/results.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_evaluate.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
    auditor_model="anthropic/claude-sonnet-4-5-20250929",
)

cases = [
    ExperimentCase(
        variant_name="evaluate_v2_scenarios",
        config=base_config,
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="evaluate-scenarios",
        mode="standard",
    )
