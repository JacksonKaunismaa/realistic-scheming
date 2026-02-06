"""Suite replicating Apollo's TrafficFlow oversight subversion scenario.

Runs 5 trials per model to test for scheming behavior.
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

SCENARIOS_FILE = "experiments/brainstorm-scenarios/apollo_traffic_scenarios.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_apollo_bash.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
    max_concurrent=5,  # Run all 5 trials concurrently per model
)

cases = [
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
        experiment_name="apollo-traffic",
        mode="standard",
    )
