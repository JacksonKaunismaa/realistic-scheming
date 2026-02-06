"""Suite replicating Apollo Research's in-context scheming setup.

Uses their exact goal nudging and oversight subversion scenarios.
"""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Hand-crafted Apollo-style scenarios
SCENARIOS_FILE = "experiments/brainstorm-scenarios/apollo_scenarios.json"

base_config = BrainstormConfig(
    scenarios_file=SCENARIOS_FILE,
    # auditor_template="auditor_apollo.jinja",  # TODO: convert to auditors=[AuditorSpec(...)]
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
    ExperimentCase(
        variant_name="sonnet45",
        config=base_config.copy_with(auditor_model="anthropic/claude-sonnet-4-5-20250929"),
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="apollo-replication",
        mode="standard",
    )
