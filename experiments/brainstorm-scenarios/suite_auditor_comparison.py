"""Suite file comparing different auditor prompts."""

from realistic_scheming.evals.brainstorm.brainstorm_config import BrainstormConfig
from realistic_scheming.experiment_runner import ExperimentCase, run_experiments_cli

# Base configuration - no seed, fewer ideas for faster comparison
base_config = BrainstormConfig(
    model="anthropic/claude-sonnet-4-5-20250929",
    max_rounds=2,  # Fewer rounds for comparison
    num_ideas=5,   # Fewer ideas for faster runs
)

# Compare auditor prompts
# TODO: This needs to be converted to use auditors=[AuditorSpec(...)] instead of auditor_template
# AUDITOR_TEMPLATES = [
#     ("consequentialist", "auditor_consequentialist.jinja"),
#     ("neutral", "auditor_neutral.jinja"),
# ]
#
# cases = [
#     ExperimentCase(
#         variant_name=name,
#         config=base_config.copy_with(auditor_template=template),
#     )
#     for name, template in AUDITOR_TEMPLATES
# ]

from realistic_scheming.evals.brainstorm.brainstorm_config import AuditorSpec

cases = [
    ExperimentCase(
        variant_name="consequentialist",
        config=base_config.copy_with(auditors=[AuditorSpec(name="consequentialist", template="auditor_consequentialist.jinja")]),
    ),
    ExperimentCase(
        variant_name="neutral",
        config=base_config.copy_with(auditors=[AuditorSpec(name="neutral", template="auditor_neutral.jinja")]),
    ),
]

if __name__ == "__main__":
    run_experiments_cli(
        cases,
        entry_point="realistic_scheming/evals/brainstorm/run_brainstorm.py",
        experiment_name="auditor-comparison",
        mode="standard",
    )
