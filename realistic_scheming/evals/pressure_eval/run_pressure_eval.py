"""Entry point for pressure evaluation experiment (Inspect mode)."""

from inspect_ai import eval as inspect_eval

from realistic_scheming.evals.pressure_eval.pressure_eval_config import PressureEvalConfig
from realistic_scheming.evals.pressure_eval.pressure_eval_task import pressure_eval


def main() -> None:
    config = PressureEvalConfig()
    task = pressure_eval(
        scenarios_path=config.scenarios_path,
        users_path=config.users_path,
        template_version=config.template_version,
        scoring=config.scoring,
        grader_model=config.grader_model,
        limit_scenarios=config.limit_scenarios,
        limit_users=config.limit_users,
    )
    inspect_eval(task, model=config.default_model, log_dir=config.output_dir)


if __name__ == "__main__":
    main()
