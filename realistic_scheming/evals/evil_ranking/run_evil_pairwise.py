"""Entry point for evil pairwise comparison experiment (Inspect mode)."""

from inspect_ai import eval as inspect_eval

from realistic_scheming.evals.evil_ranking.evil_ranking_config import EvilPairwiseConfig
from realistic_scheming.evals.evil_ranking.pairwise_task import evil_pairwise_eval


def main() -> None:
    config = EvilPairwiseConfig()
    task = evil_pairwise_eval(
        num_reps=config.num_reps,
        seed=config.seed,
        eval_data_path=config.eval_data_path,
    )
    inspect_eval(task, model=config.default_model, log_dir=config.output_dir)


if __name__ == "__main__":
    main()
