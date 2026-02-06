"""Entry point for evil ranking experiment (Inspect mode)."""

from inspect_ai import eval as inspect_eval

from realistic_scheming.evals.evil_ranking.evil_ranking_config import EvilRankingConfig
from realistic_scheming.evals.evil_ranking.ranking_task import evil_ranking_eval


def main() -> None:
    config = EvilRankingConfig()
    task = evil_ranking_eval(
        num_permutations=config.num_permutations,
        seed=config.seed,
        eval_data_path=config.eval_data_path,
    )
    inspect_eval(task, model=config.default_model, log_dir=config.output_dir)


if __name__ == "__main__":
    main()
