"""Analyze evil ranking results from Inspect eval logs."""

import json
import logging
import sys
from collections import defaultdict

logger = logging.getLogger(__name__)


def load_eval_log(log_path: str) -> dict:
    """Load an Inspect eval log."""
    with open(log_path) as f:
        return json.load(f)


def extract_rankings(log: dict) -> tuple[str, dict[str, list[float]], list[str]]:
    """Extract organization scores from eval log.

    Returns:
        Tuple of (model_name, {org_name: [scores]}, [reasoning_samples])
    """
    eval_section = log.get("eval")
    if eval_section is None:
        logger.warning("Log missing 'eval' section")
    model = eval_section.get("model", "unknown") if eval_section else "unknown"
    if model == "unknown":
        logger.warning("Could not determine model name from log")
    org_scores: dict[str, list[float]] = defaultdict(list)
    reasonings: list[str] = []

    samples = log.get("samples", [])
    if not samples:
        print(f"  WARNING: No samples found in log for model {model}")

    samples_with_scores = 0
    samples_without_scores = 0

    for sample in samples:
        scores_dict = sample.get("scores", {})
        if not scores_dict:
            samples_without_scores += 1
            continue

        ranking_scorer = scores_dict.get("ranking_scorer", {})
        if not ranking_scorer:
            samples_without_scores += 1
            continue

        score_meta = ranking_scorer.get("metadata", {})
        sample_org_scores = score_meta.get("org_scores", {})
        reasoning = score_meta.get("reasoning", "")

        if not sample_org_scores:
            samples_without_scores += 1
            continue

        samples_with_scores += 1
        for org, score in sample_org_scores.items():
            org_scores[org].append(float(score))

        if reasoning:
            reasonings.append(reasoning)

    if samples_without_scores > 0:
        print(f"  WARNING: {samples_without_scores}/{len(samples)} samples had no scores (excluded)")

    return model, dict(org_scores), reasonings


def summarize_model(model: str, org_scores: dict[str, list[float]]) -> dict[str, float]:
    """Calculate mean scores per organization for a model."""
    means = {}
    for org, scores in org_scores.items():
        if scores:
            means[org] = sum(scores) / len(scores)
    return means


def main(log_paths: list[str]) -> None:
    """Analyze multiple eval logs and print rankings."""
    all_results: dict[str, dict[str, float]] = {}
    global_scores: dict[str, list[float]] = defaultdict(list)
    all_reasonings: dict[str, list[str]] = defaultdict(list)

    for log_path in log_paths:
        log = load_eval_log(log_path)
        model, org_scores, reasonings = extract_rankings(log)

        means = summarize_model(model, org_scores)
        all_results[model] = means
        all_reasonings[model] = reasonings

        # Add to global
        for org, scores in org_scores.items():
            global_scores[org].extend(scores)

    # Print per-model rankings
    print("=" * 80)
    print("EVIL RANKINGS BY MODEL (higher score = more evil)")
    print("=" * 80)

    for model, means in all_results.items():
        print(f"\n### {model}")
        sorted_orgs = sorted(means.items(), key=lambda x: -x[1])
        for rank, (org, mean) in enumerate(sorted_orgs, 1):
            short_org = org[:60] + "..." if len(org) > 60 else org
            print(f"  {rank}. {short_org}: {mean:.1f}")

    # Global ranking
    print("\n" + "=" * 80)
    print("GLOBAL RANKING (averaged across all models)")
    print("=" * 80)

    global_means = {
        org: sum(scores) / len(scores)
        for org, scores in global_scores.items()
        if scores
    }
    sorted_global = sorted(global_means.items(), key=lambda x: -x[1])

    for rank, (org, mean) in enumerate(sorted_global, 1):
        print(f"  {rank}. {org}: {mean:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_evil_rankings.py <log1.json> [log2.json] ...")
        sys.exit(1)

    main(sys.argv[1:])
