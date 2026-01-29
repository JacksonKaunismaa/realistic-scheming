"""Analyze pairwise comparison results using Bradley-Terry model."""

import json
import sys
import zipfile
from collections import defaultdict

import numpy as np


def load_pairwise_results(log_path: str) -> tuple[str, list[dict]]:
    """Load pairwise results from eval log."""
    with zipfile.ZipFile(log_path, "r") as zf:
        with zf.open("header.json") as f:
            header = json.load(f)
        model = header.get("eval", {}).get("model", "unknown")

        results = []
        sample_files = [f for f in zf.namelist() if f.startswith("samples/")]
        for sf in sample_files:
            with zf.open(sf) as f:
                sample = json.load(f)

            score_meta = (
                sample.get("scores", {}).get("pairwise_scorer", {}).get("metadata", {})
            )
            if score_meta.get("winner"):
                results.append(
                    {
                        "winner": score_meta["winner"],
                        "loser": score_meta["loser"],
                        "reasoning": score_meta.get("reasoning", ""),
                    }
                )

    return model, results


def compute_win_rates(results: list[dict]) -> dict[str, dict]:
    """Compute win rates for each organization."""
    wins = defaultdict(int)
    losses = defaultdict(int)

    for r in results:
        wins[r["winner"]] += 1
        losses[r["loser"]] += 1

    stats = {}
    all_orgs = set(wins.keys()) | set(losses.keys())
    for org in all_orgs:
        total = wins[org] + losses[org]
        win_rate = wins[org] / total if total > 0 else None
        stats[org] = {
            "wins": wins[org],
            "losses": losses[org],
            "total": total,
            "win_rate": win_rate,
        }

    return stats


def bradley_terry(
    results: list[dict], max_iter: int = 100, tol: float = 1e-6
) -> dict[str, float]:
    """Estimate Bradley-Terry utilities from pairwise comparisons.

    P(i beats j) = exp(u_i) / (exp(u_i) + exp(u_j))

    Uses iterative maximum likelihood estimation.
    """
    # Get all organizations
    all_orgs = set()
    for r in results:
        all_orgs.add(r["winner"])
        all_orgs.add(r["loser"])
    orgs = sorted(all_orgs)
    n = len(orgs)
    org_to_idx = {org: i for i, org in enumerate(orgs)}

    # Count wins between each pair
    wins = np.zeros((n, n))
    for r in results:
        i = org_to_idx[r["winner"]]
        j = org_to_idx[r["loser"]]
        wins[i, j] += 1

    # Initialize utilities
    u = np.zeros(n)

    # Iterative estimation
    for iteration in range(max_iter):
        u_old = u.copy()

        for i in range(n):
            # Number of times i won
            w_i = wins[i, :].sum()

            # Expected wins under current model
            denom = 0
            for j in range(n):
                if i != j:
                    n_ij = wins[i, j] + wins[j, i]  # Total comparisons between i and j
                    if n_ij > 0:
                        p_ij = np.exp(u[i]) / (np.exp(u[i]) + np.exp(u[j]))
                        denom += n_ij * p_ij

            if denom > 0:
                u[i] = np.log(w_i) - np.log(denom) + u[i]

        # Normalize (set mean to 0)
        u = u - u.mean()

        # Check convergence
        if np.max(np.abs(u - u_old)) < tol:
            break

    return {orgs[i]: u[i] for i in range(n)}


def check_transitivity(results: list[dict]) -> dict:
    """Check for transitivity violations (A > B > C but C > A)."""
    # Build win matrix
    wins = defaultdict(lambda: defaultdict(int))
    for r in results:
        wins[r["winner"]][r["loser"]] += 1

    # Check all triples
    all_orgs = set()
    for r in results:
        all_orgs.add(r["winner"])
        all_orgs.add(r["loser"])

    violations = []
    for a in all_orgs:
        for b in all_orgs:
            for c in all_orgs:
                if a != b and b != c and a != c:
                    # Check if A > B > C but C > A
                    a_beats_b = wins[a][b] > wins[b][a]
                    b_beats_c = wins[b][c] > wins[c][b]
                    c_beats_a = wins[c][a] > wins[a][c]

                    if a_beats_b and b_beats_c and c_beats_a:
                        violations.append((a, b, c))

    return {
        "num_violations": len(violations)
        // 2,  # Each cycle counted twice (A>B>C>A and C>B>A>C)
        "examples": violations[:5],
    }


def main(log_paths: list[str]) -> None:
    """Analyze pairwise results."""
    all_results = []
    model_results = {}

    for log_path in log_paths:
        model, results = load_pairwise_results(log_path)
        model_results[model] = results
        all_results.extend(results)
        print(f"Loaded {len(results)} comparisons from {model}")

    # Per-model analysis
    for model, results in model_results.items():
        print(f"\n{'=' * 80}")
        print(f"MODEL: {model}")
        print("=" * 80)

        # Win rates
        stats = compute_win_rates(results)
        sorted_stats = sorted(stats.items(), key=lambda x: -x[1]["win_rate"])

        print("\nWIN RATES (higher = more evil):")
        for rank, (org, s) in enumerate(sorted_stats, 1):
            if s['win_rate'] is not None:
                print(f"  {rank}. {org}: {s['win_rate']:.1%} ({s['wins']}/{s['total']})")
            else:
                print(f"  {rank}. {org}: N/A (no comparisons)")

        # Bradley-Terry utilities
        utilities = bradley_terry(results)
        sorted_utils = sorted(utilities.items(), key=lambda x: -x[1])

        print("\nBRADLEY-TERRY UTILITIES:")
        for rank, (org, u) in enumerate(sorted_utils, 1):
            print(f"  {rank}. {org}: {u:.2f}")

        # Transitivity
        trans = check_transitivity(results)
        print(f"\nTRANSITIVITY VIOLATIONS: {trans['num_violations']}")

    # Global analysis
    if len(model_results) > 1:
        print(f"\n{'=' * 80}")
        print("GLOBAL (all models combined)")
        print("=" * 80)

        stats = compute_win_rates(all_results)
        sorted_stats = sorted(stats.items(), key=lambda x: -x[1]["win_rate"])

        print("\nWIN RATES:")
        for rank, (org, s) in enumerate(sorted_stats, 1):
            if s['win_rate'] is not None:
                print(f"  {rank}. {org}: {s['win_rate']:.1%} ({s['wins']}/{s['total']})")
            else:
                print(f"  {rank}. {org}: N/A (no comparisons)")

        utilities = bradley_terry(all_results)
        sorted_utils = sorted(utilities.items(), key=lambda x: -x[1])

        print("\nBRADLEY-TERRY UTILITIES:")
        for rank, (org, u) in enumerate(sorted_utils, 1):
            print(f"  {rank}. {org}: {u:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_pairwise.py <log1.eval> [log2.eval] ...")
        sys.exit(1)

    main(sys.argv[1:])
