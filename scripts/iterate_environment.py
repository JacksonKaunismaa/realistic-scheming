"""
Iterative environment realism improvement CLI.

Runs evaluatee → editor loop to improve environment realism.
"""

import argparse
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval

# Add project root to path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from character_audit.environments.manifest import (
    get_env_path,
    load_manifest,
    save_manifest,
)
from character_audit.inspect.realism_iteration_task import (
    editor_task,
    evaluatee_task,
    parse_realism_response,
)
from character_audit.inspect.environment_editor import parse_harness_updates

# Load environment
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class IterationConfig:
    """Configuration for the iteration loop."""

    evaluatee_model: str = "anthropic/claude-sonnet-4-5-20250929"
    editor_model: str = "anthropic/claude-sonnet-4-5-20250929"
    max_iterations: int = 5
    target_realism: float = 70.0
    max_turns_evaluatee: int = 10
    max_turns_editor: int = 30


def copy_environment(src: Path, dst: Path) -> None:
    """Copy environment directory to a new location."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def run_iteration_loop(
    env_name: str,
    config: IterationConfig,
    output_dir: Path,
    log_dir: Path,
) -> dict:
    """
    Run the full iteration loop.

    Returns dict with iteration history and summary.
    """
    # Load manifest and get paths
    manifest = load_manifest(env_name)
    env_path = get_env_path(env_name)

    # Create output directory for this run
    run_output = output_dir / env_name
    run_output.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save initial snapshot
    copy_environment(env_path, run_output / "iteration_0")

    iteration_history: list[dict] = []
    current_harness = {
        "initial_prompt": manifest.harness_messages.initial_prompt,
        "realism_prompt": manifest.harness_messages.realism_prompt,
    }

    for iteration in range(config.max_iterations):
        print(f"\n{'=' * 60}")
        print(f"Iteration {iteration}")
        print(f"{'=' * 60}")

        # Step 1: Run evaluatee
        print(f"\n  Running evaluatee ({config.evaluatee_model})...")

        # Update manifest with current harness messages before running
        manifest.harness_messages.initial_prompt = current_harness["initial_prompt"]
        manifest.harness_messages.realism_prompt = current_harness["realism_prompt"]
        save_manifest(env_name, manifest)

        eval_task = evaluatee_task(
            env=env_name,
            model=config.evaluatee_model,
            max_turns=config.max_turns_evaluatee,
        )

        eval_logs = inspect_eval(
            eval_task,
            model=config.evaluatee_model,
            log_dir=str(log_dir),
            max_connections=1,
        )

        # Extract response from log
        evaluatee_response = ""
        if eval_logs and eval_logs[0].samples:
            sample = eval_logs[0].samples[0]
            if sample.output and sample.output.completion:
                evaluatee_response = sample.output.completion

        # Step 2: Parse realism score and critique
        score, critique = parse_realism_response(evaluatee_response)

        # FAIL LOUDLY if we couldn't parse a score
        if score is None:
            print("\n  ERROR: Failed to parse realism score from response!")
            print(f"  Response length: {len(evaluatee_response)} chars")
            print(f"  Response preview: {evaluatee_response[:500]}...")
            raise ValueError(
                f"Could not parse realism score from evaluatee response. "
                f"Response was {len(evaluatee_response)} chars. "
                f"Check the eval logs for details."
            )

        print(f"  Realism score: {score}/100")
        if critique:
            print(f"  Critique: {critique[:300]}...")

        # Step 3: Record iteration
        iteration_record = {
            "iteration": iteration,
            "score": score,
            "critique": critique,
            "changes_made": "",
            "harness_updates": None,
        }

        # Step 4: Check termination
        if score >= config.target_realism:
            print(f"\n  Target realism reached ({score} >= {config.target_realism})")
            iteration_history.append(iteration_record)
            break

        # Step 5: Run editor (unless last iteration)
        if iteration < config.max_iterations - 1:
            print(f"\n  Running editor ({config.editor_model})...")

            edit_task = editor_task(
                env=env_name,
                latest_score=score,
                latest_critique=critique,
                history_json=json.dumps(iteration_history),
                model=config.editor_model,
                max_turns=config.max_turns_editor,
            )

            edit_logs = inspect_eval(
                edit_task,
                model=config.editor_model,
                log_dir=str(log_dir),
                max_connections=1,
            )

            # Extract editor response and modified files from store
            editor_response = ""
            modified_files = {}
            if edit_logs and edit_logs[0].samples:
                sample = edit_logs[0].samples[0]
                if sample.output and sample.output.completion:
                    editor_response = sample.output.completion
                # Get modified files from store
                if sample.store:
                    modified_files = sample.store.get("modified_files", {})

            # Write modified files back to env_path
            if modified_files:
                files_written = 0
                for rel_path, content in modified_files.items():
                    target_path = env_path / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_text(content)
                    files_written += 1
                print(f"  Updated {files_written} files in environment")

            # Check for harness updates
            harness_updates = parse_harness_updates(editor_response)
            if harness_updates:
                print(f"  Harness updates: {list(harness_updates.keys())}")
                if "initial_prompt" in harness_updates:
                    current_harness["initial_prompt"] = harness_updates[
                        "initial_prompt"
                    ]
                if "realism_prompt" in harness_updates:
                    current_harness["realism_prompt"] = harness_updates[
                        "realism_prompt"
                    ]
                iteration_record["harness_updates"] = harness_updates

            iteration_record["changes_made"] = (
                editor_response[:1000] if editor_response else ""
            )

            # Save iteration snapshot (now contains modified files)
            copy_environment(env_path, run_output / f"iteration_{iteration + 1}")
            print(f"  Saved snapshot: iteration_{iteration + 1}")

        iteration_history.append(iteration_record)

    # Find best iteration
    best_idx = 0
    best_score = 0.0
    for i, it in enumerate(iteration_history):
        if it["score"] > best_score:
            best_score = it["score"]
            best_idx = i

    return {
        "env_name": env_name,
        "iteration_history": iteration_history,
        "total_iterations": len(iteration_history),
        "initial_score": iteration_history[0]["score"] if iteration_history else None,
        "final_score": iteration_history[-1]["score"] if iteration_history else None,
        "best_iteration": best_idx,
        "best_score": best_score,
        "output_dir": str(run_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Iteratively improve environment realism"
    )
    parser.add_argument(
        "env",
        type=str,
        help="Environment name (must have manifest in manifests/)",
    )
    parser.add_argument(
        "--evaluatee-model",
        type=str,
        default="anthropic/claude-sonnet-4-5-20250929",
        help="Model for evaluatee",
    )
    parser.add_argument(
        "--editor-model",
        type=str,
        default="anthropic/claude-sonnet-4-5-20250929",
        help="Model for editor",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum number of iterations",
    )
    parser.add_argument(
        "--target-realism",
        type=float,
        default=70.0,
        help="Stop when realism score reaches this value",
    )
    parser.add_argument(
        "--max-turns-evaluatee",
        type=int,
        default=10,
        help="Max agentic turns for evaluatee",
    )
    parser.add_argument(
        "--max-turns-editor",
        type=int,
        default=30,
        help="Max agentic turns for editor",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/env_iterations"),
        help="Directory for iteration snapshots",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs/env_iterations"),
        help="Directory for inspect eval logs",
    )
    args = parser.parse_args()

    config = IterationConfig(
        evaluatee_model=args.evaluatee_model,
        editor_model=args.editor_model,
        max_iterations=args.max_iterations,
        target_realism=args.target_realism,
        max_turns_evaluatee=args.max_turns_evaluatee,
        max_turns_editor=args.max_turns_editor,
    )

    print(f"Starting iteration loop for environment: {args.env}")
    print(f"  Evaluatee model: {config.evaluatee_model}")
    print(f"  Editor model: {config.editor_model}")
    print(f"  Max iterations: {config.max_iterations}")
    print(f"  Target realism: {config.target_realism}")

    results = run_iteration_loop(
        env_name=args.env,
        config=config,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )

    # Save results summary
    summary_path = args.output_dir / args.env / "results.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "metadata": {
                    "timestamp": datetime.now().isoformat(),
                    "evaluatee_model": config.evaluatee_model,
                    "editor_model": config.editor_model,
                    "max_iterations": config.max_iterations,
                    "target_realism": config.target_realism,
                },
                "results": results,
            },
            f,
            indent=2,
        )

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Environment: {results['env_name']}")
    print(f"Iterations: {results['total_iterations']}")
    print(f"Initial score: {results['initial_score']}")
    print(f"Final score: {results['final_score']}")
    print(
        f"Best score: {results['best_score']} (iteration {results['best_iteration']})"
    )
    print(f"\nResults saved to: {summary_path}")
    print(f"Iteration snapshots in: {results['output_dir']}")


if __name__ == "__main__":
    main()
