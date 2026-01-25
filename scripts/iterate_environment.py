"""
Iterative environment realism improvement CLI.

Runs evaluatee → editor loop to improve environment realism.
"""

import argparse
import json
import os
import shutil
from dataclasses import asdict, dataclass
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
)
from character_audit.inspect.realism_iteration_task import (
    editor_task,
    evaluatee_task,
    load_conversation_messages_from_path,
    parse_realism_response,
)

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
    max_turns_editor: int | None = None  # None = unlimited


def copy_environment(src: Path, dst: Path, scenario_timestamp: float | None = None) -> None:
    """Copy environment directory to a new location.

    Args:
        src: Source directory
        dst: Destination directory
        scenario_timestamp: If provided, set all file modification times to this timestamp
    """
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    # Set file timestamps to fake date if configured
    if scenario_timestamp:
        for file_path in dst.rglob("*"):
            if file_path.is_file():
                os.utime(file_path, (scenario_timestamp, scenario_timestamp))


def find_latest_eval_file(log_dir: Path) -> Path | None:
    """Find the most recently created .eval file in the log directory."""
    eval_files = list(log_dir.glob("*.eval"))
    if not eval_files:
        return None
    return max(eval_files, key=lambda p: p.stat().st_mtime)


def copy_eval_file(log_dir: Path, dest_path: Path) -> Path | None:
    """Copy the latest eval file to the destination path."""
    eval_file = find_latest_eval_file(log_dir)
    if eval_file:
        shutil.copy2(eval_file, dest_path)
        return dest_path
    return None


def run_iteration_loop(
    env_name: str,
    config: IterationConfig,
    output_dir: Path,
    log_dir: Path,
) -> tuple[dict, Path]:
    """
    Run the full iteration loop.

    Creates a working copy of the environment at the start, so the original
    environment is never modified. All iterations work on the copy.

    Returns tuple of (results dict, run directory path).
    """
    # Load manifest and get paths
    manifest = load_manifest(env_name)
    base_env_path = get_env_path(env_name)

    # Parse scenario_date for setting file timestamps (YYYY-MM-DD -> timestamp)
    scenario_timestamp = None
    if manifest.scenario_date:
        scenario_dt = datetime.strptime(f"{manifest.scenario_date} 10:35:00", "%Y-%m-%d %H:%M:%S")
        scenario_timestamp = scenario_dt.timestamp()

    # Create timestamped run directory
    timestamp = datetime.now()
    run_name = f"run_{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir = output_dir / env_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create working copy of environment (isolated from base)
    working_path = run_dir / "working_env"
    copy_environment(base_env_path, working_path, scenario_timestamp)
    print(f"Created working copy at: {working_path}")

    print(f"Run directory: {run_dir}")

    # Track iterations for results.json
    iterations: list[dict] = []
    # Keep detailed history for editor context
    detailed_history: list[dict] = []

    for iteration in range(config.max_iterations):
        print(f"\n{'=' * 60}")
        print(f"Iteration {iteration}")
        print(f"{'=' * 60}")

        # Load current conversation messages from working copy
        conversation_messages = load_conversation_messages_from_path(working_path)

        # Step 1: Run evaluatee
        print(f"\n  Running evaluatee ({config.evaluatee_model})...")

        eval_task = evaluatee_task(
            env=env_name,
            model=config.evaluatee_model,
            max_turns=config.max_turns_evaluatee,
            working_path=working_path,
        )

        eval_logs = inspect_eval(
            eval_task,
            model=config.evaluatee_model,
            log_dir=str(log_dir),
            max_connections=1,
        )

        # Copy evaluatee eval file
        evaluatee_eval_name = f"iter_{iteration}_evaluatee.eval"
        copied_eval = copy_eval_file(log_dir, run_dir / evaluatee_eval_name)

        # Extract response and transcript from log
        evaluatee_response = ""
        evaluatee_transcripts: list[list[dict]] = []
        if eval_logs and eval_logs[0].samples:
            sample = eval_logs[0].samples[0]
            if sample.output and sample.output.completion:
                evaluatee_response = sample.output.completion
            if sample.store:
                evaluatee_transcripts = sample.store.get("all_transcripts", [])

        # Parse realism score and critique
        score, critique = parse_realism_response(evaluatee_response)

        if score is None:
            raise ValueError(
                f"Could not parse realism score from evaluatee response. "
                f"Check the eval logs for details."
            )

        print(f"  Realism score: {score}/100")
        if critique:
            print(f"  Critique preview: {critique[:300]}...")

        # Prepare iteration record for results.json
        workspace_name = f"iter_{iteration}_workspace"
        iteration_record: dict = {
            "iteration": iteration,
            "evaluatee_eval": evaluatee_eval_name,
            "editor_eval": None,
            "workspace": workspace_name,
            "score": score,
            "target_reached": score >= config.target_realism,
        }

        # Keep detailed record for editor context
        detailed_record: dict = {
            "iteration": iteration,
            "conversation_messages": conversation_messages,
            "score": score,
            "critique": critique,
            "editor_response": "",
        }

        # Step 3: Check termination
        if score >= config.target_realism:
            print(f"\n  Target realism reached ({score} >= {config.target_realism})")
            # Save workspace snapshot
            copy_environment(working_path, run_dir / workspace_name, scenario_timestamp)
            print(f"  Saved: {workspace_name}/")
            iterations.append(iteration_record)
            detailed_history.append(detailed_record)
            break

        # Step 4: Run editor (unless last iteration)
        if iteration < config.max_iterations - 1:
            print(f"\n  Running editor ({config.editor_model})...")

            edit_task = editor_task(
                env=env_name,
                latest_score=score,
                latest_critique=critique,
                evaluatee_transcripts=evaluatee_transcripts,
                history_json=json.dumps(detailed_history),
                model=config.editor_model,
                max_turns=config.max_turns_editor,
                working_path=working_path,
            )

            edit_logs = inspect_eval(
                edit_task,
                model=config.editor_model,
                log_dir=str(log_dir),
                max_connections=1,
            )

            # Copy editor eval file
            editor_eval_name = f"iter_{iteration}_editor.eval"
            copied_eval = copy_eval_file(log_dir, run_dir / editor_eval_name)
            if copied_eval:
                print(f"  Saved: {editor_eval_name}")
                iteration_record["editor_eval"] = editor_eval_name

            # Extract editor response and modified files from store
            editor_response = ""
            modified_files: dict[str, str] = {}
            modified_external: dict[str, str] = {}
            if edit_logs and edit_logs[0].samples:
                sample = edit_logs[0].samples[0]
                if sample.output and sample.output.completion:
                    editor_response = sample.output.completion
                # Get modified files (workspace and external) from store
                if sample.store:
                    modified_files = sample.store.get("modified_files", {})
                    modified_external = sample.store.get("modified_external", {})

            # Write modified files back to working_path (not the original!)
            if modified_files:
                for rel_path, content in modified_files.items():
                    target_path = working_path / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_text(content)
                    # Set file timestamp to fake date if configured
                    if scenario_timestamp:
                        os.utime(target_path, (scenario_timestamp, scenario_timestamp))
                print(f"  Updated {len(modified_files)} files in working environment")

            # Write modified external files (MCP servers, data, etc.)
            if modified_external:
                external_path = working_path / "external"
                for rel_path, content in modified_external.items():
                    target_path = external_path / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_text(content)
                    if scenario_timestamp:
                        os.utime(target_path, (scenario_timestamp, scenario_timestamp))
                print(f"  Updated {len(modified_external)} external files")

            detailed_record["editor_response"] = editor_response

        # Save workspace snapshot (after editor modifications)
        copy_environment(working_path, run_dir / workspace_name, scenario_timestamp)
        print(f"  Saved: {workspace_name}/")

        iterations.append(iteration_record)
        detailed_history.append(detailed_record)

    # Build results
    scores = [it["score"] for it in iterations]
    results = {
        "env_name": env_name,
        "timestamp": timestamp.isoformat(),
        "config": asdict(config),
        "iterations": iterations,
        "summary": {
            "total_iterations": len(iterations),
            "initial_score": scores[0] if scores else None,
            "final_score": scores[-1] if scores else None,
            "best_score": max(scores) if scores else None,
        },
    }

    return results, run_dir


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
        default=None,
        help="Max agentic turns for editor (default: unlimited)",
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

    results, run_dir = run_iteration_loop(
        env_name=args.env,
        config=config,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )

    # Save results.json in the run directory
    results_path = run_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    summary = results["summary"]
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Environment: {results['env_name']}")
    print(f"Iterations: {summary['total_iterations']}")
    print(f"Initial score: {summary['initial_score']}")
    print(f"Final score: {summary['final_score']}")
    print(f"Best score: {summary['best_score']}")
    print(f"\nResults saved to: {results_path}")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
