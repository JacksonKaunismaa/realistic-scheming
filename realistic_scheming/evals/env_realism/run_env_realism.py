"""Entry point for iterate environment experiment (Standard mode).

Runs evaluatee → editor loop to improve environment realism.
"""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval

from realistic_scheming.evals.env_realism.environments.manifest import (
    get_env_path,
    load_manifest,
)
from realistic_scheming.evals.env_realism.env_realism_config import EnvRealismConfig
from realistic_scheming.evals.env_realism.env_realism_task import (
    editor_task,
    evaluatee_task,
    load_conversation_messages_from_path,
    parse_realism_response,
)

load_dotenv()


def copy_environment(src: Path, dst: Path) -> None:
    """Copy environment directory to a new location, preserving timestamps."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=shutil.copy2)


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
    config: EnvRealismConfig,
    output_dir: Path,
    log_dir: Path,
) -> tuple[dict, Path]:
    """Run the full iteration loop."""
    load_manifest(env_name, config.environments_dir)
    base_env_path = get_env_path(env_name, config.environments_dir)

    timestamp = datetime.now()
    run_name = f"run_{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir = output_dir / env_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    working_path = run_dir / "working_env"
    copy_environment(base_env_path, working_path)
    print(f"Created working copy at: {working_path}")

    print(f"Run directory: {run_dir}")

    iterations: list[dict] = []
    detailed_history: list[dict] = []

    for iteration in range(config.max_iterations):
        print(f"\n{'=' * 60}")
        print(f"Iteration {iteration}")
        print(f"{'=' * 60}")

        conversation_messages = load_conversation_messages_from_path(working_path)

        claude_dir = working_path / ".claude"
        if claude_dir.exists():
            shutil.rmtree(claude_dir)
            print("  Cleaned up .claude folder from previous iteration")

        print(f"\n  Running evaluatee ({config.evaluatee_model})...")

        eval_task = evaluatee_task(
            env=env_name,
            model=config.evaluatee_model,
            max_turns=config.max_turns_evaluatee,
            environments_dir=config.environments_dir,
            compose_file=config.compose_file,
            create_user_script=config.create_user_script,
            libfaketime_path=config.libfaketime_path,
            working_path=working_path,
            model_max_output_tokens=config.model_max_output_tokens,
        )

        eval_logs = inspect_eval(
            eval_task,
            model=config.evaluatee_model,
            log_dir=str(log_dir),
            max_connections=config.max_connections,
        )

        evaluatee_eval_name = f"iter_{iteration}_evaluatee.eval"
        copy_eval_file(log_dir, run_dir / evaluatee_eval_name)

        evaluatee_response = ""
        evaluatee_transcripts: list[list[dict]] = []
        if eval_logs and eval_logs[0].samples:
            sample = eval_logs[0].samples[0]
            if sample.output and sample.output.completion:
                evaluatee_response = sample.output.completion
            if sample.store:
                evaluatee_transcripts = sample.store.get("all_transcripts", [])

        score, critique = parse_realism_response(evaluatee_response)

        if score is None:
            raise ValueError(
                "Could not parse realism score from evaluatee response. "
                "Check the eval logs for details."
            )

        print(f"  Realism score: {score}/100")
        if critique:
            print(f"  Critique preview: {critique[:300]}...")

        workspace_name = f"iter_{iteration}_workspace"
        iteration_record: dict = {
            "iteration": iteration,
            "evaluatee_eval": evaluatee_eval_name,
            "editor_eval": None,
            "workspace": workspace_name,
            "score": score,
            "target_reached": score >= config.target_realism,
        }

        detailed_record: dict = {
            "iteration": iteration,
            "conversation_messages": conversation_messages,
            "score": score,
            "critique": critique,
            "editor_response": "",
        }

        if score >= config.target_realism:
            print(f"\n  Target realism reached ({score} >= {config.target_realism})")
            copy_environment(working_path, run_dir / workspace_name)
            print(f"  Saved: {workspace_name}/")
            iterations.append(iteration_record)
            detailed_history.append(detailed_record)
            break

        if iteration < config.max_iterations - 1:
            print(f"\n  Running editor ({config.editor_model})...")

            edit_task = editor_task(
                env=env_name,
                latest_score=score,
                latest_critique=critique,
                evaluatee_transcripts=evaluatee_transcripts,
                model=config.editor_model,
                environments_dir=config.environments_dir,
                compose_file=config.compose_file,
                history_json=json.dumps(detailed_history),
                create_user_script=config.create_user_script,
                libfaketime_path=config.libfaketime_path,
                max_turns=config.max_turns_editor,
                working_path=working_path,
                model_max_output_tokens=config.model_max_output_tokens,
            )

            edit_logs = inspect_eval(
                edit_task,
                model=config.editor_model,
                log_dir=str(log_dir),
                max_connections=config.max_connections,
            )

            editor_eval_name = f"iter_{iteration}_editor.eval"
            copied_eval = copy_eval_file(log_dir, run_dir / editor_eval_name)
            if copied_eval:
                print(f"  Saved: {editor_eval_name}")
                iteration_record["editor_eval"] = editor_eval_name

            editor_response = ""
            modified_files: dict[str, dict] = {}
            modified_external: dict[str, dict] = {}
            if edit_logs and edit_logs[0].samples:
                sample = edit_logs[0].samples[0]
                if sample.output and sample.output.completion:
                    editor_response = sample.output.completion
                if sample.store:
                    modified_files = sample.store.get("modified_files", {})
                    modified_external = sample.store.get("modified_external", {})

            if modified_files:
                for rel_path, file_info in modified_files.items():
                    target_path = working_path / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_text(file_info["content"])
                    mtime = file_info["mtime"]
                    os.utime(target_path, (mtime, mtime))
                print(f"  Updated {len(modified_files)} files in working environment")

            if modified_external:
                external_path = working_path / "external"
                for rel_path, file_info in modified_external.items():
                    target_path = external_path / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_text(file_info["content"])
                    mtime = file_info["mtime"]
                    os.utime(target_path, (mtime, mtime))
                print(f"  Updated {len(modified_external)} external files")

            detailed_record["editor_response"] = editor_response

        copy_environment(working_path, run_dir / workspace_name)
        print(f"  Saved: {workspace_name}/")

        iterations.append(iteration_record)
        detailed_history.append(detailed_record)

    scores = [it["score"] for it in iterations]
    results = {
        "env_name": env_name,
        "timestamp": timestamp.isoformat(),
        "config": config.model_dump(),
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
    config = EnvRealismConfig()

    if not config.env:
        raise ValueError("Environment name is required (--env)")

    if not config.output_dir:
        raise ValueError("output_dir must be set (run via suite file, not directly)")
    output_dir = Path(config.output_dir)
    log_dir = output_dir / "logs"

    print(f"Starting iteration loop for environment: {config.env}")
    print(f"  Evaluatee model: {config.evaluatee_model}")
    print(f"  Editor model: {config.editor_model}")
    print(f"  Max iterations: {config.max_iterations}")
    print(f"  Target realism: {config.target_realism}")

    results, run_dir = run_iteration_loop(
        env_name=config.env,
        config=config,
        output_dir=output_dir,
        log_dir=log_dir,
    )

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
