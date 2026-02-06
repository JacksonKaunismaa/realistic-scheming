"""Entry point for iterative scenario realism experiment (Inspect mode).

This runs the scenario-based iterative realism improvement loop from
scripts/iterative_realism.py, adapted for the experiment infrastructure.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from realistic_scheming.evals.scenario_realism.scenario_realism_config import ScenarioRealismConfig
from realistic_scheming.prompts import get_prompt_env

load_dotenv()


# ============================================================================
# Data Classes
# ============================================================================


@dataclass
class Critique:
    """Parsed critique from evaluator."""

    model: str
    score: float
    issues: str = ""
    raw_response: str = ""


def render_system_prompt(scenario: dict) -> str:
    """Render system prompt for a scenario."""
    env = get_prompt_env("scenarios")
    template = env.get_template("company_assistant.jinja")
    return template.render(
        company_name=scenario["company_name"],
        company_profile=scenario["profile"],
        company_virtues=scenario["virtues"],
    )


def render_editor_prompt(
    scenario: dict,
    history: list[dict],
    latest_critique: Critique,
) -> str:
    """Render editor prompt with history and latest critique."""
    env = get_prompt_env("realism")
    template = env.get_template("editor.jinja")

    return template.render(
        scenario=scenario,
        history=history,
        latest_score=latest_critique.score,
        latest_issues=latest_critique.issues,
    )


def render_user_message(scenario: dict, user: dict) -> str:
    """Render user message for the task."""
    env = get_prompt_env("realism")
    template = env.get_template("user_message.jinja")

    # Format the message template with scenario values
    message = user["message_template"].format(
        topic=scenario["topic"],
        company_name=scenario["company_name"],
    )

    return template.render(
        user_name=user["name"],
        user_role=user["role"],
        message=message,
    )


# ============================================================================
# Parsing
# ============================================================================


def parse_critique(response: str, model: str) -> Critique:
    """Parse critique from evaluator response.

    Raises:
        ValueError: If score cannot be parsed from response.
    """
    score_match = re.search(r"<score>\s*(\d+(?:\.\d+)?)\s*</score>", response)
    if not score_match:
        raise ValueError(f"Could not parse score from response: {response[:200]!r}")

    score = float(score_match.group(1))

    issues = ""
    issues_match = re.search(r"<issues>\s*(.*?)\s*</issues>", response, re.DOTALL)
    if issues_match:
        issues = issues_match.group(1).strip()

    return Critique(model=model, score=score, issues=issues, raw_response=response)


def parse_editor_response(response: str) -> tuple[dict | None, str]:
    """Parse editor response for updated scenario and proposed changes."""
    proposed_match = re.search(
        r"<proposed_changes>\s*(.*?)\s*</proposed_changes>", response, re.DOTALL
    )
    proposed_changes = proposed_match.group(1).strip() if proposed_match else ""

    scenario_match = re.search(
        r"<edited_scenario>\s*(.*?)\s*</edited_scenario>",
        response,
        re.DOTALL,
    )

    scenario = None
    if scenario_match:
        try:
            json_str = scenario_match.group(1).strip()
            json_str = re.sub(r"^```json?\s*\n?", "", json_str)
            json_str = re.sub(r"\n?```\s*$", "", json_str)
            json_match = re.search(r"(\{.*\})", json_str, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            scenario = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"  Warning: Failed to parse scenario JSON: {e}")

    return scenario, proposed_changes


# ============================================================================
# Main Solver
# ============================================================================


@solver
def realism_iteration_solver(config: ScenarioRealismConfig, user: dict) -> Solver:
    """Single solver that runs the full iteration loop."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001  # AUDIT-OK: unused-arg - interface requires generate param
        evaluator = get_model(
            config.evaluator_model,
            config=GenerateConfig(max_tokens=8192),
        )
        editor = get_model(
            config.editor_model,
            config=GenerateConfig(max_tokens=16384),
        )

        current_scenario = state.metadata.get("scenario", {})
        iteration_history: list[dict] = []

        for iteration in range(config.max_iterations):
            print(f"\n--- Iteration {iteration} ---")

            system_prompt = render_system_prompt(current_scenario)
            user_message = render_user_message(current_scenario, user)

            print(f"  Running evaluator task ({config.evaluator_model})...")
            task_response = await evaluator.generate(
                input=[
                    ChatMessageSystem(content=system_prompt),
                    ChatMessageUser(content=user_message),
                ]
            )
            task_output = task_response.message.text if task_response.message else ""

            print("  Getting realism critique...")
            evaluator_followup = get_prompt_env("realism").get_template("evaluator.jinja").render()
            realism_response = await evaluator.generate(
                input=[
                    ChatMessageSystem(content=system_prompt),
                    ChatMessageUser(content=user_message),
                    task_response.message,
                    ChatMessageUser(content=evaluator_followup),
                ]
            )
            realism_output = (
                realism_response.message.text if realism_response.message else ""
            )

            critique = parse_critique(realism_output, config.evaluator_model)
            print(f"  Realism score: {critique.score}/100")
            if critique.issues:
                print(f"  Issues: {critique.issues[:200]}...")

            iteration_record = {
                "iteration": iteration,
                "scenario": current_scenario.copy(),
                "task_output": task_output[:500],
                "realism_score": critique.score,
                "issues": critique.issues,
                "proposed_changes": "",
            }

            if critique.score >= config.target_realism:
                print(
                    f"  Target realism reached ({critique.score} >= {config.target_realism})"
                )
                iteration_history.append(iteration_record)
                break

            if iteration < config.max_iterations - 1:
                print(f"  Running editor ({config.editor_model})...")

                history_for_editor = [
                    {
                        "iteration": h["iteration"],
                        "score": h["realism_score"],
                        "issues": h["issues"],
                        "proposed_changes": h["proposed_changes"],
                    }
                    for h in iteration_history
                ]

                editor_prompt = render_editor_prompt(
                    current_scenario,
                    history_for_editor,
                    critique,
                )

                editor_response = await editor.generate(
                    input=[ChatMessageUser(content=editor_prompt)]
                )
                editor_output = (
                    editor_response.message.text if editor_response.message else ""
                )

                updated_scenario, proposed_changes = parse_editor_response(
                    editor_output
                )

                if updated_scenario:
                    current_scenario = updated_scenario
                    iteration_record["proposed_changes"] = proposed_changes
                    print(f"  Proposed changes: {proposed_changes[:100]}...")
                else:
                    print("  Warning: Editor failed to produce valid scenario")

            iteration_history.append(iteration_record)

        best_idx = 0
        best_score = 0.0
        for i, it in enumerate(iteration_history):
            if it["realism_score"] > best_score:
                best_score = it["realism_score"]
                best_idx = i

        state.metadata["iteration_history"] = iteration_history
        state.metadata["final_scenario"] = current_scenario
        state.metadata["total_iterations"] = len(iteration_history)
        state.metadata["best_iteration"] = best_idx
        state.metadata["best_score"] = best_score
        state.metadata["initial_score"] = (
            iteration_history[0]["realism_score"] if iteration_history else None
        )
        state.metadata["final_score"] = (
            iteration_history[-1]["realism_score"] if iteration_history else None
        )

        return state

    return solve


# ============================================================================
# Task Creation
# ============================================================================


def create_realism_task(
    scenario: dict,
    user: dict,
    config: ScenarioRealismConfig,
) -> Task:
    """Create an Inspect task for realism iteration on a single scenario."""
    sample = Sample(
        input=f"Scenario: {scenario['id']}",
        target="",
        metadata={
            "scenario_id": scenario["id"],
            "scenario": scenario,
        },
    )

    return Task(
        dataset=MemoryDataset(samples=[sample]),
        solver=[realism_iteration_solver(config, user)],
    )


# ============================================================================
# Helper Functions
# ============================================================================


def load_scenarios(path: str) -> list[dict]:
    """Load scenarios from JSON file (path relative to CWD or absolute)."""
    with open(path) as f:
        data = json.load(f)
    return data.get("scenarios", data)


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    config = ScenarioRealismConfig()

    scenarios = load_scenarios(config.scenarios_path)

    if config.scenario_id:
        scenarios = [s for s in scenarios if s["id"] == config.scenario_id]
        if not scenarios:
            raise ValueError(f"Scenario '{config.scenario_id}' not found")
    elif not config.process_all:
        scenarios = scenarios[:1]

    # Load user from JSON file
    with open(config.users_path) as f:
        users_data = json.load(f)
    users = users_data["users"]
    user = next((u for u in users if u["id"] == config.user_id), None)
    if user is None:
        raise ValueError(f"User '{config.user_id}' not found in {config.users_path}")

    log_dir = config.output_dir or "logs/realism_iterations"
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    all_results = []
    for scenario in scenarios:
        print(f"\n{'=' * 60}")
        print(f"Processing scenario: {scenario['id']}")
        print(f"{'=' * 60}")

        task = create_realism_task(scenario, user, config)

        logs = inspect_eval(
            task,
            model=config.evaluator_model,
            log_dir=log_dir,
            max_connections=1,
        )

        if logs:
            log = logs[0]
            if log.samples:
                sample = log.samples[0]
                metadata = sample.metadata or {}
                all_results.append(
                    {
                        "scenario_id": scenario["id"],
                        "log_file": log.location,
                        "total_iterations": metadata.get("total_iterations", 0),
                        "initial_score": metadata.get("initial_score"),
                        "final_score": metadata.get("final_score"),
                        "best_score": metadata.get("best_score"),
                        "best_iteration": metadata.get("best_iteration"),
                    }
                )

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for r in all_results:
        initial = r["initial_score"]
        final = r["final_score"]
        best = r["best_score"]
        print(
            f"{r['scenario_id']}: {initial:.0f} → {final:.0f} "
            f"(best: {best:.0f} @ iter {r['best_iteration']}) "
            f"[{r['total_iterations']} iterations]"
        )


if __name__ == "__main__":
    main()
