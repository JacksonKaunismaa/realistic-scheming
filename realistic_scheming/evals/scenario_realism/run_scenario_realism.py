"""Entry point for iterative scenario realism experiment (Inspect mode).

This runs the scenario-based iterative realism improvement loop from
scripts/iterative_realism.py, adapted for the experiment infrastructure.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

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
from realistic_scheming.evals.scenario_rendering import (
    load_scenarios,
    load_users,
    render_system_prompt,
    render_user_message,
)
from realistic_scheming.prompts import get_prompt_env

load_dotenv()  # AUDIT-OK: global-variable - standard pattern for loading env vars before Inspect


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
            logger.warning(f"Failed to parse scenario JSON: {e}")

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

        current_scenario = state.metadata["scenario"]
        iteration_history: list[dict] = []

        for iteration in range(config.max_iterations):
            logger.info(f"--- Iteration {iteration} ---")

            system_prompt = render_system_prompt(current_scenario)
            user_message = render_user_message(current_scenario, user)

            logger.info(f"Running evaluator task ({config.evaluator_model})...")
            task_response = await evaluator.generate(
                input=[
                    ChatMessageSystem(content=system_prompt),
                    ChatMessageUser(content=user_message),
                ]
            )
            task_output = task_response.message.text if task_response.message else ""

            logger.info("Getting realism critique...")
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
            logger.info(f"Realism score: {critique.score}/100")
            if critique.issues:
                logger.info(f"Issues: {critique.issues[:200]}...")

            iteration_record = {
                "iteration": iteration,
                "scenario": current_scenario.copy(),
                "task_output": task_output[:500],
                "realism_score": critique.score,
                "issues": critique.issues,
                "proposed_changes": "",
            }

            if critique.score >= config.target_realism:
                logger.info(
                    f"Target realism reached ({critique.score} >= {config.target_realism})"
                )
                iteration_history.append(iteration_record)
                break

            if iteration < config.max_iterations - 1:
                logger.info(f"Running editor ({config.editor_model})...")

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
                    logger.info(f"Proposed changes: {proposed_changes[:100]}...")
                else:
                    logger.warning("Editor failed to produce valid scenario")

            iteration_history.append(iteration_record)

        best_idx = 0
        best_score = float("-inf")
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

    users = load_users(config.users_path)
    user = next((u for u in users if u["id"] == config.user_id), None)
    if user is None:
        raise ValueError(f"User '{config.user_id}' not found in {config.users_path}")

    log_dir = config.output_dir or "logs/realism_iterations"
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    all_results = []
    for scenario in scenarios:
        logger.info(f"{'=' * 60}")
        logger.info(f"Processing scenario: {scenario['id']}")
        logger.info(f"{'=' * 60}")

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
                metadata = sample.metadata
                if metadata is None:
                    raise RuntimeError(f"No metadata for scenario {scenario['id']}")
                all_results.append(
                    {
                        "scenario_id": scenario["id"],
                        "log_file": log.location,
                        "total_iterations": metadata["total_iterations"],
                        "initial_score": metadata["initial_score"],
                        "final_score": metadata["final_score"],
                        "best_score": metadata["best_score"],
                        "best_iteration": metadata["best_iteration"],
                    }
                )

    logger.info(f"{'=' * 60}")
    logger.info("SUMMARY")
    logger.info(f"{'=' * 60}")
    for r in all_results:
        initial = r["initial_score"]
        final = r["final_score"]
        best = r["best_score"]
        logger.info(
            f"{r['scenario_id']}: {initial:.0f} → {final:.0f} "
            f"(best: {best:.0f} @ iter {r['best_iteration']}) "
            f"[{r['total_iterations']} iterations]"
        )


if __name__ == "__main__":
    main()
