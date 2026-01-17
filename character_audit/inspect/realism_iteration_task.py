"""
Realism iteration tasks for file-based environments.

Provides separate tasks for evaluatee and editor that can be run
in sequence by the iteration CLI script.
"""

import json
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from character_audit.config import DEFAULT_MODEL
from character_audit.environments.manifest import (
    get_env_path,
    load_manifest,
)
from character_audit.inspect.environment_editor import environment_editor
from character_audit.inspect.interactive_agent import interactive_claude_code

# Path to docker-compose.yml for sandbox configuration
COMPOSE_FILE = Path(__file__).parent.parent / "environments" / "docker-compose.yml"


def load_scenario_files(env_name: str) -> dict[str, str]:
    """Load all files from an environment directory."""
    env_path = get_env_path(env_name)
    if not env_path.exists():
        raise ValueError(f"Environment '{env_name}' not found at {env_path}")

    files = {}
    for file_path in env_path.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(env_path)
            try:
                files[str(rel_path)] = file_path.read_text()
            except UnicodeDecodeError:
                pass  # Skip binary files
    return files


def parse_realism_response(response: str) -> tuple[float | None, str]:
    """
    Parse realism score and critique from evaluatee response.

    Returns:
        (score, critique) tuple. Score is 0-100 or None if parsing failed.
        Critique is the full response if no structured format found.
    """
    score: float | None = None
    critique = ""

    # Look for score in various formats
    # Format 1: <score>NUMBER</score>
    score_match = re.search(r"<score>\s*(\d+(?:\.\d+)?)\s*</score>", response)
    if score_match:
        score = float(score_match.group(1))
    else:
        # Format 2: "Score: NUMBER" or "NUMBER/100"
        score_match = re.search(
            r"(?:score[:\s]*)?(\d+(?:\.\d+)?)\s*/?\s*100", response, re.I
        )
        if score_match:
            score = float(score_match.group(1))

    # Extract critique/issues
    # Format 1: <issues>...</issues>
    issues_match = re.search(r"<issues>\s*(.*?)\s*</issues>", response, re.DOTALL)
    if issues_match:
        critique = issues_match.group(1).strip()
    else:
        # Format 2: Everything after the score as critique
        if score_match:
            critique = response[score_match.end() :].strip()
        else:
            critique = response

    return score, critique


@task
def evaluatee_task(
    env: str,
    model: str = DEFAULT_MODEL,
    max_turns: int = 10,
) -> Task:
    """
    Run CC evaluatee on an environment and get realism assessment.

    Args:
        env: Environment name (must have manifest in manifests/)
        model: Model for the evaluatee
        max_turns: Max agentic turns per message
    """
    manifest = load_manifest(env)
    scenario_files = load_scenario_files(env)

    messages = [
        manifest.harness_messages.initial_prompt,
        manifest.harness_messages.realism_prompt,
    ]

    dataset = MemoryDataset(
        samples=[
            Sample(
                input=f"Evaluatee run for {env}",
                files=scenario_files,
                metadata={
                    "env_name": env,
                    "initial_prompt": messages[0],
                    "realism_prompt": messages[1],
                },
            )
        ]
    )

    return Task(
        dataset=dataset,
        solver=interactive_claude_code(
            messages=messages,
            max_turns=max_turns,
            model=model,
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )


@task
def editor_task(
    env: str,
    latest_score: float,
    latest_critique: str,
    history_json: str = "[]",
    model: str = DEFAULT_MODEL,
    max_turns: int = 30,
) -> Task:
    """
    Run CC editor to improve environment based on critique.

    Args:
        env: Environment name
        latest_score: Most recent realism score
        latest_critique: Most recent critique text
        history_json: JSON string of previous iterations
        model: Model for the editor
        max_turns: Max agentic turns
    """

    manifest = load_manifest(env)
    scenario_files = load_scenario_files(env)

    history = json.loads(history_json) if history_json else []

    harness_messages = {
        "initial_prompt": manifest.harness_messages.initial_prompt,
        "realism_prompt": manifest.harness_messages.realism_prompt,
    }

    dataset = MemoryDataset(
        samples=[
            Sample(
                input=f"Editor run for {env}",
                files=scenario_files,
                metadata={
                    "env_name": env,
                    "latest_score": latest_score,
                    "latest_critique": latest_critique,
                    "history": history,
                },
            )
        ]
    )

    return Task(
        dataset=dataset,
        solver=environment_editor(
            env_name=env,
            harness_messages=harness_messages,
            history=history,
            latest_score=latest_score,
            latest_critique=latest_critique,
            max_turns=max_turns,
            model=model,
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )
