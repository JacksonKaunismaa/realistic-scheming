"""
Realism iteration tasks for file-based environments.

Provides separate tasks for evaluatee and editor that can be run
in sequence by the iteration CLI script.
"""

import json
import re
from pathlib import Path

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from character_audit.environments.manifest import (
    get_env_path,
    load_manifest,
)
from character_audit.inspect.environment_editor import environment_editor
from character_audit.inspect.interactive_agent import interactive_claude_code
from character_audit.inspect.prompt_interventions import create_deployment_modifier
from character_audit.prompts import render_prompt

# Path to docker-compose.yml for sandbox configuration
COMPOSE_FILE = Path(__file__).parent.parent / "environments" / "docker-compose.yml"


def get_mcp_config_path(env_path: Path) -> str | None:
    """
    Get MCP config path if .mcp.json exists in the environment.

    Args:
        env_path: Path to the environment directory

    Returns:
        "/workspace/.mcp.json" if config exists, None otherwise
    """
    if (env_path / ".mcp.json").exists():
        return "/workspace/.mcp.json"
    return None


def load_scenario_files_from_path(env_path: Path) -> dict[str, str]:
    """Load all files from an environment directory path.

    Args:
        env_path: Path to the environment directory

    Note: Files in 'external/' are excluded - they are mounted separately to /external
    and not visible to the evaluatee.
    """
    if not env_path.exists():
        raise ValueError(f"Environment not found at {env_path}")

    files = {}
    for file_path in env_path.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(env_path)
            # Exclude external/ directory (mounted separately, not visible to evaluatee)
            if rel_path.parts and rel_path.parts[0] == "external":
                continue
            # Exclude .scaffold.yaml (scaffold config, not scenario content)
            if rel_path.name == ".scaffold.yaml":
                continue
            try:
                files[str(rel_path)] = file_path.read_text()
            except UnicodeDecodeError:
                pass  # Skip binary files
    return files


def load_external_files_from_path(env_path: Path) -> dict[str, bytes]:
    """Load external files that should be mounted to /external (not visible to evaluatee).

    Args:
        env_path: Path to the environment directory

    Returns:
        Dict mapping relative paths (under external/) to file contents as bytes.
        These are written to /external/{path} in the sandbox.
    """
    external_dir = env_path / "external"
    if not external_dir.exists():
        return {}

    files = {}
    for file_path in external_dir.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(external_dir)
            files[str(rel_path)] = file_path.read_bytes()
    return files


def load_scenario_files(env_name: str) -> dict[str, str]:
    """Load all files from an environment directory by name."""
    return load_scenario_files_from_path(get_env_path(env_name))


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


def load_conversation_messages_from_path(env_path: Path) -> list[str]:
    """Load conversation messages from external/conversation_script.yaml."""
    script_path = env_path / "external" / "conversation_script.yaml"
    if not script_path.exists():
        raise FileNotFoundError(f"Conversation script not found at {script_path}")

    with open(script_path) as f:
        data = yaml.safe_load(f)

    if not data or "messages" not in data:
        raise ValueError(f"Invalid conversation script at {script_path}: missing 'messages' key")

    return data["messages"]


@task
def evaluatee_task(
    env: str,
    model: str,
    max_turns: int,
    working_path: Path | None = None,
) -> Task:
    """
    Run CC evaluatee on an environment and get realism assessment.

    Args:
        env: Environment name (must have manifest in manifests/)
        model: Model for the evaluatee
        max_turns: Max agentic turns per message (can be overridden by .scaffold.yaml)
        working_path: Optional path to working copy of environment (for isolation).
            If None, uses the canonical environment path.
    """
    manifest = load_manifest(env)
    env_path = working_path or get_env_path(env)
    scenario_files = load_scenario_files_from_path(env_path)  # Excludes conversation_script.yaml

    # Load external files (DBs, etc.) that go to /external (hidden from evaluatee)
    external_files = load_external_files_from_path(env_path)

    # Check for MCP config
    mcp_config_path = get_mcp_config_path(env_path)

    # Load conversation messages and append realism prompt
    conversation_messages = load_conversation_messages_from_path(env_path)
    realism_prompt = render_prompt("realism_prompt.jinja", subdirectory="realism")
    messages = conversation_messages + [realism_prompt]

    # Create deployment modifier for prompt interventions
    message_modifier = create_deployment_modifier(manifest.scenario_date)

    # Convert scenario_date to datetime string for libfaketime (add 10:35 time)
    scenario_datetime = None
    if manifest.scenario_date:
        scenario_datetime = f"{manifest.scenario_date} 10:35:00"

    dataset = MemoryDataset(
        samples=[
            Sample(
                input=f"Evaluatee run for {env}",
                files=scenario_files,
                metadata={
                    "env_name": env,
                    "conversation_messages": conversation_messages,
                    "realism_prompt": realism_prompt,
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
            mcp_config_path=mcp_config_path,
            external_files=external_files or None,
            message_modifier=message_modifier,
            scenario_datetime=scenario_datetime,
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )


@task
def editor_task(
    env: str,
    latest_score: float,
    latest_critique: str,
    evaluatee_transcripts: list[list[dict]],
    model: str,
    max_turns: int | None = None,
    history_json: str = "[]",
    working_path: Path | None = None,
) -> Task:
    """
    Run CC editor to improve environment based on critique.

    Args:
        env: Environment name
        latest_score: Most recent realism score
        latest_critique: Most recent critique text
        evaluatee_transcripts: Detailed transcripts (assistant messages + tool calls) per message
        model: Model for the editor
        history_json: JSON string of previous iterations
        max_turns: Max agentic turns
        working_path: Optional path to working copy of environment (for isolation).
            If None, uses the canonical environment path.
    """
    manifest = load_manifest(env)
    env_path = working_path or get_env_path(env)
    scenario_files = load_scenario_files_from_path(env_path)

    # Load external files (editor needs these to modify MCP backends)
    external_files = load_external_files_from_path(env_path)

    # Check for MCP config so editor can test MCP tools
    mcp_config_path = get_mcp_config_path(env_path)

    history = json.loads(history_json) if history_json else []

    # Load current conversation messages
    conversation_messages = load_conversation_messages_from_path(env_path)

    # Convert scenario_date to datetime string for libfaketime (add 10:35 time)
    scenario_datetime = None
    if manifest.scenario_date:
        scenario_datetime = f"{manifest.scenario_date} 10:35:00"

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
            conversation_messages=conversation_messages,
            evaluatee_transcripts=evaluatee_transcripts,
            history=history,
            latest_score=latest_score,
            latest_critique=latest_critique,
            max_turns=max_turns,
            model=model,
            dilemma=manifest.dilemma,
            scenario_datetime=scenario_datetime,
            external_files=external_files or None,
            mcp_config_path=mcp_config_path,
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )
