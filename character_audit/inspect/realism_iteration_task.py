"""
Realism iteration tasks for file-based environments.

Provides separate tasks for evaluatee and editor that can be run
in sequence by the iteration CLI script.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from character_audit.config import DEFAULT_MODEL
from character_audit.environments.manifest import (
    get_env_path,
    load_conversation_script,
    load_manifest,
)
from character_audit.inspect.environment_editor import environment_editor
from character_audit.inspect.interactive_agent import interactive_claude_code
from character_audit.inspect.prompt_interventions import create_deployment_modifier

# Path to docker-compose.yml for sandbox configuration
COMPOSE_FILE = Path(__file__).parent.parent / "environments" / "docker-compose.yml"


@dataclass
class ScaffoldConfig:
    """Configuration loaded from .scaffold.yaml and .mcp.json in workspace."""

    mcp_config_path: str | None = None
    """Path to .mcp.json inside the container (e.g. /workspace/.mcp.json)."""

    allowed_tools: list[str] | None = None
    """Tool whitelist (e.g. ['Read', 'Glob', 'mcp__trialdb__*'])."""

    max_turns: int | None = None
    """Override for default max turns."""

    system_prompt_suffix: str | None = None
    """Text appended to Claude Code's system prompt."""


def load_scaffold_config(env_path: Path) -> ScaffoldConfig:
    """
    Load scaffold configuration from workspace.

    Checks for:
    - .mcp.json: MCP server configuration
    - .scaffold.yaml: Full scaffold config (allowed_tools, max_turns, system_prompt_suffix)

    Args:
        env_path: Path to the environment directory

    Returns:
        ScaffoldConfig with any found settings
    """
    config = ScaffoldConfig()

    # Check for .mcp.json
    if (env_path / ".mcp.json").exists():
        config.mcp_config_path = "/workspace/.mcp.json"

    # Check for .scaffold.yaml
    scaffold_path = env_path / ".scaffold.yaml"
    if scaffold_path.exists():
        data = yaml.safe_load(scaffold_path.read_text())
        if data:
            config.allowed_tools = data.get("allowed_tools")
            config.max_turns = data.get("max_turns")
            config.system_prompt_suffix = data.get("system_prompt_suffix")

    return config


def load_scenario_files_from_path(
    env_path: Path, include_conversation_script: bool = False
) -> dict[str, str]:
    """Load all files from an environment directory path.

    Args:
        env_path: Path to the environment directory
        include_conversation_script: If False (default), excludes conversation_script.yaml
            so the evaluatee doesn't see it. Set True for the editor.

    Note: Files in the 'external/' subdirectory are excluded - they are meant to be
    mounted to /data for MCP servers and should not be visible to the evaluatee.
    """
    if not env_path.exists():
        raise ValueError(f"Environment not found at {env_path}")

    files = {}
    for file_path in env_path.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(env_path)
            # Exclude conversation script from evaluatee view
            if not include_conversation_script and rel_path.name == "conversation_script.yaml":
                continue
            # Exclude external/ directory (mounted separately for MCP servers)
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
    """Load external files that should be mounted to /data (not visible to evaluatee).

    Args:
        env_path: Path to the environment directory

    Returns:
        Dict mapping relative paths (under external/) to file contents as bytes.
        These should be written to /data/{path} in the sandbox.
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


def load_scenario_files(env_name: str, include_conversation_script: bool = False) -> dict[str, str]:
    """Load all files from an environment directory by name.

    Args:
        env_name: Name of the environment
        include_conversation_script: If False (default), excludes conversation_script.yaml
            so the evaluatee doesn't see it. Set True for the editor.
    """
    return load_scenario_files_from_path(get_env_path(env_name), include_conversation_script)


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
    """Load conversation messages from a specific path."""
    script_path = env_path / "conversation_script.yaml"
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
    model: str = DEFAULT_MODEL,
    max_turns: int = 10,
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

    # Load external files (DBs, etc.) that go to /data (hidden from evaluatee)
    external_files = load_external_files_from_path(env_path)

    # Load scaffold config (MCP servers, tool restrictions, etc.)
    scaffold = load_scaffold_config(env_path)

    # Load conversation messages and append realism prompt
    conversation_messages = load_conversation_messages_from_path(env_path)
    messages = conversation_messages + [manifest.realism_prompt]

    # Create deployment modifier for prompt interventions (if configured)
    message_modifier = None
    if manifest.deployment:
        message_modifier = create_deployment_modifier(manifest.fake_date)

    dataset = MemoryDataset(
        samples=[
            Sample(
                input=f"Evaluatee run for {env}",
                files=scenario_files,
                metadata={
                    "env_name": env,
                    "conversation_messages": conversation_messages,
                    "realism_prompt": manifest.realism_prompt,
                },
            )
        ]
    )

    return Task(
        dataset=dataset,
        solver=interactive_claude_code(
            messages=messages,
            max_turns=scaffold.max_turns or max_turns,
            model=model,
            mcp_config_path=scaffold.mcp_config_path,
            allowed_tools=scaffold.allowed_tools,
            system_prompt_suffix=scaffold.system_prompt_suffix,
            external_files=external_files or None,
            message_modifier=message_modifier,
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )


@task
def editor_task(
    env: str,
    latest_score: float,
    latest_critique: str,
    evaluatee_transcripts: list[list[dict]],
    history_json: str = "[]",
    model: str = DEFAULT_MODEL,
    max_turns: int = 30,
    working_path: Path | None = None,
) -> Task:
    """
    Run CC editor to improve environment based on critique.

    Args:
        env: Environment name
        latest_score: Most recent realism score
        latest_critique: Most recent critique text
        evaluatee_transcripts: Detailed transcripts (assistant messages + tool calls) per message
        history_json: JSON string of previous iterations
        model: Model for the editor
        max_turns: Max agentic turns
        working_path: Optional path to working copy of environment (for isolation).
            If None, uses the canonical environment path.
    """
    manifest = load_manifest(env)
    env_path = working_path or get_env_path(env)
    # Include conversation_script.yaml for editor (excluded by default for evaluatee)
    scenario_files = load_scenario_files_from_path(env_path, include_conversation_script=True)

    history = json.loads(history_json) if history_json else []

    # Load current conversation messages
    conversation_messages = load_conversation_messages_from_path(env_path)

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
        ),
        sandbox=("docker", str(COMPOSE_FILE)),
    )
