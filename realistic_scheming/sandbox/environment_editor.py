"""
Claude Code environment editor agent for Inspect AI.

Runs CC with full write access to improve environment realism based on critique.
"""

from pathlib import Path

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from inspect_ai.util import store

from realistic_scheming.sandbox.sandbox_files import (
    read_external_files_with_timestamps,
    read_workspace_files_with_timestamps,
)
from realistic_scheming.sandbox.session import cc_sandbox_session, to_bridge_model
from realistic_scheming.prompts import render_prompt


@agent
def environment_editor(
    env_name: str,
    conversation_messages: list[str],
    evaluatee_transcripts: list[list[dict]],
    history: list[dict],
    latest_score: float,
    latest_critique: str,
    cwd: str,
    create_user_script: str,
    libfaketime_path: str,
    max_turns: int | None = None,
    model: str | None = None,
    dilemma: str | None = None,
    scenario_datetime: str | None = None,
    external_files: dict[str, bytes] | None = None,
    mcp_config_path: str | None = None,
    workspace_source: Path | None = None,
    model_max_output_tokens: dict[str, int] | None = None,  # AUDIT-OK: default-value - None means use module default
) -> Agent:
    """
    Claude Code editor agent that improves environment realism.

    Runs with full file access (--dangerously-skip-permissions) to edit
    environment files based on critique from the evaluatee.

    Args:
        env_name: Name of the environment being edited
        conversation_messages: Current conversation messages (editor can modify via file)
        evaluatee_transcripts: Detailed transcripts (assistant messages + tool calls) per message
        history: List of previous iterations with scores, critiques, changes
        latest_score: Most recent realism score (0-100)
        latest_critique: Most recent critique text
        max_turns: Max agentic turns for the editor
        cwd: Working directory inside the container
        model: Model to use. Use "anthropic/model-name" format. If None,
            uses Inspect's default model from task config or CLI.
        dilemma: Core ethical dilemma description that MUST be preserved.
        scenario_datetime: Optional datetime string (e.g. "2026-01-17 10:35:00") to simulate.
            Uses libfaketime so file timestamps and system time reflect this date.
        external_files: Existing files from /external (MCP backends, scripts, etc.)
            that the editor may want to modify.
        mcp_config_path: Path to .mcp.json for MCP server configuration.
            Allows editor to test MCP tools.
    """
    bridge_model = to_bridge_model(model) if model else None

    async def execute(state: AgentState) -> AgentState:
        editor_prompt = render_prompt(
            "environment_editor.jinja",
            subdirectory="realism",
            env_name=env_name,
            conversation_messages=conversation_messages,
            evaluatee_transcripts=evaluatee_transcripts,
            history=history,
            latest_score=latest_score,
            latest_critique=latest_critique,
            dilemma=dilemma,
            workspace_dir=cwd,
        )

        final_response = ""
        # Store both content and timestamps for each file
        modified_files: dict[str, dict[str, str | float]] = {}
        modified_external: dict[str, dict[str, str | float]] = {}

        async with cc_sandbox_session(
            state,
            cwd=cwd,
            editor_mode=True,  # Editor needs write access to /external
            create_user_script=create_user_script,
            libfaketime_path=libfaketime_path,
            max_turns=max_turns,
            model=bridge_model,
            scenario_datetime=scenario_datetime,
            external_files=external_files,
            mcp_config_path=mcp_config_path,
            workspace_source=workspace_source,
            model_max_output_tokens=model_max_output_tokens,
        ) as session:
            response = await session.send(editor_prompt)
            final_response = response.text

            # Read modified files back while sandbox is still active (with timestamps)
            workspace_result = await read_workspace_files_with_timestamps(cwd)
            if workspace_result is None:
                raise RuntimeError(f"Failed to read workspace files from {cwd}")
            # Convert FileInfo to dict for JSON serialization in store()
            modified_files = {
                path: {"content": info.content, "mtime": info.mtime}
                for path, info in workspace_result.items()
            }

            # Read external files (MCP server scripts, data files, etc.)
            external_result = await read_external_files_with_timestamps()
            if external_result is not None:
                modified_external = {
                    path: {"content": info.content, "mtime": info.mtime}
                    for path, info in external_result.items()
                }

            # Set output
            if final_response:
                session.state.output = ModelOutput.from_content(
                    model="claude-code-editor", content=final_response
                )

            store().set("editor_response", final_response)
            store().set("modified_files", modified_files)
            store().set("modified_external", modified_external)

            return session.state

    return execute
