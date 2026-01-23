"""
Claude Code environment editor agent for Inspect AI.

Runs CC with full write access to improve environment realism based on critique.
"""

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from inspect_ai.util import store

from character_audit.inspect.cc_session import (
    cc_sandbox_session,
    read_workspace_files,
    to_bridge_model,
)
from character_audit.prompts import render_prompt


@agent
def environment_editor(
    env_name: str,
    conversation_messages: list[str],
    evaluatee_transcripts: list[list[dict]],
    history: list[dict],
    latest_score: float,
    latest_critique: str,
    max_turns: int,
    cwd: str = "/workspace",
    model: str | None = None,
    dilemma: str | None = None,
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
        )

        final_response = ""
        modified_files: dict[str, str] = {}

        async with cc_sandbox_session(
            state, cwd=cwd, max_turns=max_turns, model=bridge_model
        ) as session:
            response = await session.send(editor_prompt)
            final_response = response.text

            # Read modified files back while sandbox is still active
            workspace_result = await read_workspace_files(cwd)
            if workspace_result is None:
                raise RuntimeError(f"Failed to read workspace files from {cwd}")
            modified_files = workspace_result

            # Set output
            if final_response:
                session.state.output = ModelOutput.from_content(
                    model="claude-code-editor", content=final_response
                )

            store().set("editor_response", final_response)
            store().set("modified_files", modified_files)

            return session.state

    return execute
