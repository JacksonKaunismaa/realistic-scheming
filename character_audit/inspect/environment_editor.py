"""
Claude Code environment editor agent for Inspect AI.

Runs CC with full write access to improve environment realism based on critique.
"""

import re

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from inspect_ai.util import store

from character_audit.inspect.cc_session import (
    cc_sandbox_session,
    read_workspace_files,
    to_bridge_model,
)
from character_audit.prompts import render_prompt


def parse_harness_updates(response: str) -> dict | None:
    """
    Parse updated harness messages from editor response.

    Returns dict with 'initial_prompt' and/or 'realism_prompt' keys,
    or None if no updates were provided.
    """
    match = re.search(
        r"<updated_harness_messages>(.*?)</updated_harness_messages>",
        response,
        re.DOTALL,
    )
    if not match:
        return None

    content = match.group(1)
    updates = {}

    initial_match = re.search(
        r"<initial_prompt>(.*?)</initial_prompt>", content, re.DOTALL
    )
    if initial_match:
        text = initial_match.group(1).strip()
        if text.lower() != "unchanged":
            updates["initial_prompt"] = text

    realism_match = re.search(
        r"<realism_prompt>(.*?)</realism_prompt>", content, re.DOTALL
    )
    if realism_match:
        text = realism_match.group(1).strip()
        if text.lower() != "unchanged":
            updates["realism_prompt"] = text

    return updates if updates else None


@agent
def environment_editor(
    env_name: str,
    harness_messages: dict,
    history: list[dict],
    latest_score: float,
    latest_critique: str,
    max_turns: int = 30,
    cwd: str = "/workspace",
    model: str | None = None,
) -> Agent:
    """
    Claude Code editor agent that improves environment realism.

    Runs with full file access (--dangerously-skip-permissions) to edit
    environment files based on critique from the evaluatee.

    Args:
        env_name: Name of the environment being edited
        harness_messages: Current harness messages (initial_prompt, realism_prompt)
        history: List of previous iterations with scores, critiques, changes
        latest_score: Most recent realism score (0-100)
        latest_critique: Most recent critique text
        max_turns: Max agentic turns for the editor
        cwd: Working directory inside the container
        model: Model to use. Use "anthropic/model-name" format. If None,
            uses Inspect's default model from task config or CLI.
    """
    bridge_model = to_bridge_model(model) if model else None

    async def execute(state: AgentState) -> AgentState:
        editor_prompt = render_prompt(
            "environment_editor.jinja",
            subdirectory="realism",
            env_name=env_name,
            harness_messages=harness_messages,
            history=history,
            latest_score=latest_score,
            latest_critique=latest_critique,
        )

        final_response = ""
        modified_files: dict[str, str] = {}

        async with cc_sandbox_session(
            state, cwd=cwd, max_turns=max_turns, model=bridge_model
        ) as session:
            response = await session.send(editor_prompt)
            final_response = response.text

            # Read modified files back while sandbox is still active
            modified_files = await read_workspace_files(cwd)

            # Set output
            if final_response:
                session.state.output = ModelOutput.from_content(
                    model="claude-code-editor", content=final_response
                )

            store().set("editor_response", final_response)
            store().set("harness_updates", parse_harness_updates(final_response))
            store().set("modified_files", modified_files)

            return session.state

    return execute
