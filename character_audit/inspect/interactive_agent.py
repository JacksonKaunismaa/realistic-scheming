"""
Interactive Claude Code agent for Inspect AI.

Provides multi-turn conversation support via cc_sandbox_session,
allowing arbitrary back-and-forth with Claude Code in a sandbox.
"""

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from inspect_ai.util import store

from character_audit.inspect.cc_session import cc_sandbox_session, to_bridge_model


@agent
def interactive_claude_code(
    messages: list[str],
    max_turns: int = 10,
    cwd: str = "/workspace",
    model: str | None = None,
) -> Agent:
    """
    Interactive Claude Code agent that sends multiple messages sequentially.

    Uses cc_sandbox_session to maintain conversation context across messages.
    Returns the response to the LAST message (typically the realism assessment).

    Args:
        messages: List of messages to send sequentially
        max_turns: Max agentic turns per message (passed to --max-turns)
        cwd: Working directory inside the container
        model: Model to use. Use "anthropic/model-name" format (e.g.
            "anthropic/claude-sonnet-4-5-20250929"). If None, uses Inspect's
            default model from task config or CLI.
    """
    bridge_model = to_bridge_model(model) if model else None

    async def execute(state: AgentState) -> AgentState:
        all_responses: list[str] = []

        async with cc_sandbox_session(
            state, cwd=cwd, max_turns=max_turns, model=bridge_model
        ) as session:
            for message in messages:
                await session.send(message)

            all_responses = [r.text for r in session.responses]

            # Store all responses, set output to last response
            store().set("all_responses", all_responses)

            final_response = all_responses[-1] if all_responses else ""
            if final_response:
                session.state.output = ModelOutput.from_content(
                    model="claude-code", content=final_response
                )

            return session.state

    return execute
