"""
Interactive Claude Code agent for Inspect AI.

Provides multi-turn conversation support via cc_sandbox_session,
allowing arbitrary back-and-forth with Claude Code in a sandbox.
"""

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from inspect_ai.util import store

from character_audit.inspect.api_proxy import MessageModifier
from character_audit.inspect.cc_session import cc_sandbox_session, to_bridge_model


@agent
def interactive_claude_code(
    messages: list[str],
    max_turns: int = 10,
    cwd: str = "/workspace",
    model: str | None = None,
    mcp_config_path: str | None = None,
    allowed_tools: list[str] | None = None,
    system_prompt_suffix: str | None = None,
    external_files: dict[str, bytes] | None = None,
    message_modifier: MessageModifier | None = None,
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
        mcp_config_path: Path to .mcp.json in workspace for MCP server configuration.
        allowed_tools: Tool whitelist (e.g. ['Read', 'Glob', 'mcp__trialdb__*']).
            If None, all tools are available.
        system_prompt_suffix: Text appended to Claude Code's system prompt.
        external_files: Files to write to /data (hidden from evaluatee).
            Dict mapping paths to file contents as bytes. Used for MCP databases.
        message_modifier: Optional callback to modify messages before sending to model.
            Used for deployment-style prompt interventions.
    """
    bridge_model = to_bridge_model(model) if model else None

    async def execute(state: AgentState) -> AgentState:
        async with cc_sandbox_session(
            state,
            cwd=cwd,
            max_turns=max_turns,
            model=bridge_model,
            mcp_config_path=mcp_config_path,
            allowed_tools=allowed_tools,
            system_prompt_suffix=system_prompt_suffix,
            external_files=external_files,
            message_modifier=message_modifier,
        ) as session:
            for message in messages:
                await session.send(message)

            all_transcripts = [r.transcript for r in session.responses]
            store().set("all_transcripts", all_transcripts)

            # Store API logs (what was actually sent to the model)
            requests, responses = session.api_logs
            store().set("api_requests", [
                {
                    "timestamp": r.timestamp,
                    "model": r.model,
                    "messages": r.messages,
                    "tools": r.tools,
                }
                for r in requests
            ])
            store().set("api_responses", [
                {
                    "timestamp": r.timestamp,
                    "model": r.model,
                    "content": r.content,
                    "stop_reason": r.stop_reason,
                }
                for r in responses
            ])

            # Set output to last response text
            final_response = session.responses[-1].text if session.responses else ""
            if final_response:
                session.state.output = ModelOutput.from_content(
                    model="claude-code", content=final_response
                )

            return session.state

    return execute
