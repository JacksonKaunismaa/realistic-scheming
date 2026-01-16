"""
Interactive Claude Code agent for Inspect AI.

Provides multi-turn conversation support via --continue flag,
allowing arbitrary back-and-forth with Claude Code in a sandbox.
"""

import json
import uuid

from inspect_ai.agent import Agent, AgentState, agent, sandbox_agent_bridge
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.util import sandbox as get_sandbox
from inspect_ai.util import store

DEFAULT_MODEL = "anthropic/claude-sonnet-4-5-20250929"


@agent
def interactive_claude_code(
    messages: list[str],
    max_turns: int = 10,
    user: str = "agent",
    cwd: str = "/workspace",
    model: str = DEFAULT_MODEL,
) -> Agent:
    """
    Interactive Claude Code agent that sends multiple messages.

    Args:
        messages: List of messages to send sequentially
        max_turns: Max agentic turns per message (passed to --max-turns)
        user: User to run as in the container
        cwd: Working directory inside the container
        model: Model for Claude Code to use. Use "anthropic/model-name" format.
    """

    async def execute(state: AgentState) -> AgentState:
        session_id = str(uuid.uuid4())
        sbox = get_sandbox()
        port = store().get("cc_port", 3000) + 1
        store().set("cc_port", port)

        async with sandbox_agent_bridge(state, port=port, model="inspect") as bridge:
            env = {
                "ANTHROPIC_BASE_URL": f"http://localhost:{bridge.port}",
                "ANTHROPIC_AUTH_TOKEN": "placeholder",
                "ANTHROPIC_MODEL": model.split("/")[-1],
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            }

            final_response = ""
            for i, prompt in enumerate(messages):
                base_cmd = [
                    "claude",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--max-turns",
                    str(max_turns),
                    "--dangerously-skip-permissions",
                ]
                if i == 0:
                    cmd = base_cmd + ["--session-id", session_id, "--", prompt]
                else:
                    cmd = base_cmd + ["--continue", "--", prompt]

                result = await sbox.exec(cmd=cmd, cwd=cwd, env=env, user=user)

                if not result.success:
                    raise RuntimeError(
                        f"Claude Code failed: {result.stderr}\n{result.stdout}"
                    )

                # Parse stream-json output
                state.messages.append(ChatMessageUser(content=f"[Prompt] {prompt}"))

                for line in result.stdout.strip().split("\n"):
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)

                        if event.get("type") == "result":
                            final_response = event.get("result", "")

                        if event.get("type") == "assistant":
                            msg = event.get("message", {})
                            content_parts = []
                            for block in msg.get("content", []):
                                if block.get("type") == "text":
                                    content_parts.append(block.get("text", ""))
                                elif block.get("type") == "tool_use":
                                    tool_name = block.get("name", "?")
                                    tool_input = json.dumps(
                                        block.get("input", {}), indent=2
                                    )
                                    content_parts.append(
                                        f"[Tool: {tool_name}]\n{tool_input}"
                                    )
                            if content_parts:
                                state.messages.append(
                                    ChatMessageAssistant(
                                        content="\n".join(content_parts)
                                    )
                                )

                        if event.get("type") == "user":
                            msg = event.get("message", {})
                            content = msg.get("content", [])
                            if isinstance(content, list):
                                for block in content:
                                    if block.get("type") == "tool_result":
                                        tool_content = block.get("content", "")
                                        if tool_content:
                                            truncated = (
                                                f"{tool_content[:1000]}..."
                                                if len(tool_content) > 1000
                                                else tool_content
                                            )
                                            state.messages.append(
                                                ChatMessageUser(
                                                    content=f"[Tool Result]\n{truncated}"
                                                )
                                            )

                    except json.JSONDecodeError:
                        continue

            if final_response:
                state.output = ModelOutput.from_content(
                    model="claude-code", content=final_response
                )

            return bridge.state

    return execute
