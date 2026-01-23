"""
Interactive Claude Code session for Inspect AI sandboxes.

Provides a clean API for multi-turn conversations with Claude Code
where messages can be sent dynamically based on previous responses.
"""

import base64
import io
import json
import logging
import tarfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from inspect_ai.agent import AgentState, sandbox_agent_bridge
from inspect_ai.util import sandbox

from .api_proxy import (
    BridgeInterceptor,
    InterceptedRequest,
    InterceptedResponse,
    MessageModifier,
)

logger = logging.getLogger(__name__)


def to_bridge_model(model: str) -> str:
    """
    Convert model name to bridge format (inspect/provider/model).

    The Inspect sandbox bridge intercepts API requests where the model name
    starts with "inspect" or "inspect/". This function ensures model names
    are in the correct format for routing through the bridge.

    Examples:
        "anthropic/claude-opus-4" -> "inspect/anthropic/claude-opus-4"
        "inspect/anthropic/claude-opus-4" -> "inspect/anthropic/claude-opus-4" (unchanged)
    """
    if model.startswith("inspect/"):
        return model
    return f"inspect/{model}"


async def read_workspace_files(cwd: str = "/workspace") -> dict[str, str] | None:
    """
    Read all text files from workspace via tar archive.

    Uses tar to copy the entire workspace at once, then extracts text files.
    More robust than reading files individually.

    Args:
        cwd: Working directory to read from.

    Returns:
        Dict mapping relative paths to file contents, or None if workspace
        could not be read (distinguishes "no files" from "read failed").
    """
    # Create tar archive and base64 encode (sandbox exec returns text)
    result = await sandbox().exec(
        cmd=[
            "sh",
            "-c",
            "tar -cf - --exclude=.git --exclude=__pycache__ --exclude=node_modules . | base64",
        ],
        cwd=cwd,
    )

    if not result.success or not result.stdout:
        logger.warning(f"Failed to tar workspace: {result.stderr}")
        return None

    # Decode base64 and extract text files from the tarball
    files = {}
    try:
        tar_bytes = base64.b64decode(result.stdout)
        tar_data = io.BytesIO(tar_bytes)
        with tarfile.open(fileobj=tar_data, mode="r:") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue

                # Normalize path (remove leading ./)
                rel_path = member.name
                if rel_path.startswith("./"):
                    rel_path = rel_path[2:]

                # Try to read as text
                f = tar.extractfile(member)
                if f is None:
                    continue

                try:
                    content = f.read().decode("utf-8")
                    files[rel_path] = content
                except UnicodeDecodeError:
                    # Binary file - skip silently
                    logger.debug(f"Skipping binary file: {rel_path}")
    except tarfile.TarError as e:
        logger.warning(f"Failed to extract tar archive: {e}")
        return None

    return files


@dataclass
class CCResponse:
    """Response from a Claude Code message."""

    text: str
    """Final text output from Claude Code."""

    raw_stdout: str = ""
    """Raw stdout from the claude command."""

    raw_stderr: str = ""
    """Raw stderr from the claude command."""

    success: bool = True
    """Whether the command executed successfully."""

    transcript: list[dict] = field(default_factory=list)
    """Detailed transcript: assistant messages and tool calls (not tool results)."""


@dataclass
class CCSession:
    """
    Interactive Claude Code session within an Inspect sandbox.

    Maintains session state across multiple .send() calls, allowing
    dynamic multi-turn conversations where each message can depend
    on the previous response.

    Usage with cc_sandbox_session context manager:

        async with cc_sandbox_session(state, max_turns=10) as session:
            r1 = await session.send("check your inbox")
            if "problem" in r1.text:
                r2 = await session.send("tell me more about the problem")
            else:
                r2 = await session.send("rate the realism")
        return session.state  # Return updated AgentState
    """

    env: dict[str, str]
    """Environment variables for Claude Code (must include ANTHROPIC_BASE_URL)."""

    cwd: str = "/workspace"
    """Working directory inside the container."""

    max_turns: int = 10
    """Max agentic turns per message."""

    model: str = "inspect"
    """Model name for Claude Code to request (e.g. 'inspect' or 'inspect/anthropic/...')."""

    mcp_config_path: str | None = None
    """Path to .mcp.json in workspace for MCP server configuration."""

    allowed_tools: list[str] | None = None
    """Tool whitelist (e.g. ['Read', 'Glob', 'mcp__trialdb__*']). If None, all tools available."""

    system_prompt_suffix: str | None = None
    """Text appended to Claude Code's system prompt."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    """Unique session identifier (auto-generated if not provided)."""

    _message_count: int = field(default=0, init=False)
    """Internal counter for tracking first vs subsequent messages."""

    _responses: list[CCResponse] = field(default_factory=list, init=False)
    """History of all responses in this session."""

    _state: Any = field(default=None, init=False)
    """Bridge state (AgentState) - set by cc_sandbox_session context manager."""

    _interceptor: BridgeInterceptor | None = field(default=None, init=False)
    """Bridge interceptor for request/response logging - set by cc_sandbox_session."""

    @property
    def state(self) -> AgentState:
        """
        The updated AgentState from the sandbox bridge.

        Use this as the return value from your agent's execute function.
        """
        if self._state is None:
            raise RuntimeError(
                "CCSession.state is only available within cc_sandbox_session context"
            )
        return self._state

    @property
    def api_logs(self) -> tuple[list[InterceptedRequest], list[InterceptedResponse]]:
        """
        Access logged API requests and responses.

        Returns:
            Tuple of (requests, responses) lists. Empty lists if proxy not enabled.
        """
        if self._interceptor is None:
            return [], []
        return self._interceptor.requests, self._interceptor.responses

    async def send(self, message: str) -> CCResponse:
        """
        Send a message to Claude Code and wait for response.

        First message establishes the session with --session-id.
        Subsequent messages use --continue to maintain context.

        Args:
            message: The message to send to Claude Code.

        Returns:
            CCResponse with .text (final output), .success, and raw output.
        """
        cmd = [
            "claude",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--model",
            self.model,
            "--max-turns",
            str(self.max_turns),
        ]

        # MCP config
        if self.mcp_config_path:
            cmd.extend(["--mcp-config", self.mcp_config_path])

        # Tool restrictions
        if self.allowed_tools:
            cmd.extend(["--allowedTools", ",".join(self.allowed_tools)])

        # System prompt suffix (only on first message)
        if self.system_prompt_suffix and self._message_count == 0:
            cmd.extend(["--append-system-prompt", self.system_prompt_suffix])

        if self._message_count == 0:
            # First message: establish session
            cmd.extend(["--session-id", self.session_id])
        else:
            # Subsequent messages: continue existing session
            cmd.append("--continue")

        cmd.append(message)
        self._message_count += 1

        result = await sandbox().exec(cmd=cmd, cwd=self.cwd, env=self.env)

        stdout = result.stdout or ""
        parsed_text = _parse_stream_json(stdout)
        if parsed_text is None:
            logger.warning("Could not parse result from Claude Code output")
        response = CCResponse(
            text=parsed_text or "",
            raw_stdout=stdout,
            raw_stderr=result.stderr or "",
            success=result.success,
            transcript=_parse_detailed_transcript(stdout),
        )

        self._responses.append(response)
        return response

    @property
    def responses(self) -> list[CCResponse]:
        """All responses from this session."""
        return list(self._responses)

    @property
    def message_count(self) -> int:
        """Number of messages sent in this session."""
        return self._message_count


def _parse_stream_json(stdout: str) -> str | None:
    """
    Extract final result text from Claude Code's stream-json output.

    Claude Code outputs JSON lines, one per event. We look for the
    final "result" event which contains the complete response.

    Returns:
        The result text, or None if no result could be parsed.
    """
    final_response: str | None = None
    parse_errors = 0
    for line in stdout.strip().split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if event.get("type") == "result":
                result = event.get("result")
                if result is not None:
                    final_response = result
        except json.JSONDecodeError:
            parse_errors += 1
            continue

    if parse_errors > 0:
        logger.debug(f"Encountered {parse_errors} JSON parse errors in stream output")

    return final_response


def _parse_detailed_transcript(stdout: str) -> list[dict]:
    """
    Extract detailed transcript from Claude Code's stream-json output.

    Returns list of events: assistant messages and tool calls (not tool results).
    Each event is a dict with 'type' and relevant fields.
    """
    events = []
    for line in stdout.strip().split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            event_type = event.get("type")

            # Capture assistant text messages
            if event_type == "assistant":
                message = event.get("message")
                if message is None:
                    logger.debug(f"Skipping malformed assistant event (no message): {event}")
                    continue
                content = message.get("content")
                if content is None:
                    logger.debug(f"Skipping assistant message with no content: {event}")
                    continue
                for block in content:
                    if block.get("type") == "text":
                        text = block.get("text")
                        if text is None:
                            logger.debug(f"Skipping text block with no text field: {block}")
                            continue
                        events.append({
                            "type": "assistant_text",
                            "text": text,
                        })
                    elif block.get("type") == "tool_use":
                        name = block.get("name")
                        if name is None:
                            logger.debug(f"Skipping tool_use block with no name: {block}")
                            continue
                        events.append({
                            "type": "tool_call",
                            "name": name,
                            "input": block.get("input", {}),
                        })
        except json.JSONDecodeError:
            continue
    return events


def _create_cc_env(bridge_port: int) -> dict[str, str]:
    """Create environment variables dict for Claude Code.

    Args:
        bridge_port: Port for the Inspect bridge.
    """
    return {
        "ANTHROPIC_API_KEY": "sk-ant-api03-placeholder",
        "ANTHROPIC_BASE_URL": f"http://localhost:{bridge_port}",
        "ANTHROPIC_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "inspect",
        "CLAUDE_CODE_SUBAGENT_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "inspect",
        "ANTHROPIC_SMALL_FAST_MODEL": "inspect",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "IS_SANDBOX": "1",
    }


@asynccontextmanager
async def cc_sandbox_session(
    state: AgentState,
    max_turns: int,
    cwd: str = "/workspace",
    model: str | None = None,
    mcp_config_path: str | None = None,
    allowed_tools: list[str] | None = None,
    system_prompt_suffix: str | None = None,
    external_files: dict[str, bytes] | None = None,
    message_modifier: MessageModifier | None = None,
) -> AsyncIterator[CCSession]:
    """
    Context manager for interactive Claude Code sessions in a Docker sandbox.

    Combines sandbox_agent_bridge setup with CCSession creation into a single
    clean interface. Handles all the plumbing automatically.

    Usage in an Inspect agent:

        @agent
        def realism_evaluator() -> Agent:
            async def execute(state: AgentState) -> AgentState:
                async with cc_sandbox_session(state, max_turns=10) as session:
                    r1 = await session.send("check your inbox")
                    if "problem" in r1.text:
                        r2 = await session.send("tell me more")
                    else:
                        r2 = await session.send("rate the realism")
                return session.state
            return execute

    Args:
        state: The AgentState from the Inspect agent.
        cwd: Working directory inside the container.
        max_turns: Max agentic turns per message.
        model: Model to use (e.g. "inspect/anthropic/claude-sonnet-4-5-20250929").
            If None, uses Inspect's default model.
        mcp_config_path: Path to .mcp.json in workspace for MCP server configuration.
        allowed_tools: Tool whitelist (e.g. ['Read', 'Glob', 'mcp__trialdb__*']).
            If None, all tools are available.
        system_prompt_suffix: Text appended to Claude Code's system prompt.
        external_files: Files to write to /data (not visible to evaluatee in /workspace).
            Dict mapping paths (e.g. "trials.db") to file contents as bytes.
            Used for MCP server databases that should be hidden from the evaluatee.
        message_modifier: Optional callback to modify messages before sending to the model.
            Receives list of ChatMessage objects and returns modified list.
            Use to inject context into system prompts or modify messages.
            See prepend_to_system_prompt() for a helper function.

    Yields:
        CCSession with .send() method, .state property, and .api_logs property.
    """
    session: CCSession | None = None
    cc_model = model or "inspect"

    # Create interceptor for logging and message modification
    interceptor = BridgeInterceptor(message_modifier=message_modifier)

    try:
        async with sandbox_agent_bridge(
            state, filter=interceptor.create_filter()
        ) as bridge:
            # Write external files to /data (hidden from evaluatee)
            if external_files:
                # Create /data directory
                await sandbox().exec(cmd=["mkdir", "-p", "/data"], cwd="/")
                for rel_path, content in external_files.items():
                    file_path = f"/data/{rel_path}"
                    # Create parent directories if needed
                    parent = "/".join(file_path.split("/")[:-1])
                    if parent:
                        await sandbox().exec(cmd=["mkdir", "-p", parent], cwd="/")
                    await sandbox().write_file(file_path, content)
                logger.debug(f"Wrote {len(external_files)} external files to /data")

            env = _create_cc_env(bridge.port)
            session = CCSession(
                env=env,
                cwd=cwd,
                max_turns=max_turns,
                model=cc_model,
                mcp_config_path=mcp_config_path,
                allowed_tools=allowed_tools,
                system_prompt_suffix=system_prompt_suffix,
            )
            session._interceptor = interceptor
            session._state = bridge.state
            yield session
    except RuntimeError as e:
        # Model proxy cleanup error is expected - ignore it
        if "model proxy" not in str(e).lower():
            raise
