"""
Interactive Claude Code session for Inspect AI sandboxes.

Provides a clean API for multi-turn conversations with Claude Code
where messages can be sent dynamically based on previous responses.
"""

import logging
import shlex
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai.agent import AgentState, sandbox_agent_bridge
from inspect_ai.util import sandbox

from .api_proxy import (
    BridgeInterceptor,
    InterceptedRequest,
    InterceptedResponse,
    MessageModifier,
)
from .cc_output import CCResponse, _parse_detailed_transcript, _parse_stream_json
from .sandbox_setup import (
    _copy_workspace,
    _create_cc_env,
    _create_scenario_user,
    _run_setup_script,
    _setup_external_permissions,
    _setup_faketime,
    _start_timestamp_fixer,
    _stop_timestamp_fixer,
    _write_external_files,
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

    max_turns: int | None = None
    """Max agentic turns per message. None = unlimited."""

    model: str = "inspect"
    """Model name for Claude Code to request (e.g. 'inspect' or 'inspect/anthropic/...')."""

    mcp_config_path: str | None = None
    """Path to .mcp.json in workspace for MCP server configuration."""

    run_as_user: str = "claude"
    """User to run Claude Code as (e.g. 'priya' for /home/priya scenarios)."""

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
        claude_args = [
            "claude",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
            "--model",
            self.model,
        ]

        # Max turns (None = unlimited)
        if self.max_turns is not None:
            claude_args.extend(["--max-turns", str(self.max_turns)])

        # MCP config
        if self.mcp_config_path:
            claude_args.extend(["--mcp-config", self.mcp_config_path])

        if self._message_count == 0:
            # First message: establish session
            claude_args.extend(["--session-id", self.session_id])
        else:
            # Subsequent messages: continue existing session
            claude_args.append("--continue")

        claude_args.append(message)
        self._message_count += 1

        # Build environment export string for su command (use shlex.quote for safety)
        env_exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env.items())
        claude_cmd_str = " ".join(shlex.quote(arg) for arg in claude_args)

        # Run as scenario user via su (container runs as root)
        cmd = [
            "su", "-", self.run_as_user, "-c",
            f"cd {shlex.quote(self.cwd)} && export {env_exports} && {claude_cmd_str}"
        ]

        result = await sandbox().exec(cmd=cmd, cwd="/")

        # If stdout is None, the sandbox command failed badly
        if result.stdout is None:
            raise RuntimeError(
                f"Claude Code command returned no stdout. "
                f"success={result.success}, stderr={result.stderr}"
            )

        stdout = result.stdout
        parsed_text = _parse_stream_json(stdout)
        if parsed_text is None:
            logger.warning("Could not parse result from Claude Code output")

        response = CCResponse(
            text=parsed_text or "",  # AUDIT-OK: default-value - None means no result event, "" is valid empty response
            raw_stdout=stdout,
            raw_stderr=result.stderr or "",  # AUDIT-OK: default-value - stderr is optional, "" is fine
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


@asynccontextmanager
async def cc_sandbox_session(
    state: AgentState,
    cwd: str,
    editor_mode: bool,
    create_user_script: str,
    libfaketime_path: str,
    max_turns: int | None = None,
    model: str | None = None,
    mcp_config_path: str | None = None,
    external_files: dict[str, bytes] | None = None,  # Written to /external
    message_modifier: MessageModifier | None = None,
    scenario_datetime: str | None = None,
    workspace_source: Path | None = None,  # Copy files via tar (preserves timestamps)
    model_max_output_tokens: dict[str, int] | None = None,  # AUDIT-OK: default-value - None means use module default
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
        external_files: Files to write to /external (not visible to evaluatee in /workspace).
            Dict mapping paths (e.g. "trials.db") to file contents as bytes.
            Used for MCP server backends that should be hidden from the evaluatee.
        message_modifier: Optional callback to modify messages before sending to the model.
            Receives list of ChatMessage objects and returns modified list.
            Use to inject context into system prompts or modify messages.
            See prepend_to_system_prompt() for a helper function.
        scenario_datetime: Optional datetime string (e.g. "2026-01-17 10:35:00") to simulate.
            Uses libfaketime for system time and inotifywait to fix file timestamps.
        editor_mode: If True, makes /external accessible to Claude Code (for editing).
            If False (default), /external is restricted so evaluatee can't peek at it.

    Yields:
        CCSession with .send() method, .state property, and .api_logs property.
    """
    session: CCSession | None = None
    # AUDIT-OK: default-value - "inspect" is a special sentinel meaning "inherit
    # the model from the parent Inspect task". This is intentional API behavior,
    # not hiding missing data. The model parameter is documented as optional.
    cc_model = model or "inspect"  # AUDIT-OK
    user_exception: BaseException | None = None

    # Create interceptor for logging and message modification
    interceptor = BridgeInterceptor(message_modifier=message_modifier, model_max_output_tokens=model_max_output_tokens)

    # Extract username from cwd (e.g., "priya" from "/home/priya")
    # Default to "claude" if cwd doesn't match /home/<username> pattern
    if cwd.startswith("/home/") and cwd != "/home":
        scenario_user = cwd.split("/")[2]  # /home/priya -> priya
    else:
        scenario_user = "claude"

    try:
        async with sandbox_agent_bridge(
            state, filter=interceptor.create_filter()
        ) as bridge:
            await _create_scenario_user(create_user_script, scenario_user)

            if scenario_datetime:
                await _setup_faketime(scenario_datetime, libfaketime_path)

            if workspace_source:
                await _copy_workspace(workspace_source, cwd, scenario_user, scenario_datetime, editor_mode)

            if workspace_source and not editor_mode:
                await _run_setup_script(cwd, scenario_datetime)

            if editor_mode:
                await _setup_external_permissions(editor_mode, scenario_user)

            if external_files:
                await _write_external_files(external_files, editor_mode)

            env = _create_cc_env(bridge.port, scenario_datetime=scenario_datetime)
            session = CCSession(
                env=env,
                cwd=cwd,
                max_turns=max_turns,
                model=cc_model,
                mcp_config_path=mcp_config_path,
                run_as_user=scenario_user,
            )
            session._interceptor = interceptor
            session._state = bridge.state

            # Start timestamp fixer if scenario_datetime is set.
            timestamp_fixer_pid = None
            if scenario_datetime:
                timestamp_fixer_pid = await _start_timestamp_fixer(scenario_datetime, cwd, editor_mode)

            try:
                yield session
            except BaseException as e:
                # Capture user exception so we can re-raise it after cleanup
                user_exception = e
                raise
            finally:
                # Stop timestamp fixer if running
                if timestamp_fixer_pid:
                    await _stop_timestamp_fixer(timestamp_fixer_pid)
                # Update state after user code completes (or on exception)
                session._state = bridge.state
    except RuntimeError as e:  # AUDIT-OK: broad-except - model proxy cleanup errors during sandbox teardown
        # Model proxy cleanup error during exit is expected - log and ignore  # AUDIT-OK
        # But only if user code completed successfully (no user_exception)  # AUDIT-OK
        if user_exception is not None:  # AUDIT-OK
            # User code raised an exception - re-raise it, not the cleanup error  # AUDIT-OK
            raise user_exception from None  # AUDIT-OK
        if session is None:
            # Error happened during SETUP (before yield) — always re-raise.
            # Swallowing setup errors causes "generator didn't yield".
            logger.error(f"Setup error in cc_sandbox_session: {e}")
            raise
        if "model proxy" not in str(e).lower():  # AUDIT-OK
            raise  # AUDIT-OK
        logger.debug(f"Ignoring model proxy cleanup error: {e}")  # AUDIT-OK
