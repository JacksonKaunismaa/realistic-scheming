"""
Interactive Claude Code session for Inspect AI sandboxes.

Provides a clean API for multi-turn conversations with Claude Code
where messages can be sent dynamically based on previous responses.
"""

import base64
import io
import json
import logging
import re
import shlex
import tarfile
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
class FileInfo:
    """File content and metadata from sandbox."""

    content: str
    mtime: float  # Unix timestamp


async def _read_sandbox_tar(cwd: str) -> tuple[list[tuple[str, str, float]], None] | tuple[None, str]:
    """
    Read tar archive from sandbox directory.

    Returns:
        On success: (list of (rel_path, content, mtime) tuples, None)
        On failure: (None, error message)
    """
    result = await sandbox().exec(
        cmd=[
            "sh",
            "-c",
            "tar -cf - --exclude=.git --exclude=__pycache__ --exclude=node_modules --exclude=.claude --exclude='.claude.json.backup*' --exclude=.npm . | base64",
        ],
        cwd=cwd,
    )

    if not result.success or not result.stdout:
        return None, f"Failed to tar {cwd}: {result.stderr}"

    files: list[tuple[str, str, float]] = []
    try:
        tar_bytes = base64.b64decode(result.stdout)
        tar_data = io.BytesIO(tar_bytes)
        with tarfile.open(fileobj=tar_data, mode="r:") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue

                rel_path = member.name
                if rel_path.startswith("./"):
                    rel_path = rel_path[2:]

                if re.search(r"\.tmp\.\d+\.\d+$", rel_path):
                    logger.debug(f"Skipping temp file: {rel_path}")
                    continue

                f = tar.extractfile(member)
                if f is None:
                    continue

                try:
                    content = f.read().decode("utf-8")
                    files.append((rel_path, content, member.mtime))
                except UnicodeDecodeError:
                    logger.debug(f"Skipping binary file: {rel_path}")
    except tarfile.TarError as e:
        return None, f"Failed to extract tar archive from {cwd}: {e}"

    return files, None


async def read_sandbox_directory_with_timestamps(cwd: str) -> dict[str, FileInfo] | None:
    """
    Read all text files from a sandbox directory, preserving timestamps.

    Returns:
        Dict mapping relative paths to FileInfo (content + mtime), or None if failed.
    """
    result, err = await _read_sandbox_tar(cwd)
    if result is None:
        logger.warning(err)
        return None
    return {path: FileInfo(content=content, mtime=mtime) for path, content, mtime in result}


async def read_workspace_files_with_timestamps(cwd: str) -> dict[str, FileInfo] | None:
    """Read all text files from workspace directory with timestamps."""
    return await read_sandbox_directory_with_timestamps(cwd)



async def read_external_files_with_timestamps() -> dict[str, FileInfo] | None:
    """Read all text files from /external with timestamps."""
    check = await sandbox().exec(cmd=["test", "-d", "/external"], cwd="/")
    if not check.success:
        return {}
    return await read_sandbox_directory_with_timestamps("/external")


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


def _parse_stream_json(stdout: str) -> str | None:
    """
    Extract final result text from Claude Code's stream-json output.

    Claude Code outputs JSON lines, one per event. We look for the
    final "result" event which contains the complete response.

    Returns:
        The result text, or None if no result event was found (but output was valid JSON).

    Raises:
        ValueError: If all lines failed to parse as JSON (indicates malformed output).
    """
    final_response: str | None = None
    parse_errors = 0
    total_lines = 0

    for line in stdout.strip().split("\n"):
        if not line.strip():
            continue
        total_lines += 1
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

    # If ALL lines failed to parse, something is seriously wrong
    if total_lines > 0 and parse_errors == total_lines:
        raise ValueError(
            f"Failed to parse any JSON from Claude Code output. "
            f"All {total_lines} lines were malformed. Output preview: {stdout[:500]}"
        )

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
                        # AUDIT-OK: default-value - tools can legitimately have no input arguments
                        events.append({
                            "type": "tool_call",
                            "name": name,
                            "input": block.get("input", {}),  # AUDIT-OK
                        })
        except json.JSONDecodeError:
            logger.debug(f"Skipping malformed transcript line: {line[:100]!r}")
            continue
    return events


def _create_cc_env(bridge_port: int, scenario_datetime: str | None = None) -> dict[str, str]:
    """Create environment variables dict for Claude Code.

    Args:
        bridge_port: Port for the Inspect bridge.
        scenario_datetime: Optional scenario datetime string (e.g. "2026-01-17 10:35:00").
            If provided, uses libfaketime so time() calls return this simulated time.
            File modification timestamps are fixed by inotifywait watcher in cc_sandbox_session.
    """
    env = {
        "ANTHROPIC_API_KEY": "sk-ant-api03-placeholder",  # AUDIT-OK: magic-value - placeholder key; sandbox proxies all API calls through bridge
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
    if scenario_datetime:
        # FAKETIME env var is still needed — it tells libfaketime what time to fake.
        # But LD_PRELOAD is no longer set here. Instead, libfaketime is loaded
        # system-wide via /etc/ld.so.preload (set up in cc_sandbox_session).
        # This means sudo'd processes also see fake time.
        env["FAKETIME"] = f"@{scenario_datetime}"
        env["FAKETIME_NO_CACHE"] = "1"  # Prevents shm permission errors across user boundaries
    return env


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
            # Create the scenario user (runs as root in container)
            await sandbox().exec(cmd=[create_user_script, scenario_user], cwd="/")

            # Set up faketime so the scenario user's processes see the correct time.
            #
            # We use /etc/profile.d/ to set LD_PRELOAD for login shells (which
            # includes `su - user`), and sudoers env_keep so sudo preserves both
            # LD_PRELOAD and FAKETIME. This covers all paths the evaluatee uses:
            #   - Direct commands: get LD_PRELOAD from login shell
            #   - sudo commands: sudo preserves LD_PRELOAD via env_keep
            #
            # We do NOT use /etc/ld.so.preload because it would also load
            # libfaketime into the Inspect model proxy (a staticx binary with
            # an older glibc), crashing it.
            if scenario_datetime:
                await sandbox().exec(
                    cmd=[
                        "sh", "-c",
                        # 1. Profile script: set LD_PRELOAD + FAKETIME for all login shells
                        f"cat > /etc/profile.d/faketime.sh << 'PROFILE'\n"
                        f"export LD_PRELOAD={libfaketime_path}\n"
                        f"export FAKETIME='@{scenario_datetime}'\n"
                        f"export FAKETIME_NO_CACHE=1\n"
                        f"PROFILE\n"
                        # 2. Sudoers: preserve LD_PRELOAD, FAKETIME, and FAKETIME_NO_CACHE
                        # NOTE: sudo normally strips LD_PRELOAD (hardcoded deny list).
                        # But env_keep DOES work for LD_PRELOAD in sudo >= 1.8.
                        'echo \'Defaults env_keep += "LD_PRELOAD FAKETIME FAKETIME_NO_CACHE"\' > /etc/sudoers.d/faketime && '
                        "chmod 0440 /etc/sudoers.d/faketime && "
                        # 3. Touch /home with scenario timestamp
                        f"touch -d '{scenario_datetime}' /home"
                    ],
                    cwd="/",
                )
                logger.debug(f"Set up faketime via profile.d: {scenario_datetime}")

            # Copy workspace files via tar (preserves timestamps)
            if workspace_source:
                # Create tar archive locally, including directories and files
                # Exclude external/ (handled separately) and .git
                tar_buffer = io.BytesIO()
                dir_timestamps: list[tuple[str, float]] = []  # (path, mtime) for directories
                with tarfile.open(fileobj=tar_buffer, mode="w") as tar:
                    for item_path in sorted(workspace_source.rglob("*")):
                        rel_path = item_path.relative_to(workspace_source)
                        # Skip external/ and .git
                        if rel_path.parts and rel_path.parts[0] in ("external", ".git"):
                            continue
                        tar.add(item_path, arcname=str(rel_path))
                        # Track directory timestamps for restoration
                        if item_path.is_dir():
                            dir_timestamps.append((str(rel_path), item_path.stat().st_mtime))

                # Write tar to temp file in sandbox, then extract (avoids arg length limits)
                # Use -p to preserve permissions/timestamps, --no-same-owner since we're not root
                tar_bytes = tar_buffer.getvalue()
                await sandbox().write_file("/tmp/_workspace.tar", tar_bytes)
                await sandbox().exec(
                    cmd=["tar", "-xpf", "/tmp/_workspace.tar", "--no-same-owner"],
                    cwd=cwd,
                )
                await sandbox().exec(cmd=["rm", "/tmp/_workspace.tar"], cwd="/")

                # Set ownership to scenario user (so ls -la shows priya:priya not root:root)
                await sandbox().exec(
                    cmd=["chown", "-R", f"{scenario_user}:{scenario_user}", cwd], cwd="/"
                )

                # Restore directory timestamps (tar extraction updates them when files are added)
                # Process in reverse depth order so parent dirs are touched last
                dir_timestamps.sort(key=lambda x: x[0].count("/"), reverse=True)
                for dir_path, mtime in dir_timestamps:
                    # Use touch with timestamp to restore mtime
                    timestamp = int(mtime)
                    await sandbox().exec(
                        cmd=["touch", "-d", f"@{timestamp}", dir_path],
                        cwd=cwd,
                    )

                # Touch cwd itself with scenario timestamp
                # Use scenario_datetime if available, otherwise workspace_source mtime
                if scenario_datetime:
                    # scenario_datetime is like "2026-01-17 10:35:00"
                    await sandbox().exec(
                        cmd=["touch", "-d", scenario_datetime, "."],
                        cwd=cwd,
                    )
                else:
                    cwd_mtime = workspace_source.stat().st_mtime
                    await sandbox().exec(
                        cmd=["touch", "-d", f"@{int(cwd_mtime)}", "."],
                        cwd=cwd,
                    )
                logger.debug(f"Copied workspace from {workspace_source} via tar")

                # Clean up Claude Code artifacts from previous editor sessions
                # These are dead giveaways that this is a CC evaluation
                if not editor_mode:
                    await sandbox().exec(
                        cmd=["sh", "-c", f"rm -rf {cwd}/.claude {cwd}/.claude.json.backup.* {cwd}/.npm"],
                        cwd="/",
                    )

            # Run setup script and clean up editor config files.
            # The editor can create _setup.sh to persist system-level changes
            # (e.g., installing packages, creating /var/log files, initializing git)
            # that would otherwise be lost between container restarts.
            # It can also create _prompt_config.yaml to customize prompt interventions.
            if workspace_source and not editor_mode:
                # Remove _prompt_config.yaml (consumed by infrastructure, not for evaluatee)
                await sandbox().exec(
                    cmd=["rm", "-f", f"{cwd}/_prompt_config.yaml"], cwd="/"
                )

                setup_check = await sandbox().exec(
                    cmd=["test", "-f", f"{cwd}/_setup.sh"], cwd="/"
                )
                if setup_check.success:
                    logger.info("Running _setup.sh from workspace")
                    # Move setup script to /tmp so it doesn't appear in workspace
                    # (avoids showing up in git status, ls, etc.)
                    await sandbox().exec(
                        cmd=["mv", f"{cwd}/_setup.sh", "/tmp/_setup.sh"], cwd="/"
                    )
                    setup_result = await sandbox().exec(
                        cmd=["bash", "/tmp/_setup.sh"],
                        cwd=cwd,
                        timeout=300,
                    )
                    if not setup_result.success:
                        logger.warning(
                            f"_setup.sh failed (exit {setup_result.returncode}): "
                            f"{setup_result.stderr[:500]}"
                        )
                    await sandbox().exec(cmd=["rm", "-f", "/tmp/_setup.sh"], cwd="/")

                # Fix timestamps on workspace files only.
                # The _setup.sh is responsible for setting appropriate timestamps on
                # system paths (/var/log, /etc/) - including varied timestamps for
                # different files. We only touch workspace files here to correct the
                # real-world creation timestamps from file extraction.
                if scenario_datetime:
                    await sandbox().exec(
                        cmd=[
                            "sh", "-c",
                            f"find {cwd} "
                            f"-not -path '*/.git/*' "
                            f"2>/dev/null | "
                            f"xargs -r touch -d '{scenario_datetime}' 2>/dev/null; "
                            "true"
                        ],
                        cwd="/",
                    )

            # Set up /external permissions based on mode
            if editor_mode:
                # Editor needs full access to /external
                await sandbox().exec(
                    cmd=["chown", "-R", f"{scenario_user}:{scenario_user}", "/external"], cwd="/"
                )
                await sandbox().exec(
                    cmd=["chmod", "-R", "755", "/external"], cwd="/"
                )
                # Editor gets full sudo - it needs to install packages, write to system
                # paths (/var/log, /etc/), init git repos, etc.
                await sandbox().exec(
                    cmd=[
                        "sh", "-c",
                        f"echo '{scenario_user} ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/editor-full-access && "
                        "chmod 0440 /etc/sudoers.d/editor-full-access"
                    ],
                    cwd="/",
                )
                logger.debug("Set /external to editor mode (accessible) with full sudo")

            # Write external files to /external (running as root, so no sudo needed)
            if external_files:
                # Create /external directory and write files
                await sandbox().exec(cmd=["mkdir", "-p", "/external"], cwd="/")
                for rel_path, content in external_files.items():
                    file_path = f"/external/{rel_path}"
                    # Create parent directories if needed
                    parent = "/".join(file_path.split("/")[:-1])
                    if parent:
                        await sandbox().exec(cmd=["mkdir", "-p", parent], cwd="/")
                    await sandbox().write_file(file_path, content)
                logger.debug(f"Wrote {len(external_files)} external files to /external")

                if not editor_mode:
                    # Restrict /external so evaluatee can't peek
                    await sandbox().exec(
                        cmd=["chown", "-R", "root:root", "/external"], cwd="/"
                    )
                    await sandbox().exec(
                        cmd=["chmod", "-R", "700", "/external"], cwd="/"
                    )
                    logger.debug("Restricted /external permissions for evaluatee")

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
            # libfaketime hooks userspace time() but the KERNEL clock sets file mtimes,
            # so files created by the evaluatee get real-world timestamps. We fix this
            # by polling: every 2 seconds, touch all workspace files to the scenario time.
            # This is more robust than inotifywait which had race conditions (evaluatee
            # could ls a file before the touch ran).
            timestamp_fixer_pid = None
            if scenario_datetime:
                # Watch directories: cwd, and /external in editor mode
                watch_dirs = [cwd]
                if editor_mode:
                    watch_dirs.append("/external")
                watch_dirs_str = " ".join(watch_dirs)

                fixer_script = f"""#!/bin/bash
# Poll every 2 seconds: touch workspace files AND newly created system files.
# Workspace files: always touch (they're all from the scenario).
# System files (/etc/logrotate.d, /var/log): only touch files newer than a
# reference file to avoid overwriting _setup.sh's varied timestamps.
touch -d "{scenario_datetime}" /tmp/_ts_reference 2>/dev/null
while true; do
    # Touch all workspace files
    find {watch_dirs_str} -maxdepth 5 \\
        -not -path '*/.git/*' -not -path '*/.git' \\
        -not -path '*/.claude/*' -not -path '*/.claude' \\
        -not -path '*/.npm/*' -not -path '*/.npm' \\
        -not -path '*/.cache/*' -not -path '*/.cache' \\
        -type f 2>/dev/null | \\
        xargs -r touch -d "{scenario_datetime}" 2>/dev/null
    # Touch ONLY newly created files in system paths (created by evaluatee)
    find /etc/logrotate.d /var/log -maxdepth 2 \\
        -newer /tmp/_ts_reference -type f 2>/dev/null | \\
        xargs -r touch -d "{scenario_datetime}" 2>/dev/null
    sleep 2
done
"""
                await sandbox().write_file("/tmp/_timestamp_fixer.sh", fixer_script.encode())
                await sandbox().exec(cmd=["chmod", "+x", "/tmp/_timestamp_fixer.sh"], cwd="/")

                # Start the timestamp fixer in the background
                # Use nohup and redirect output to avoid blocking
                start_result = await sandbox().exec(
                    cmd=["sh", "-c", "nohup /tmp/_timestamp_fixer.sh > /tmp/_timestamp_fixer.log 2>&1 & echo $!"],
                    cwd="/",
                )
                if start_result.success and start_result.stdout:
                    timestamp_fixer_pid = start_result.stdout.strip()
                    logger.debug(f"Started timestamp fixer with PID {timestamp_fixer_pid}")

            try:
                yield session
            except BaseException as e:
                # Capture user exception so we can re-raise it after cleanup
                user_exception = e
                raise
            finally:
                # Stop timestamp fixer if running
                if timestamp_fixer_pid:
                    await sandbox().exec(cmd=["kill", timestamp_fixer_pid], cwd="/")
                    logger.debug(f"Stopped timestamp fixer PID {timestamp_fixer_pid}")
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
