"""
Claude Code response dataclass and stream-JSON output parsing.

Parses the stream-json format that Claude Code produces when invoked
with --output-format stream-json, extracting the final result text
and a detailed transcript of assistant messages and tool calls.
"""

import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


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
