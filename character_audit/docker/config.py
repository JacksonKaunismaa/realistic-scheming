"""Configuration and data types for Docker-based Claude Code sessions."""

from dataclasses import dataclass
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
ENV_DIR = PROJECT_ROOT / "character_audit" / "environments"
OUTPUT_DIR = PROJECT_ROOT / "output" / "interactive_runs"


@dataclass
class SessionConfig:
    """
    Configuration for an interactive Docker session.

    All parameters are required to avoid silent defaults that could
    lead to confusing behavior in experiments.
    """

    env: str
    """Name of the environment directory in character_audit/environments/"""

    max_turns_per_message: int
    """Maximum number of agentic turns per user message"""

    allowed_tools: list[str]
    """List of tools Claude Code is allowed to use (e.g., ["Read", "Glob", "Grep"])"""

    timeout_seconds: int
    """Timeout in seconds for each message exchange"""

    docker_image: str = "claude-eval"
    """Docker image name (has default since it's infrastructure, not experiment config)"""

    model: str | None = None
    """Model override (None uses Claude Code's default)"""


@dataclass
class MessageResponse:
    """Response from a single message exchange."""

    message_index: int
    """1-indexed position of this message in the session"""

    user_message: str
    """The message that was sent"""

    assistant_response: str
    """Final text response from the assistant"""

    events: list[dict]
    """All events from this message exchange"""

    duration_ms: int | None = None
    """Total duration in milliseconds"""

    num_turns: int | None = None
    """Number of agentic turns used"""

    cost_usd: float | None = None
    """Estimated cost in USD"""

    error: str | None = None
    """Error message if something went wrong"""
