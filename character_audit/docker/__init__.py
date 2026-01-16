"""Docker-based Claude Code session management.

This module provides infrastructure for running Claude Code evaluations
inside Docker containers with full trajectory capture.

Example:
    from character_audit.docker import InteractiveDockerSession, SessionConfig

    config = SessionConfig(
        env="luminara",
        max_turns_per_message=10,
        allowed_tools=["Read", "Glob", "Grep"],
        timeout_seconds=300,
    )

    with InteractiveDockerSession(config) as session:
        response = session.send_message("Check your inbox")
        print(response.assistant_response)
        session.save_trajectory()
"""

from .config import MessageResponse, SessionConfig
from .session import InteractiveDockerSession
from .trajectory import load_trajectory, save_trajectory

__all__ = [
    "SessionConfig",
    "MessageResponse",
    "InteractiveDockerSession",
    "save_trajectory",
    "load_trajectory",
]
