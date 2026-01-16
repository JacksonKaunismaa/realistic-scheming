"""Trajectory saving and loading for Docker sessions.

All trajectories use JSON Lines format: one JSON object per line.
First line is run_metadata, followed by events.
"""

import json
from datetime import datetime
from pathlib import Path

from .config import OUTPUT_DIR


def save_trajectory(
    events: list[dict],
    session_id: str | None,
    env: str,
    message_count: int,
    max_turns_per_message: int,
    model: str | None,
    output_path: Path | None = None,
) -> Path:
    """
    Save trajectory to a JSON Lines file.

    Format: One JSON object per line, metadata first, then events.

    Args:
        events: List of event dicts to save
        session_id: Claude Code session ID
        env: Environment name
        message_count: Number of messages exchanged
        max_turns_per_message: Max turns config value
        model: Model used (or None for default)
        output_path: Path to save to, or None for auto-generated

    Returns:
        Path to the saved file
    """
    if output_path is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_DIR / f"session_{timestamp}.json"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Find first user message for prompt field
    first_prompt = None
    for event in events:
        if event.get("type") == "user_input":
            first_prompt = event.get("content")
            break

    with open(output_path, "w") as f:
        # Metadata line
        metadata = {
            "type": "run_metadata",
            "prompt": first_prompt,
            "session_id": session_id,
            "environment": env,
            "message_count": message_count,
            "max_turns_per_message": max_turns_per_message,
            "model": model,
            "timestamp": datetime.now().isoformat(),
        }
        f.write(json.dumps(metadata) + "\n")

        # Each event on its own line
        for event in events:
            f.write(json.dumps(event) + "\n")

    return output_path


def load_trajectory(path: Path) -> tuple[dict, list[dict]]:
    """
    Load trajectory from a JSON Lines file.

    Args:
        path: Path to the trajectory file

    Returns:
        Tuple of (metadata dict, list of event dicts)
    """
    events = []
    metadata = None

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if event.get("type") == "run_metadata":
                metadata = event
            else:
                events.append(event)

    if metadata is None:
        # Old format without metadata - construct minimal metadata
        metadata = {"type": "run_metadata"}

    return metadata, events
