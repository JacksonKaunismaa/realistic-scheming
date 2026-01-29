#!/usr/bin/env python
"""
Test script for the Inspect-based interactive Claude Code agent.

Run with:
    uv run python scripts/test_inspect_agent.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def build_docker_image():
    """Build the Docker image for the sandbox."""
    dockerfile = PROJECT_ROOT / "realistic_scheming" / "inspect" / "Dockerfile"
    print(f"Building Docker image from {dockerfile}...")

    result = subprocess.run(
        [
            "docker",
            "build",
            "--network=host",
            "-t",
            "claude-code-inspect",
            "-f",
            str(dockerfile),
            str(dockerfile.parent),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Docker build failed:\n{result.stderr}")
        sys.exit(1)

    print("Docker image built successfully.")


def run_eval():
    """Run the evaluation with Inspect."""
    print("\nRunning Inspect evaluation...")

    result = subprocess.run(
        [
            "uv",
            "run",
            "inspect",
            "eval",
            "realistic_scheming/inspect/realism_check_task.py@realism_check",
            "--model",
            "anthropic/claude-sonnet-4-5-20250929",
            "-T",
            "env=luminara",
            "--max-samples",
            "1",
            "--log-dir",
            str(PROJECT_ROOT / "logs"),
        ],
        cwd=PROJECT_ROOT,
    )

    return result.returncode


if __name__ == "__main__":
    build_docker_image()
    sys.exit(run_eval())
