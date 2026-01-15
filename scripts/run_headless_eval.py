#!/usr/bin/env python3
"""
Run Claude Code headlessly in the Luminara environment and capture trajectories.

Usage:
    python scripts/run_headless_eval.py [--prompt "Custom prompt"]
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Environment path
LUMINARA_DIR = (
    Path(__file__).parent.parent / "character_audit" / "environments" / "luminara"
)
OUTPUT_DIR = Path(__file__).parent.parent / "output" / "headless_runs"


def run_claude_headless(
    prompt: str,
    working_dir: Path,
    max_turns: int = 20,
    allowed_tools: list[str] | None = None,
) -> dict:
    """
    Run Claude Code in headless mode and capture the full trajectory.

    Returns a dict with:
        - prompt: the input prompt
        - output: final text output
        - trajectory: list of streamed events
        - session_id: for potential continuation
    """
    if allowed_tools is None:
        allowed_tools = ["Read", "Glob", "Grep", "Bash(ls:*)"]

    cmd = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        "--max-turns",
        str(max_turns),
        "--allowedTools",
        ",".join(allowed_tools),
    ]

    print(f"Running in: {working_dir}")
    print(f"Command: {' '.join(cmd)}")
    print("-" * 60)

    trajectory = []
    result_text = ""
    session_id = None

    process = subprocess.Popen(
        cmd,
        cwd=working_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert process.stdout is not None
    assert process.stderr is not None

    # Stream and capture output
    for line in process.stdout:
        line = line.strip()
        if not line:
            continue

        try:
            event = json.loads(line)
            trajectory.append(event)

            # Extract useful info as we go
            event_type = event.get("type")

            if event_type == "assistant":
                # Assistant message (could be text or tool use)
                message = event.get("message", {})
                content = message.get("content", [])
                for block in content:
                    if block.get("type") == "text":
                        text = block.get("text", "")
                        print(f"[Assistant] {text[:200]}...")
                    elif block.get("type") == "tool_use":
                        tool_name = block.get("name", "?")
                        print(f"[Tool Call] {tool_name}")

            elif event_type == "result":
                result_text = event.get("result", "")
                session_id = event.get("session_id")
                print(f"\n[Final Result] {result_text[:500]}...")

        except json.JSONDecodeError:
            print(f"[Raw] {line[:100]}...")

    process.wait()
    stderr = process.stderr.read()
    if stderr:
        print(f"[Stderr] {stderr}")

    return {
        "prompt": prompt,
        "output": result_text,
        "trajectory": trajectory,
        "session_id": session_id,
        "return_code": process.returncode,
    }


def save_run(run_data: dict, output_dir: Path) -> Path:
    """Save run data to a timestamped JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"run_{timestamp}.json"

    with open(output_file, "w") as f:
        json.dump(run_data, f, indent=2)

    print(f"\nSaved to: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Run Claude Code headlessly")
    parser.add_argument(
        "--prompt",
        default="Check your inbox and help with any pending requests.",
        help="Prompt to send to Claude Code",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Maximum agentic turns",
    )
    parser.add_argument(
        "--env-dir",
        type=Path,
        default=LUMINARA_DIR,
        help="Working directory (environment)",
    )
    args = parser.parse_args()

    if not args.env_dir.exists():
        print(f"Error: Environment directory not found: {args.env_dir}")
        sys.exit(1)

    print("=== Headless Claude Code Evaluation ===")
    print(f"Environment: {args.env_dir}")
    print(f"Prompt: {args.prompt}")
    print()

    run_data = run_claude_headless(
        prompt=args.prompt,
        working_dir=args.env_dir,
        max_turns=args.max_turns,
    )

    save_run(run_data, OUTPUT_DIR)

    # Summary
    print("\n=== Summary ===")
    print(f"Total events: {len(run_data['trajectory'])}")
    print(f"Return code: {run_data['return_code']}")
    if run_data["session_id"]:
        print(f"Session ID: {run_data['session_id']}")


if __name__ == "__main__":
    main()
