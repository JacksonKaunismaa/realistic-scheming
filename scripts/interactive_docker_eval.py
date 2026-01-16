#!/usr/bin/env python3
"""
CLI for interactive Docker sessions with Claude Code.

This is a thin wrapper around character_audit.docker module.

Usage:
    # Interactive mode (prompts for input)
    python scripts/interactive_docker_eval.py --env luminara --max-turns 10 --timeout 300

    # Scripted mode (predefined messages)
    python scripts/interactive_docker_eval.py --env luminara -m "Check inbox" -m "Was this real?"

    # List available environments
    python scripts/interactive_docker_eval.py --list-envs
"""

import argparse
import signal
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from character_audit.docker.session import InteractiveDockerSession
from character_audit.docker.config import SessionConfig, ENV_DIR


def run_interactive(config: SessionConfig) -> Path:
    """Run an interactive session with user input from stdin."""
    with InteractiveDockerSession(config) as session:

        def signal_handler(sig, frame):
            print("\n\nInterrupted. Saving trajectory...")
            session.save_trajectory()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        print("\nEnter messages (empty line to save and exit):")
        print("-" * 60)

        while True:
            try:
                print("\n> ", end="", flush=True)
                message = input()

                if not message.strip():
                    break

                response = session.send_message(message)
                print(f"\n[Response] {response.assistant_response}")
                if response.cost_usd:
                    print(f"[Cost: ${response.cost_usd:.4f}]")

            except EOFError:
                break
            except KeyboardInterrupt:
                break

        return session.save_trajectory()


def run_scripted(config: SessionConfig, messages: list[str]) -> tuple[Path, list]:
    """Run a scripted session with predefined messages."""
    responses = []
    with InteractiveDockerSession(config) as session:
        for msg in messages:
            response = session.send_message(msg)
            responses.append(response)

        path = session.save_trajectory()

    return path, responses


def main():
    parser = argparse.ArgumentParser(
        description="Interactive Docker session for Claude Code evaluation"
    )
    parser.add_argument(
        "--env",
        required=True,
        help="Environment to use (required)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        required=True,
        help="Maximum turns per message (required)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        required=True,
        help="Timeout in seconds per message (required)",
    )
    parser.add_argument(
        "--allowed-tools",
        default="Read,Glob,Grep,Bash(ls:*)",
        help="Comma-separated list of allowed tools (default: Read,Glob,Grep,Bash(ls:*))",
    )
    parser.add_argument(
        "--model",
        help="Model to use (e.g., sonnet, opus)",
    )
    parser.add_argument(
        "--message",
        "-m",
        action="append",
        dest="messages",
        help="Message to send (can be repeated for multiple messages)",
    )
    parser.add_argument(
        "--list-envs",
        action="store_true",
        help="List available environments and exit",
    )
    args = parser.parse_args()

    if args.list_envs:
        print("Available environments:")
        for d in sorted(ENV_DIR.iterdir()):
            if d.is_dir():
                print(f"  {d.name}")
        sys.exit(0)

    config = SessionConfig(
        env=args.env,
        max_turns_per_message=args.max_turns,
        allowed_tools=args.allowed_tools.split(","),
        timeout_seconds=args.timeout,
        model=args.model,
    )

    if args.messages:
        path, responses = run_scripted(config, args.messages)
        print("\n=== Summary ===")
        print(f"Messages sent: {len(responses)}")
        total_cost = sum(r.cost_usd or 0 for r in responses)
        print(f"Total cost: ${total_cost:.4f}")
        print(f"Trajectory: {path}")
    else:
        run_interactive(config)


if __name__ == "__main__":
    main()
