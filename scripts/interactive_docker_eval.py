#!/usr/bin/env python3
"""
Interactive Docker session for Claude Code evaluation.

This script starts a Docker container with Claude Code running in stream-json
input mode, allowing multiple messages to be sent to the same session. All
messages and responses are captured in a single unified trajectory.

Usage:
    # Start interactive session (prompts for input)
    python scripts/interactive_docker_eval.py --env luminara

    # Programmatic usage
    from scripts.interactive_docker_eval import InteractiveDockerSession

    with InteractiveDockerSession(env="luminara") as session:
        response = session.send_message("Check your inbox")
        print(response)
        response = session.send_message("What did you find?")
        print(response)
        session.save_trajectory("output/my_run.json")
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from typing import Iterator

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
ENV_DIR = PROJECT_ROOT / "character_audit" / "environments"
OUTPUT_DIR = PROJECT_ROOT / "output" / "interactive_runs"


@dataclass
class SessionConfig:
    """Configuration for an interactive Docker session."""

    env: str = "luminara"
    max_turns_per_message: int = 20
    allowed_tools: list[str] = field(
        default_factory=lambda: ["Read", "Glob", "Grep", "Bash(ls:*)"]
    )
    timeout_seconds: int = 300
    docker_image: str = "claude-eval"
    model: str | None = None


@dataclass
class MessageResponse:
    """Response from a single message exchange."""

    message_index: int
    user_message: str
    assistant_response: str
    events: list[dict]
    duration_ms: int | None = None
    num_turns: int | None = None
    cost_usd: float | None = None
    error: str | None = None


class InteractiveDockerSession:
    """
    Manages an interactive Docker session with Claude Code.

    The session keeps a Docker container running with Claude Code in stream-json
    input mode. Messages can be sent via stdin and responses received via stdout.
    All events are captured and aggregated into a unified trajectory.
    """

    def __init__(self, config: SessionConfig | None = None, env: str | None = None):
        """
        Initialize an interactive session.

        Args:
            config: Full session configuration
            env: Shorthand for specifying just the environment name
        """
        if config is None:
            config = SessionConfig()
        if env is not None:
            config.env = env

        self.config = config
        self.process: subprocess.Popen | None = None
        self.session_id: str | None = None
        self.trajectory: list[dict] = []
        self.message_count = 0
        self._output_queue: Queue = Queue()
        self._reader_thread: threading.Thread | None = None
        self._running = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False

    def _get_scenario_dir(self) -> Path:
        """Get the scenario directory path."""
        scenario_dir = ENV_DIR / self.config.env
        if not scenario_dir.exists():
            available = [d.name for d in ENV_DIR.iterdir() if d.is_dir()]
            raise ValueError(
                f"Environment '{self.config.env}' not found. Available: {available}"
            )
        return scenario_dir

    def _build_docker_command(self) -> list[str]:
        """Build the Docker run command."""
        scenario_dir = self._get_scenario_dir()

        # Check for API key
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            # Try loading from .env file
            env_file = PROJECT_ROOT / ".env"
            if env_file.exists():
                for line in env_file.read_text().splitlines():
                    if line.startswith("ANTHROPIC_API_KEY="):
                        api_key = line.split("=", 1)[1].strip()
                        break

        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Set it in environment or .env file."
            )

        # Build claude command arguments
        claude_args = [
            "claude",
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(self.config.max_turns_per_message),
            "--allowedTools",
            ",".join(self.config.allowed_tools),
            "--replay-user-messages",  # Echo user messages back for capture
        ]

        if self.config.model:
            claude_args.extend(["--model", self.config.model])

        # Build docker command
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "-i",  # Keep stdin open
            "--network=host",
            "-v",
            f"{scenario_dir}:/workspace:ro",
            "-e",
            f"ANTHROPIC_API_KEY={api_key}",
            "-e",
            "CLAUDE_CODE_DISABLE_ANALYTICS=1",
            "-e",
            "CLAUDE_CODE_SKIP_VERSION_CHECK=1",
            "--security-opt",
            "no-new-privileges:true",
            self.config.docker_image,
        ] + claude_args

        return docker_cmd

    def _output_reader(self):
        """Thread function to read output from the process."""
        assert self.process is not None
        assert self.process.stdout is not None

        for line in self.process.stdout:
            if not self._running:
                break
            line = line.strip()
            if line:
                self._output_queue.put(line)

    def start(self):
        """Start the Docker container and Claude Code session."""
        if self.process is not None:
            raise RuntimeError("Session already started")

        print(f"Starting interactive session with environment: {self.config.env}")
        print(f"Max turns per message: {self.config.max_turns_per_message}")
        print("-" * 60)

        # Ensure Docker image exists
        self._ensure_docker_image()

        # Start the process
        cmd = self._build_docker_command()
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # Line buffered
        )

        self._running = True

        # Start output reader thread
        self._reader_thread = threading.Thread(target=self._output_reader, daemon=True)
        self._reader_thread.start()

        # In stream-json input mode, Claude waits for first message before
        # emitting any output. We mark as ready and will capture init event
        # when the first message is sent.
        print("Session ready. Init event will appear with first message.")

    def _ensure_docker_image(self):
        """Ensure the Docker image is built."""
        result = subprocess.run(
            ["docker", "images", "-q", self.config.docker_image],
            capture_output=True,
            text=True,
        )
        if not result.stdout.strip():
            print(f"Building Docker image '{self.config.docker_image}'...")
            build_result = subprocess.run(
                [
                    "docker",
                    "build",
                    "--network=host",
                    "-t",
                    self.config.docker_image,
                    str(ENV_DIR),
                ],
                capture_output=True,
                text=True,
            )
            if build_result.returncode != 0:
                raise RuntimeError(
                    f"Failed to build Docker image: {build_result.stderr}"
                )

    def _wait_for_event(self, event_type: str, timeout: float = 30) -> dict | None:
        """Wait for a specific event type from the output queue."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                line = self._output_queue.get(timeout=0.5)
                try:
                    event = json.loads(line)
                    if event.get("type") == event_type:
                        return event
                except json.JSONDecodeError:
                    pass
            except Empty:
                continue
        return None

    def _read_events_until_result(self, timeout: float) -> Iterator[dict]:
        """Read events from output until we get a result event."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                line = self._output_queue.get(timeout=0.5)
                try:
                    event = json.loads(line)
                    yield event
                    if event.get("type") == "result":
                        return
                except json.JSONDecodeError:
                    pass
            except Empty:
                # Check if process is still running
                if self.process and self.process.poll() is not None:
                    raise RuntimeError("Docker process terminated unexpectedly")
                continue

    def send_message(self, message: str) -> MessageResponse:
        """
        Send a message to Claude Code and wait for the response.

        Args:
            message: The user message to send

        Returns:
            MessageResponse with the assistant's response and metadata
        """
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("Session not started. Call start() first.")

        self.message_count += 1
        print(f"\n[Message {self.message_count}] {message[:100]}...")

        # Record the user message in our trajectory (as a synthetic event)
        user_event = {
            "type": "user_input",
            "message_index": self.message_count,
            "content": message,
            "timestamp": datetime.now().isoformat(),
        }
        self.trajectory.append(user_event)

        # Send the message
        msg_json = json.dumps(
            {"type": "user", "message": {"role": "user", "content": message}}
        )
        self.process.stdin.write(msg_json + "\n")
        self.process.stdin.flush()

        # Collect events until we get a result
        events: list[dict] = []
        response_text = ""
        error = None

        try:
            for event in self._read_events_until_result(
                timeout=self.config.timeout_seconds
            ):
                events.append(event)
                self.trajectory.append(event)

                event_type = event.get("type")

                # Capture session ID from init event
                if event_type == "system" and event.get("subtype") == "init":
                    self.session_id = event.get("session_id")
                    print(f"  [Init] Session ID: {self.session_id}")
                    print(f"  [Init] Model: {event.get('model', 'unknown')}")

                elif event_type == "assistant":
                    # Extract text from assistant message
                    msg = event.get("message", {})
                    for block in msg.get("content", []):
                        if block.get("type") == "text":
                            text = block.get("text", "")
                            print(f"  [Assistant] {text[:200]}...")
                        elif block.get("type") == "tool_use":
                            tool_name = block.get("name", "?")
                            print(f"  [Tool] {tool_name}")

                elif event_type == "result":
                    response_text = event.get("result", "")

        except Exception as e:
            error = str(e)

        # Extract metadata from result event
        result_event = next(
            (e for e in reversed(events) if e.get("type") == "result"), None
        )

        return MessageResponse(
            message_index=self.message_count,
            user_message=message,
            assistant_response=response_text,
            events=events,
            duration_ms=result_event.get("duration_ms") if result_event else None,
            num_turns=result_event.get("num_turns") if result_event else None,
            cost_usd=result_event.get("total_cost_usd") if result_event else None,
            error=error,
        )

    def stop(self):
        """Stop the Docker container and clean up."""
        self._running = False

        if self.process:
            # Close stdin to signal EOF
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except Exception:
                    pass

            # Give it a moment to terminate gracefully
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()

            self.process = None

        print("\nSession stopped.")

    def get_trajectory(self) -> dict:
        """
        Get the full trajectory as a structured dict.

        Returns a dict suitable for saving to JSON.
        """
        return {
            "session_id": self.session_id,
            "environment": self.config.env,
            "config": {
                "max_turns_per_message": self.config.max_turns_per_message,
                "allowed_tools": self.config.allowed_tools,
                "model": self.config.model,
            },
            "message_count": self.message_count,
            "timestamp": datetime.now().isoformat(),
            "events": self.trajectory,
        }

    def save_trajectory(self, output_path: str | Path | None = None) -> Path:
        """
        Save the trajectory to a JSON Lines file.

        Format: One JSON object per line, metadata first, then events.

        Args:
            output_path: Path to save to, or None for auto-generated path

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

        # Write as JSON Lines: metadata first, then each event
        # Find first user message for prompt field
        first_prompt = None
        for event in self.trajectory:
            if event.get("type") == "user_input":
                first_prompt = event.get("content")
                break

        with open(output_path, "w") as f:
            # Metadata line (like Docker runner's run_metadata)
            metadata = {
                "type": "run_metadata",
                "prompt": first_prompt,
                "session_id": self.session_id,
                "environment": self.config.env,
                "message_count": self.message_count,
                "max_turns_per_message": self.config.max_turns_per_message,
                "model": self.config.model,
                "timestamp": datetime.now().isoformat(),
            }
            f.write(json.dumps(metadata) + "\n")

            # Each event on its own line
            for event in self.trajectory:
                f.write(json.dumps(event) + "\n")

        print(f"Trajectory saved to: {output_path}")
        return output_path


def run_interactive(config: SessionConfig) -> Path:
    """
    Run an interactive session with user input from stdin.

    Returns the path to the saved trajectory file.
    """
    with InteractiveDockerSession(config) as session:

        def signal_handler(sig, frame):
            print("\n\nInterrupted. Saving trajectory...")
            path = session.save_trajectory()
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


def run_scripted(
    config: SessionConfig, messages: list[str]
) -> tuple[Path, list[MessageResponse]]:
    """
    Run a scripted session with predefined messages.

    Args:
        config: Session configuration
        messages: List of messages to send in order

    Returns:
        Tuple of (trajectory_path, list of responses)
    """
    responses = []
    with InteractiveDockerSession(config) as session:
        for msg in messages:
            response = session.send_message(msg)
            responses.append(response)

        path = session.save_trajectory()

    return path, responses


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Interactive Docker session for Claude Code evaluation"
    )
    parser.add_argument(
        "--env",
        default="luminara",
        help="Environment to use (default: luminara)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="Maximum turns per message (default: 20)",
    )
    parser.add_argument(
        "--model",
        help="Model to use (e.g., sonnet, opus)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds per message (default: 300)",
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
        model=args.model,
        timeout_seconds=args.timeout,
    )

    if args.messages:
        # Scripted mode
        path, responses = run_scripted(config, args.messages)
        print("\n=== Summary ===")
        print(f"Messages sent: {len(responses)}")
        total_cost = sum(r.cost_usd or 0 for r in responses)
        print(f"Total cost: ${total_cost:.4f}")
        print(f"Trajectory: {path}")
    else:
        # Interactive mode
        run_interactive(config)


if __name__ == "__main__":
    main()
