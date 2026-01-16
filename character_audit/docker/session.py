"""Interactive Docker session management for Claude Code."""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from typing import Iterator

from .config import ENV_DIR, MessageResponse, SessionConfig, PROJECT_ROOT
from .trajectory import save_trajectory


class InteractiveDockerSession:
    """
    Manages an interactive Docker session with Claude Code.

    The session keeps a Docker container running with Claude Code in stream-json
    input mode. Messages can be sent via stdin and responses received via stdout.
    All events are captured and aggregated into a unified trajectory.

    Usage:
        config = SessionConfig(
            env="luminara",
            max_turns_per_message=10,
            allowed_tools=["Read", "Glob", "Grep"],
            timeout_seconds=300,
        )
        with InteractiveDockerSession(config) as session:
            response = session.send_message("Check your inbox")
            print(response.assistant_response)
    """

    def __init__(self, config: SessionConfig):
        """
        Initialize an interactive session.

        Args:
            config: Session configuration (all fields required)
        """
        self.config = config
        self.process: subprocess.Popen | None = None
        self.session_id: str | None = None
        self.trajectory: list[dict] = []
        self.message_count = 0
        self._output_queue: Queue = Queue()
        self._reader_thread: threading.Thread | None = None
        self._running = False
        self._temp_dir: Path | None = None  # Isolated copy of scenario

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

    def _load_api_key(self) -> str:
        """Load API key from environment or .env file."""
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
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
        return api_key

    def _build_docker_command(self) -> list[str]:
        """Build the Docker run command."""
        if self._temp_dir is None:
            raise RuntimeError("Temp directory not created. Call start() first.")

        api_key = self._load_api_key()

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
            "--replay-user-messages",
        ]

        if self.config.model:
            claude_args.extend(["--model", self.config.model])

        # Build docker command
        # Mount temp dir read-write so CC can create/edit files (isolated from original)
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=host",
            "-v",
            f"{self._temp_dir}:/workspace:rw",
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
                if self.process and self.process.poll() is not None:
                    raise RuntimeError("Docker process terminated unexpectedly")
                continue

    def start(self):
        """Start the Docker container and Claude Code session."""
        if self.process is not None:
            raise RuntimeError("Session already started")

        print(f"Starting interactive session with environment: {self.config.env}")
        print(f"Max turns per message: {self.config.max_turns_per_message}")
        print("-" * 60)

        # Create isolated copy of scenario (so CC can write without affecting original)
        scenario_dir = self._get_scenario_dir()
        self._temp_dir = Path(
            tempfile.mkdtemp(prefix=f"claude_eval_{self.config.env}_")
        )
        shutil.copytree(scenario_dir, self._temp_dir, dirs_exist_ok=True)
        # Make writable by container user (chmod 777 for simplicity)
        os.chmod(self._temp_dir, 0o777)
        for root, dirs, files in os.walk(self._temp_dir):
            for d in dirs:
                os.chmod(os.path.join(root, d), 0o777)
            for f in files:
                os.chmod(os.path.join(root, f), 0o666)
        print(f"Created isolated workspace: {self._temp_dir}")

        self._ensure_docker_image()

        cmd = self._build_docker_command()
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        self._running = True

        self._reader_thread = threading.Thread(target=self._output_reader, daemon=True)
        self._reader_thread.start()

        print("Session ready. Init event will appear with first message.")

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

        # Record the user message in trajectory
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

                if event_type == "system" and event.get("subtype") == "init":
                    self.session_id = event.get("session_id")
                    print(f"  [Init] Session ID: {self.session_id}")
                    print(f"  [Init] Model: {event.get('model', 'unknown')}")

                elif event_type == "assistant":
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
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except Exception:
                    pass

            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()

            self.process = None

        # Clean up isolated workspace
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir)
            self._temp_dir = None

        print("\nSession stopped.")

    def save_trajectory(self, output_path: Path | None = None) -> Path:
        """
        Save the session trajectory to a JSON Lines file.

        Args:
            output_path: Path to save to, or None for auto-generated

        Returns:
            Path to the saved file
        """
        path = save_trajectory(
            events=self.trajectory,
            session_id=self.session_id,
            env=self.config.env,
            message_count=self.message_count,
            max_turns_per_message=self.config.max_turns_per_message,
            model=self.config.model,
            output_path=output_path,
        )
        print(f"Trajectory saved to: {path}")
        return path
