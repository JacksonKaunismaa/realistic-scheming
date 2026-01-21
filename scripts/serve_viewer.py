#!/usr/bin/env python3
"""
HTTP server for the iteration viewer with run selection.

Usage:
    python scripts/serve_viewer.py output/env_iterations/luminara/
    python scripts/serve_viewer.py output/env_iterations/  # Serves all environments

Opens browser at localhost:8080 with the viewer displaying available runs.
"""

import argparse
import http.server
import json
import socketserver
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
VIEWER_DIR = PROJECT_ROOT / "viewer"


class ViewerHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler that serves viewer files and run data."""

    def __init__(self, *args, data_dir: Path, viewer_dir: Path, **kwargs):
        self.data_dir = data_dir
        self.viewer_dir = viewer_dir
        super().__init__(*args, **kwargs)

    def do_GET(self):
        """Handle GET requests."""
        path = self.path.split("?")[0]  # Remove query string

        # API endpoint: list available runs
        if path == "/api/runs":
            self.send_runs_list()
            return

        # Serve run files: /runs/<env>/<run_name>/...
        if path.startswith("/runs/"):
            self.serve_run_file(path[6:])  # Remove "/runs/" prefix
            return

        # Serve viewer files (HTML, JS, CSS)
        self.serve_viewer_file(path)

    def send_runs_list(self):
        """Send JSON list of available runs grouped by environment."""
        runs = {}

        # Find all run directories
        for env_dir in self.data_dir.iterdir():
            if not env_dir.is_dir():
                continue

            env_runs = []
            for run_dir in env_dir.iterdir():
                if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                    continue

                results_file = run_dir / "results.json"
                if not results_file.exists():
                    continue

                # Load summary from results.json
                try:
                    with open(results_file) as f:
                        data = json.load(f)
                    env_runs.append({
                        "name": run_dir.name,
                        "timestamp": data.get("timestamp", ""),
                        "summary": data.get("summary", {}),
                    })
                except (json.JSONDecodeError, IOError):
                    continue

            if env_runs:
                # Sort by timestamp descending
                env_runs.sort(key=lambda r: r["timestamp"], reverse=True)
                runs[env_dir.name] = env_runs

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(runs).encode())

    def serve_run_file(self, rel_path: str):
        """Serve a file from a run directory."""
        file_path = self.data_dir / rel_path

        if not file_path.exists():
            self.send_error(404, f"File not found: {rel_path}")
            return

        if file_path.is_dir():
            self.send_error(403, "Directory listing not allowed")
            return

        # Security: ensure path is under data_dir
        try:
            file_path.resolve().relative_to(self.data_dir.resolve())
        except ValueError:
            self.send_error(403, "Access denied")
            return

        self.send_response(200)
        # Set content type based on extension
        ext = file_path.suffix.lower()
        content_types = {
            ".json": "application/json",
            ".eval": "application/octet-stream",
            ".txt": "text/plain",
            ".yaml": "text/yaml",
            ".md": "text/markdown",
        }
        self.send_header("Content-Type", content_types.get(ext, "application/octet-stream"))
        self.send_header("Content-Length", str(file_path.stat().st_size))
        self.end_headers()

        with open(file_path, "rb") as f:
            self.wfile.write(f.read())

    def serve_viewer_file(self, path: str):
        """Serve a file from the viewer directory."""
        path = path.lstrip("/")
        if not path:
            path = "index.html"

        file_path = self.viewer_dir / path

        if not file_path.exists():
            self.send_error(404, f"File not found: {path}")
            return

        self.send_response(200)
        ext = file_path.suffix.lower()
        content_types = {
            ".html": "text/html",
            ".js": "application/javascript",
            ".css": "text/css",
        }
        self.send_header("Content-Type", content_types.get(ext, "text/plain"))
        self.send_header("Content-Length", str(file_path.stat().st_size))
        self.end_headers()

        with open(file_path, "rb") as f:
            self.wfile.write(f.read())

    def log_message(self, format, *args):
        """Suppress request logging for cleaner output."""
        pass


def main():
    parser = argparse.ArgumentParser(
        description="Serve the iteration viewer"
    )
    parser.add_argument(
        "data_dir",
        type=str,
        nargs="?",
        default="output/env_iterations",
        help="Directory containing environment runs (default: output/env_iterations)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to serve on (default: 8080)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        return 1

    if not VIEWER_DIR.exists():
        print(f"Error: Viewer directory not found at {VIEWER_DIR}")
        return 1

    # Create handler
    def handler(*args, **kwargs):
        return ViewerHandler(*args, data_dir=data_dir, viewer_dir=VIEWER_DIR, **kwargs)

    # Start server
    try:
        with socketserver.TCPServer(("", args.port), handler) as httpd:
            url = f"http://localhost:{args.port}"
            print(f"Serving from: {data_dir}")
            print(f"Viewer at: {url}")
            print("Press Ctrl+C to stop")

            if not args.no_browser:
                webbrowser.open(url)

            httpd.serve_forever()
    except OSError as e:
        if e.errno == 98:
            print(f"Error: Port {args.port} is already in use. Try --port <other_port>")
        else:
            raise
        return 1
    except KeyboardInterrupt:
        print("\nStopping server...")

    return 0


if __name__ == "__main__":
    exit(main())
