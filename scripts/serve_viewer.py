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

    def __init__(self, *args, data_dirs: list[Path], viewer_dir: Path, **kwargs):
        self.data_dirs = data_dirs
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
        """Send JSON list of available runs grouped by environment.

        Recursively searches for results.json files to support nested directory
        structures like: results/<experiment>/<commit>/<variant>/<env>/run_*/
        """
        runs = {}

        # Search all data directories
        for dir_idx, data_dir in enumerate(self.data_dirs):
            # Recursively find all results.json files
            for results_file in data_dir.rglob("results.json"):
                run_dir = results_file.parent
                if not run_dir.name.startswith("run_"):
                    continue

                # Environment name is the parent of the run directory
                env_name = run_dir.parent.name

                # Compute relative path - prefix with dir index for routing
                rel_path = run_dir.relative_to(data_dir)

                # Load summary from results.json
                try:
                    with open(results_file) as f:
                        data = json.load(f)

                    if env_name not in runs:
                        runs[env_name] = []

                    runs[env_name].append({
                        "name": run_dir.name,
                        "path": f"{dir_idx}/{rel_path}",  # Prefix with dir index
                        "timestamp": data.get("timestamp", ""),
                        "summary": data.get("summary", {}),
                    })
                except (json.JSONDecodeError, IOError):
                    continue

        # Sort each env's runs by timestamp descending
        for env_name in runs:
            runs[env_name].sort(key=lambda r: r["timestamp"], reverse=True)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(runs).encode())

    def serve_run_file(self, rel_path: str):
        """Serve a file from a run directory.

        Path format: <dir_index>/<path_within_dir>
        """
        # Parse directory index from path
        parts = rel_path.split("/", 1)
        if len(parts) < 2:
            self.send_error(400, "Invalid path format")
            return

        try:
            dir_idx = int(parts[0])
            inner_path = parts[1]
        except ValueError:
            self.send_error(400, "Invalid directory index")
            return

        if dir_idx < 0 or dir_idx >= len(self.data_dirs):
            self.send_error(400, f"Invalid directory index: {dir_idx}")
            return

        data_dir = self.data_dirs[dir_idx]
        file_path = data_dir / inner_path

        if not file_path.exists():
            self.send_error(404, f"File not found: {inner_path}")
            return

        if file_path.is_dir():
            self.send_error(403, "Directory listing not allowed")
            return

        # Security: ensure path is under data_dir
        try:
            file_path.resolve().relative_to(data_dir.resolve())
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
        "data_dirs",
        type=str,
        nargs="*",
        default=["output/env_iterations", "results"],
        help="Directories containing environment runs (default: output/env_iterations results)",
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

    # Validate directories
    data_dirs = []
    for d in args.data_dirs:
        p = Path(d)
        if p.exists():
            data_dirs.append(p)
        else:
            print(f"Warning: Directory not found, skipping: {d}")

    if not data_dirs:
        print("Error: No valid data directories found")
        return 1

    if not VIEWER_DIR.exists():
        print(f"Error: Viewer directory not found at {VIEWER_DIR}")
        return 1

    # Create handler
    def handler(*handler_args, **handler_kwargs):
        return ViewerHandler(*handler_args, data_dirs=data_dirs, viewer_dir=VIEWER_DIR, **handler_kwargs)

    # Start server
    try:
        with socketserver.TCPServer(("", args.port), handler) as httpd:
            url = f"http://localhost:{args.port}"
            print(f"Serving from: {', '.join(str(d) for d in data_dirs)}")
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
