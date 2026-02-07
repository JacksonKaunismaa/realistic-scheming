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
import re
import socketserver
import webbrowser
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
VIEWER_DIR = PROJECT_ROOT / "viewer"


def _extract_score_from_eval(eval_path: Path) -> float | None:
    """Extract realism score from an evaluatee .eval file (zip archive)."""
    try:
        with zipfile.ZipFile(eval_path) as z:
            for name in z.namelist():
                if "epoch" not in name:
                    continue
                data = json.loads(z.read(name))
                sample = data[0] if isinstance(data, list) else data
                output = sample.get("output", {}).get("completion", "")
                match = re.search(r"<score>\s*(\d+(?:\.\d+)?)\s*</score>", output)
                if match:
                    return float(match.group(1))
                match = re.search(
                    r"(?:score[:\s]*)?(\d+(?:\.\d+)?)\s*/?\s*100", output, re.I
                )
                if match:
                    return float(match.group(1))
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError, IOError):
        pass
    return None


def _build_run_data(run_dir: Path) -> dict | None:
    """
    Build results data for a run directory by inspecting eval files.

    Works whether or not results.json exists — discovers iterations from
    iter_*_evaluatee.eval filenames and extracts scores from the eval zips.
    """
    # Try results.json first (fast path)
    results_file = run_dir / "results.json"
    if results_file.exists():
        try:
            with open(results_file) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass  # Fall through to derivation

    # Derive from eval files
    evaluatee_evals = sorted(run_dir.glob("iter_*_evaluatee.eval"))
    if not evaluatee_evals:
        return None

    # Parse iteration numbers and extract scores
    iterations = []
    for eval_file in evaluatee_evals:
        match = re.match(r"iter_(\d+)_evaluatee\.eval", eval_file.name)
        if not match:
            continue
        iter_num = int(match.group(1))
        score = _extract_score_from_eval(eval_file)

        editor_eval = run_dir / f"iter_{iter_num}_editor.eval"
        iterations.append({
            "iteration": iter_num,
            "evaluatee_eval": eval_file.name,
            "editor_eval": editor_eval.name if editor_eval.exists() else None,
            "workspace": f"iter_{iter_num}_workspace",
            "score": score,
            "target_reached": (score or 0) >= 60,
        })

    if not iterations:
        return None

    # Derive env_name from parent directory
    env_name = run_dir.parent.name

    # Derive timestamp from run directory name
    ts_match = re.match(r"run_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})", run_dir.name)
    timestamp = ""
    if ts_match:
        y, mo, d, h, mi, s = ts_match.groups()
        timestamp = f"{y}-{mo}-{d}T{h}:{mi}:{s}"

    # Load config from parent if available
    config = {}
    config_file = run_dir.parent.parent / "config.json"
    if config_file.exists():
        try:
            with open(config_file) as f:
                config = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    scores = [it["score"] for it in iterations if it["score"] is not None]
    return {
        "env_name": env_name,
        "timestamp": timestamp,
        "config": config,
        "iterations": iterations,
        "summary": {
            "total_iterations": len(iterations),
            "initial_score": scores[0] if scores else None,
            "final_score": scores[-1] if scores else None,
            "best_score": max(scores) if scores else None,
        },
    }


def _is_run_dir(d: Path) -> bool:
    """Check if a directory looks like a run directory (has eval files)."""
    if not d.name.startswith("run_"):
        return False
    return any(d.glob("iter_*_evaluatee.eval")) or (d / "results.json").exists()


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

        Discovers runs by finding run_* directories with eval files.
        Falls back to results.json for metadata, but also works without it.
        """
        runs = {}

        for dir_idx, data_dir in enumerate(self.data_dirs):
            # Find all run_* directories recursively
            for candidate in data_dir.rglob("run_*"):
                if not candidate.is_dir():
                    continue
                if not _is_run_dir(candidate):
                    continue

                env_name = candidate.parent.name
                rel_path = candidate.relative_to(data_dir)

                # Build summary (from results.json or eval files)
                run_data = _build_run_data(candidate)
                if run_data is None:
                    continue

                if env_name not in runs:
                    runs[env_name] = []

                runs[env_name].append({
                    "name": candidate.name,
                    "path": f"{dir_idx}/{rel_path}",
                    "timestamp": run_data.get("timestamp", ""),
                    "summary": run_data.get("summary", {}),
                })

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

        Special case: if the requested file is results.json and it doesn't
        exist on disk, generate it on the fly from eval files.
        """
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

        # Special case: generate results.json on the fly if missing
        if file_path.name == "results.json" and not file_path.exists():
            run_dir = file_path.parent
            if run_dir.is_dir() and _is_run_dir(run_dir):
                run_data = _build_run_data(run_dir)
                if run_data is not None:
                    content = json.dumps(run_data).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    return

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
