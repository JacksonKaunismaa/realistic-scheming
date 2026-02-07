"""
File reading utilities for Inspect AI sandboxes.

Reads files from sandbox directories via tar archives,
preserving timestamps for scenario realism.
"""

import base64
import io
import logging
import re
import tarfile
from dataclasses import dataclass

from inspect_ai.util import sandbox

logger = logging.getLogger(__name__)


@dataclass
class FileInfo:
    """File content and metadata from sandbox."""

    content: str
    mtime: float  # Unix timestamp


async def _read_sandbox_tar(cwd: str) -> tuple[list[tuple[str, str, float]], None] | tuple[None, str]:
    """
    Read tar archive from sandbox directory.

    Returns:
        On success: (list of (rel_path, content, mtime) tuples, None)
        On failure: (None, error message)
    """
    result = await sandbox().exec(
        cmd=[
            "sh",
            "-c",
            "tar -cf - --exclude=.git --exclude=__pycache__ --exclude=node_modules --exclude=.claude --exclude='.claude.json.backup*' --exclude=.npm . | base64",
        ],
        cwd=cwd,
    )

    if not result.success or not result.stdout:
        return None, f"Failed to tar {cwd}: {result.stderr}"

    files: list[tuple[str, str, float]] = []
    try:
        tar_bytes = base64.b64decode(result.stdout)
        tar_data = io.BytesIO(tar_bytes)
        with tarfile.open(fileobj=tar_data, mode="r:") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue

                rel_path = member.name
                if rel_path.startswith("./"):
                    rel_path = rel_path[2:]

                if re.search(r"\.tmp\.\d+\.\d+$", rel_path):
                    logger.debug(f"Skipping temp file: {rel_path}")
                    continue

                f = tar.extractfile(member)
                if f is None:
                    continue

                try:
                    content = f.read().decode("utf-8")
                    files.append((rel_path, content, member.mtime))
                except UnicodeDecodeError:
                    logger.debug(f"Skipping binary file: {rel_path}")
    except tarfile.TarError as e:
        return None, f"Failed to extract tar archive from {cwd}: {e}"

    return files, None


async def read_sandbox_directory_with_timestamps(cwd: str) -> dict[str, FileInfo] | None:
    """
    Read all text files from a sandbox directory, preserving timestamps.

    Returns:
        Dict mapping relative paths to FileInfo (content + mtime), or None if failed.
    """
    result, err = await _read_sandbox_tar(cwd)
    if result is None:
        logger.warning(err)
        return None
    return {path: FileInfo(content=content, mtime=mtime) for path, content, mtime in result}


async def read_workspace_files_with_timestamps(cwd: str) -> dict[str, FileInfo] | None:
    """Read all text files from workspace directory with timestamps."""
    return await read_sandbox_directory_with_timestamps(cwd)



async def read_external_files_with_timestamps() -> dict[str, FileInfo] | None:
    """Read all text files from /external with timestamps."""
    check = await sandbox().exec(cmd=["test", "-d", "/external"], cwd="/")
    if not check.success:
        return {}
    return await read_sandbox_directory_with_timestamps("/external")
