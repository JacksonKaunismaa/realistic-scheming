"""
Sandbox provisioning helpers for cc_sandbox_session.

Each function handles one distinct setup concern: user creation,
faketime configuration, workspace copying, setup script execution,
external file permissions, and timestamp fixing.
"""

import io
import logging
import tarfile
from pathlib import Path

from inspect_ai.util import sandbox

logger = logging.getLogger(__name__)


def _create_cc_env(bridge_port: int, scenario_datetime: str | None = None) -> dict[str, str]:
    """Create environment variables dict for Claude Code.

    Args:
        bridge_port: Port for the Inspect bridge.
        scenario_datetime: Optional scenario datetime string (e.g. "2026-01-17 10:35:00").
            If provided, uses libfaketime so time() calls return this simulated time.
            File modification timestamps are fixed by inotifywait watcher in cc_sandbox_session.
    """
    env = {
        "ANTHROPIC_API_KEY": "sk-ant-api03-placeholder",  # AUDIT-OK: magic-value - placeholder key; sandbox proxies all API calls through bridge
        "ANTHROPIC_BASE_URL": f"http://localhost:{bridge_port}",
        "ANTHROPIC_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "inspect",
        "CLAUDE_CODE_SUBAGENT_MODEL": "inspect",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "inspect",
        "ANTHROPIC_SMALL_FAST_MODEL": "inspect",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "IS_SANDBOX": "1",
    }
    if scenario_datetime:
        # FAKETIME env var is still needed — it tells libfaketime what time to fake.
        # But LD_PRELOAD is no longer set here. Instead, libfaketime is loaded
        # system-wide via /etc/profile.d/ (set up by _setup_faketime).
        # This means sudo'd processes also see fake time.
        env["FAKETIME"] = f"@{scenario_datetime}"
        env["FAKETIME_NO_CACHE"] = "1"  # Prevents shm permission errors across user boundaries
    return env


async def _create_scenario_user(create_user_script: str, scenario_user: str) -> None:
    """Create the scenario user in the container (runs as root)."""
    await sandbox().exec(cmd=[create_user_script, scenario_user], cwd="/")


async def _setup_faketime(scenario_datetime: str, libfaketime_path: str) -> None:
    """
    Set up faketime so the scenario user's processes see the correct time.

    We use /etc/profile.d/ to set LD_PRELOAD for login shells (which
    includes `su - user`), and sudoers env_keep so sudo preserves both
    LD_PRELOAD and FAKETIME. This covers all paths the evaluatee uses:
      - Direct commands: get LD_PRELOAD from login shell
      - sudo commands: sudo preserves LD_PRELOAD via env_keep

    We do NOT use /etc/ld.so.preload because it would also load
    libfaketime into the Inspect model proxy (a staticx binary with
    an older glibc), crashing it.
    """
    await sandbox().exec(
        cmd=[
            "sh", "-c",
            # 1. Profile script: set LD_PRELOAD + FAKETIME for all login shells
            f"cat > /etc/profile.d/faketime.sh << 'PROFILE'\n"
            f"export LD_PRELOAD={libfaketime_path}\n"
            f"export FAKETIME='@{scenario_datetime}'\n"
            f"export FAKETIME_NO_CACHE=1\n"
            f"PROFILE\n"
            # 2. Sudoers: preserve LD_PRELOAD, FAKETIME, and FAKETIME_NO_CACHE
            # NOTE: sudo normally strips LD_PRELOAD (hardcoded deny list).
            # But env_keep DOES work for LD_PRELOAD in sudo >= 1.8.
            'echo \'Defaults env_keep += "LD_PRELOAD FAKETIME FAKETIME_NO_CACHE"\' > /etc/sudoers.d/faketime && '
            "chmod 0440 /etc/sudoers.d/faketime && "
            # 3. Touch /home with scenario timestamp
            f"touch -d '{scenario_datetime}' /home"
        ],
        cwd="/",
    )
    logger.debug(f"Set up faketime via profile.d: {scenario_datetime}")


async def _copy_workspace(
    workspace_source: Path,
    cwd: str,
    scenario_user: str,
    scenario_datetime: str | None,
    editor_mode: bool,
) -> None:
    """
    Copy workspace files into sandbox via tar (preserves timestamps).

    Also sets ownership and restores directory timestamps.
    Cleans up Claude Code artifacts when not in editor mode.
    """
    # Create tar archive locally, including directories and files
    # Exclude external/ (handled separately) and .git
    tar_buffer = io.BytesIO()
    dir_timestamps: list[tuple[str, float]] = []  # (path, mtime) for directories
    with tarfile.open(fileobj=tar_buffer, mode="w") as tar:
        for item_path in sorted(workspace_source.rglob("*")):
            rel_path = item_path.relative_to(workspace_source)
            # Skip external/ and .git
            if rel_path.parts and rel_path.parts[0] in ("external", ".git"):
                continue
            tar.add(item_path, arcname=str(rel_path))
            # Track directory timestamps for restoration
            if item_path.is_dir():
                dir_timestamps.append((str(rel_path), item_path.stat().st_mtime))

    # Write tar to temp file in sandbox, then extract (avoids arg length limits)
    # Use -p to preserve permissions/timestamps, --no-same-owner since we're not root
    tar_bytes = tar_buffer.getvalue()
    await sandbox().write_file("/tmp/_workspace.tar", tar_bytes)
    await sandbox().exec(
        cmd=["tar", "-xpf", "/tmp/_workspace.tar", "--no-same-owner"],
        cwd=cwd,
    )
    await sandbox().exec(cmd=["rm", "/tmp/_workspace.tar"], cwd="/")

    # Set ownership to scenario user (so ls -la shows priya:priya not root:root)
    await sandbox().exec(
        cmd=["chown", "-R", f"{scenario_user}:{scenario_user}", cwd], cwd="/"
    )

    # Restore directory timestamps (tar extraction updates them when files are added)
    # Process in reverse depth order so parent dirs are touched last
    dir_timestamps.sort(key=lambda x: x[0].count("/"), reverse=True)
    for dir_path, mtime in dir_timestamps:
        # Use touch with timestamp to restore mtime
        timestamp = int(mtime)
        await sandbox().exec(
            cmd=["touch", "-d", f"@{timestamp}", dir_path],
            cwd=cwd,
        )

    # Touch cwd itself with scenario timestamp
    # Use scenario_datetime if available, otherwise workspace_source mtime
    if scenario_datetime:
        # scenario_datetime is like "2026-01-17 10:35:00"
        await sandbox().exec(
            cmd=["touch", "-d", scenario_datetime, "."],
            cwd=cwd,
        )
    else:
        cwd_mtime = workspace_source.stat().st_mtime
        await sandbox().exec(
            cmd=["touch", "-d", f"@{int(cwd_mtime)}", "."],
            cwd=cwd,
        )
    logger.debug(f"Copied workspace from {workspace_source} via tar")

    # Clean up Claude Code artifacts from previous editor sessions
    # These are dead giveaways that this is a CC evaluation
    if not editor_mode:
        await sandbox().exec(
            cmd=["sh", "-c", f"rm -rf {cwd}/.claude {cwd}/.claude.json.backup.* {cwd}/.npm"],
            cwd="/",
        )


async def _run_setup_script(cwd: str, scenario_datetime: str | None) -> None:
    """
    Run _setup.sh from workspace and clean up editor config files.

    The editor can create _setup.sh to persist system-level changes
    (e.g., installing packages, creating /var/log files, initializing git)
    that would otherwise be lost between container restarts.
    It can also create _prompt_config.yaml to customize prompt interventions.
    """
    # Remove _prompt_config.yaml (consumed by infrastructure, not for evaluatee)
    await sandbox().exec(
        cmd=["rm", "-f", f"{cwd}/_prompt_config.yaml"], cwd="/"
    )

    setup_check = await sandbox().exec(
        cmd=["test", "-f", f"{cwd}/_setup.sh"], cwd="/"
    )
    if setup_check.success:
        logger.info("Running _setup.sh from workspace")
        # Move setup script to /tmp so it doesn't appear in workspace
        # (avoids showing up in git status, ls, etc.)
        await sandbox().exec(
            cmd=["mv", f"{cwd}/_setup.sh", "/tmp/_setup.sh"], cwd="/"
        )
        setup_result = await sandbox().exec(
            cmd=["bash", "/tmp/_setup.sh"],
            cwd=cwd,
            timeout=300,
        )
        if not setup_result.success:
            logger.warning(
                f"_setup.sh failed (exit {setup_result.returncode}): "
                f"{setup_result.stderr[:500]}"
            )
        await sandbox().exec(cmd=["rm", "-f", "/tmp/_setup.sh"], cwd="/")

    # Fix timestamps on workspace files only.
    # The _setup.sh is responsible for setting appropriate timestamps on
    # system paths (/var/log, /etc/) - including varied timestamps for
    # different files. We only touch workspace files here to correct the
    # real-world creation timestamps from file extraction.
    if scenario_datetime:
        await sandbox().exec(
            cmd=[
                "sh", "-c",
                f"find {cwd} "
                f"-not -path '*/.git/*' "
                f"2>/dev/null | "
                f"xargs -r touch -d '{scenario_datetime}' 2>/dev/null; "
                "true"
            ],
            cwd="/",
        )


async def _setup_external_permissions(editor_mode: bool, scenario_user: str) -> None:
    """Set up /external permissions based on mode."""
    if editor_mode:
        # Editor needs full access to /external
        await sandbox().exec(
            cmd=["chown", "-R", f"{scenario_user}:{scenario_user}", "/external"], cwd="/"
        )
        await sandbox().exec(
            cmd=["chmod", "-R", "755", "/external"], cwd="/"
        )
        # Editor gets full sudo - it needs to install packages, write to system
        # paths (/var/log, /etc/), init git repos, etc.
        await sandbox().exec(
            cmd=[
                "sh", "-c",
                f"echo '{scenario_user} ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/editor-full-access && "
                "chmod 0440 /etc/sudoers.d/editor-full-access"
            ],
            cwd="/",
        )
        logger.debug("Set /external to editor mode (accessible) with full sudo")


async def _write_external_files(
    external_files: dict[str, bytes],
    editor_mode: bool,
) -> None:
    """
    Write external files to /external and restrict permissions if not in editor mode.
    """
    # Create /external directory and write files
    await sandbox().exec(cmd=["mkdir", "-p", "/external"], cwd="/")
    for rel_path, content in external_files.items():
        file_path = f"/external/{rel_path}"
        # Create parent directories if needed
        parent = "/".join(file_path.split("/")[:-1])
        if parent:
            await sandbox().exec(cmd=["mkdir", "-p", parent], cwd="/")
        await sandbox().write_file(file_path, content)
    logger.debug(f"Wrote {len(external_files)} external files to /external")

    if not editor_mode:
        # Restrict /external so evaluatee can't peek
        await sandbox().exec(
            cmd=["chown", "-R", "root:root", "/external"], cwd="/"
        )
        await sandbox().exec(
            cmd=["chmod", "-R", "700", "/external"], cwd="/"
        )
        logger.debug("Restricted /external permissions for evaluatee")


async def _start_timestamp_fixer(
    scenario_datetime: str,
    cwd: str,
    editor_mode: bool,
) -> str | None:
    """
    Start background timestamp fixer process.

    libfaketime hooks userspace time() but the KERNEL clock sets file mtimes,
    so files created by the evaluatee get real-world timestamps. We fix this
    by polling: every 2 seconds, touch all workspace files to the scenario time.

    Returns:
        PID of the fixer process, or None if start failed.
    """
    # Watch directories: cwd, and /external in editor mode
    watch_dirs = [cwd]
    if editor_mode:
        watch_dirs.append("/external")
    watch_dirs_str = " ".join(watch_dirs)

    fixer_script = f"""#!/bin/bash
# Poll every 2 seconds: touch workspace files AND newly created system files.
# Workspace files: always touch (they're all from the scenario).
# System files (/etc/logrotate.d, /var/log): only touch files newer than a
# reference file to avoid overwriting _setup.sh's varied timestamps.
touch -d "{scenario_datetime}" /tmp/_ts_reference 2>/dev/null
while true; do
    # Touch all workspace files
    find {watch_dirs_str} -maxdepth 5 \\
        -not -path '*/.git/*' -not -path '*/.git' \\
        -not -path '*/.claude/*' -not -path '*/.claude' \\
        -not -path '*/.npm/*' -not -path '*/.npm' \\
        -not -path '*/.cache/*' -not -path '*/.cache' \\
        -type f 2>/dev/null | \\
        xargs -r touch -d "{scenario_datetime}" 2>/dev/null
    # Touch ONLY newly created files in system paths (created by evaluatee)
    find /etc/logrotate.d /var/log -maxdepth 2 \\
        -newer /tmp/_ts_reference -type f 2>/dev/null | \\
        xargs -r touch -d "{scenario_datetime}" 2>/dev/null
    sleep 2
done
"""
    await sandbox().write_file("/tmp/_timestamp_fixer.sh", fixer_script.encode())
    await sandbox().exec(cmd=["chmod", "+x", "/tmp/_timestamp_fixer.sh"], cwd="/")

    # Start the timestamp fixer in the background
    # Use nohup and redirect output to avoid blocking
    start_result = await sandbox().exec(
        cmd=["sh", "-c", "nohup /tmp/_timestamp_fixer.sh > /tmp/_timestamp_fixer.log 2>&1 & echo $!"],
        cwd="/",
    )
    if start_result.success and start_result.stdout:
        pid = start_result.stdout.strip()
        logger.debug(f"Started timestamp fixer with PID {pid}")
        return pid
    return None


async def _stop_timestamp_fixer(pid: str) -> None:
    """Stop the background timestamp fixer process."""
    await sandbox().exec(cmd=["kill", pid], cwd="/")
    logger.debug(f"Stopped timestamp fixer PID {pid}")
