"""On-disk snapshot of watcher queue state for cross-process visibility.

The FlushCoordinator writes this file at every tick (~1 Hz). The MCP
``handle_list_repos`` handler reads it to render queue depth, throughput,
and ETA alongside the existing host.json-derived alive/dead signal.

Atomic write (tmp+os.replace) is used because the file is rewritten ~1/s
and concurrent readers would otherwise routinely catch a torn JSON.
This is a stricter pattern than ``host.json`` (write-once, existence-only
probe) and matches the pattern in ``core/meta.py:228-230``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

WATCHER_STATE_FILENAME: Final[str] = 'watcher_state.json'
WATCHER_STATE_SCHEMA_VERSION: Final[int] = 1
# 10s ~= 10 coordinator ticks; absorbs transient long ticks without obscuring
# a crash. Reader policy: snapshot older than this -> "alive (stale-state)".
# Note: DriftCache caches watcher_alive for 30s, so a real crash may show
# "alive (stale-state)" for up to ~30s before flipping to "dead".
WATCHER_STATE_STALE_SECONDS: Final[float] = 10.0


@dataclass(frozen=True)
class WatcherStateSnapshot:
    """One sampling of the watcher's pending-work state.

    Time fields use the following clock conventions to keep the snapshot
    coherent across processes:

    - ``written_at`` is wall-clock (``time.time()``), used by readers to
      compute staleness.
    - All ``*_age_s`` / ``seconds_since_*`` fields are computed at the moment
      ``written_at`` is taken, so they are clock-domain-agnostic deltas. No
      reader-side conversion is required.
    """

    schema_version: int
    written_at: float  # wall clock, time.time()
    depth: int  # post-tick queue size
    oldest_age_s: float | None  # age of oldest pending change
    seconds_since_last_flush: float | None  # None when no successful flush yet
    seconds_since_last_push: float | None  # None when no push yet
    recent_throughput_fps: float | None  # None when < _MIN_THROUGHPUT_SAMPLES
    recent_arrival_fps: float | None  # None when arrival window empty
    trend: str  # "growing"|"shrinking"|"stable"|"idle"
    catching_up: bool | None  # None when either rate is missing


def watcher_state_path(repo_path: Path) -> Path:
    """Return the canonical path for the watcher state file."""
    return repo_path / '.axon' / WATCHER_STATE_FILENAME


def write_watcher_state(
    repo_path: Path, snapshot: WatcherStateSnapshot
) -> None:
    """Atomically replace the snapshot file. POSIX-atomic via os.replace.

    Failures are logged at WARNING and swallowed; a missed snapshot must
    never crash the watcher tick.

    Args:
        repo_path: Root of the repository being watched.
        snapshot: The snapshot to persist.
    """
    path = watcher_state_path(repo_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.json.tmp')
        payload = dataclasses.asdict(snapshot)
        tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, path)  # atomic on same filesystem (POSIX)
    except OSError:
        logger.warning('Failed to write watcher_state.json', exc_info=True)


def load_watcher_state(repo_path: Path) -> WatcherStateSnapshot | None:
    """Return the snapshot, or None when missing / malformed / wrong version.

    Args:
        repo_path: Root of the repository to read state for.

    Returns:
        Parsed snapshot, or None on any failure.
    """
    path = watcher_state_path(repo_path)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get('schema_version') != WATCHER_STATE_SCHEMA_VERSION:
        logger.debug(
            'Ignoring watcher_state.json with unknown schema_version=%r',
            raw.get('schema_version'),
        )
        return None
    try:
        return WatcherStateSnapshot(**raw)
    except TypeError:
        # missing / extra fields
        return None


def clear_watcher_state(repo_path: Path) -> None:
    """Best-effort removal. Called from FlushCoordinator shutdown finally.

    Args:
        repo_path: Root of the repository whose state file to remove.
    """
    try:
        watcher_state_path(repo_path).unlink(missing_ok=True)
    except OSError:
        logger.warning('Failed to remove watcher_state.json', exc_info=True)


def is_snapshot_stale(
    snapshot: WatcherStateSnapshot, *, now: float | None = None
) -> bool:
    """Return True when the snapshot is older than WATCHER_STATE_STALE_SECONDS.

    Args:
        snapshot: Snapshot to check.
        now: Wall-clock time to use; defaults to time.time().

    Returns:
        True when the snapshot is considered stale.
    """
    wall_now = time.time() if now is None else now
    return (wall_now - snapshot.written_at) > WATCHER_STATE_STALE_SECONDS
