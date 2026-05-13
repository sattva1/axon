"""Canonical helpers for reading and probing the per-repo host.json file.

host.json is written by ``axon serve --watch`` / ``axon host`` to signal
that a live Axon process owns a given repo. It is read by the drift probe
(Tier 0), the CLI liveness checks, and the MCP dispatch layer.

All path construction goes through ``host_json_path`` so callers never
hard-code the ``.axon/host.json`` location.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def host_json_path(repo_path: Path) -> Path:
    """Canonical path to the per-repo host.json sentinel file."""
    return repo_path / '.axon' / 'host.json'


def load_host_meta(repo_path: Path) -> dict | None:
    """Read and parse host.json for *repo_path*.

    Returns None when the file is absent or malformed.
    """
    path = host_json_path(repo_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None


def _pid_is_alive_from_meta(meta: dict | None) -> bool:
    """Return True when *meta* contains a pid mapping to a running process.

    POSIX semantics via os.kill(pid, 0). On Windows the AttributeError /
    OSError branches degrade to False - Windows is not a watcher target
    today. Kernel PID reuse is an inherent race; the cost/benefit of closing
    it (lease files, sentinel pipes) is not justified for this signal.

    Args:
        meta: Parsed host.json dict, or None when the file is absent/malformed.

    Returns:
        True when the pid in *meta* refers to a currently running process.
    """
    if meta is None:
        return False
    pid = meta.get('pid')
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except (OSError, AttributeError, ProcessLookupError):
        return False
    return True


def is_host_alive_fast(repo_path: Path) -> bool:
    """Existence and PID liveness check - no HTTP probe.

    Returns False when host.json is absent, malformed, missing a pid, or the
    pid no longer points at a running process. Sub-millisecond on the happy
    and not-found paths.

    Internally reads host.json (single read) and runs one os.kill(pid, 0).
    Drift Tier 0 should prefer ``load_host_meta`` + ``_pid_is_alive_from_meta``
    to avoid double-reading the file in the same probe (see drift.py:_probe_tier0).

    Args:
        repo_path: Root of the repository whose host.json to probe.

    Returns:
        True when host.json exists and its pid is a currently running process.
    """
    if not host_json_path(repo_path).exists():
        return False
    return _pid_is_alive_from_meta(load_host_meta(repo_path))
