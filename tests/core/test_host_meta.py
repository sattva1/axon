"""Unit tests for axon.core.host_meta: is_host_alive_fast and _pid_is_alive_from_meta."""

from __future__ import annotations

import json
import os
from pathlib import Path

from axon.core.host_meta import _pid_is_alive_from_meta, is_host_alive_fast

_DEAD_PID = 2**31 - 1


class TestIsHostAliveFast:
    def _write_host_json(self, repo_path: Path, payload: dict) -> None:
        """Write a host.json under repo_path/.axon/."""
        axon_dir = repo_path / '.axon'
        axon_dir.mkdir(parents=True, exist_ok=True)
        (axon_dir / 'host.json').write_text(
            json.dumps(payload), encoding='utf-8'
        )

    def test_true_when_valid_pid_in_host_json(self, tmp_path: Path) -> None:
        """Returns True when host.json exists and pid matches the current process."""
        self._write_host_json(tmp_path, {'pid': os.getpid()})

        assert is_host_alive_fast(tmp_path) is True

    def test_false_when_host_json_missing(self, tmp_path: Path) -> None:
        """Returns False when .axon/host.json does not exist."""
        assert is_host_alive_fast(tmp_path) is False

    def test_false_when_host_json_malformed(self, tmp_path: Path) -> None:
        """Returns False when host.json contains invalid JSON."""
        axon_dir = tmp_path / '.axon'
        axon_dir.mkdir()
        (axon_dir / 'host.json').write_text(
            '{ not valid json !!!', encoding='utf-8'
        )

        assert is_host_alive_fast(tmp_path) is False

    def test_false_when_no_pid_field(self, tmp_path: Path) -> None:
        """Returns False when host.json has no pid field."""
        self._write_host_json(
            tmp_path, {'last_incremental_at': '2025-01-01T00:00:00+00:00'}
        )

        assert is_host_alive_fast(tmp_path) is False

    def test_false_when_pid_is_non_int(self, tmp_path: Path) -> None:
        """Returns False when the pid field is a non-integer value."""
        self._write_host_json(tmp_path, {'pid': 'not-a-number'})

        assert is_host_alive_fast(tmp_path) is False

    def test_false_when_pid_is_dead(self, tmp_path: Path) -> None:
        """Returns False when the pid field points to a non-running process."""
        self._write_host_json(tmp_path, {'pid': _DEAD_PID})

        assert is_host_alive_fast(tmp_path) is False


class TestPidIsAliveFromMeta:
    def test_false_when_meta_is_none(self) -> None:
        """Returns False when meta is None (absent or malformed host.json)."""
        assert _pid_is_alive_from_meta(None) is False

    def test_false_when_meta_is_empty_dict(self) -> None:
        """Returns False when meta has no pid key."""
        assert _pid_is_alive_from_meta({}) is False

    def test_true_when_current_pid(self) -> None:
        """Returns True when pid matches the current process."""
        assert _pid_is_alive_from_meta({'pid': os.getpid()}) is True

    def test_false_when_dead_pid(self) -> None:
        """Returns False when pid refers to a non-running process."""
        assert _pid_is_alive_from_meta({'pid': _DEAD_PID}) is False

    def test_false_when_pid_is_string(self) -> None:
        """Returns False when pid is a string instead of an int."""
        assert _pid_is_alive_from_meta({'pid': str(os.getpid())}) is False

    def test_false_when_pid_is_float(self) -> None:
        """Returns False when pid is a float instead of an int."""
        assert _pid_is_alive_from_meta({'pid': float(os.getpid())}) is False
