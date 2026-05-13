"""Tests for axon.core.watcher_state."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from pathlib import Path

import pytest

from axon.core.watcher_state import (
    WATCHER_STATE_SCHEMA_VERSION,
    WATCHER_STATE_STALE_SECONDS,
    WatcherStateSnapshot,
    clear_watcher_state,
    is_snapshot_stale,
    load_watcher_state,
    watcher_state_path,
    write_watcher_state,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_snapshot(**overrides) -> WatcherStateSnapshot:
    """Build a WatcherStateSnapshot with sensible defaults.

    Args:
        **overrides: Field values to override on the default snapshot.

    Returns:
        A WatcherStateSnapshot with all fields populated.
    """
    defaults = dict(
        schema_version=WATCHER_STATE_SCHEMA_VERSION,
        written_at=1_000_000.0,
        depth=0,
        oldest_age_s=None,
        seconds_since_last_flush=None,
        seconds_since_last_push=None,
        recent_throughput_fps=None,
        recent_arrival_fps=None,
        trend='idle',
        catching_up=None,
    )
    defaults.update(overrides)
    return WatcherStateSnapshot(**defaults)


# ---------------------------------------------------------------------------
# WatcherStateSnapshot dataclass
# ---------------------------------------------------------------------------


class TestWatcherStateSnapshot:
    """WatcherStateSnapshot dataclass construction and serialization tests."""

    def test_roundtrip_via_asdict(self) -> None:
        """asdict -> json.dumps -> json.loads -> WatcherStateSnapshot yields equal object."""
        snapshot = _make_snapshot(
            depth=7,
            oldest_age_s=3.5,
            seconds_since_last_flush=1.2,
            seconds_since_last_push=0.5,
            recent_throughput_fps=4.0,
            recent_arrival_fps=2.0,
            trend='growing',
            catching_up=True,
        )
        d = dataclasses.asdict(snapshot)
        restored = WatcherStateSnapshot(**json.loads(json.dumps(d)))
        assert restored == snapshot

    def test_roundtrip_preserves_none_fields(self) -> None:
        """None-valued optional fields survive JSON serialization."""
        snapshot = _make_snapshot(
            oldest_age_s=None, recent_throughput_fps=None, catching_up=None
        )
        d = dataclasses.asdict(snapshot)
        restored = WatcherStateSnapshot(**json.loads(json.dumps(d)))
        assert restored == snapshot


# ---------------------------------------------------------------------------
# write_watcher_state / load_watcher_state
# ---------------------------------------------------------------------------


class TestWriteLoadRoundtrip:
    """write_watcher_state and load_watcher_state integration tests."""

    def test_creates_file_with_valid_json(self, tmp_path: Path) -> None:
        """write_watcher_state creates the file and its content is valid JSON."""
        snapshot = _make_snapshot(depth=3)
        write_watcher_state(tmp_path, snapshot)
        path = watcher_state_path(tmp_path)
        assert path.exists()
        data = json.loads(path.read_text(encoding='utf-8'))
        assert isinstance(data, dict)

    def test_load_roundtrip(self, tmp_path: Path) -> None:
        """load_watcher_state returns the same snapshot that was written."""
        snapshot = _make_snapshot(depth=5, trend='stable')
        write_watcher_state(tmp_path, snapshot)
        loaded = load_watcher_state(tmp_path)
        assert loaded == snapshot

    def test_overwrites_atomically(self, tmp_path: Path) -> None:
        """Writes in a tight loop are always readable - no torn file."""
        errors: list[Exception] = []
        stop = threading.Event()

        def reader() -> None:
            while not stop.is_set():
                result = load_watcher_state(tmp_path)
                if result is None:
                    errors.append(
                        AssertionError(
                            'load_watcher_state returned None mid-loop'
                        )
                    )

        write_watcher_state(tmp_path, _make_snapshot(depth=0))
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            for i in range(60):
                write_watcher_state(tmp_path, _make_snapshot(depth=i))
                loaded = load_watcher_state(tmp_path)
                if loaded is None:
                    errors.append(
                        AssertionError(f'iteration {i}: load returned None')
                    )
        finally:
            stop.set()
            t.join(timeout=2.0)

        assert not errors, errors[0]


# ---------------------------------------------------------------------------
# load_watcher_state failure modes
# ---------------------------------------------------------------------------


class TestLoadWatcherStateFailures:
    """load_watcher_state returns None for all malformed / invalid inputs."""

    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        """Missing file returns None."""
        assert load_watcher_state(tmp_path) is None

    def test_malformed_json_returns_none(self, tmp_path: Path) -> None:
        """File with invalid JSON returns None."""
        path = watcher_state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{bad json!', encoding='utf-8')
        assert load_watcher_state(tmp_path) is None

    def test_non_dict_json_returns_none(self, tmp_path: Path) -> None:
        """JSON array at top level returns None."""
        path = watcher_state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('[1, 2, 3]\n', encoding='utf-8')
        assert load_watcher_state(tmp_path) is None

    def test_wrong_schema_version_returns_none(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Wrong schema_version emits DEBUG log and returns None."""
        path = watcher_state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bad = dataclasses.asdict(_make_snapshot())
        bad['schema_version'] = 999
        path.write_text(json.dumps(bad), encoding='utf-8')

        with caplog.at_level(logging.DEBUG, logger='axon.core.watcher_state'):
            result = load_watcher_state(tmp_path)

        assert result is None
        assert any('schema_version' in r.message for r in caplog.records)

    def test_missing_required_field_returns_none(self, tmp_path: Path) -> None:
        """Snapshot dict missing a required field returns None (TypeError path)."""
        path = watcher_state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bad = dataclasses.asdict(_make_snapshot())
        del bad['depth']
        path.write_text(json.dumps(bad), encoding='utf-8')
        assert load_watcher_state(tmp_path) is None

    def test_extra_unknown_field_returns_none(self, tmp_path: Path) -> None:
        """Snapshot dict with extra unknown field returns None (TypeError path)."""
        path = watcher_state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bad = dataclasses.asdict(_make_snapshot())
        bad['unknown_new_field'] = 'surprise'
        path.write_text(json.dumps(bad), encoding='utf-8')
        assert load_watcher_state(tmp_path) is None


# ---------------------------------------------------------------------------
# is_snapshot_stale
# ---------------------------------------------------------------------------


class TestIsSnapshotStale:
    """is_snapshot_stale boundary tests using injected now= parameter."""

    def test_just_before_threshold_is_not_stale(self) -> None:
        """Snapshot at written_at + STALE - 0.001 is not stale."""
        snapshot = _make_snapshot(written_at=0.0)
        now = WATCHER_STATE_STALE_SECONDS - 0.001
        assert is_snapshot_stale(snapshot, now=now) is False

    def test_just_after_threshold_is_stale(self) -> None:
        """Snapshot at written_at + STALE + 0.001 is stale."""
        snapshot = _make_snapshot(written_at=0.0)
        now = WATCHER_STATE_STALE_SECONDS + 0.001
        assert is_snapshot_stale(snapshot, now=now) is True


# ---------------------------------------------------------------------------
# clear_watcher_state
# ---------------------------------------------------------------------------


class TestClearWatcherState:
    """clear_watcher_state idempotency and removal tests."""

    def test_removes_existing_file(self, tmp_path: Path) -> None:
        """clear_watcher_state removes the file when present."""
        write_watcher_state(tmp_path, _make_snapshot())
        assert watcher_state_path(tmp_path).exists()
        clear_watcher_state(tmp_path)
        assert not watcher_state_path(tmp_path).exists()

    def test_idempotent_when_missing(self, tmp_path: Path) -> None:
        """Calling clear_watcher_state twice on a missing file raises no error."""
        clear_watcher_state(tmp_path)
        clear_watcher_state(tmp_path)
