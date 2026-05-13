"""Tests for FlushCoordinator and ChangeQueue from watcher_flush.py."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from watchfiles import Change

from axon.core.ingestion.watcher_flush import (
    _ARRIVAL_WINDOW_SECONDS,
    _MIN_THROUGHPUT_SAMPLES,
    ChangeQueue,
    FlushCoordinator,
    FlushPolicy,
    PendingChange,
)
from axon.core.watcher_state import (
    WATCHER_STATE_SCHEMA_VERSION,
    watcher_state_path,
)

# ---------------------------------------------------------------------------
# ChangeQueue tests
# ---------------------------------------------------------------------------


class TestChangeQueue:
    """ChangeQueue unit tests."""

    def test_coalesces_repeat_events_for_same_path(self) -> None:
        """Second push for the same path overwrites the first (last-event-wins)."""
        q = ChangeQueue()
        path = Path('/repo/src/foo.py')

        q.push(Change.modified, path)
        q.push(Change.deleted, path)

        assert len(q) == 1
        items = q.drain()
        assert items[0].change_type == Change.deleted

    def test_push_if_absent_preserves_newer_event(self) -> None:
        """push_if_absent is a no-op when a newer event already exists for the path."""
        q = ChangeQueue()
        path = Path('/repo/src/foo.py')

        q.push(Change.modified, path)
        existing = list(q._items.values())[0]

        stale = PendingChange(
            abs_path=path,
            change_type=Change.deleted,
            queued_at_monotonic=existing.queued_at_monotonic - 1.0,
        )
        result = q.push_if_absent(stale)

        assert result is False
        items = q.drain()
        assert items[0].change_type == Change.modified

    def test_first_added_age_tracks_oldest_pending(self) -> None:
        """first_added_age_seconds reflects the oldest queued event, not the newest."""
        q = ChangeQueue()
        path_a = Path('/repo/src/a.py')
        path_b = Path('/repo/src/b.py')

        q.push(Change.modified, path_a)
        first_age_after_a = q.first_added_age_seconds(time.monotonic())

        # Small sleep to ensure a measurable gap.
        time.sleep(0.05)
        q.push(Change.modified, path_b)
        age_after_both = q.first_added_age_seconds(time.monotonic())

        assert first_age_after_a is not None
        assert age_after_both is not None
        # The age after adding b should be >= age measured right after a.
        assert age_after_both >= first_age_after_a

    def test_drain_resets_first_added_at(self) -> None:
        """drain() clears the queue and resets _first_added_at to None."""
        q = ChangeQueue()
        q.push(Change.modified, Path('/repo/src/a.py'))

        assert q.first_added_age_seconds(time.monotonic()) is not None

        drained = q.drain()

        assert len(drained) == 1
        assert len(q) == 0
        assert q.first_added_age_seconds(time.monotonic()) is None
        assert q._last_push_at is None


# ---------------------------------------------------------------------------
# FlushCoordinator helpers
# ---------------------------------------------------------------------------


def _make_coordinator(
    tmp_path: Path, policy: FlushPolicy | None = None
) -> FlushCoordinator:
    """Build a FlushCoordinator with a fresh ChangeQueue and no-op git."""
    if policy is None:
        policy = FlushPolicy(
            interval_seconds=5.0, max_queue_size=200, quiet_period_seconds=1.0
        )
    queue = ChangeQueue()
    lock = asyncio.Lock()
    db_path = tmp_path / 'kuzu'
    with patch(
        'axon.core.ingestion.watcher_flush.get_head_sha', return_value=None
    ):
        coordinator = FlushCoordinator(
            repo_path=tmp_path,
            db_path=db_path,
            queue=queue,
            gitignore_patterns=None,
            policy=policy,
            global_lock=lock,
        )
    return coordinator


# ---------------------------------------------------------------------------
# FlushCoordinator trigger tests
# ---------------------------------------------------------------------------


class TestFlushCoordinatorTriggers:
    """Flush trigger condition tests for FlushCoordinator."""

    async def test_opens_rw_only_when_queue_nonempty(
        self, tmp_path: Path
    ) -> None:
        """Empty queue causes _maybe_flush to return without opening any backend."""
        coordinator = _make_coordinator(tmp_path)

        with patch.object(coordinator, '_flush_batch_blocking') as mock_flush:
            await coordinator._maybe_flush()

        mock_flush.assert_not_called()

    async def test_size_trigger_fires_at_max_queue_size(
        self, tmp_path: Path
    ) -> None:
        """Pushing max_queue_size distinct paths triggers a flush."""
        policy = FlushPolicy(
            interval_seconds=9999.0,
            max_queue_size=5,
            quiet_period_seconds=9999.0,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        queue = coordinator._queue

        for i in range(5):
            queue.push(Change.modified, Path(f'/repo/src/file{i}.py'))

        with patch.object(coordinator, '_flush_batch_blocking') as mock_flush:
            await coordinator._maybe_flush()

        mock_flush.assert_called_once()

    async def test_interval_trigger_fires_after_interval(
        self, tmp_path: Path
    ) -> None:
        """After interval_seconds elapses since first push, flush fires."""
        policy = FlushPolicy(
            interval_seconds=0.05,
            max_queue_size=9999,
            quiet_period_seconds=9999.0,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))

        time.sleep(0.1)

        with patch.object(coordinator, '_flush_batch_blocking') as mock_flush:
            await coordinator._maybe_flush()

        mock_flush.assert_called_once()

    async def test_quiet_trigger_fires_after_idle(
        self, tmp_path: Path
    ) -> None:
        """After quiet_period_seconds of no new pushes, flush fires."""
        policy = FlushPolicy(
            interval_seconds=9999.0,
            max_queue_size=9999,
            quiet_period_seconds=0.05,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))

        time.sleep(0.1)

        with patch.object(coordinator, '_flush_batch_blocking') as mock_flush:
            await coordinator._maybe_flush()

        mock_flush.assert_called_once()

    async def test_starvation_trigger_at_max_dirty_age(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Starvation trigger fires when the queue age exceeds MAX_DIRTY_AGE."""
        low_age = 0.05
        monkeypatch.setattr(
            'axon.core.ingestion.watcher_flush.MAX_DIRTY_AGE', low_age
        )
        policy = FlushPolicy(
            interval_seconds=9999.0,
            max_queue_size=9999,
            quiet_period_seconds=9999.0,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))

        time.sleep(low_age + 0.05)

        with patch.object(coordinator, '_flush_batch_blocking') as mock_flush:
            await coordinator._maybe_flush()

        mock_flush.assert_called_once()


# ---------------------------------------------------------------------------
# FlushCoordinator failure and re-queue tests
# ---------------------------------------------------------------------------


class TestFlushCoordinatorRequeue:
    """Flush failure and re-queue behaviour tests."""

    async def test_requeues_on_initialize_failure_with_push_if_absent(
        self, tmp_path: Path
    ) -> None:
        """When KuzuBackend.initialize raises, items go back via push_if_absent."""
        policy = FlushPolicy(
            interval_seconds=0.0, max_queue_size=1, quiet_period_seconds=0.0
        )
        coordinator = _make_coordinator(tmp_path, policy)
        path = Path('/repo/src/a.py')
        coordinator._queue.push(Change.modified, path)

        with patch(
            'axon.core.ingestion.watcher_flush.KuzuBackend'
        ) as mock_backend_cls:
            instance = mock_backend_cls.return_value
            instance.initialize.side_effect = RuntimeError('lock')

            push_if_absent_calls: list[PendingChange] = []

            def _track_push_if_absent(item: PendingChange) -> bool:
                push_if_absent_calls.append(item)
                return (
                    coordinator._queue._items.__setitem__(item.abs_path, item)
                    or True
                )

            # Patch push_if_absent on the queue instance directly.
            original_pia = coordinator._queue.push_if_absent
            coordinator._queue.push_if_absent = (  # type: ignore[method-assign]
                lambda item: _track_push_if_absent(item)
            )

            await coordinator._maybe_flush()

        assert len(push_if_absent_calls) == 1
        assert push_if_absent_calls[0].abs_path == path

        # Restore for cleanup safety.
        coordinator._queue.push_if_absent = original_pia  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# FlushCoordinator commit-transition tests
# ---------------------------------------------------------------------------


class TestFlushCoordinatorCommitTransition:
    """Coupling and drift-input update on commit-transition tests."""

    def _make_coordinator_with_mock_flush(
        self, tmp_path: Path, sha_sequence: list[str | None]
    ) -> tuple[FlushCoordinator, list[str]]:
        """Build a coordinator whose _flush_batch_blocking is real but patched.

        Returns the coordinator and an empty list that records coupling calls.
        """
        policy = FlushPolicy(
            interval_seconds=0.0, max_queue_size=1, quiet_period_seconds=0.0
        )
        queue = ChangeQueue()
        lock = asyncio.Lock()
        db_path = tmp_path / 'kuzu'
        sha_iter = iter(sha_sequence)
        with patch(
            'axon.core.ingestion.watcher_flush.get_head_sha',
            side_effect=sha_iter,
        ):
            coordinator = FlushCoordinator(
                repo_path=tmp_path,
                db_path=db_path,
                queue=queue,
                gitignore_patterns=None,
                policy=policy,
                global_lock=lock,
            )
        return coordinator

    async def test_runs_coupling_only_on_commit_transition(
        self, tmp_path: Path
    ) -> None:
        """Coupling fires only when HEAD SHA changes between flushes."""
        coupling_calls: list[bool] = []

        def fake_flush(batch: list[PendingChange]) -> None:
            coupling_calls.append(True)

        coordinator = self._make_coordinator_with_mock_flush(
            tmp_path, ['sha1', 'sha1']
        )
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))

        # Patch get_head_sha to return the same SHA as _last_known_commit.
        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha1',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ) as mock_inc,
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (1, {'src/x.py'})
            instance = mock_backend_cls.return_value
            instance.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        # same SHA: run_coupling=False
        mock_inc.assert_called_once()
        _, kwargs = mock_inc.call_args
        assert kwargs.get('run_coupling') is False

        # Now with a different SHA.
        coordinator._queue.push(Change.modified, Path('/repo/src/y.py'))
        coordinator._last_known_commit = 'sha1'

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha2',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ) as mock_inc2,
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri2,
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.compute_drift_inputs',
                return_value={},
            ),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls2,
        ):
            mock_ri2.return_value = (1, {'src/y.py'})
            instance2 = mock_backend_cls2.return_value
            instance2.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        mock_inc2.assert_called_once()
        _, kwargs2 = mock_inc2.call_args
        assert kwargs2.get('run_coupling') is True

    async def test_updates_drift_inputs_only_on_commit_transition(
        self, tmp_path: Path
    ) -> None:
        """compute_drift_inputs is called only when the commit changes."""
        coordinator = self._make_coordinator_with_mock_flush(
            tmp_path, ['sha1', 'sha1']
        )
        coordinator._queue.push(Change.modified, Path('/repo/src/z.py'))
        coordinator._last_known_commit = 'sha1'

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha1',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.compute_drift_inputs'
            ) as mock_drift,
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (1, {'src/z.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        mock_drift.assert_not_called()

    async def test_writes_last_incremental_at_exactly_once_per_flush(
        self, tmp_path: Path
    ) -> None:
        """update_meta is called exactly once with last_incremental_at per flush."""
        coordinator = self._make_coordinator_with_mock_flush(
            tmp_path, ['sha1', 'sha1']
        )
        # Push several events (one distinct path each).
        for i in range(3):
            coordinator._queue.push(
                Change.modified, Path(f'/repo/src/f{i}.py')
            )
        coordinator._last_known_commit = 'sha1'

        update_meta_calls: list[dict] = []

        def tracking_update_meta(repo_root: Path, **fields) -> None:
            update_meta_calls.append(fields)

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha1',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch(
                'axon.core.ingestion.watcher_flush.update_meta',
                side_effect=tracking_update_meta,
            ),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (3, {'src/f0.py', 'src/f1.py', 'src/f2.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        incremental_writes = [
            c for c in update_meta_calls if 'last_incremental_at' in c
        ]
        assert len(incremental_writes) == 1


# ---------------------------------------------------------------------------
# FlushCoordinator on_commit_transition callback tests
# ---------------------------------------------------------------------------


class TestOnCommitTransitionCallback:
    """on_commit_transition callback wiring in _flush_batch_blocking."""

    def _make_coordinator_with_callback(
        self, tmp_path: Path, callback: object, initial_sha: str = 'sha1'
    ) -> FlushCoordinator:
        """Build a FlushCoordinator with a callback and a known initial commit."""
        policy = FlushPolicy(
            interval_seconds=0.0, max_queue_size=1, quiet_period_seconds=0.0
        )
        queue = ChangeQueue()
        lock = asyncio.Lock()
        db_path = tmp_path / 'kuzu'
        with patch(
            'axon.core.ingestion.watcher_flush.get_head_sha',
            return_value=initial_sha,
        ):
            coordinator = FlushCoordinator(
                repo_path=tmp_path,
                db_path=db_path,
                queue=queue,
                gitignore_patterns=None,
                policy=policy,
                global_lock=lock,
                on_commit_transition=callback,
            )
        return coordinator

    async def test_called_when_commit_transition_true(
        self, tmp_path: Path
    ) -> None:
        """Callback is invoked once with repo_path on a commit-transition flush."""
        callback = MagicMock()
        coordinator = self._make_coordinator_with_callback(
            tmp_path, callback, initial_sha='sha1'
        )
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))
        # Ensure _last_known_commit differs from the current HEAD to force a
        # commit transition.
        coordinator._last_known_commit = 'sha1'

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha2',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.compute_drift_inputs',
                return_value={},
            ),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (1, {'src/x.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        callback.assert_called_once_with(tmp_path)

    async def test_not_called_when_commit_transition_false(
        self, tmp_path: Path
    ) -> None:
        """Callback is not invoked when the HEAD sha is unchanged."""
        callback = MagicMock()
        coordinator = self._make_coordinator_with_callback(
            tmp_path, callback, initial_sha='sha1'
        )
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))
        coordinator._last_known_commit = 'sha1'

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha1',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (1, {'src/x.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            await coordinator._maybe_flush()

        callback.assert_not_called()

    async def test_exception_swallowed_and_update_meta_still_runs(
        self, tmp_path: Path
    ) -> None:
        """Callback exception is swallowed; last_incremental_at is still written."""
        callback = MagicMock(side_effect=RuntimeError('boom'))
        coordinator = self._make_coordinator_with_callback(
            tmp_path, callback, initial_sha='sha1'
        )
        coordinator._queue.push(Change.modified, Path('/repo/src/x.py'))
        coordinator._last_known_commit = 'sha1'

        update_meta_calls: list[dict] = []

        def tracking_update_meta(repo_root: Path, **fields) -> None:
            update_meta_calls.append(fields)

        with (
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value='sha2',
            ),
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch(
                'axon.core.ingestion.watcher_flush.update_meta',
                side_effect=tracking_update_meta,
            ),
            patch(
                'axon.core.ingestion.watcher_flush.compute_drift_inputs',
                return_value={},
            ),
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
        ):
            mock_ri.return_value = (1, {'src/x.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            # Must not raise even though callback raises RuntimeError.
            await coordinator._maybe_flush()

        incremental_writes = [
            c for c in update_meta_calls if 'last_incremental_at' in c
        ]
        assert len(incremental_writes) == 1


# ---------------------------------------------------------------------------
# Throughput math
# ---------------------------------------------------------------------------


class TestThroughputMath:
    """_build_snapshot throughput calculation tests."""

    def test_throughput_equals_total_files_over_total_time(
        self, tmp_path: Path
    ) -> None:
        """recent_throughput_fps = sum(sizes) / sum(elapsed)."""
        coordinator = _make_coordinator(tmp_path)
        pairs = [(10.0, 2.0), (20.0, 5.0), (5.0, 1.0)]
        for pair in pairs:
            coordinator._recent_flushes.append(pair)

        snapshot = coordinator._build_snapshot()

        total_files = sum(b for b, _ in pairs)
        total_time = sum(t for _, t in pairs)
        assert snapshot.recent_throughput_fps == pytest.approx(
            total_files / total_time
        )

    def test_below_min_samples_throughput_is_none(
        self, tmp_path: Path
    ) -> None:
        """Fewer than _MIN_THROUGHPUT_SAMPLES flushes yields throughput=None."""
        coordinator = _make_coordinator(tmp_path)
        for _ in range(_MIN_THROUGHPUT_SAMPLES - 1):
            coordinator._recent_flushes.append((5.0, 1.0))

        snapshot = coordinator._build_snapshot()

        assert snapshot.recent_throughput_fps is None

    def test_exactly_min_samples_yields_throughput(
        self, tmp_path: Path
    ) -> None:
        """Exactly _MIN_THROUGHPUT_SAMPLES flushes yields a non-None throughput."""
        coordinator = _make_coordinator(tmp_path)
        for _ in range(_MIN_THROUGHPUT_SAMPLES):
            coordinator._recent_flushes.append((4.0, 2.0))

        snapshot = coordinator._build_snapshot()

        assert snapshot.recent_throughput_fps is not None


# ---------------------------------------------------------------------------
# Arrival rate
# ---------------------------------------------------------------------------


class TestArrivalRate:
    """note_push and _build_snapshot arrival-rate tests."""

    def test_arrival_rate_approximates_count_over_window(
        self, tmp_path: Path
    ) -> None:
        """recent_arrival_fps > 0 for pushes within the window."""
        coordinator = _make_coordinator(tmp_path)
        now = time.monotonic()
        for i in range(5):
            coordinator.note_push(now - 10.0 + i * 2.0)

        snapshot = coordinator._build_snapshot()

        assert snapshot.recent_arrival_fps is not None
        assert snapshot.recent_arrival_fps > 0.0

    def test_pushes_outside_window_are_trimmed(self, tmp_path: Path) -> None:
        """Timestamps older than the arrival window are removed by _trim_push_times."""
        coordinator = _make_coordinator(tmp_path)
        now = time.monotonic()
        coordinator._recent_push_times.append(
            now - _ARRIVAL_WINDOW_SECONDS - 100.0
        )
        coordinator._recent_push_times.append(now - 1.0)

        coordinator._trim_push_times(now)

        assert len(coordinator._recent_push_times) == 1


# ---------------------------------------------------------------------------
# Trend transitions
# ---------------------------------------------------------------------------


class TestTrendTransitions:
    """_build_snapshot trend string follows implementation rules."""

    def test_both_zero_depth_yields_idle(self, tmp_path: Path) -> None:
        """depth=0 on both current and previous tick -> 'idle'."""
        coordinator = _make_coordinator(tmp_path)
        coordinator._prev_pre_tick_depth = 0
        snapshot = coordinator._build_snapshot()
        assert snapshot.trend == 'idle'

    def test_depth_increase_beyond_jitter_yields_growing(
        self, tmp_path: Path
    ) -> None:
        """Large depth increase compared to previous tick yields 'growing'."""
        coordinator = _make_coordinator(tmp_path)
        coordinator._prev_pre_tick_depth = 0
        for i in range(10):
            coordinator._queue.push(Change.modified, Path(f'/repo/f{i}.py'))

        snapshot = coordinator._build_snapshot()
        assert snapshot.trend == 'growing'

    def test_depth_decrease_beyond_jitter_yields_shrinking(
        self, tmp_path: Path
    ) -> None:
        """Large depth decrease from previous tick yields 'shrinking'."""
        coordinator = _make_coordinator(tmp_path)
        coordinator._prev_pre_tick_depth = 20

        snapshot = coordinator._build_snapshot()
        assert snapshot.trend == 'shrinking'

    def test_small_delta_yields_stable(self, tmp_path: Path) -> None:
        """Delta within the jitter band yields 'stable' (when not both zero)."""
        coordinator = _make_coordinator(tmp_path)
        coordinator._prev_pre_tick_depth = 5
        for i in range(5):
            coordinator._queue.push(Change.modified, Path(f'/repo/f{i}.py'))

        snapshot = coordinator._build_snapshot()
        assert snapshot.trend == 'stable'

    def test_prev_depth_updated_after_build_snapshot(
        self, tmp_path: Path
    ) -> None:
        """_prev_pre_tick_depth is updated to current depth after each call."""
        coordinator = _make_coordinator(tmp_path)
        for i in range(5):
            coordinator._queue.push(Change.modified, Path(f'/repo/f{i}.py'))

        coordinator._build_snapshot()
        assert coordinator._prev_pre_tick_depth == 5


# ---------------------------------------------------------------------------
# _build_snapshot invariants
# ---------------------------------------------------------------------------


class TestBuildSnapshotInvariants:
    """_build_snapshot structural correctness tests."""

    def test_depth_matches_queue_length(self, tmp_path: Path) -> None:
        """Snapshot depth equals len(queue) at snapshot time."""
        coordinator = _make_coordinator(tmp_path)
        for i in range(7):
            coordinator._queue.push(Change.modified, Path(f'/repo/f{i}.py'))

        snapshot = coordinator._build_snapshot()

        assert snapshot.depth == 7

    def test_oldest_age_is_none_when_empty(self, tmp_path: Path) -> None:
        """oldest_age_s is None when the queue is empty."""
        coordinator = _make_coordinator(tmp_path)
        snapshot = coordinator._build_snapshot()
        assert snapshot.oldest_age_s is None

    def test_oldest_age_is_nonnegative_when_populated(
        self, tmp_path: Path
    ) -> None:
        """oldest_age_s is >= 0 when the queue has at least one item."""
        coordinator = _make_coordinator(tmp_path)
        coordinator._queue.push(Change.modified, Path('/repo/src/a.py'))
        snapshot = coordinator._build_snapshot()
        assert snapshot.oldest_age_s is not None
        assert snapshot.oldest_age_s >= 0.0

    def test_schema_version_is_module_constant(self, tmp_path: Path) -> None:
        """schema_version equals WATCHER_STATE_SCHEMA_VERSION."""
        coordinator = _make_coordinator(tmp_path)
        snapshot = coordinator._build_snapshot()
        assert snapshot.schema_version == WATCHER_STATE_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# catching_up flag
# ---------------------------------------------------------------------------


class TestCatchingUp:
    """catching_up field logic tests."""

    def test_throughput_greater_than_arrival_is_catching_up(
        self, tmp_path: Path
    ) -> None:
        """throughput > arrival -> catching_up=True."""
        coordinator = _make_coordinator(tmp_path)
        for _ in range(_MIN_THROUGHPUT_SAMPLES):
            coordinator._recent_flushes.append((100.0, 1.0))
        now = time.monotonic()
        coordinator._recent_push_times.append(now - 5.0)
        coordinator._recent_push_times.append(now - 1.0)

        snapshot = coordinator._build_snapshot()

        assert snapshot.catching_up is True

    def test_throughput_less_than_arrival_is_falling_behind(
        self, tmp_path: Path
    ) -> None:
        """throughput < arrival -> catching_up=False."""
        coordinator = _make_coordinator(tmp_path)
        for _ in range(_MIN_THROUGHPUT_SAMPLES):
            coordinator._recent_flushes.append((1.0, 100.0))
        now = time.monotonic()
        for i in range(20):
            coordinator._recent_push_times.append(now - i * 0.1)

        snapshot = coordinator._build_snapshot()

        assert snapshot.catching_up is False

    def test_missing_throughput_gives_none(self, tmp_path: Path) -> None:
        """No throughput samples -> catching_up=None."""
        coordinator = _make_coordinator(tmp_path)
        now = time.monotonic()
        coordinator._recent_push_times.append(now - 1.0)

        snapshot = coordinator._build_snapshot()

        assert snapshot.catching_up is None

    def test_missing_arrival_gives_none(self, tmp_path: Path) -> None:
        """No arrival data -> catching_up=None."""
        coordinator = _make_coordinator(tmp_path)
        for _ in range(_MIN_THROUGHPUT_SAMPLES):
            coordinator._recent_flushes.append((10.0, 1.0))

        snapshot = coordinator._build_snapshot()

        assert snapshot.catching_up is None


# ---------------------------------------------------------------------------
# Lifecycle: watcher_state.json cleanup
# ---------------------------------------------------------------------------


class TestLifecycle:
    """run_until_stopped cleanup tests."""

    async def test_state_file_removed_after_graceful_stop(
        self, tmp_path: Path
    ) -> None:
        """watcher_state.json does not exist after run_until_stopped returns."""
        policy = FlushPolicy(
            interval_seconds=999.0,
            max_queue_size=999,
            quiet_period_seconds=0.01,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        stop_event = asyncio.Event()

        async def _stopper() -> None:
            await asyncio.sleep(0.05)
            stop_event.set()

        await asyncio.gather(
            coordinator.run_until_stopped(stop_event), _stopper()
        )

        assert not watcher_state_path(tmp_path).exists()

    async def test_state_file_removed_after_cancelled_error(
        self, tmp_path: Path
    ) -> None:
        """watcher_state.json is cleaned up even when a CancelledError propagates."""
        policy = FlushPolicy(
            interval_seconds=999.0,
            max_queue_size=999,
            quiet_period_seconds=0.01,
        )
        coordinator = _make_coordinator(tmp_path, policy)
        stop_event = asyncio.Event()

        task = asyncio.ensure_future(coordinator.run_until_stopped(stop_event))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not watcher_state_path(tmp_path).exists()


# ---------------------------------------------------------------------------
# _flush_batch_blocking returns (count, elapsed)
# ---------------------------------------------------------------------------


class TestFlushBatchBlockingSignature:
    """_flush_batch_blocking returns a 2-tuple of (int, float)."""

    def test_returns_tuple_with_elapsed_positive(self, tmp_path: Path) -> None:
        """Smoke: mocked backend returns a 2-tuple; elapsed > 0."""
        coordinator = _make_coordinator(tmp_path)
        batch = [
            PendingChange(
                abs_path=Path('/repo/src/x.py'),
                change_type=Change.modified,
                queued_at_monotonic=time.monotonic(),
            )
        ]
        with (
            patch(
                'axon.core.ingestion.watcher_flush.KuzuBackend'
            ) as mock_backend_cls,
            patch(
                'axon.core.ingestion.watcher_flush.reindex_files'
            ) as mock_ri,
            patch(
                'axon.core.ingestion.watcher_flush.run_incremental_global_phases'
            ),
            patch('axon.core.ingestion.watcher_flush.update_meta'),
            patch(
                'axon.core.ingestion.watcher_flush.get_head_sha',
                return_value=None,
            ),
        ):
            mock_ri.return_value = (1, {'src/x.py'})
            mock_backend_cls.return_value.get_file_index.return_value = {}

            result = coordinator._flush_batch_blocking(batch)

        count, elapsed = result
        assert isinstance(count, int)
        assert elapsed > 0.0


# ---------------------------------------------------------------------------
# set_on_push wiring
# ---------------------------------------------------------------------------


class TestSetOnPushWiring:
    """set_on_push callback is called with monotonic timestamp on push."""

    def test_hook_called_with_monotonic_time(self) -> None:
        """Pushing to a queue with a hook set calls the hook with a float."""
        received: list[float] = []
        queue = ChangeQueue()
        queue.set_on_push(received.append)

        before = time.monotonic()
        queue.push(Change.modified, Path('/repo/src/a.py'))
        after = time.monotonic()

        assert len(received) == 1
        assert before <= received[0] <= after

    def test_hook_called_on_every_push(self) -> None:
        """Hook is called once per push, regardless of coalescing."""
        calls: list[float] = []
        queue = ChangeQueue()
        queue.set_on_push(calls.append)
        path = Path('/repo/src/a.py')

        queue.push(Change.modified, path)
        queue.push(Change.deleted, path)

        assert len(calls) == 2

    def test_no_hook_push_does_not_error(self) -> None:
        """Queue with no hook set does not raise on push."""
        queue = ChangeQueue()
        queue.push(Change.modified, Path('/repo/src/a.py'))
