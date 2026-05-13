"""Batched-flush coordinator for the file watcher.

Provides the producer-consumer infrastructure that lets the watcher release
the Kuzu write lock between change bursts.  The coordinator drains the
ChangeQueue on configurable triggers (interval, size, quiet period,
starvation) and opens the RW backend only for the duration of one flush.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from watchfiles import Change

from axon.core.drift import compute_drift_inputs
from axon.core.ingestion.reindex import (
    get_head_sha,
    reindex_files,
    run_incremental_global_phases,
)
from axon.core.meta import now_iso, update_meta
from axon.core.repos import _FLUSH_OPEN_RETRIES, _FLUSH_OPEN_RETRY_DELAY
from axon.core.storage.kuzu_backend import KuzuBackend
from axon.core.watcher_state import (
    WATCHER_STATE_SCHEMA_VERSION,
    WatcherStateSnapshot,
    clear_watcher_state,
    write_watcher_state,
)

logger = logging.getLogger(__name__)

# Fairness bound: starvation trigger. SSOT is here (review N3).
MAX_DIRTY_AGE: Final[float] = 60.0

_THROUGHPUT_WINDOW: Final[int] = 10  # last N flushes contribute
_MIN_THROUGHPUT_SAMPLES: Final[int] = 2  # below this, ETA is None
_ARRIVAL_WINDOW_SECONDS: Final[float] = 30.0
_TREND_JITTER: Final[int] = 2  # |delta| <= this -> "stable"


@dataclass(frozen=True)
class FlushPolicy:
    """Single source of truth for batch trigger thresholds.

    quiet_period_seconds doubles as the coordinator's poll cadence -
    finer debouncing requires faster polling. Intentional coupling.
    """

    interval_seconds: float = 5.0
    max_queue_size: int = 200
    quiet_period_seconds: float = 1.0


@dataclass
class PendingChange:
    """A single pending file-system event waiting to be flushed."""

    abs_path: Path
    change_type: Change
    queued_at_monotonic: float


class ChangeQueue:
    """Bounded coalescing queue of pending FS events.

    Coalescing rule: last event for a given path wins (push). For re-queue
    after a failed flush, push_if_absent preserves any newer event that
    arrived during the flush attempt.

    Thread-safety invariant: ALL mutations (push, push_if_absent, drain)
    must occur on the asyncio event loop. drain() is an atomic
    snapshot-and-clear; the returned list may be safely consumed inside
    asyncio.to_thread by the worker that received it.
    """

    def __init__(self) -> None:
        self._items: dict[Path, PendingChange] = {}
        self._first_added_at: float | None = None
        self._last_push_at: float | None = None
        self._on_push: Callable[[float], None] | None = None

    def set_on_push(self, callback: Callable[[float], None]) -> None:
        """Register a callback invoked on every push with the monotonic time.

        Keeps __init__ signature unchanged for back-compat with existing call
        sites. Called by watch_repo after constructing both queue and
        coordinator.

        Args:
            callback: Callable receiving the monotonic timestamp of the push.
        """
        self._on_push = callback

    def push(self, change: Change, path: Path) -> None:
        """Add or overwrite the event for *path* (last event wins).

        Args:
            change: The type of change that occurred.
            path: Absolute path of the changed file.
        """
        now = time.monotonic()
        if path not in self._items:
            if self._first_added_at is None:
                self._first_added_at = now
        self._items[path] = PendingChange(
            abs_path=path,
            change_type=change,
            queued_at_monotonic=now,
        )
        self._last_push_at = now
        if self._on_push is not None:
            self._on_push(now)

    def push_if_absent(self, change: PendingChange) -> bool:
        """Add *change* only when no event for that path is already queued.

        Preserves a newer event that arrived during a failed flush attempt.

        Args:
            change: PendingChange to conditionally re-queue.

        Returns:
            True when the item was inserted, False when a newer entry existed.
        """
        if change.abs_path in self._items:
            return False
        now = time.monotonic()
        if self._first_added_at is None:
            self._first_added_at = now
        self._items[change.abs_path] = change
        if self._last_push_at is None:
            self._last_push_at = now
        if self._on_push is not None:
            self._on_push(now)
        return True

    def __len__(self) -> int:
        return len(self._items)

    def drain(self) -> list[PendingChange]:
        """Atomically snapshot and clear the queue.

        Resets first_added_at so the next push starts a fresh age window.

        Returns:
            All pending changes at the time of the call.
        """
        items = list(self._items.values())
        self._items.clear()
        self._first_added_at = None
        self._last_push_at = None
        return items

    def first_added_age_seconds(self, now: float) -> float | None:
        """Return seconds since the oldest pending change was queued.

        Args:
            now: Current monotonic clock value.

        Returns:
            Age in seconds, or None when the queue is empty.
        """
        if self._first_added_at is None:
            return None
        return now - self._first_added_at

    @property
    def _last_push_age_seconds(self) -> float | None:
        """Seconds since the most recent push, or None when never pushed."""
        if self._last_push_at is None:
            return None
        return time.monotonic() - self._last_push_at


class FlushCoordinator:
    """Drives periodic batched flushes of accumulated FS events.

    Checks trigger conditions every policy.quiet_period_seconds and opens
    the RW KuzuBackend only for the duration of a flush. The asyncio
    global_lock serializes flush ticks vs. the optional periodic global
    refresh task.

    Args:
        repo_path: Root of the repository being watched.
        db_path: Path to the KuzuDB directory.
        queue: Shared change queue populated by the watchfiles producer.
        gitignore_patterns: Patterns loaded from .gitignore.
        policy: Trigger thresholds.
        global_lock: asyncio.Lock shared with _periodic_refresh.
        on_commit_transition: Optional callback invoked after a successful
            commit-transition flush. Receives repo_path. Exceptions are
            logged and swallowed so callback errors never break the flush.
            Only fires when the watcher and caller share a process (e.g.
            axon serve --watch); cross-process callers are not notified.
    """

    def __init__(
        self,
        repo_path: Path,
        db_path: Path,
        queue: ChangeQueue,
        gitignore_patterns: list[str] | None,
        policy: FlushPolicy,
        global_lock: asyncio.Lock,
        on_commit_transition: Callable[[Path], None] | None = None,
    ) -> None:
        self._repo_path = repo_path
        self._db_path = db_path
        self._queue = queue
        self._gitignore_patterns = gitignore_patterns
        self._policy = policy
        self._global_lock = global_lock
        self._last_flush_at: float = 0.0
        self._last_known_commit: str | None = get_head_sha(repo_path)
        self._on_commit_transition = on_commit_transition
        # Throughput/arrival tracking - all mutations on the event loop only.
        self._recent_flushes: deque[tuple[float, float]] = deque(
            maxlen=_THROUGHPUT_WINDOW
        )  # (batch_size, elapsed_s)
        self._recent_push_times: deque[float] = deque()  # monotonic timestamps
        self._prev_pre_tick_depth: int = 0
        self._last_flush_wall_at: float | None = None
        self._last_push_wall_at: float | None = None

    async def run_until_stopped(self, stop_event: asyncio.Event) -> None:
        """Poll for trigger conditions until stop_event is set.

        Args:
            stop_event: Setting this event causes the coordinator to exit.
        """
        logger.info('Flush coordinator started for %s', self._repo_path)
        try:
            while not stop_event.is_set():
                await asyncio.sleep(self._policy.quiet_period_seconds)
                await self._maybe_flush()
                # Write snapshot after any flush so depth/throughput reflect
                # this tick. Runs even when queue is empty (alive idle branch).
                self._write_snapshot()
        finally:
            clear_watcher_state(self._repo_path)
            logger.info('Flush coordinator stopped.')

    def note_push(self, now_monotonic: float) -> None:
        """Record a push event for arrival-rate tracking.

        Called on the event loop by ChangeQueue via the on_push hook.

        Args:
            now_monotonic: Monotonic timestamp of the push event.
        """
        self._recent_push_times.append(now_monotonic)
        self._last_push_wall_at = time.time()
        self._trim_push_times(now_monotonic)

    def _trim_push_times(self, now_monotonic: float) -> None:
        """Remove push timestamps older than the arrival window.

        Args:
            now_monotonic: Current monotonic clock value.
        """
        cutoff = now_monotonic - _ARRIVAL_WINDOW_SECONDS
        while self._recent_push_times and self._recent_push_times[0] < cutoff:
            self._recent_push_times.popleft()

    def _build_snapshot(self) -> WatcherStateSnapshot:
        """Construct a snapshot from current coordinator and queue state.

        MUST be called on the asyncio event loop, never from a worker thread.

        Returns:
            A fully populated WatcherStateSnapshot.
        """
        now_mono = time.monotonic()
        now_wall = time.time()

        depth = len(self._queue)
        oldest_age = self._queue.first_added_age_seconds(now_mono)

        # Throughput
        if len(self._recent_flushes) >= _MIN_THROUGHPUT_SAMPLES:
            total_files = sum(b for b, _ in self._recent_flushes)
            total_time = sum(t for _, t in self._recent_flushes)
            throughput: float | None = (
                (total_files / total_time) if total_time > 0 else None
            )
        else:
            throughput = None

        # Arrival
        self._trim_push_times(now_mono)
        arrival_count = len(self._recent_push_times)
        if arrival_count == 0:
            arrival: float | None = None
        else:
            window = min(
                _ARRIVAL_WINDOW_SECONDS, now_mono - self._recent_push_times[0]
            )
            arrival = (arrival_count / window) if window > 0 else None

        # Trend (pre-tick depth N vs. pre-tick depth N-1)
        delta = depth - self._prev_pre_tick_depth
        if depth == 0 and self._prev_pre_tick_depth == 0:
            trend = 'idle'
        elif abs(delta) <= _TREND_JITTER:
            trend = 'stable'
        elif delta > 0:
            trend = 'growing'
        else:
            trend = 'shrinking'
        self._prev_pre_tick_depth = depth

        # Catching up?
        catching_up: bool | None
        if throughput is None or arrival is None:
            catching_up = None
        elif throughput == 0 and arrival == 0:
            catching_up = None
        else:
            catching_up = throughput >= arrival

        seconds_since_last_flush: float | None = (
            None
            if self._last_flush_wall_at is None
            else max(0.0, now_wall - self._last_flush_wall_at)
        )
        seconds_since_last_push: float | None = (
            None
            if self._last_push_wall_at is None
            else max(0.0, now_wall - self._last_push_wall_at)
        )

        return WatcherStateSnapshot(
            schema_version=WATCHER_STATE_SCHEMA_VERSION,
            written_at=now_wall,
            depth=depth,
            oldest_age_s=oldest_age,
            seconds_since_last_flush=seconds_since_last_flush,
            seconds_since_last_push=seconds_since_last_push,
            recent_throughput_fps=throughput,
            recent_arrival_fps=arrival,
            trend=trend,
            catching_up=catching_up,
        )

    def _write_snapshot(self) -> None:
        """Build and persist the watcher state snapshot. Swallows all errors."""
        try:
            write_watcher_state(self._repo_path, self._build_snapshot())
        except Exception:
            logger.warning('Snapshot build failed', exc_info=True)

    async def _maybe_flush(self) -> None:
        """Check trigger conditions and flush when any fires.

        Holds the asyncio global_lock for the entire tick to serialize flush
        vs. periodic global-refresh task. The OS-level Kuzu file lock is
        released the moment backend.close() runs inside _flush_batch_blocking.
        The asyncio lock outlives the OS lock by microseconds - no other
        process is blocked once the OS lock is freed.
        """
        if len(self._queue) == 0:
            return

        now = time.monotonic()
        first_age = self._queue.first_added_age_seconds(now)
        if first_age is None:
            return

        quiet_age = self._queue._last_push_age_seconds
        size_trigger = len(self._queue) >= self._policy.max_queue_size
        interval_trigger = first_age >= self._policy.interval_seconds
        quiet_trigger = (
            quiet_age is not None
            and quiet_age >= self._policy.quiet_period_seconds
        )
        starvation_trigger = first_age >= MAX_DIRTY_AGE

        if not (
            size_trigger or interval_trigger or quiet_trigger or starvation_trigger
        ):
            return

        async with self._global_lock:
            batch = self._queue.drain()
            if not batch:
                return
            try:
                result = await asyncio.to_thread(
                    self._flush_batch_blocking, batch
                )
                # Record throughput on the event loop after to_thread returns.
                count_processed, elapsed = result
                if count_processed > 0 and elapsed > 0:
                    self._recent_flushes.append(
                        (float(count_processed), elapsed)
                    )
                self._last_flush_at = time.monotonic()
                self._last_flush_wall_at = time.time()
            except Exception:
                logger.warning(
                    'Flush failed (%d events); re-queueing',
                    len(batch),
                    exc_info=True,
                )
                for item in batch:
                    # Don't overwrite a newer event that arrived during the flush.
                    self._queue.push_if_absent(item)

    def _flush_batch_blocking(
        self, batch: list[PendingChange]
    ) -> tuple[int, float]:
        """Open RW, reindex the batch, run global phases, then close.

        This is the only place that opens a RW KuzuBackend. It uses the
        patient retry policy so transient lock contention from concurrent
        reads is absorbed without propagating to the re-queue path.

        Args:
            batch: Drained list of pending changes to process.

        Returns:
            Tuple of (files_reindexed, elapsed_seconds). The coordinator
            records this into _recent_flushes on the event loop after
            to_thread returns; this function must not touch coordinator state.
        """
        start = time.monotonic()
        changes = [(item.change_type, item.abs_path) for item in batch]
        backend = KuzuBackend()
        backend.initialize(
            self._db_path,
            max_retries=_FLUSH_OPEN_RETRIES,
            retry_delay=_FLUSH_OPEN_RETRY_DELAY,
        )
        try:
            count, reindexed = reindex_files(
                changes,
                self._repo_path,
                backend,
                self._gitignore_patterns,
            )

            if not reindexed:
                elapsed = time.monotonic() - start
                return (0, elapsed)

            current_commit = get_head_sha(self._repo_path)
            commit_transition = current_commit != self._last_known_commit

            run_incremental_global_phases(
                backend,
                self._repo_path,
                reindexed,
                run_coupling=commit_transition,
            )

            if commit_transition:
                update_meta(
                    self._repo_path,
                    **compute_drift_inputs(
                        self._repo_path,
                        list(backend.get_file_index().keys()),
                    ),
                )
                self._last_known_commit = current_commit
                if self._on_commit_transition is not None:
                    try:
                        self._on_commit_transition(self._repo_path)
                    except Exception:
                        logger.warning(
                            'on_commit_transition callback failed for %s',
                            self._repo_path,
                            exc_info=True,
                        )

            # Single authoritative write of last_incremental_at per flush (Major #1).
            update_meta(self._repo_path, last_incremental_at=now_iso())

            elapsed = time.monotonic() - start
            logger.info(
                'Flush complete: %d path(s), commit_transition=%s',
                count,
                commit_transition,
            )
            return (len(reindexed), elapsed)
        finally:
            backend.close()
