"""Unit tests for the _make_watch_filter factory in axon.core.ingestion.watcher."""

from __future__ import annotations

from pathlib import Path

import pytest
from watchfiles import Change

from axon.core.ingestion.watcher import _make_watch_filter


class TestMakeWatchFilterAxonDir:
    def test_rejects_axon_subpath(self, tmp_path: Path) -> None:
        """Filter excludes any path inside the .axon directory."""
        axon_file = tmp_path / '.axon' / 'host.json'
        axon_file.parent.mkdir()
        axon_file.touch()

        watch_filter = _make_watch_filter(tmp_path, [])

        assert watch_filter(Change.modified, str(axon_file)) is False

    def test_rejects_axon_nested_subpath(self, tmp_path: Path) -> None:
        """Filter excludes deeply nested paths under .axon/."""
        nested = tmp_path / '.axon' / 'db' / 'node.kuzu'
        nested.parent.mkdir(parents=True)
        nested.touch()

        watch_filter = _make_watch_filter(tmp_path, [])

        assert watch_filter(Change.modified, str(nested)) is False


class TestMakeWatchFilterDefaultIgnores:
    def test_rejects_pycache_file(self, tmp_path: Path) -> None:
        """Filter excludes __pycache__/foo.pyc (inherited from DefaultFilter)."""
        pyc = tmp_path / '__pycache__' / 'foo.pyc'
        pyc.parent.mkdir()
        pyc.touch()

        watch_filter = _make_watch_filter(tmp_path, [])

        assert watch_filter(Change.modified, str(pyc)) is False

    def test_rejects_vim_swap_file(self, tmp_path: Path) -> None:
        """Filter excludes vim swap files like .foo.py.swp (inherited from DefaultFilter)."""
        swap = tmp_path / 'src' / '.foo.py.swp'
        swap.parent.mkdir()
        swap.touch()

        watch_filter = _make_watch_filter(tmp_path, [])

        assert watch_filter(Change.modified, str(swap)) is False


class TestMakeWatchFilterGitignorePatterns:
    @pytest.fixture()
    def repo_with_gitignore(self, tmp_path: Path) -> Path:
        """Repository root with src/ present."""
        (tmp_path / 'src').mkdir()
        (tmp_path / 'src' / 'a.py').write_text('x = 1\n', encoding='utf-8')
        return tmp_path

    def test_rejects_gitignored_directory(
        self, repo_with_gitignore: Path
    ) -> None:
        """Filter excludes paths matching a gitignore directory pattern."""
        build_file = repo_with_gitignore / 'build' / 'x.o'
        build_file.parent.mkdir()
        build_file.touch()

        watch_filter = _make_watch_filter(
            repo_with_gitignore, ['build/', 'secret.key']
        )

        assert watch_filter(Change.added, str(build_file)) is False

    def test_rejects_gitignored_filename(
        self, repo_with_gitignore: Path
    ) -> None:
        """Filter excludes paths matching an exact-name gitignore pattern."""
        secret = repo_with_gitignore / 'secret.key'
        secret.touch()

        watch_filter = _make_watch_filter(
            repo_with_gitignore, ['build/', 'secret.key']
        )

        assert watch_filter(Change.added, str(secret)) is False

    def test_accepts_non_ignored_source_file(
        self, repo_with_gitignore: Path
    ) -> None:
        """Filter accepts src/a.py when it matches no gitignore pattern."""
        src_file = repo_with_gitignore / 'src' / 'a.py'

        watch_filter = _make_watch_filter(
            repo_with_gitignore, ['build/', 'secret.key']
        )

        assert watch_filter(Change.modified, str(src_file)) is True

    def test_accepts_source_file_with_empty_gitignore(
        self, repo_with_gitignore: Path
    ) -> None:
        """Filter accepts source paths when gitignore_patterns is an empty list."""
        src_file = repo_with_gitignore / 'src' / 'a.py'

        watch_filter = _make_watch_filter(repo_with_gitignore, [])

        assert watch_filter(Change.modified, str(src_file)) is True


class TestMakeWatchFilterOutOfRepo:
    def test_rejects_out_of_repo_path(self, tmp_path: Path) -> None:
        """Filter excludes paths that do not fall under repo_path."""
        repo_path = tmp_path / 'a'
        repo_path.mkdir()

        other = tmp_path / 'other' / 'file.py'
        other.parent.mkdir()
        other.touch()

        watch_filter = _make_watch_filter(repo_path, [])

        assert watch_filter(Change.modified, str(other)) is False


class TestMakeWatchFilterCallable:
    def test_filter_is_callable_with_change_enum(self, tmp_path: Path) -> None:
        """Filter callable accepts a Change enum value as first argument."""
        src = tmp_path / 'app.py'
        src.write_text('pass\n', encoding='utf-8')

        watch_filter = _make_watch_filter(tmp_path, [])

        # Smoke test: must not raise; result must be a bool.
        result = watch_filter(Change.modified, str(src))
        assert isinstance(result, bool)

    def test_filter_works_with_all_change_types(self, tmp_path: Path) -> None:
        """Filter callable works correctly for added, modified, and deleted events."""
        src = tmp_path / 'app.py'
        src.write_text('pass\n', encoding='utf-8')

        watch_filter = _make_watch_filter(tmp_path, [])

        for change_type in (Change.added, Change.modified, Change.deleted):
            result = watch_filter(change_type, str(src))
            assert isinstance(result, bool)
