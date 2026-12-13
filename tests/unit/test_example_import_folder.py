"""Offline tests for ``examples/import-folder.py`` using an in-memory fake client."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from notebooklm.exceptions import RateLimitError

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "import-folder.py"
_spec = importlib.util.spec_from_file_location("import_folder_example", EXAMPLE)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)


class FakeClient:
    def __init__(self, notebooks: dict[str, tuple[str, list[str]]] | None = None) -> None:
        # id -> (title, [source titles])
        self.data = dict(notebooks or {})
        self._ids = itertools.count(1)
        self.rate_limit_once: set[str] = set()
        self.notebooks = SimpleNamespace(list=self._list_notebooks, create=self._create)
        self.sources = SimpleNamespace(
            list=self._list_sources, add_text=self._add_text, add_file=self._add_file
        )
        self.settings = SimpleNamespace(get_account_limits=self._limits)

    async def _limits(self):
        return SimpleNamespace(source_limit=3)

    async def _list_notebooks(self):
        return [SimpleNamespace(id=k, title=v[0]) for k, v in self.data.items()]

    async def _create(self, title):
        nb_id = f"nb{next(self._ids)}"
        self.data[nb_id] = (title, [])
        return SimpleNamespace(id=nb_id, title=title)

    async def _list_sources(self, nb_id):
        return [SimpleNamespace(title=t) for t in self.data[nb_id][1]]

    async def _add_text(self, nb_id, title, content):
        if title in self.rate_limit_once:
            self.rate_limit_once.discard(title)
            raise RateLimitError("slow down", retry_after=0)
        self.data[nb_id][1].append(title)

    async def _add_file(self, nb_id, path, *, title=None):
        self.data[nb_id][1].append(title)


def _write(root: Path, rel: str, text: str = "lesson body") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def course(tmp_path: Path) -> Path:
    _write(tmp_path, "Module 1/Lesson 10.md")
    _write(tmp_path, "Module 1/Lesson 2.md")
    _write(tmp_path, "Module 1/Lesson 1.txt")
    _write(tmp_path, "Module 2/Lesson 1.md")
    _write(tmp_path, "Module 2/notes.json", "{}")  # unsupported extension
    _write(tmp_path, ".hidden.md")
    (tmp_path / "Module 2" / "slides.pdf").write_bytes(b"%PDF-1.4")
    return tmp_path


def test_collect_items_natural_order_and_titles(course: Path) -> None:
    items = mod.collect_items(course, mod.DEFAULT_SUFFIXES)
    assert [i.title for i in items] == [
        "Module 1 / Lesson 1",
        "Module 1 / Lesson 2",
        "Module 1 / Lesson 10",
        "Module 2 / Lesson 1",
        "Module 2 / slides",
    ]
    assert [i.as_text for i in items] == [True, True, True, True, False]


async def test_titled_series_spills_and_resumes(course: Path) -> None:
    client = FakeClient()
    items = mod.collect_items(course, mod.DEFAULT_SUFFIXES)
    client.rate_limit_once.add("Module 1 / Lesson 2")

    report = await mod.run_import(
        client, items, notebook_id=None, title="Course", delay=0, dry_run=False
    )
    assert len(report.added) == 5 and not report.failed
    titles = {v[0]: v[1] for v in client.data.values()}
    assert titles["Course"] == [
        "Module 1 / Lesson 1",
        "Module 1 / Lesson 2",
        "Module 1 / Lesson 10",
    ]
    assert titles["Course (2)"] == ["Module 2 / Lesson 1", "Module 2 / slides"]

    # A re-run adds nothing and creates no new notebooks.
    _write(course, "Module 3/Lesson 1.md")
    again = await mod.run_import(
        client,
        mod.collect_items(course, mod.DEFAULT_SUFFIXES),
        notebook_id=None,
        title="Course",
        delay=0,
        dry_run=False,
    )
    assert again.added == ["Module 3 / Lesson 1"]
    assert len(again.skipped) == 5
    assert len(client.data) == 2
    assert titles["Course (2)"][-1] == "Module 3 / Lesson 1"


async def test_fixed_notebook_reports_overflow_and_empty_files(course: Path) -> None:
    _write(course, "Module 0/Empty.md", "   ")
    client = FakeClient({"abc": ("Mine", ["Module 1 / Lesson 1"])})
    items = mod.collect_items(course, mod.DEFAULT_SUFFIXES)

    report = await mod.run_import(
        client, items, notebook_id="abc", title=None, delay=0, dry_run=False
    )
    assert report.skipped == ["Module 1 / Lesson 1"]
    assert [name for name, _ in report.failed] == ["Module 0 / Empty"]
    assert report.added == ["Module 1 / Lesson 2"]
    assert report.not_imported == [
        "Module 1 / Lesson 10",
        "Module 2 / Lesson 1",
        "Module 2 / slides",
    ]


async def test_dry_run_changes_nothing(course: Path) -> None:
    client = FakeClient()
    items = mod.collect_items(course, mod.DEFAULT_SUFFIXES)
    report = await mod.run_import(
        client, items, notebook_id=None, title="Course", delay=0, dry_run=True
    )
    assert len(report.added) == 5
    assert client.data == {}


async def test_main_rejects_missing_folder(tmp_path: Path) -> None:
    assert await mod.main([str(tmp_path / "nope"), "--title", "X"]) == 2
