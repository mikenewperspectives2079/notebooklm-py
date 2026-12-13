#!/usr/bin/env python3
"""Import a whole folder of files (for example, course transcripts) into NotebookLM.

This script demonstrates:
1. Finding or creating a notebook by title (or using an existing notebook ID)
2. Adding every matching file in a folder, in natural lesson order
3. Skipping files already present (by source title), so a re-run resumes
4. Respecting the account's per-notebook source limit, spilling into
   "<title> (2)", "<title> (3)", ... notebooks when a notebook fills up
5. Pacing requests and backing off on rate limits

Text-like files (.md, .txt) are added as copied-text sources so the source
title is the lesson name; everything else (.pdf, .docx, audio, ...) is
uploaded as a file. Titles keep the sub-folder path, so a layout like
``Module 01/Lesson 03 - Entities.md`` becomes ``Module 01 / Lesson 03 - Entities``.

Prerequisites:
    pip install "notebooklm-py[browser]" && playwright install chromium
    notebooklm login
    # Full install guide: https://github.com/teng-lin/notebooklm-py/blob/main/docs/installation.md

Usage:
    python import-folder.py ./transcripts --title "Topical Authority Course" --dry-run
    python import-folder.py ./transcripts --title "Topical Authority Course"
    python import-folder.py ./transcripts --notebook <notebook-id>
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from notebooklm import NotebookLMClient
from notebooklm.exceptions import RateLimitError

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
DEFAULT_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx", ".csv", ".mp3", ".m4a", ".wav"}
#: Free-tier per-notebook source cap, used when the account limit is unknown.
FALLBACK_SOURCE_LIMIT = 50
MAX_RATE_LIMIT_RETRIES = 3


@dataclass
class ImportItem:
    path: Path
    title: str
    as_text: bool


@dataclass
class ImportReport:
    added: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    not_imported: list[str] = field(default_factory=list)
    notebooks: list[tuple[str, str]] = field(default_factory=list)


def natural_key(text: str) -> list[Any]:
    """Sort key that orders "Lesson 2" before "Lesson 10"."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", text)]


def collect_items(folder: Path, suffixes: set[str]) -> list[ImportItem]:
    """Find importable files under ``folder`` in natural order, with titles."""
    items = []
    for path in folder.rglob("*"):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in suffixes:
            continue
        rel = path.relative_to(folder).with_suffix("")
        title = " / ".join(rel.parts)
        items.append(ImportItem(path=path, title=title, as_text=suffix in TEXT_SUFFIXES))
    items.sort(key=lambda item: natural_key(item.title))
    return items


def part_title(base: str, part: int) -> str:
    return base if part == 1 else f"{base} ({part})"


async def _with_backoff(make_call: Any, delay: float) -> Any:
    """Run ``make_call()``; on RateLimitError wait and retry a few times."""
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return await make_call()
        except RateLimitError as exc:
            if attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            if exc.retry_after is not None:
                wait = float(exc.retry_after)
            else:
                wait = max(delay, 1.0) * 30 * (attempt + 1)
            print(f"    rate limited; waiting {wait:.0f}s before retrying")
            await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def _add_one(client: Any, notebook_id: str, item: ImportItem, delay: float) -> None:
    if item.as_text:
        content = item.path.read_text(encoding="utf-8", errors="replace")
        if not content.strip():
            raise ValueError("file is empty")
        await _with_backoff(
            lambda: client.sources.add_text(notebook_id, item.title, content), delay
        )
    else:
        await _with_backoff(
            lambda: client.sources.add_file(notebook_id, item.path, title=item.title), delay
        )


async def _existing_titles(client: Any, notebook_id: str) -> set[str]:
    return {s.title for s in await client.sources.list(notebook_id) if s.title}


async def run_import(
    client: Any,
    items: list[ImportItem],
    *,
    notebook_id: str | None,
    title: str | None,
    delay: float,
    dry_run: bool,
    source_limit: int | None = None,
) -> ImportReport:
    """Import ``items`` into one notebook (``notebook_id``) or a titled series."""
    report = ImportReport()
    if source_limit is None:
        limits = await client.settings.get_account_limits()
        source_limit = limits.source_limit or FALLBACK_SOURCE_LIMIT

    # Notebooks already in the series, by title, so re-runs reuse them.
    by_title: dict[str, str] = {}
    if title is not None:
        by_title = {nb.title: nb.id for nb in await client.notebooks.list()}

    # Titles already present anywhere in the series: never add twice.
    part = 1
    seen: set[str] = set()
    if notebook_id is not None:
        seen |= await _existing_titles(client, notebook_id)
    else:
        assert title is not None
        while part_title(title, part) in by_title:
            seen |= await _existing_titles(client, by_title[part_title(title, part)])
            part += 1
        part = 1

    pending = []
    for item in items:
        if item.title in seen:
            report.skipped.append(item.title)
        else:
            pending.append(item)

    queue = list(pending)
    while queue:
        if notebook_id is not None:
            current_id, current_title = notebook_id, notebook_id
        else:
            assert title is not None
            current_title = part_title(title, part)
            current_id = by_title.get(current_title, "")
        count = len(await client.sources.list(current_id)) if current_id else 0
        room = source_limit - count
        if room <= 0:
            if notebook_id is not None:
                report.not_imported.extend(item.title for item in queue)
                break
            part += 1
            continue

        batch, queue = queue[:room], queue[room:]
        if dry_run:
            print(f"\n[dry run] {current_title}: would add {len(batch)} ({count} already there)")
            for item in batch:
                print(f"  + {item.title}")
                report.added.append(item.title)
            if notebook_id is not None:
                report.not_imported.extend(item.title for item in queue)
                break
            part += 1
            continue

        if not current_id:
            print(f"\nCreating notebook: {current_title}")
            nb = await client.notebooks.create(current_title)
            current_id = nb.id
            by_title[current_title] = current_id
        report.notebooks.append((current_title, current_id))
        print(f"\n{current_title} ({current_id}): adding {len(batch)}")
        for index, item in enumerate(batch, 1):
            try:
                await _add_one(client, current_id, item, delay)
                report.added.append(item.title)
                print(f"  + [{index}/{len(batch)}] {item.title}")
            except Exception as exc:  # report and keep going
                report.failed.append((item.title, str(exc)))
                print(f"  - [{index}/{len(batch)}] {item.title}: {exc}")
            if delay:
                await asyncio.sleep(delay)

        if notebook_id is not None:
            report.not_imported.extend(item.title for item in queue)
            break
        part += 1

    return report


def print_report(report: ImportReport, dry_run: bool) -> None:
    print("\n" + "=" * 40)
    print("Dry run complete" if dry_run else "Import complete")
    print(f"  {'Would add' if dry_run else 'Added'}: {len(report.added)}")
    print(f"  Already present (skipped): {len(report.skipped)}")
    print(f"  Failed: {len(report.failed)}")
    for name, error in report.failed:
        print(f"    - {name}: {error}")
    if report.not_imported:
        print(f"  Not imported, notebook full: {len(report.not_imported)}")
        print("    Re-run with --title to spill the rest into extra notebooks.")
    for name, nb_id in report.notebooks:
        print(f"  Notebook: {name} -> {nb_id}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folder", type=Path, help="Folder of files to import (searched recursively)"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--notebook", help="Existing notebook ID to add sources to")
    target.add_argument(
        "--title",
        help="Notebook title; created if missing, with '(2)', '(3)' ... when it fills up",
    )
    parser.add_argument(
        "--ext",
        action="append",
        help="File extension to include, e.g. --ext .md (repeatable; default: common text, "
        "document and audio types)",
    )
    parser.add_argument(
        "--delay", type=float, default=2.0, help="Seconds to wait between adds (default 2)"
    )
    parser.add_argument(
        "--source-limit",
        type=int,
        help="Sources per notebook (default: your account's limit, e.g. 50 free / 300 Pro)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show the plan; change nothing")
    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.folder.is_dir():
        print(f"Not a folder: {args.folder}", file=sys.stderr)
        return 2
    suffixes = (
        {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext}
        if args.ext
        else DEFAULT_SUFFIXES
    )
    items = collect_items(args.folder, suffixes)
    if not items:
        print(f"No matching files in {args.folder}", file=sys.stderr)
        return 1
    print(f"Found {len(items)} file(s) in {args.folder}")

    async with NotebookLMClient.from_storage() as client:
        report = await run_import(
            client,
            items,
            notebook_id=args.notebook,
            title=args.title,
            delay=args.delay,
            dry_run=args.dry_run,
            source_limit=args.source_limit,
        )
    print_report(report, args.dry_run)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
