"""The check of the event register's reading (oracle/events_report.py): counts, the calendar's reports
it saw or missed, and a sample to be read by hand."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.fixtures.news import news_item
from trading_system.cli import main
from trading_system.oracle.events_report import format_register, read_register
from trading_system.storage.news import NewsRepository, open_news_store

UTC = timezone.utc
NOW = datetime(2026, 12, 22, 15, 0, tzinfo=UTC)


@pytest.fixture
def repo(tmp_path: Path, db_url: str) -> NewsRepository:
    return open_news_store(f"sqlite:///{(tmp_path / 'news.db').as_posix()}", db_url)


def _calendar(tmp_path: Path, days: dict[str, dict[str, str]]) -> Path:
    path = tmp_path / "earnings_calendar.json"
    path.write_text(
        json.dumps({d: {"fetched_at": NOW.isoformat(), "rows": rows} for d, rows in days.items()}),
        encoding="utf-8",
    )
    return path


def test_the_calendar_shows_which_reports_the_reader_missed(
    repo: NewsRepository, tmp_path: Path
) -> None:
    repo.save(
        [
            news_item(
                1,
                ["NKE"],
                datetime(2026, 12, 18, 11, 0, tzinfo=UTC),
                headline="Nike Reports Fiscal 2027 Second Quarter Results",
            ),
            news_item(2, ["NKE"], NOW - timedelta(days=1), headline="Baird Downgrades Nike"),
            news_item(
                3,
                ["MU"],
                datetime(2026, 12, 14, 11, 0, tzinfo=UTC),
                headline="Micron Reports First Quarter Results",
            ),
        ],
        seen_at=NOW,
    )
    calendar = _calendar(
        tmp_path,
        {
            "2026-12-17": {"NKE": "post", "MU": "post", "ZZZZ": "pre"},  # ZZZZ is not followed
            "2026-12-21": {"NKE": "post"},  # the day after is not over yet
        },
    )

    report = read_register(repo, ["NKE", "MU"], NOW, 30, calendar)

    assert report.reports == 2 and report.missed == [("2026-12-17", "MU")]
    text = format_register(report, sample=2, seed=1)
    assert "that day or the next: 1 of 2" in text and "missed: MU 2026-12-17" in text
    assert "2 random events to read by hand" in text and 'quote: "' in text


def test_without_a_calendar_the_check_is_left_out_and_said(
    repo: NewsRepository, tmp_path: Path
) -> None:
    report = read_register(repo, ["NKE"], NOW, 30, tmp_path / "nothing.json")

    assert not report.calendar_read and "could not be read" in format_register(report)


def test_the_command(
    repo: NewsRepository, make_settings: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = datetime.now(UTC)
    repo.save(
        [news_item(1, ["NKE"], now - timedelta(days=2), headline="Baird Downgrades Nike")],
        seen_at=now,
    )
    settings = make_settings(
        news_database_url=f"sqlite:///{(tmp_path / 'news.db').as_posix()}",
        heartbeat_path=str(tmp_path / "heartbeat.json"),
    )

    with patch("trading_system.cli.Settings", return_value=settings):
        assert main(["news-events", "--days", "7", "--sample", "5"]) == 0

    out = capsys.readouterr().out
    assert "1 events in 1 article-stock pairs of the last 7 days" in out
    assert "NKE downgrade: Baird Downgrades Nike" in out
