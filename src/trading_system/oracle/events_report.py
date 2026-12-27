"""The check of the event register's READING (docs/oracle-provider-task.md, section 5.8): how many events
of each kind the rules find, a random sample to be read by hand (at least 90 % must be right), and how
many of the calendar's reports have a `results` event. No price is read and nothing is judged."""

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from trading_system.oracle.events import READER, Event, EventType, read_article
from trading_system.oracle.news_input import MAX_SYMBOLS
from trading_system.storage.news import NewsRepository

ALL_ROWS = 100_000  # every article of one stock


@dataclass(frozen=True)
class Found:
    """An event and the stock it was found for."""

    symbol: str
    event: Event
    headline: str


@dataclass
class EventsReport:
    """What the register read in a stretch of days."""

    days: int
    articles: int = 0  # article-stock pairs read
    found: list[Found] = field(default_factory=list)
    reports: int = 0  # of the calendar, for the stocks we follow
    missed: list[tuple[str, str]] = field(default_factory=list)  # (day, symbol)
    calendar_read: bool = False


def _calendar(path: Optional[Path]) -> Optional[dict[str, Any]]:
    """The kept earnings calendar, or None."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_register(
    repo: NewsRepository,
    symbols: Iterable[str],
    now: datetime,
    days: int,
    calendar_path: Optional[Path] = None,
) -> EventsReport:
    """Reads the stored news of these stocks, and the reports in the calendar that it missed."""
    report = EventsReport(days)
    results: dict[str, set[date]] = {}  # the UTC days with a `results` event
    followed = sorted(set(symbols))
    for symbol in followed:
        rows = repo.for_symbol(
            symbol,
            before=now,
            max_age=timedelta(days=days),
            limit=ALL_ROWS,
            max_symbols=MAX_SYMBOLS,
        )
        report.articles += len(rows)
        for row in rows:
            for event in read_article(row, symbol):
                report.found.append(Found(symbol, event, row.headline))
                if event.type is EventType.RESULTS:
                    results.setdefault(symbol, set()).add(row.created_at.date())
    calendar = _calendar(calendar_path)
    report.calendar_read = calendar is not None
    for day_text, entry in sorted((calendar or {}).items()):
        day = date.fromisoformat(day_text)
        begins = datetime.combine(day, time(), tzinfo=timezone.utc)
        # Only days that are over with the one after them, and that the articles read reach back to.
        if begins + timedelta(days=2) > now or begins < now - timedelta(days=days):
            continue
        listed = {str(name).replace("/", ".") for name in (entry or {}).get("rows") or {}}
        for symbol in sorted(listed & set(followed)):
            report.reports += 1
            if not results.get(symbol, set()) & {day, day + timedelta(days=1)}:
                report.missed.append((day_text, symbol))
    return report


def format_register(report: EventsReport, sample: int = 0, seed: int = 0) -> str:
    """The report as text, with a sample to check by hand."""
    kinds = Counter(f.event.type for f in report.found)
    named = Counter(f.event.type for f in report.found if f.event.named)
    hedged = Counter(f.event.type for f in report.found if f.event.hedged)
    lines = [
        f"The event register, reader {READER}: {len(report.found)} events in {report.articles} "
        f"article-stock pairs of the last {report.days} days (no price is read)",
    ]
    for kind in EventType:
        lines.append(
            f"  {kind.value:15} {kinds[kind]:5}  (names the company {named[kind]}, "
            f"unconfirmed {hedged[kind]})"
        )
    if report.calendar_read:
        seen = report.reports - len(report.missed)
        lines.append(
            f"  reports in the earnings calendar with a `results` event that day or the next: "
            f"{seen} of {report.reports}"
        )
        if report.missed:
            lines.append("  missed: " + ", ".join(f"{s} {d}" for d, s in report.missed))
    else:
        lines.append("  the earnings calendar could not be read: that check is left out")
    if sample > 0 and report.found:
        chosen = random.Random(seed).sample(report.found, min(sample, len(report.found)))
        lines.append(f"  {len(chosen)} random events to read by hand (seed {seed}):")
        for number, f in enumerate(chosen, 1):
            marks = ("" if f.event.named else " [not named]") + (
                " [unconfirmed]" if f.event.hedged else ""
            )
            lines.append(f"  {number:3} {f.symbol} {f.event.type.value}{marks}: {f.headline}")
            lines.append(f'        quote: "{f.event.quote}"')
    return "\n".join(lines)
