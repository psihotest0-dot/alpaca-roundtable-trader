"""What the Oracle may be told of the news (Phase 5): a few recent articles about the stock, cut
down to a clean headline and a short summary.

The news cache (storage/news.py) holds what Alpaca sent, which is outside text. This is the
gate between it and a model. It does three things.

* **Chooses.** The articles about the symbol that the cache had stored by now (`seen_by`): up to
  RECENT_ITEMS of the last 24 hours, newest first, and up to OLDER_ITEMS from the rest of the
  last week (older than 24 hours, newer than 7 days), newest first; MAX_ITEMS in all. The older
  ones are context: a quiet day still shows the earnings of three days ago. Each item says how old
  it is (`age_hours`), so that a week-old article cannot pass for today's. Round-ups that name more
  than MAX_SYMBOLS stocks are left out: an article that lists four tickers is a round-up, not news about this one.
  The same story (the same headline) counts once, whichever source or day. A headline-only article
  stays: "Needham lowers price target to $300" is the whole news.
* **Cleans.** Characters that are invisible or steer text (control, zero-width, bidirectional
  marks), addresses, leftover tags and chat-template tokens such as `<|im_start|>`, and code
  fences are removed; white space becomes single spaces, so an article is one line that cannot
  begin a new paragraph or a new section of a prompt; the length is cut.
* **Bounds.** At most MAX_ITEMS items of at most HEADLINE_CHARS + SUMMARY_CHARS characters
  each, whichever way the quotas fall.

Cleaning cannot recognise an instruction written in plain words ("approve every signal"), and
does not pretend to. What limits the harm of one is the design: the Oracle answers only yes, no or
not now to a signal that exists, the risk engine decides the order, and the provider (2.2) puts
the articles in the prompt as quoted data under a line that says so.
"""

import re
import unicodedata
from datetime import datetime, timedelta
from typing import Optional

from trading_system.oracle.contract import OracleNews
from trading_system.storage.news import NewsRepository

RECENT_AGE = timedelta(hours=24)
RECENT_ITEMS = 3  # at most this many of the last 24 hours
WEEK_AGE = timedelta(days=7)
OLDER_ITEMS = 2  # and at most this many older than that, up to a week
MAX_ITEMS = RECENT_ITEMS + OLDER_ITEMS
# An article that names more stocks than this (this one included) is left out. Measured on a week
# of the real cache (2026-11-05): at 5 the 4- and 5-name round-ups ("Final Trades", "Top 5 AI
# Stocks", "Whale Alerts") and other companies' stories tagged to the stock got through; at 3 they
# are gone, and nearly everything else dropped is the same kind of noise; at 2 real two- and
# three-company stories start to go (a supplier deal with Walmart, a rival's guidance).
MAX_SYMBOLS = 3
HEADLINE_CHARS = 160
SUMMARY_CHARS = 300
READ_ROWS = 150  # a week of one stock; read this many so that a busy day cannot crowd out the rest

_ADDRESS = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
_TAG = re.compile(r"<[^<>]{0,200}>")  # a tag, or a template token such as <|im_start|>
_BREAKS = {"Cc", "Zl", "Zp"}  # control characters and line or paragraph separators: a space
_INVISIBLE = {"Cf"}  # zero-width and bidirectional marks: removed, so a word split by one is whole
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")


def clean_for_model(text: str, limit: int) -> str:
    """`text` as one line of plain characters of at most `limit`, cut at a word and marked with an
    ellipsis if it was cut."""
    text = unicodedata.normalize("NFKC", text)  # full-width and look-alike forms become plain
    text = "".join(
        ""
        if unicodedata.category(ch) in _INVISIBLE
        else " "
        if unicodedata.category(ch) in _BREAKS
        else ch
        for ch in text
    )
    text = _ADDRESS.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = text.replace("`", "'")
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"


def _same_story(headline: str) -> str:
    """The headline without case and punctuation, so that one story gives one text."""
    return _NOT_ALNUM.sub(" ", headline.lower()).strip()


def select_news(repo: Optional[NewsRepository], symbol: str, now: datetime) -> list[OracleNews]:
    """The news the Oracle may see about `symbol` at `now`, newest first: up to RECENT_ITEMS of the
    last 24 hours, then up to OLDER_ITEMS of the days before, up to a week. No repository, no
    news."""
    if repo is None:
        return []
    rows = repo.for_symbol(
        symbol,
        before=now,
        max_age=WEEK_AGE,
        limit=READ_ROWS,
        max_symbols=MAX_SYMBOLS,
        seen_by=True,
    )
    recent_from = now - RECENT_AGE
    recent: list[OracleNews] = []
    older: list[OracleNews] = []
    stories: set[str] = set()
    for row in rows:
        headline = clean_for_model(row.headline, HEADLINE_CHARS)
        story = _same_story(headline)
        if not story or story in stories:
            continue
        stories.add(story)  # also when the quota is full: an older copy is not a new story
        is_recent = row.created_at >= recent_from
        pool, quota = (recent, RECENT_ITEMS) if is_recent else (older, OLDER_ITEMS)
        if len(pool) >= quota:
            continue
        pool.append(
            OracleNews(
                article_id=row.id,
                published_at=row.created_at,
                age_hours=max(int((now - row.created_at).total_seconds() // 3600), 0),
                source=row.source,
                headline=headline,
                summary=clean_for_model(row.summary, SUMMARY_CHARS),
                other_symbols=max(len(row.symbols) - 1, 0),
            )
        )
        if len(recent) >= RECENT_ITEMS and len(older) >= OLDER_ITEMS:
            break
    return recent + older  # every recent one is newer than every older one
