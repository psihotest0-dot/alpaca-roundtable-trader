"""The event register: what the news says HAPPENED to a stock, as a closed list of facts with a quote
(docs/oracle-provider-task.md, section 5.8; registered 2026-12-22, a record only).

An article becomes zero or more `Event`s, a stock gets exactly one `Status` from its events of the last
WINDOW. Nothing is traded or refused because of it and the model does not see it: the status goes into
the `oracle_facts` row of every question, so that a rule can be judged on it later.

The reader is a set of rules over the HEADLINE, not a model: the headlines of both sources are
formulaic, the rules can be tested and need no slot of the model. A model could take the reader's
place one day under the same condition, which `read_article` enforces for any reader: **the quote has to
stand in the headline word for word**, or there is no event.

Two traps of the sources, both seen in the cache:
* An analyst's own ticker. "Goldman Sachs Downgrades Waste Connections" can be tagged GS. Such an
  article says nothing about GS and gives no event for it.
* The wrong company. An article on Cresco Labs is tagged CL (Colgate-Palmolive). `Event.named` says
  whether the headline names the company; an unnamed bad event is "unclear", never "bad".

`READER` is the label of these rules. Whoever changes a rule changes the label: rows written under
another label are another reader's.
"""

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional, Sequence

from trading_system.data.company_names import COMPANY_NAMES
from trading_system.oracle.news_input import MAX_SYMBOLS
from trading_system.storage.news import NewsRepository, StoredNews

READER = "rules-1"
WINDOW = timedelta(hours=72)  # a weekend fits; every event keeps its age for a stricter rule later
READ_ROWS = 500  # three days of one stock, far more than the busiest one has


class EventType(str, Enum):
    """The kinds of event the register knows."""

    GUIDANCE_CUT = "guidance_cut"
    GUIDANCE_RAISE = "guidance_raise"  # only to see that two articles contradict each other
    SHARE_OFFERING = "share_offering"
    STATE_ACTION = (
        "state_action"  # sued, charged or fined by a public body; not a law firm's advert
    )
    TRADING_HALT = "trading_halt"
    ACQUISITION = "acquisition"
    DOWNGRADE = "downgrade"
    TARGET_CUT = "target_cut"
    RESULTS = "results"  # only for the check of the reading against the earnings calendar


BAD = frozenset(
    {
        EventType.GUIDANCE_CUT,
        EventType.SHARE_OFFERING,
        EventType.STATE_ACTION,
        EventType.TRADING_HALT,
    }
)
_ANALYST = frozenset({EventType.DOWNGRADE, EventType.TARGET_CUT})


class Status(str, Enum):
    """One per stock, in the order they win."""

    UNKNOWN = "unknown"  # the news could not be read: never "clean"
    BAD_EVENT = "bad_event"
    UNCLEAR = "unclear"
    ACQUISITION = "acquisition"
    DOWNGRADE = "downgrade"
    RUMOUR = "rumour"
    CLEAN = "clean"


@dataclass(frozen=True)
class Event:
    """One event read from a headline."""

    type: EventType
    article_id: int
    published_at: datetime
    quote: str  # stands in the headline word for word
    named: bool  # the headline names the company
    hedged: bool  # "in talks", "reportedly": said, not confirmed

    def as_details(self, now: datetime) -> dict[str, Any]:
        """The event as the journal keeps it."""
        return {
            "type": self.type.value,
            "article_id": self.article_id,
            "age_hours": max(int((now - self.published_at).total_seconds() // 3600), 0),
            "quote": self.quote,
            "named": self.named,
            "hedged": self.hedged,
        }


# --------------------------------------------------------------------- who the headline is about

# Words that end an official name and that a headline leaves out.
_SUFFIXES = frozenset(
    "inc incorporated corp corporation co company companies ltd limited plc llc nv sa ag as holding "
    "holdings group new the".split()
)
# First words that many companies share: the name needs the next word too ("Dollar Tree").
_COMMON = frozenset(
    "american general first united applied advanced international global digital western royal dollar "
    "air best bank interactive public capital national us s&p new live las edison canadian delta "
    "southern southwest union waste texas palo take trade morgan".split()
)
# Other ways a headline names the same company, and brands that are the company for a reader.
ALIASES: dict[str, tuple[str, ...]] = {
    "AMAT": ("Applied Mat",),
    "BAC": ("BofA",),
    "BDX": ("BD",),
    "C": ("Citi",),
    "CFG": ("Citizens",),
    "DAL": ("Delta",),
    "DE": ("John Deere",),
    "DIS": ("Disney",),
    "GM": ("GM",),
    "GOOG": ("Google", "Waymo", "YouTube"),
    "GOOGL": ("Google", "Waymo", "YouTube"),
    "HIG": ("Hartford",),
    "JPM": ("J.P. Morgan",),
    "KEY": ("KeyBanc", "KeyBank"),
    "LLY": ("Lilly",),
    "LUV": ("Southwest",),
    "META": ("Facebook", "Instagram", "WhatsApp"),
    "MMM": ("3M",),
    "MSTR": ("MicroStrategy",),
    "PANW": ("Palo Alto",),
    "PEG": ("PSEG",),
    "PG": ("P&G",),
    "SPCX": ("SpaceX", "Starlink"),
    "TSM": ("TSMC",),
    "TTD": ("Trade Desk",),
    "TTWO": ("Take-Two", "Rockstar"),
    "USB": ("U.S. Bank",),
    "XOM": ("Exxon",),
}
# A different company whose name begins the same way.
NOT_THIS: dict[str, tuple[str, ...]] = {"MRK": ("Merck KGaA",)}
# Tickers that a headline in capitals means as something else (an agency, an exchange).
_OTHER_ACRONYMS = frozenset({"ASX", "CMS", "ICE"})
# Followed stocks whose own analysts publish ratings: at the head of a rating headline they are the
# one who speaks, not the one who is spoken about.
ANALYST_FIRMS = frozenset({"BAC", "C", "CFG", "GS", "JPM", "KEY", "MS", "SCHW", "TFC", "WFC"})


def _plain(text: str) -> str:
    """Lower case, no accents, initials joined ("D.R." is "dr"), every run of anything but letters,
    digits and & as one space, with a space at both ends, so that ` name ` finds whole words only."""
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"(?<![A-Za-z0-9])([A-Za-z])\.(?=[A-Za-z]\b)", r"\1", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    return " " + re.sub(r"[^a-z0-9&]+", " ", text).strip() + " "


def _short_name(official: str) -> str:
    """The part of an official name a headline can be expected to use: up to the first word that is
    neither common nor very short ("D.R. Horton", "Dollar Tree", "Caterpillar")."""
    words = _plain(official).split()
    if len(words) > 1 and words[0] == "the":
        words.pop(0)
    whole = list(words)
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    if len(words) == 1 and words[0] in _COMMON:  # "Southern Company", not every "Southern"
        return " ".join(whole[:2])
    taken: list[str] = []
    for word in words:
        taken.append(word)
        if len(word) >= 3 and word not in _COMMON:
            break
    return " ".join(taken)


def names_of(symbol: str) -> tuple[str, ...]:
    """The spellings of the company's name to look for, already plain."""
    official = COMPANY_NAMES.get(symbol)
    spellings = [_short_name(official)] if official else []
    spellings += [_plain(alias).strip() for alias in ALIASES.get(symbol, ())]
    return tuple(dict.fromkeys(s for s in spellings if s))


def _named(symbol: str, text: str) -> bool:
    """True if the text names the company."""
    for other in NOT_THIS.get(symbol, ()):
        text = re.sub(re.escape(other), " ", text, flags=re.IGNORECASE)
    if len(symbol) >= 2 and re.search(rf"(?:\(|: ?|\$){re.escape(symbol)}\b", text):
        return True  # "(RBRK)", "NYSE: SMR", "$TSLA"
    if len(symbol) >= 3 and symbol not in _OTHER_ACRONYMS:
        if re.search(rf"\b{re.escape(symbol)}\b", text):  # "ADP Raises Full-Year Guidance"
            return True
    # "Price Target" is not the retailer.
    plain = _plain(re.sub(r"\bprice targets?\b", " ", text, flags=re.IGNORECASE))
    return any(f" {name} " in plain for name in names_of(symbol))


# --------------------------------------------------------------------------------- the rules

_I = re.IGNORECASE
_GUIDANCE = r"[^;.|]{0,60}?\b(?:guidance|outlook|forecast)\b"
# "lower" alone is not here: "Expected at Lower End of Guidance" is no cut.
_CUT = r"\b(?:cuts?|lowers|lowered|slashe[sd]|withdraws|suspends|reduce[sd]|trims|trimmed)\b"
_TARGET = r"\bprice (?:target|objective)s?\b"
_BODIES = (
    r"\b(?:SEC|DOJ|FTC|CFPB|FCC|EPA|NLRB|EEOC|Justice Department|Department of Justice|Labor "
    r"Department|Department of Labor|Attorneys? General|European Commission|EU|CMA|Competition "
    r"(?:Commission|Authority)|State of [A-Z]\w+|[Pp]rosecutors?)\b"
)
_ACTS = r"\b(?i:sues?|sued|charges|charged|fines|fined|files (?:\w+ )?(?:law)?suit|indicts)\b"

RULES: tuple[tuple[EventType, re.Pattern[str]], ...] = (
    (EventType.GUIDANCE_CUT, re.compile(_CUT + _GUIDANCE, _I)),
    (
        EventType.GUIDANCE_RAISE,
        re.compile(r"\b(?:raises?|raised|boosts?|lifts?|increases?)\b" + _GUIDANCE, _I),
    ),
    (
        EventType.SHARE_OFFERING,
        re.compile(
            r"\b(?:common stock|equity|share|secondary|follow-on|at-the-market|"
            r"convertible (?:senior )?(?:notes|bonds))\s+offering\b"
            r"|\boffering of\b[^;.|]{0,50}?\b(?:common stock|common shares|convertible)\b",
            _I,
        ),
    ),
    (
        EventType.STATE_ACTION,
        re.compile(
            rf"{_BODIES}[^;.|]{{0,40}}?{_ACTS}"
            rf"|{_ACTS}[^;.|]{{0,30}}?\b[Bb]y\b[^;.|]{{0,20}}?{_BODIES}"
        ),
    ),
    (
        EventType.TRADING_HALT,
        re.compile(r"\btrading halt(?:ed|s)?\b|\btrading (?:is )?suspended\b", _I),
    ),
    (
        EventType.ACQUISITION,
        re.compile(
            # "to buy" only after "agrees": "Upgrades Cisco to Buy" is a rating.
            r"\b(?:to|will) (?:acquire|be acquired|be bought|merge with)\b"
            r"|\bagree[sd]? to buy\b|\b(?:merger|takeover) (?:agreement|bid|offer)\b",
            _I,
        ),
    ),
    (EventType.DOWNGRADE, re.compile(r"\bdowngrad(?:es|ed)\b", _I)),
    (
        EventType.TARGET_CUT,
        re.compile(
            rf"{_CUT}[^;.|]{{0,60}}?{_TARGET}|{_TARGET}[^;.|]{{0,60}}?\b(?:lowered|cut|reduced)\b",
            _I,
        ),
    ),
    (
        EventType.RESULTS,
        re.compile(
            r"\bQ[1-4]\b[^;|]{0,30}\b(?:EPS|FFO)\b[^;|]{0,30}\b(?:beats?|misses|miss|inline|in-line)\b"
            r"|\breport(?:s|ed)\b[^;.|]{0,60}?\b(?:quarter|Q[1-4]|full[- ]year|fiscal(?: year)?)\b"
            r"[^;.|]{0,40}?\b(?:results|earnings|loss|profit)\b",
            _I,
        ),
    ),
)

_HEDGE = re.compile(
    r"\b(?:reportedly|rumou?r(?:ed|s)?|in talks|exploring|explores|considering|considers|weighing|"
    r"weighs|said to|could|may|might|sources?|potential(?:ly)?|seeks|"
    r"nearing|rejects|opposes)\b",
    _I,
)
# The company is only the bank, the agent or the seller of advice in somebody else's offering.
_SERVES = re.compile(r"\b(?:book-?runn\w*|underwrit\w*|manager|advis\w+|agent|participates)\b", _I)
_ANALYSTS_SAY = re.compile(r"\b(?:analysts?|strategists?|economists?)\b", _I)
_DONE = re.compile(r"\b(?:closes|closed|closing|completes|completed|completion)\b", _I)  # old news
_SETTLED = re.compile(r"\b(?:settles?|settled|settlement|dismiss\w*|drops)\b", _I)
# "Raises Investment Plan and Updates EPS Guidance": the verb belongs to something else.
_SECOND_VERB = re.compile(
    r"\band (?:provides|updates|issues|gives|reaffirms|reiterates|maintains|announces|sees)\b", _I
)


def _speaker(symbol: str, headline: str) -> bool:
    """The headline opens with this firm's own name and is not about a rating it was GIVEN."""
    if symbol not in ANALYST_FIRMS:
        return False
    head = _plain(headline)
    opens = any(head.startswith(f" {name} ") for name in names_of(symbol))
    return opens and not re.search(
        r"\b(?:downgraded|lowered|cut|reduced)\b.{0,60}\bby\b", headline, _I
    )


def _is_about(kind: EventType, symbol: str, headline: str, match: re.Match[str]) -> bool:
    """False when the company plays another part in the headline than the event needs."""
    if kind in _ANALYST:
        return not _speaker(symbol, headline)
    if kind in (EventType.GUIDANCE_CUT, EventType.GUIDANCE_RAISE):
        # A company cuts its OWN forecast; "Analysts Slash Their Forecasts On X" is an opinion.
        if _ANALYSTS_SAY.search(headline) or _SECOND_VERB.search(match.group(0)):
            return False
        if symbol in ANALYST_FIRMS and "guidance" not in match.group(0).lower():
            return False  # "Goldman Sachs Lowers Gold Price Forecast"
        return _acts(symbol, headline, match)
    if kind is EventType.SHARE_OFFERING:
        if _SERVES.search(headline) or _DONE.search(headline):
            return False
        return _acts(symbol, headline, match)
    if kind is EventType.STATE_ACTION:
        if _SETTLED.search(headline):
            return False
        # The accused stands right after the verb ("EU Sues IBM"), or before it ("Meta Fined by").
        # "Charges Three Defendants in Conspiracy to Divert NVIDIA Technology" is not against NVIDIA.
        accused = " ".join(headline[match.end() :].split()[:4])
        return (
            _named(symbol, headline[: match.start()])
            or _named(symbol, accused)
            or not _named(symbol, headline)
        )
    return True


def _acts(symbol: str, headline: str, match: re.Match[str]) -> bool:
    """False when the company is named only AFTER the event: somebody else did it."""
    before, after = headline[: match.start()], headline[match.start() :]
    return _named(symbol, before) or not _named(symbol, after)


def read_article(article: StoredNews, symbol: str) -> list[Event]:
    """The events one article holds for one of its stocks, at most one of a type."""
    headline = article.headline
    hedged = bool(_HEDGE.search(headline))
    named = _named(symbol, headline)
    out: list[Event] = []
    for kind, rule in RULES:
        match = rule.search(headline)
        if match is None or not _is_about(kind, symbol, headline, match):
            continue
        quote = match.group(0)
        if not quote.strip() or quote not in headline:  # the condition for any reader
            continue
        out.append(Event(kind, article.id, article.created_at, quote, named, hedged))
    return out


def events_for(
    repo: NewsRepository, symbol: str, now: datetime, max_age: timedelta = WINDOW
) -> list[Event]:
    """The events of `symbol` in the articles we had SEEN by `now`, newest first. Round-ups are left
    out by the same line as for the model (`news_input.MAX_SYMBOLS`)."""
    rows = repo.for_symbol(
        symbol, before=now, max_age=max_age, limit=READ_ROWS, max_symbols=MAX_SYMBOLS, seen_by=True
    )
    return [event for row in rows for event in read_article(row, symbol)]


def status_of(events: Optional[Sequence[Event]]) -> Status:
    """The one status of a stock. `None`: the news could not be read."""
    if events is None:
        return Status.UNKNOWN
    confirmed = [e for e in events if not e.hedged]
    bad = [e for e in confirmed if e.type in BAD]
    if bad:
        raised = any(e.type is EventType.GUIDANCE_RAISE for e in confirmed)
        sure = [e for e in bad if e.named and not (raised and e.type is EventType.GUIDANCE_CUT)]
        return Status.BAD_EVENT if sure else Status.UNCLEAR
    kinds = {e.type for e in confirmed if e.named}
    if EventType.ACQUISITION in kinds:
        return Status.ACQUISITION
    if kinds & _ANALYST:
        return Status.DOWNGRADE
    said = BAD | _ANALYST | {EventType.ACQUISITION}
    if any(e.hedged and e.named and e.type in said for e in events):
        return Status.RUMOUR
    return Status.CLEAN
