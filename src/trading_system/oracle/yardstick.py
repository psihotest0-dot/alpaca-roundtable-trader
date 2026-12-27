"""Questions C and D: the fast yardstick and the simple rule (docs/oracle-provider-task.md, sections
5.6 and 5.7; registered 2026-12-22 before the first recorded fact and before any result). The docs call
them by the Cyrillic letters that follow A, Б/В: Г is "C" here and Д is "D".

**The yardstick** is the stock's move minus SPY's over the same time: from the open of the first
regular-session 15-minute bar that starts AFTER the model's answer to the close of the 26th bar from
there (one session). It measures information, not profit: no costs, no stop. SPY's own session bars are
the clock. A stock without a bar at the start is left out and counted; a bar missing later means the
last close before it. 4 and 16 bars (one hour, four hours) are printed as a description, only at a look.

**D**: does the model know anything about the near move? The approved minus the not approved (a VETO, or
a signal left on HOLD).

**C**: is the model better than a simple rule? RULE skips a signal whose live price is more than 0.2 %
from the closed bar, either way, or whose bar's volume is under half the norm, and takes the rest: the
two numeric reasons for a HOLD that the backend's prompt itself names. The mean of what the model took
minus the mean of what the rule took, on the SAME signals. The two groups overlap, so only the signals
they disagree about make the difference, and refusing more is no advantage by itself.

**The rules, the same for both, are in the code like those of A and B (`oracle/judge.py`):** only
signals with a reply and an `oracle_facts` row; at least MIN_PER_GROUP in each group (for C as many
disagreements too) on MIN_DAYS trading days, all with the whole session behind them, and MIN_AVAILABILITY;
below that COUNTS ONLY, and no move is computed. The t is clustered by trading day, because the signals
of one day move together. One look at t 2.4 with the same sign in both halves, a second and last one at
double the minimum and 2.7; every look is journalled with its period and question. A control (D: the
labels shuffled; C: a coin for every disagreement) must stay under t 2.
"""

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Optional, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from trading_system.common.text import percent
from trading_system.data.bars import utc_stamp
from trading_system.oracle.facts import FACTS_EVENT
from trading_system.oracle.judge import (
    CONTROL_MAX_T,
    JUDGEMENT_EVENT,
    MAX_LOOKS,
    MIN_AVAILABILITY,
    START,
    Counts,
    _looks_taken,
    _new_york_day,
    assign_periods,
    collect,
    count,
    period_key,
)
from trading_system.research.signals import CONTROL_SEED
from trading_system.runtime.schedule import regular_session_mask
from trading_system.storage.repositories import (
    AuditRepository,
    MarketBarRepository,
    OracleDecisionRepository,
)

QUESTION_C = "C"
QUESTION_D = "D"
MARKET = "SPY"
SESSION_BARS = 26  # the yardstick with a verdict: one session of 15-minute bars
DESCRIBED_BARS = (4, 16)  # one hour and four hours: printed, never judged

# Bars are read from a little before the first answer, so that a stock whose newest bar is older than it
# is seen as "not fetched yet" and not as "no bars".
READ_BEFORE = timedelta(days=7)

RULE = "price-volume-1"  # a changed threshold is another rule and another name
RULE_MAX_AWAY_PCT = 0.2
RULE_MIN_VOLUME_RATIO = 0.5

MIN_PER_GROUP = 60
MIN_DISAGREEMENTS = 60
MIN_DAYS = 20
FIRST_LOOK_T = 2.4
SECOND_LOOK_T = 2.7

Floats = npt.NDArray[np.float64]
Flags = npt.NDArray[np.bool_]


def rule_takes(facts: dict[str, Any]) -> Optional[bool]:
    """What RULE does with the signal of an `oracle_facts` row. None: a number it needs is not known."""
    away, volume = facts.get("away_pct"), facts.get("volume_ratio")
    if away is None or volume is None:
        return None
    return abs(float(away)) <= RULE_MAX_AWAY_PCT and float(volume) >= RULE_MIN_VOLUME_RATIO


@dataclass(frozen=True)
class Asked:
    """A signal with a reply and the facts of the question that got it."""

    signal_id: str
    symbol: str
    decided_at: pd.Timestamp
    model_takes: bool
    rule_takes: Optional[bool]


@dataclass(frozen=True)
class Placed:
    """Where on SPY's clock a signal's yardstick starts. It says nothing about any price."""

    asked: Asked
    first: int
    day: date  # the New York day of the start


@dataclass
class Placement:
    """The signals that can be measured, and how many cannot yet."""

    ready: list[Placed]  # the whole session is behind them
    waiting: int = 0  # the session has not passed, or the store does not reach that far yet
    no_start: int = 0  # the stock has no bar at the start


@dataclass(frozen=True)
class Sample:
    """What both questions look at: the current period, only the signals with an `oracle_facts` row."""

    counts: Counts
    key: str  # the period, as the journal writes it
    periods: int
    asked: list[Asked]  # with a reply
    without_facts: int  # asked since the recording began, with no row (the journal failed)
    statuses: dict[str, int]  # the event register's status at those questions


@dataclass(frozen=True)
class Difference:
    """The mean of what one side took minus the mean of the other, with a t clustered by day."""

    taken_mean: float
    other_mean: float
    edge: float
    t: float


@dataclass(frozen=True)
class Look:
    """The numbers of one look."""

    session: Difference
    first_half: float
    second_half: float
    control_t: float
    described: dict[int, Difference]


@dataclass(frozen=True)
class YardstickJudgement:
    """The verdict on question C or D, and its counts."""

    question: str
    sample: Sample
    looks_before: int
    taken: int  # approved, with the session behind them
    other: int  # D: not approved; C: taken by the rule
    disagreements: int  # C only
    days: int
    waiting: int
    no_start: int
    rule_unknown: int  # C only: signals the rule has no number for
    verdict: str
    reason: str
    look: Optional[Look] = None


# ----------------------------------------------------------------------------- the sample


def _facts_by_signal(audit: AuditRepository, now: datetime) -> dict[str, list[dict[str, Any]]]:
    """The facts recorded for each signal, in the order they were written."""
    out: dict[str, list[dict[str, Any]]] = {}
    for _, details in audit.events(FACTS_EVENT, START, now + timedelta(days=1)):
        out.setdefault(str(details.get("signal_id")), []).append(details)
    return out


def _facts_of_answer(
    rows: Sequence[dict[str, Any]], decided_at: pd.Timestamp
) -> Optional[dict[str, Any]]:
    """The newest row from before the answer: a signal put on HOLD can be asked about again, and each
    question has a row of its own."""
    before = [r for r in rows if utc_stamp(r["asked_at"]) <= decided_at]
    return max(before, key=lambda r: utc_stamp(r["asked_at"])) if before else None


def read_sample(
    session_factory: Any,
    oracle_repo: OracleDecisionRepository,
    audit: AuditRepository,
    now: datetime,
) -> Sample:
    """The current period's signals, with the facts recorded at their questions."""
    everything = collect(session_factory, oracle_repo)
    mapping, current, ordered = assign_periods(everything)
    in_period = {k: e for k, e in everything.items() if current is None or mapping[k] == current}
    rows = _facts_by_signal(audit, now)
    began = min((utc_stamp(r["asked_at"]) for group in rows.values() for r in group), default=None)
    facts: dict[str, dict[str, Any]] = {}
    without = 0
    for signal_id, entry in in_period.items():
        decided = utc_stamp(entry["decided_at"])
        found = _facts_of_answer(rows.get(signal_id, ()), decided)
        if found is not None:
            facts[signal_id] = found
        elif began is not None and decided >= began:
            without += 1
    recorded = {k: in_period[k] for k in facts}
    asked = [
        Asked(
            signal_id=signal_id,
            symbol=str(entry["symbol"]),
            decided_at=utc_stamp(entry["decided_at"]),
            model_takes=bool(entry["final"] and entry["verdict"] == "APPROVE"),
            rule_takes=rule_takes(facts[signal_id]),
        )
        for signal_id, entry in recorded.items()
        if not entry["failed"]
    ]
    statuses = Counter(
        str((row.get("register") or {}).get("status", "unknown")) for row in facts.values()
    )
    return Sample(
        count(recorded, current),
        period_key(current),
        len(ordered),
        asked,
        without,
        dict(statuses),
    )


# -------------------------------------------------------------------------- the yardstick


class Yardstick:
    """The bars of the observation store, on SPY's clock."""

    def __init__(self, bars: MarketBarRepository, since: pd.Timestamp) -> None:
        self._bars, self._since = bars, since
        self._frames: dict[str, pd.DataFrame] = {}
        market = self._session(MARKET)
        self.clock = pd.DatetimeIndex(market.index)
        self._market = market

    def _session(self, symbol: str) -> pd.DataFrame:
        """The regular-session bars of a symbol, read once."""
        if symbol not in self._frames:
            frame = self._bars.load([symbol], "15m", start=self._since.to_pydatetime()).get(symbol)
            if frame is None or frame.empty:
                frame = pd.DataFrame(
                    {"open": [], "close": []}, index=pd.DatetimeIndex([], tz="UTC"), dtype=float
                )
            index = pd.DatetimeIndex(frame.index)
            self._frames[symbol] = frame.loc[regular_session_mask(index), ["open", "close"]]
        return self._frames[symbol]

    def place(self, signals: Sequence[Asked]) -> Placement:
        """Where each signal starts and whether its session has passed. Reads times, not prices."""
        out = Placement([])
        for signal in signals:
            first = int(self.clock.searchsorted(signal.decided_at, side="right"))
            last = first + SESSION_BARS - 1
            if last >= len(self.clock):
                out.waiting += 1
                continue
            own = self._session(signal.symbol).index
            if len(own) and own[-1] < self.clock[last]:
                # Its newest bar is older than the end: not fetched yet, which is not "missing".
                out.waiting += 1
            elif self.clock[first] not in own:
                out.no_start += 1
            else:
                out.ready.append(Placed(signal, first, _new_york_day(self.clock[first])))
        return out

    def move(self, placed: Placed, bars: int) -> float:
        """The stock's move minus SPY's over `bars` bars from the start, as a fraction."""
        start, end = self.clock[placed.first], self.clock[placed.first + bars - 1]
        moves = []
        for frame in (self._session(placed.asked.symbol), self._market):
            at_end = int(frame.index.searchsorted(end, side="right")) - 1  # the last bar up to it
            moves.append(float(frame["close"].iloc[at_end]) / float(frame.at[start, "open"]) - 1)
        return moves[0] - moves[1]


# --------------------------------------------------------------------------- the statistics


def clustered(moves: Floats, taken: Flags, other: Flags, days: Sequence[date]) -> Difference:
    """Mean of `taken` minus mean of `other`; the two may overlap (question C) or not (D). The error
    comes from the sums per day of each signal's share in the difference: the signals of one day are one
    observation. nan where a group is empty or there are fewer than two days."""
    nan = float("nan")
    n_taken, n_other = int(taken.sum()), int(other.sum())
    if not n_taken or not n_other:
        return Difference(nan, nan, nan, nan)
    taken_mean, other_mean = float(moves[taken].mean()), float(moves[other].mean())
    edge = taken_mean - other_mean
    share = taken * (moves - taken_mean) / n_taken - other * (moves - other_mean) / n_other
    sums = pd.Series(share).groupby(np.asarray(days, dtype=object)).sum().to_numpy(dtype=float)
    groups = len(sums)
    if groups < 2:
        return Difference(taken_mean, other_mean, edge, nan)
    error = math.sqrt(groups / (groups - 1) * float((sums**2).sum()))
    if error < 1e-12:  # no spread at all (made-up data): not a number to divide by
        t = 0.0 if abs(edge) < 1e-12 else math.copysign(math.inf, edge)
    else:
        t = edge / error
    return Difference(taken_mean, other_mean, edge, t)


def _look(yardstick: Yardstick, placed: Sequence[Placed], question: str) -> Look:
    """Measures the two groups over the next session, its halves and the random control."""
    ordered = sorted(placed, key=lambda p: (p.first, p.asked.signal_id))
    days = [p.day for p in ordered]
    taken = np.array([p.asked.model_takes for p in ordered], dtype=bool)
    if question == QUESTION_C:
        other = np.array([bool(p.asked.rule_takes) for p in ordered], dtype=bool)
    else:
        other = ~taken
    moves = np.array([yardstick.move(p, SESSION_BARS) for p in ordered], dtype=float)
    middle = len(ordered) // 2
    first = clustered(moves[:middle], taken[:middle], other[:middle], days[:middle])
    second = clustered(moves[middle:], taken[middle:], other[middle:], days[middle:])

    rng = np.random.default_rng(CONTROL_SEED)
    if question == QUESTION_C:
        swap = (taken != other) & (rng.random(len(ordered)) < 0.5)
        fake_taken, fake_other = np.where(swap, other, taken), np.where(swap, taken, other)
    else:
        fake_taken = rng.permutation(taken)
        fake_other = ~fake_taken
    return Look(
        session=clustered(moves, taken, other, days),
        first_half=first.edge,
        second_half=second.edge,
        control_t=clustered(moves, fake_taken, fake_other, days).t,
        described={
            bars: clustered(
                np.array([yardstick.move(p, bars) for p in ordered], dtype=float),
                taken,
                other,
                days,
            )
            for bars in DESCRIBED_BARS
        },
    )


# ----------------------------------------------------------------------------- the verdict

_FOR = {
    QUESTION_C: ("the model is better", "what the model took moved better than what the rule took"),
    QUESTION_D: ("the model knows something", "what the model approved moved better than the rest"),
}
_AGAINST = {
    QUESTION_C: ("the rule is better", "what the rule took moved better than what the model took"),
    QUESTION_D: ("the wrong way round", "what the model approved moved worse than the rest"),
}


def _judge(
    question: str,
    sample: Sample,
    yardstick: Yardstick,
    audit: AuditRepository,
    now: datetime,
) -> YardstickJudgement:
    """Judges one question when its time has come; a look is journalled."""
    looks = _looks_taken(audit, sample.key, question, now)
    asked, unknown = sample.asked, 0
    if question == QUESTION_C:
        asked = [a for a in sample.asked if a.rule_takes is not None]
        unknown = len(sample.asked) - len(asked)
    placement = yardstick.place(asked)
    ready = placement.ready
    taken = sum(1 for p in ready if p.asked.model_takes)
    if question == QUESTION_C:
        other = sum(1 for p in ready if p.asked.rule_takes)
        disagreements = sum(1 for p in ready if p.asked.model_takes != p.asked.rule_takes)
    else:
        other, disagreements = len(ready) - taken, 0
    days = len({p.day for p in ready})

    def said(verdict: str, reason: str, look: Optional[Look] = None) -> YardstickJudgement:
        return YardstickJudgement(
            question,
            sample,
            looks,
            taken,
            other,
            disagreements,
            days,
            placement.waiting,
            placement.no_start,
            unknown,
            verdict,
            reason,
            look,
        )

    if looks >= MAX_LOOKS:
        return said(
            "no more looks",
            f"{looks} looks were taken in this period; the rules allow {MAX_LOOKS}",
        )
    times = looks + 1
    need, need_days = MIN_PER_GROUP * times, MIN_DAYS * times
    need_apart = MIN_DISAGREEMENTS * times if question == QUESTION_C else 0
    bar = FIRST_LOOK_T if looks == 0 else SECOND_LOOK_T
    if min(taken, other) < need or disagreements < need_apart or days < need_days:
        apart = f" and {need_apart} disagreements" if need_apart else ""
        return said(
            "no verdict",
            f"not enough signals with a whole session behind them: need {need} in each group"
            f"{apart} on {need_days} trading days. No move was computed and no look was used.",
        )
    availability = sample.counts.availability
    if availability < MIN_AVAILABILITY:
        return said(
            "no verdict",
            f"availability {availability:.0%} is under {MIN_AVAILABILITY:.0%}: "
            f"{sample.counts.no_reply} of {sample.counts.asked} signals got no reply",
        )

    look = _look(yardstick, ready, question)
    edge, t = look.session.edge, look.session.t
    same_sign = np.sign(look.first_half) == np.sign(look.second_half) == np.sign(edge) and edge != 0
    if abs(look.control_t) >= CONTROL_MAX_T:
        verdict, reason = (
            "control suspect",
            f"a random relabelling gave t {look.control_t:.1f}: the instrument is suspect",
        )
    elif abs(t) >= bar and same_sign:
        verdict, why = (_FOR if t > 0 else _AGAINST)[question]
        reason = f"{why} (t {t:.1f}, same sign in both halves)"
    else:
        verdict, reason = "cannot be told from noise", f"t {t:.1f} against a bar of {bar:g}"

    details: dict[str, Any] = {
        "question": question,
        "look": looks + 1,
        "period": sample.key,
        "periods_so_far": sample.periods,
        "verdict": verdict,
        "taken": taken,
        "other": other,
        "days": days,
        "t": _finite(t),
        "edge": edge,
        "control_t": _finite(look.control_t),
    }
    if question == QUESTION_C:
        details.update(rule=RULE, disagreements=disagreements)
    audit.record(JUDGEMENT_EVENT, details, when=now)
    return said(verdict, reason, look)


def _finite(value: float) -> Optional[float]:
    """The number, or None for NaN and infinity."""
    return value if math.isfinite(value) else None


def judge_yardstick(
    session_factory: Any,
    oracle_repo: OracleDecisionRepository,
    bars: MarketBarRepository,
    audit: AuditRepository,
    now: datetime,
) -> tuple[YardstickJudgement, YardstickJudgement]:
    """Questions C and D for the current period, in that order, on one reading of the sample."""
    sample = read_sample(session_factory, oracle_repo, audit, now)
    since = min((a.decided_at for a in sample.asked), default=pd.Timestamp(now))
    yardstick = Yardstick(bars, utc_stamp(since) - READ_BEFORE)
    return (
        _judge(QUESTION_C, sample, yardstick, audit, now),
        _judge(QUESTION_D, sample, yardstick, audit, now),
    )


# ------------------------------------------------------------------------------- the text


def _say(name: str, d: Difference, sides: tuple[str, str]) -> str:
    """One difference between two groups, as a line."""
    return (
        f"  {name}: {sides[0]} {percent(d.taken_mean)}, {sides[1]} {percent(d.other_mean)}; "
        f"difference {percent(d.edge)}, t by day {d.t:.1f}"
    )


def _format_look(j: YardstickJudgement, sides: tuple[str, str]) -> list[str]:
    """The look as lines; none if there was none."""
    if j.look is None:
        return []
    look = j.look
    lines = [_say("one session, minus SPY", look.session, sides)]
    lines.append(
        f"  first half {percent(look.first_half)}, second half {percent(look.second_half)}; "
        f"control t {look.control_t:.1f}"
    )
    for bars, difference in look.described.items():
        lines.append(_say(f"{bars // 4} h (description, no verdict)", difference, sides))
    lines.append(
        "  This was a LOOK: it is written to the journal and cannot be repeated for the same sample."
    )
    return lines


def format_rule_question(j: YardstickJudgement) -> str:
    """Question C as text."""
    s = j.sample
    known = [a for a in s.asked if a.rule_takes is not None]
    agree = sum(1 for a in known if a.model_takes == a.rule_takes)
    statuses = ", ".join(f"{k} {v}" for k, v in sorted(s.statuses.items())) or "none"
    lines = [
        f"Question C: is the model better than the simple rule {RULE}? (docs section 5.6)",
        f"  questions with recorded facts: {s.counts.asked} ({s.counts.no_reply} without a reply, "
        f"{s.without_facts} more have no row); the event register at them: {statuses}",
        f"  the model and the rule agree on {agree} of {len(known)}; the rule has no number for "
        f"{j.rule_unknown}",
        f"  with a whole session behind them: the model took {j.taken}, the rule took {j.other}, "
        f"they disagree on {j.disagreements}, on {j.days} trading days ({j.waiting} wait, "
        f"{j.no_start} without a bar at the start)",
        f"  looks taken in this period: {j.looks_before} of {MAX_LOOKS}",
        f"  verdict: {j.verdict}",
        f"  {j.reason}",
    ]
    return "\n".join(lines + _format_look(j, ("the model's", "the rule's")))


def format_near_move(j: YardstickJudgement) -> str:
    """Question D as text."""
    lines = [
        "Question D: does the model know anything about the next session? (docs section 5.7; "
        "information, not profit)",
        f"  with a whole session behind them: {j.taken} approved, {j.other} not approved, on "
        f"{j.days} trading days ({j.waiting} wait, {j.no_start} without a bar at the start)",
        f"  looks taken in this period: {j.looks_before} of {MAX_LOOKS}",
        f"  verdict: {j.verdict}",
        f"  {j.reason}",
    ]
    return "\n".join(lines + _format_look(j, ("approved", "not approved")))
