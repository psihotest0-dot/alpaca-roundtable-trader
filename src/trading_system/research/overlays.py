"""Variants 21, 22 and 23, judged forward in time (docs/strategy-research-plan.md, section 17,
registered on 2026-12-06 before any code and before any number).

Three VIEWS over trades the observer has already recorded, nothing traded and nothing new recorded:

* 21 `trend_cross_no_earnings` (B5): the control's trades whose earnings calendar was read and that
  have no report in the next two sessions, against all the control's trades with a known calendar.
* 22 `trend_cross_risk_parity` (B4): the control's trades weighted by inverse ATR (the mean weight of
  the sample is 1, each weight kept within [1/3, 3]), PAIRED with the same trades at weight 1.
* 23 `dip_in_uptrend_stress` (B6): the trades of `dip_in_uptrend` taken when the SPY volatility
  percentile was at least 67, against those taken below it.

The state of the world is the `signal_context` of plan section 16.1 (from 2026-11-20 on; a signal
without one is counted and left out, never filled in). The trades are played out by the same code as
`judge-candidates` (`backtest/shadow.py: play_out`).

**The rules are in the code, because the discipline is the point.** Counts only below MIN_TRADES mature
trades of the candidate or MIN_RUN_DAYS days with such a trade; at most MAX_LOOKS looks (the second wants
twice the trades of the first and a higher bar); every look is journalled once everything it shows is
computed. "helps" needs ALL FOUR of: (1) the candidate's mean net trade above zero with t against zero
of at least the bar, (2) the difference to the comparison above zero with t (paired for 22, Welch for 21
and 23) of at least DIFFERENCE_T, (3) the same sign in both halves of the sample, in time, for both the
mean and the difference, (4) a t of the per-day means of at least DAILY_T. For 21 and 23 the other side
must also have MIN_OTHER_SIDE trades. Spread, the worst trade and the share of stop exits are printed
and are NOT criteria: a candidate that evens out the risk without earning more is not "helps".
"""

import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from trading_system.backtest.analysis import t_statistic, welch_t
from trading_system.backtest.shadow import BAR, SignalToPlay, play_out
from trading_system.common.text import percent
from trading_system.data.bars import utc_stamp
from trading_system.research.candidates import (
    CONTROL,
    DAILY_T,
    DIFFERENCE_T,
    EPOCH,
    JUDGEMENT_EVENT,
    MARKET_TZ,
    MAX_LOOKS,
    MIN_RUN_DAYS,
    MIN_TRADES,
    mature_signals,
)
from trading_system.research.context import contexts_by_bar
from trading_system.storage.repositories import AuditRepository, MarketBarRepository

EARNINGS = "trend_cross_no_earnings"  # variant 21
RISK_PARITY = "trend_cross_risk_parity"  # variant 22
STRESS_DIP = "dip_in_uptrend_stress"  # variant 23
OVERLAYS = (EARNINGS, RISK_PARITY, STRESS_DIP)
DIP = "dip_in_uptrend"  # variant 19, the base of 23

# Seven candidates are looked at in all (12.1: two, 14: one, 13.1: ATR, section 17: three); Bonferroni
# for alpha 5 %, two-sided, gives 2.7. Registered, not tuned.
FIRST_LOOK_T = 2.7
SECOND_LOOK_T = 3.0
MIN_OTHER_SIDE = 30  # trades on the side the candidate is compared with (21: avoided, 23: calm)
STRESS_PERCENTILE = 67.0  # the same line as split 3 of plan section 16.3
WEIGHT_MIN = 1 / 3
WEIGHT_MAX = 3.0


@dataclass(frozen=True)
class Point:
    """One trade's value in a series."""

    entry: pd.Timestamp
    value: float  # net return as a fraction (for 22 the weighted one on the candidate side)
    still_open: bool
    stopped: bool


@dataclass(frozen=True)
class Row:
    """A played-out trade with the context journalled for its signal ({} if none)."""

    entry: pd.Timestamp
    value: float
    still_open: bool
    stopped: bool
    context: Mapping[str, Any]


@dataclass(frozen=True)
class View:
    """The trades on a view's side, and those they are compared with."""

    candidate: list[Point]
    comparison: list[Point]  # paired: the same trades as `candidate`, in the same order
    paired: bool
    left_out: int  # trades the view cannot place (no context, no calendar, no ATR, no percentile)
    other_side: Optional[int]  # trades on the side that must have MIN_OTHER_SIDE, if any
    comparison_name: str


@dataclass(frozen=True)
class Detail:
    """The numbers behind a verdict."""

    mean: float  # the candidate's mean net trade
    t: float  # against zero
    comparison_mean: float
    difference: float
    difference_t: float
    halves: tuple[float, float]
    half_differences: tuple[float, float]
    daily_t: float
    days_with_trades: int
    # printed, not criteria
    spread: tuple[float, float]  # standard deviation of a trade: candidate, comparison
    worst: tuple[float, float]
    stop_share: tuple[float, float]
    still_open: int


@dataclass(frozen=True)
class OverlayJudgement:
    """The verdict on one view, its counts and its numbers."""

    name: str
    base_trades: int  # mature played trades of the base strategy
    left_out: int
    candidate_trades: int
    comparison_trades: int
    days: int  # trading days with a trade of the candidate
    looks_before: int
    verdict: str
    reason: str
    comparison_name: str
    detail: Optional[Detail] = None


# ------------------------------------------------------------------------------------- views


def _rows(
    signals: list[SignalToPlay],
    bars: MarketBarRepository,
    settings: Any,
    contexts: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[Row]:
    """The played trades, with the state of the world at their signals."""
    played = sorted(
        play_out(signals, bars, settings, one_at_a_time=True).trades, key=lambda t: t.entry_time
    )
    rows = []
    for t in played:
        entry = utc_stamp(t.entry_time)
        # play_out enters at the open of the bar after the signal's (as in research/candidates.py)
        context = contexts.get((t.symbol, (entry - BAR).isoformat()), {})
        rows.append(
            Row(entry, t.pnl_pct, t.exit_reason == "OPEN", t.exit_reason == "STOP_LOSS", context)
        )
    return rows


def _point(row: Row, value: Optional[float] = None) -> Point:
    """The trade as a point, with its own result or another value."""
    return Point(row.entry, row.value if value is None else value, row.still_open, row.stopped)


def earnings_view(rows: Sequence[Row]) -> View:
    """Variant 21: no report in the next two sessions, against every trade with a known calendar."""
    known = [r for r in rows if r.context.get("earnings_known") is True]
    kept = [r for r in known if r.context.get("earnings_in_2_sessions") is False]
    avoided = [r for r in known if r.context.get("earnings_in_2_sessions") is True]
    return View(
        [_point(r) for r in kept],
        [_point(r) for r in known],
        False,
        len(rows) - len(known),
        len(avoided),
        "all control trades with a known calendar",
    )


def risk_parity_view(rows: Sequence[Row]) -> View:
    """Variant 22: inverse-ATR weights (mean 1 over the sample, kept within [1/3, 3]), paired with
    the same trades at weight 1."""
    usable = [r for r in rows if _positive(r.context.get("atr_pct"))]
    raw = [1.0 / float(r.context["atr_pct"]) for r in usable]
    mean_raw = float(np.mean(raw)) if raw else 1.0
    weights = [min(WEIGHT_MAX, max(WEIGHT_MIN, x / mean_raw)) for x in raw]
    return View(
        [_point(r, r.value * w) for r, w in zip(usable, weights)],
        [_point(r) for r in usable],
        True,
        len(rows) - len(usable),
        None,
        "the same trades at equal weight",
    )


def stress_view(rows: Sequence[Row]) -> View:
    """Variant 23: the dip trades taken at a SPY volatility percentile of at least 67, against those
    below it."""
    placed = [r for r in rows if isinstance(r.context.get("spy_vol20_pctile"), (int, float))]
    stress = [r for r in placed if float(r.context["spy_vol20_pctile"]) >= STRESS_PERCENTILE]
    calm = [r for r in placed if float(r.context["spy_vol20_pctile"]) < STRESS_PERCENTILE]
    return View(
        [_point(r) for r in stress],
        [_point(r) for r in calm],
        False,
        len(rows) - len(placed),
        len(calm),
        "dip trades below the stress line",
    )


def _positive(value: Any) -> bool:
    """True for a number above zero."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


# ----------------------------------------------------------------------------------- judging


def _mean(values: Sequence[float]) -> float:
    """The mean; NaN for nothing."""
    return float(np.mean(values)) if len(values) else float("nan")


def _detail(view: View) -> Detail:
    """The numbers of a look, against the comparison."""
    candidate = sorted(range(len(view.candidate)), key=lambda i: view.candidate[i].entry)
    cand = [view.candidate[i] for i in candidate]
    comparison = (
        [view.comparison[i] for i in candidate]
        if view.paired
        else sorted(view.comparison, key=lambda p: p.entry)
    )
    values = [p.value for p in cand]
    other = [p.value for p in comparison]
    boundary = cand[len(cand) // 2].entry

    def difference(first_half: Optional[bool]) -> float:
        """Candidate minus comparison, over the whole sample or one of its halves in time."""
        pick = (
            (lambda p: True)
            if first_half is None
            else (lambda p: (p.entry < boundary) == first_half)
        )
        if view.paired:
            return _mean([c.value - o.value for c, o in zip(cand, comparison) if pick(c)])
        return _mean([p.value for p in cand if pick(p)]) - _mean(
            [p.value for p in comparison if pick(p)]
        )

    by_day: dict[Any, list[float]] = {}
    for p in cand:
        by_day.setdefault(p.entry.tz_convert(MARKET_TZ).date(), []).append(p.value)
    daily = [float(np.mean(day)) for day in by_day.values()]
    if view.paired:
        diffs = [c.value - o.value for c, o in zip(cand, comparison)]
        difference_t = t_statistic(diffs)
    else:
        difference_t = welch_t(values, other)
    return Detail(
        mean=_mean(values),
        t=t_statistic(values),
        comparison_mean=_mean(other),
        difference=difference(None),
        difference_t=difference_t,
        halves=(
            _mean([p.value for p in cand if p.entry < boundary]),
            _mean([p.value for p in cand if p.entry >= boundary]),
        ),
        half_differences=(difference(True), difference(False)),
        daily_t=t_statistic(daily),
        days_with_trades=len(daily),
        spread=(_spread(values), _spread(other)),
        worst=(min(values), min(other)),
        stop_share=(
            sum(p.stopped for p in cand) / len(cand),
            sum(p.stopped for p in comparison) / len(comparison),
        ),
        still_open=sum(p.still_open for p in cand),
    )


def _spread(values: Sequence[float]) -> float:
    """The standard deviation; 0 for fewer than two values."""
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _verdict(detail: Detail, bar: float, paired: bool) -> tuple[str, str]:
    """The verdict, and which criteria failed."""
    failed: list[str] = []
    if not (detail.mean > 0 and detail.t >= bar):
        failed.append(
            f"mean net trade {detail.mean * 100:+.2f}% with t {detail.t:.1f} (bar {bar:g})"
        )
    if not (detail.difference > 0 and detail.difference_t >= DIFFERENCE_T):
        kind = "paired t" if paired else "Welch t"
        failed.append(
            f"difference to the comparison {detail.difference * 100:+.2f}% with {kind} "
            f"{detail.difference_t:.1f} (bar {DIFFERENCE_T:g})"
        )
    if not (all(h > 0 for h in detail.halves) and all(d > 0 for d in detail.half_differences)):
        failed.append("not the same sign in both halves of the sample")
    if not detail.daily_t >= DAILY_T:
        failed.append(f"t of the daily means {detail.daily_t:.1f} (bar {DAILY_T:g})")
    if failed:
        return "not shown to help", "; ".join(failed)
    return (
        "helps",
        "all four conditions hold (a reason to look further, not to switch the live loop)",
    )


_VIEWS: dict[str, tuple[str, Callable[[Sequence[Row]], View]]] = {
    EARNINGS: (CONTROL, earnings_view),
    RISK_PARITY: (CONTROL, risk_parity_view),
    STRESS_DIP: (DIP, stress_view),
}


def judge_overlays(
    audit: AuditRepository, bars: MarketBarRepository, settings: Any, now: datetime
) -> tuple[OverlayJudgement, ...]:
    """The judgement of variants 21, 22 and 23, or only their counts when it is not time. The looks
    taken are journalled at the end, once everything they show is computed."""
    mature = mature_signals(audit, now)
    contexts = contexts_by_bar(audit, now)
    rows_of: dict[str, list[Row]] = {}
    results: list[OverlayJudgement] = []
    looks_taken: list[dict[str, Any]] = []
    for name in OVERLAYS:
        base, build = _VIEWS[name]
        if base not in rows_of:
            rows_of[base] = _rows(mature.get(base, []), bars, settings, contexts)
        view = build(rows_of[base])
        days = len({p.entry.tz_convert(MARKET_TZ).date() for p in view.candidate})
        taken = [
            d
            for _, d in audit.events(JUDGEMENT_EVENT, EPOCH, now + timedelta(days=1))
            if d.get("candidate") == name
        ]
        looks = len(taken)

        def said(verdict: str, reason: str, detail: Optional[Detail] = None) -> OverlayJudgement:
            return OverlayJudgement(
                name,
                len(rows_of[base]),
                view.left_out,
                len(view.candidate),
                len(view.comparison),
                days,
                looks,
                verdict,
                reason,
                view.comparison_name,
                detail,
            )

        if looks >= MAX_LOOKS:
            results.append(
                said("no more looks", f"{looks} looks were taken; the rules allow {MAX_LOOKS}")
            )
            continue
        need = MIN_TRADES if looks == 0 else 2 * max(MIN_TRADES, *(int(d["trades"]) for d in taken))
        if len(view.candidate) < need or days < MIN_RUN_DAYS:
            results.append(
                said(
                    "no verdict",
                    f"not enough yet: {len(view.candidate)} mature trades of the candidate with a "
                    f"recorded context (need {need}) over {days} trading days (need "
                    f"{MIN_RUN_DAYS}). Nothing is computed below the minimum.",
                )
            )
            continue
        if view.other_side is not None and view.other_side < MIN_OTHER_SIDE:
            results.append(
                said(
                    "no verdict",
                    f"the other side has {view.other_side} mature trades (need {MIN_OTHER_SIDE}): "
                    "nothing to compare with yet.",
                )
            )
            continue
        detail = _detail(view)
        verdict, reason = _verdict(
            detail, FIRST_LOOK_T if looks == 0 else SECOND_LOOK_T, view.paired
        )
        looks_taken.append(
            {
                "candidate": name,
                "look": looks + 1,
                "verdict": verdict,
                "trades": len(view.candidate),
                "mean": detail.mean,
                "t": detail.t,
                "difference": detail.difference,
                "difference_t": detail.difference_t,
                "daily_t": detail.daily_t,
            }
        )
        results.append(said(verdict, reason, detail))
    for look in looks_taken:
        audit.record(JUDGEMENT_EVENT, look, when=now)
    return tuple(results)


# ----------------------------------------------------------------------------------- printing


def format_overlays(results: Sequence[OverlayJudgement]) -> str:
    """The judgements as text."""
    lines = [
        "Variants 21 to 23 (plan section 17): views over the recorded signals of the observer, "
        "nothing traded; the state of the world is the signal_context recorded from 2026-11-20:"
    ]
    for r in results:
        lines += [
            f"  {r.name}: {r.base_trades} mature trades of the base, {r.left_out} left out (no "
            f"context or no field), {r.candidate_trades} on the candidate's side, "
            f"{r.comparison_trades} in the comparison; {r.days} trading days with a candidate "
            f"trade; looks taken {r.looks_before} of {MAX_LOOKS}",
            f"    verdict: {r.verdict}",
            f"    {r.reason}",
        ]
        d = r.detail
        if d is None:
            continue
        lines += [
            f"    candidate {percent(d.mean)} per trade (t {d.t:.1f}); {r.comparison_name} "
            f"{percent(d.comparison_mean)}; difference {percent(d.difference)} (t {d.difference_t:.1f})",
            f"    first half {percent(d.halves[0])} (difference {percent(d.half_differences[0])}), second "
            f"half {percent(d.halves[1])} (difference {percent(d.half_differences[1])}); t of the daily "
            f"means {d.daily_t:.1f} over {d.days_with_trades} days; {d.still_open} trades still "
            "open, valued at the last close",
            f"    not criteria: spread of a trade {d.spread[0] * 100:.2f}% candidate, "
            f"{d.spread[1] * 100:.2f}% comparison; worst trade {percent(d.worst[0])} / "
            f"{percent(d.worst[1])}; share of stop exits {d.stop_share[0]:.0%} / {d.stop_share[1]:.0%}",
            "    This was a LOOK: it is written to the journal and cannot be repeated for the same "
            "sample.",
        ]
    return "\n".join(lines)
