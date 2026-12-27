"""The trailing stop without a target, judged forward in time: variant 24 (docs/strategy-research-plan.md,
section 18, registered on 2026-12-17 before any code and before any result).

**What is compared.** The recorded signals of the control (the live `trend_cross` over the observed
symbols, section 12.1) are played out twice: with the live exit (4 % / 5 %, one open trade per symbol, the
trades of 12.1) and with the candidate exit: the live plan's stop (4 % under the limit) as a trailing stop
TRAIL_PCT under the highest high since the entry (starting from the limit), no target
(`backtest/shadow.py: simulate_trailing_trade`). The comparison is PAIRED: exactly the control's trades;
leaving earlier does not let in signals the control skipped. A trade the stop has not reached is valued at
the last close and counted.

The rules of the looks are those of the ATR exit candidate (`research/atr_candidate.py:
judge_paired_exit`), with this candidate's own name and bar: eight candidates are looked at in all, so
Bonferroni 0.05/8, two-sided, gives 2.73 (registered as 2.75) and 0.05/16 gives 2.95 (registered as 3.0).
"""

from datetime import datetime
from decimal import Decimal
from typing import Any, Optional

from trading_system.backtest.shadow import SignalToPlay, play_out
from trading_system.research.atr_candidate import (
    AtrJudgement,
    Pair,
    Played,
    format_paired_exit,
    judge_paired_exit,
    pair_up,
)
from trading_system.research.candidates import DailyLoader
from trading_system.storage.repositories import AuditRepository, MarketBarRepository

TRAILING_CANDIDATE = "trend_cross_trailing_4"
TRAIL_PCT = Decimal(
    "0.04"
)  # registered on 2026-12-17; never changed (another width is a new variant)

FIRST_LOOK_T = 2.75
SECOND_LOOK_T = 3.0


def _pairs(
    signals: list[SignalToPlay], bars: MarketBarRepository, settings: Any
) -> tuple[list[Pair], int, Played]:
    """The same signals played with the live exit and with the trailing stop."""
    base = play_out(signals, bars, settings, one_at_a_time=True)
    taken = {t.signal_id for t in base.trades}
    candidate = play_out(
        [s for s in signals if s.signal_id in taken], bars, settings, trail_pct=TRAIL_PCT
    )
    pairs, played = pair_up(base.trades, candidate.trades)
    return pairs, 0, played


def judge_trailing_exit(
    audit: AuditRepository,
    bars: MarketBarRepository,
    settings: Any,
    now: datetime,
    daily: Optional[DailyLoader] = None,
) -> AtrJudgement:
    """The judgement of the trailing stop, or only the counts when it is not time. A look is journalled
    when taken, once everything it shows is computed (`daily`: the daily bars of the nights)."""
    return judge_paired_exit(
        audit,
        bars,
        settings,
        now,
        daily,
        name=TRAILING_CANDIDATE,
        play=_pairs,
        bars_t=(FIRST_LOOK_T, SECOND_LOOK_T),
    )


def format_trailing_exit(j: AtrJudgement) -> str:
    """The trailing stop's judgement as text."""
    return format_paired_exit(
        j,
        f"The trailing stop candidate ({TRAILING_CANDIDATE}: the live stop trailing "
        f"{float(TRAIL_PCT * 100):g} % under the highest high, no target; variant 24), the recorded signals "
        "of the live trend_cross played out with both exits:",
    )
