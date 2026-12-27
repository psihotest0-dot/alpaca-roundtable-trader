"""What a signal that was not traded would have done (Phase 3.5).

The Oracle can only be judged by what it kept us out of. A vetoed signal never becomes an
order, so its outcome is simulated here: enter at the planned price, hold with the planned stop
and target, and see which the bars reach first. It is a per-trade percentage on the cost basis,
the same measure as a real trade's `pnl_pct`, and it does not depend on the account (no
position limit, no cash): the question is whether the signal was good, not whether there was
room for it."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import pandas as pd

from trading_system.backtest.exits import resolve_exit
from trading_system.backtest.models import BacktestConfig, ShadowTrade
from trading_system.risk.entry_plan import (
    AtrExit,
    InvalidEntryPlan,
    atr_exit_percentages,
    build_entry_plan,
)
from trading_system.runtime.schedule import is_regular_session, regular_session_mask
from trading_system.storage.repositories import MarketBarRepository
from trading_system.strategy.atr import atr_and_close

BAR = timedelta(minutes=15)


def simulate_shadow_trade(
    *,
    symbol: str,
    signal_id: str,
    verdict: str,
    bars: pd.DataFrame,
    entry_time: datetime,
    entry_price: Decimal,
    stop_loss: Decimal,
    take_profit: Decimal,
    slippage_pct: float,
    fee_pct: float,
    limit_price: Decimal | None = None,
) -> ShadowTrade:
    """`bars`: the symbol's 15-minute bars, sorted, indexed by their start time (UTC). The
    position is held from the bar that starts at `entry_time`; the stop and the target are
    watched on that bar too, as for a real position. A position that neither level reaches
    before the data ends is closed at the last close and marked "OPEN".

    The levels are watched on regular-session bars only (2026-11-27, registered in
    docs/oracle-provider-task.md, section 5.4, before any look): the live bracket's legs are GTC
    orders without extended hours, which Alpaca works only from 09:30 to 16:00 New York time, so a
    pre- or after-market print through the stop closes nothing. A gap past a level by the next
    open fills at that open, as `resolve_exit` does for any gap."""
    first = int(bars.index.searchsorted(entry_time, side="left"))
    opens, highs, lows, closes = (
        bars[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close")
    )
    in_session = regular_session_mask(pd.DatetimeIndex(bars.index))

    reason = "OPEN"
    exit_time = bars.index[-1]
    raw_exit = Decimal(str(closes[-1]))
    for i in range(first, len(bars)):
        if not in_session[i]:
            continue
        hit = resolve_exit(
            Decimal(str(opens[i])),
            Decimal(str(highs[i])),
            Decimal(str(lows[i])),
            stop_loss,
            take_profit,
        )
        if hit is not None:
            reason, raw_exit = hit
            exit_time = bars.index[i]
            break

    return _closed(
        symbol=symbol,
        signal_id=signal_id,
        verdict=verdict,
        entry_time=entry_time,
        entry_price=entry_price,
        exit_time=exit_time,
        raw_exit=raw_exit,
        reason=reason,
        slippage_pct=slippage_pct,
        fee_pct=fee_pct,
        limit_price=limit_price,
        stop_price=stop_loss,
    )


def _closed(
    *,
    symbol: str,
    signal_id: str,
    verdict: str,
    entry_time: datetime,
    entry_price: Decimal,
    exit_time: pd.Timestamp,
    raw_exit: Decimal,
    reason: str,
    slippage_pct: float,
    fee_pct: float,
    limit_price: Decimal | None,
    stop_price: Decimal,
) -> ShadowTrade:
    """The trade with its costs: the exit's slippage (none on a trade still open) and the fee on both
    sides, as a per-trade percentage on the cost basis."""
    fee = Decimal(str(fee_pct))
    slippage = Decimal(str(slippage_pct)) if reason != "OPEN" else Decimal("0")
    proceeds = raw_exit * (Decimal("1") - slippage) * (Decimal("1") - fee)
    cost = entry_price * (Decimal("1") + fee)
    return ShadowTrade(
        symbol=symbol,
        signal_id=signal_id,
        verdict=verdict,
        entry_time=entry_time,
        entry_price=entry_price,
        exit_time=exit_time.to_pydatetime(),
        exit_price=raw_exit * (Decimal("1") - slippage),
        exit_reason=reason,
        pnl_pct=float(proceeds / cost - Decimal("1")),
        limit_price=limit_price,
        stop_price=stop_price,
    )


def simulate_trailing_trade(
    *,
    symbol: str,
    signal_id: str,
    verdict: str,
    bars: pd.DataFrame,
    entry_time: datetime,
    entry_price: Decimal,
    stop_loss: Decimal,
    peak: Decimal,
    trail_pct: Decimal,
    slippage_pct: float,
    fee_pct: float,
    limit_price: Decimal | None = None,
) -> ShadowTrade:
    """A trailing stop without a target (docs/strategy-research-plan.md, section 18, registered on
    2026-12-17 before any code). The stop starts at `stop_loss` (the live plan's) and the peak at
    `peak` (the limit). On each regular-session bar from the entry bar on, in this order: the bar's
    low is checked against the stop as it stood BEFORE the bar (a gap below it fills at the open),
    and only then the bar's high raises the peak and the stop becomes the higher of itself and
    `peak * (1 - trail_pct)`, unrounded; it never falls. The pessimistic order: a bar that makes a new
    high and then falls cannot close the trade at the stop that high would have raised. A trade the
    stop has not reached when the data ends is closed at the last close and marked "OPEN".

    The `stop_price` of the trade is the STARTING stop: the planned risk, which R is measured on."""
    first = int(bars.index.searchsorted(entry_time, side="left"))
    opens, highs, lows, closes = (
        bars[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close")
    )
    in_session = regular_session_mask(pd.DatetimeIndex(bars.index))
    keep = Decimal("1") - trail_pct

    stop = stop_loss
    reason = "OPEN"
    exit_time = bars.index[-1]
    raw_exit = Decimal(str(closes[-1]))
    for i in range(first, len(bars)):
        if not in_session[i]:
            continue
        hit = resolve_exit(
            Decimal(str(opens[i])), Decimal(str(highs[i])), Decimal(str(lows[i])), stop, None
        )
        if hit is not None:
            reason, raw_exit = hit
            exit_time = bars.index[i]
            break
        peak = max(peak, Decimal(str(highs[i])))
        stop = max(stop, peak * keep)

    return _closed(
        symbol=symbol,
        signal_id=signal_id,
        verdict=verdict,
        entry_time=entry_time,
        entry_price=entry_price,
        exit_time=exit_time,
        raw_exit=raw_exit,
        reason=reason,
        slippage_pct=slippage_pct,
        fee_pct=fee_pct,
        limit_price=limit_price,
        stop_price=stop_loss,
    )


@dataclass(frozen=True)
class SignalToPlay:
    """A signal to be played out. `label` is carried to the trade's `verdict` field: what the Oracle
    said for `judge-oracle`, the strategy's name for the candidates' judge."""

    signal_id: str
    symbol: str
    closed_bar: pd.Timestamp  # the start of the bar that closed and gave the signal (UTC)
    label: str
    # When the model answered: the trade starts on the first session bar after it. None: on the bar
    # after `closed_bar`, as the backtest and the candidates' judge do.
    answered_at: pd.Timestamp | None = None


def _entry_bar(signal: SignalToPlay, frame: pd.DataFrame) -> pd.Timestamp | None:
    """The bar a signal's trade starts on, or None if the stock has no such bar.

    With `answered_at` (docs/oracle-provider-task.md, section 5.9) it is the first regular-session bar
    that STARTS after the answer: the next 15-minute mark, and when that mark is outside the session
    (an answer during the last bar of the day) the stock's first session bar after it."""
    if signal.answered_at is None:
        entry = signal.closed_bar + BAR
    else:
        entry = signal.answered_at.floor(BAR) + BAR
        if not is_regular_session(entry.to_pydatetime()):
            later = frame.index[frame.index > entry]
            later = later[regular_session_mask(pd.DatetimeIndex(later))]
            return pd.Timestamp(later[0]) if len(later) else None
    return entry if entry in frame.index else None


@dataclass
class PlayedOut:
    """The shadow trades of a list of signals, and how many signals could not be played."""

    trades: list[ShadowTrade] = field(
        default_factory=list
    )  # OPEN ones are marked at the last close
    no_bars: int = 0  # signals with no bar to enter on (or no valid plan)
    skipped_busy: int = 0  # signals dropped because the symbol's earlier trade was still open
    no_atr: int = 0  # with an ATR exit: signals whose ATR is not defined


def play_out(
    signals: Sequence[SignalToPlay],
    bars: MarketBarRepository,
    settings: Any,
    *,
    one_at_a_time: bool = False,
    exit_rule: AtrExit | None = None,
    trail_pct: Decimal | None = None,
) -> PlayedOut:
    """Plays each signal out as the backtest would trade it: entry at the open of the bar after the
    signal's bar (or after the model's answer, if the signal carries one: see `_entry_bar`), the entry
    plan of the live settings (limit buffer, stop, target), the backtest's
    slippage and fee, and the first of stop and target the stored regular-session bars reach.

    One definition for every judge (the Oracle's and the candidates'). A trade that neither level has
    reached by the end of the data comes back with exit_reason "OPEN", valued at the last close: the
    caller decides whether to drop it (the Oracle judge does) or to count it (the candidates' judge).

    `one_at_a_time`: a signal on a symbol whose earlier trade (of the SAME call) is still open on the
    entry bar is skipped, the way the live loop holds one position per symbol. Give one strategy's
    signals per call.

    `exit_rule`: a CANDIDATE (research plan, section 13.1). Stop and target are multiples of the ATR
    of the live window of bars up to the signal bar (`settings.lookback_days` days) instead of the
    live percentages; a signal whose ATR is not defined is counted in `no_atr` and not played.

    `trail_pct`: a CANDIDATE (research plan, section 18). The live plan's stop becomes a trailing stop
    `trail_pct` under the highest high since the entry (starting from the limit) and there is no
    target; see `simulate_trailing_trade`. Not with `exit_rule`."""
    if exit_rule is not None and trail_pct is not None:
        raise ValueError("an ATR exit and a trailing stop are two candidates; give one")
    costs = BacktestConfig()
    by_symbol: dict[str, list[SignalToPlay]] = {}
    for signal in signals:
        by_symbol.setdefault(signal.symbol, []).append(signal)
    out = PlayedOut()
    # An ATR needs the window the live loop shows its indicators, not just the hours before.
    warmup = timedelta(days=settings.lookback_days) if exit_rule else timedelta(hours=2)
    for symbol, group in by_symbol.items():
        group = sorted(group, key=lambda s: s.closed_bar)
        first = group[0].closed_bar - warmup
        frame = bars.load([symbol], "15m", start=first.to_pydatetime()).get(symbol)
        last: ShadowTrade | None = None
        for signal in group:
            entry_time = None if frame is None else _entry_bar(signal, frame)
            if frame is None or entry_time is None:
                out.no_bars += 1
                continue
            if one_at_a_time and last is not None:
                if last.exit_reason == "OPEN" or entry_time.to_pydatetime() <= last.exit_time:
                    out.skipped_busy += 1
                    continue
            price = Decimal(str(frame.loc[entry_time, "open"]))
            stop_pct = Decimal(str(settings.stop_loss_pct))
            take_pct = Decimal(str(settings.take_profit_pct))
            try:
                if exit_rule is not None:
                    window = frame[
                        (frame.index > signal.closed_bar - timedelta(days=settings.lookback_days))
                        & (frame.index <= signal.closed_bar)
                    ]
                    pair = atr_and_close(window)
                    if pair is None:
                        out.no_atr += 1
                        continue
                    stop_pct, take_pct = atr_exit_percentages(*pair, exit_rule)
                plan = build_entry_plan(
                    price,
                    limit_buffer_pct=Decimal(str(settings.entry_limit_buffer_pct)),
                    stop_loss_pct=stop_pct,
                    take_profit_pct=take_pct,
                )
            except InvalidEntryPlan:
                out.no_bars += 1
                continue
            fill = min(plan.limit_price, price * (Decimal("1") + Decimal(str(costs.slippage_pct))))
            if trail_pct is not None:
                last = simulate_trailing_trade(
                    symbol=symbol,
                    signal_id=signal.signal_id,
                    verdict=signal.label,
                    bars=frame,
                    entry_time=entry_time.to_pydatetime(),
                    entry_price=fill,
                    stop_loss=plan.stop_price,
                    peak=plan.limit_price,
                    trail_pct=trail_pct,
                    slippage_pct=costs.slippage_pct,
                    fee_pct=costs.fee_pct_per_trade,
                    limit_price=plan.limit_price,
                )
            else:
                last = simulate_shadow_trade(
                    symbol=symbol,
                    signal_id=signal.signal_id,
                    verdict=signal.label,
                    bars=frame,
                    entry_time=entry_time.to_pydatetime(),
                    entry_price=fill,
                    stop_loss=plan.stop_price,
                    take_profit=plan.take_profit_price,
                    slippage_pct=costs.slippage_pct,
                    fee_pct=costs.fee_pct_per_trade,
                    limit_price=plan.limit_price,
                )
            out.trades.append(last)
    return out
