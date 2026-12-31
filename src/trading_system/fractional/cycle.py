"""The loop of the fractional paper trial (docs/fractional-paper-trial.md).

It trades the live loop's signals with REAL paper orders in the SECOND paper account, in fractional
quantities. Alpaca takes no bracket, no GTC stop, and no stop together with a target on one quantity
for a fractional order (docs/decisions.md, 2026-11-19), so protection is built differently from the
live loop's:

* the entry is a DAY limit order; the moment it fills, a DAY stop-sell for the whole quantity is placed
  from the REAL average entry price, and it is placed again whenever it is missing (the next tick,
  also while the market is closed: a DAY order placed after the close is checked at the open);
* what is still open of a partly filled entry is cancelled first: Alpaca refuses to sell a symbol with an
  open buy (wash-trade protection), so the shares already bought could get no stop;
* the exit is one of two (FRACTIONAL_EXIT). "target": the take-profit is software, at the target price the
  stop is cancelled and the position sold at market. "trailing": there is no target, and the price of the
  standing stop is raised after the highest price since the entry (Alpaca has no trailing stop for a
  fraction, but it does replace the price of a stop that stands);
* a position with no standing stop while the market is open is "unprotected": journalled, alarmed, and
  after five minutes the entries stop (a marker file) until `fractional-resume`.

Since the second run (section 7 of the document) the Oracle decides, as it does for `run --paper`: a
signal that could be bought is put to the model with its news, only an APPROVE is bought, a VETO ends the
signal and a HOLD keeps it waiting until it expires. The asking itself is not in this package: it is handed
in as `question` (runtime/question.py). Without one the loop buys on the signal alone, as in the first run.

Nothing here touches the live loop's trading state (its halt flag, its orders), its Risk or
Execution. Whatever happens is journalled in `audit_events` under `fractional_*` events.
"""

import logging
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest, StopOrderRequest

from trading_system.common.text import enum_text
from trading_system.data.live_price import UnusableLivePrice, check_live_price
from trading_system.data.universe import MARKET_SYMBOL, observation_universe
from trading_system.domain.enums import OracleVerdict
from trading_system.fractional.plan import (
    PRICE_THROUGH_STOP,
    QUANTITY_TOLERANCE,
    HardCapExceeded,
    Refused,
    Sized,
    live_stops_of,
    size_entry,
    stop_cover,
    stop_price_for,
    target_price_for,
    virtual_equity,
)
from trading_system.observability import metrics
from trading_system.runtime.cycle import (
    ACCOUNT_EVERY_SECONDS,
    EntriesReport,
    HeldSignal,
    Outcome,
)
from trading_system.runtime.late_bars import LateBars
from trading_system.strategy.config import StrategyConfig
from trading_system.strategy.trend import filter_signals, generate_signals

logger = logging.getLogger(__name__)

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)

# An entry that has not filled by now is cancelled (as in the live loop).
ENTRY_MAX_AGE = timedelta(minutes=15)
# A position without a standing stop for this long, with the market open, stops the entries.
UNPROTECTED_HALT_AFTER = timedelta(minutes=5)
# After Alpaca refused a stop (a 4xx answer) the next try is this much later; after a failure that may
# pass (no network, 429, 5xx) it is the shorter one.
REFUSED_RETRY = timedelta(minutes=5)
TRANSIENT_RETRY = timedelta(seconds=60)
# Waiting for the fill of an entry (to place the stop at once) and for a cancelled stop to let go.
FILL_POLLS = 10
FILL_POLL_SECONDS = 2.0
CANCEL_POLLS = 10
CANCEL_POLL_SECONDS = 1.0
# An order in one of these will not change any more.
DONE_STATUSES = ("filled", "canceled", "expired", "rejected")
# The trailing stop (section 7): the stop is moved only when it rises by at least this much, and a price
# counts for the peak only when two looks in a row, this far apart, have seen it (one bad print must not
# put the stop above the market).
MIN_STOP_RAISE = Decimal("0.005")
LOOK_GAP = timedelta(seconds=30)

BASELINE_EVENT = "fractional_baseline"
CYCLE_EVENT = "fractional_cycle"
ENTRY_UNANSWERED_EVENT = "fractional_entry_unanswered"


def _decimal(value: Any, what: str) -> Decimal:
    """The value as a Decimal; ValueError if Alpaca sent none."""
    if value is None:
        raise ValueError(f"Alpaca sent no value for {what}.")
    return Decimal(str(value))


def _when(order: Any) -> Optional[datetime]:
    """When the order was placed, or None."""
    moment: Optional[datetime] = getattr(order, "submitted_at", None) or getattr(
        order, "created_at", None
    )
    if moment is None:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _may_pass(error: Exception) -> bool:
    """No network, too many requests or a fault at Alpaca, as opposed to a refusal of the order."""
    status = getattr(error, "status_code", None)
    return not isinstance(error, APIError) or status is None or status == 429 or status >= 500


class FractionalCycle:
    """The fractional trial's loop: entries, stops and exits in an account of its own."""

    def __init__(
        self,
        *,
        settings: Any,
        broker: Any,
        data: Any,
        audit_repo: Any,
        strategy_config: StrategyConfig,
        alerts: Any = None,
        halt_path: Optional[Path] = None,
        sleep: Callable[[float], Any] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        question: Any = None,
    ) -> None:
        self.settings = settings
        self.broker = broker
        self.data = data
        self.audit_repo = audit_repo
        self.strategy_config = strategy_config
        self.alerts = alerts
        self.halt_path = halt_path or Path(settings.fractional_halt_path)
        self._sleep = sleep
        self._clock = clock
        self._baseline: Optional[Decimal] = None
        self._unprotected_since: dict[str, datetime] = {}
        self._retry_after: dict[str, datetime] = {}
        self._alerted: set[str] = set()
        self.trailing: bool = settings.fractional_exit == "trailing"
        # Both as ratios to the average entry price: after a split Alpaca changes that price, and a peak
        # kept in old dollars would put the stop above the market.
        self._peaks: dict[str, Decimal] = {}
        self._looks: dict[str, tuple[datetime, Decimal]] = {}
        self._raise_after: dict[str, datetime] = {}
        # Who is asked before an entry (runtime/question.py); None: nobody, the first run.
        self.question = question
        self._held: dict[str, HeldSignal] = {}  # by signal_id; looked at again on every tick
        self.late_bars = LateBars("fractional", strategy_config, audit_repo)
        self._account_published = float("-inf")  # time.monotonic() of the last publish
        self._peak_capital: Optional[float] = None  # read from the journal at the first publish

    @property
    def watchlist(self) -> list[str]:
        """The symbols the trial trades (docs/fractional-paper-trial.md, section 5)."""
        if self.settings.fractional_symbols == "watchlist":
            return list(self.settings.watchlist_symbols)
        return [
            s for s in observation_universe(self.settings.watchlist_symbols) if s != MARKET_SYMBOL
        ]

    # ------------------------------------------------------------------ small things

    def _journal(self, event: str, details: dict[str, Any], now: datetime) -> None:
        """Whatever cannot be written is a gap in the journal and nothing else."""
        try:
            self.audit_repo.record(event, details, when=now)
        except Exception as e:
            logger.warning(f"Could not journal {event}: {e}")

    def _alert(self, key: str, title: str, message: str, now: datetime) -> None:
        """A CRITICAL `ALERT:` line and a journal entry; the same key is said once a day."""
        marker = f"{key}:{now.date()}"
        if marker in self._alerted:
            return
        self._alerted.add(marker)
        if self.alerts is not None:
            self.alerts.send_alert(title, message)
        self._journal("fractional_alert", {"title": title, "message": message}, now)

    def halted(self) -> bool:
        """True while the marker file stops new entries."""
        return self.halt_path.exists()

    def halt(self, reason: str, now: datetime) -> None:
        """Stops new entries with a marker file and raises an alert."""
        self.halt_path.parent.mkdir(parents=True, exist_ok=True)
        self.halt_path.write_text(f"{now.isoformat()} {reason}\n", encoding="utf-8")
        self._alert("halt", "Fractional entries stopped", reason, now)

    def resume(self, now: datetime) -> list[str]:
        """Lifts the halt if every position has a standing stop. Returns the symbols that still have
        none (then the halt stays)."""
        cover = stop_cover(list(self.broker.get_open_orders()))
        missing = [
            p.symbol
            for p in self.broker.get_positions()
            if _decimal(p.qty, f"the quantity of {p.symbol}") - cover.get(p.symbol, Decimal(0))
            > QUANTITY_TOLERANCE
        ]
        if not missing and self.halted():
            self.halt_path.unlink()
            self._journal("fractional_resumed", {}, now)
        return missing

    def baseline_equity(self, now: datetime) -> Decimal:
        """The account's equity when the trial began, written once to the journal and read from it
        afterwards. Written without a safety net: a baseline that is lost would be taken again at the
        next start, and the virtual capital would silently jump."""
        if self._baseline is not None:
            return self._baseline
        found = self.audit_repo.events(BASELINE_EVENT, EPOCH, now + timedelta(days=1))
        if found:
            self._baseline = Decimal(str(found[0][1]["equity"]))
        else:
            equity = _decimal(self.broker.get_account().equity, "the account's equity")
            self.audit_repo.record(
                BASELINE_EVENT,
                {
                    "equity": str(equity),
                    "budget": str(self.settings.fractional_budget_usd),
                    # The report judges a run with the Oracle by the criteria of section 7.
                    "oracle": "off" if self.question is None else "active",
                },
                when=now,
            )
            self._baseline = equity
        return self._baseline

    def _virtual_equity(self, account: Any, now: datetime) -> Decimal:
        """The trial's own capital: the budget, moved by what the account made or lost."""
        return virtual_equity(
            Decimal(str(self.settings.fractional_budget_usd)),
            _decimal(account.equity, "the account's equity"),
            self.baseline_equity(now),
        )

    # ------------------------------------------------------------------ entries

    def run_entries(self, now: datetime, expected_bar_start: datetime) -> EntriesReport:
        """One pass over a closed bar; a crash is journalled and raised on."""
        try:
            report = self._run_entries(now, expected_bar_start)
        except Exception as e:
            self._journal(
                CYCLE_EVENT,
                {
                    "bar_start": expected_bar_start.isoformat(),
                    "skipped": f"crashed: {e}",
                    "errors": 1,
                },
                now,
            )
            raise
        self._journal(
            CYCLE_EVENT,
            {
                "bar_start": expected_bar_start.isoformat(),
                "skipped": report.skipped,
                "retry_later": report.retry_later,
                "signals": report.signals,
                "submitted": report.submitted,
                "held": report.held,
                "errors": report.errors,
                "late_symbols": report.late_symbols,
                "late_signals": report.late_signals,
                **self._numbers(now),
            },
            now,
        )
        return report

    def _numbers(self, now: datetime) -> dict[str, Any]:
        """The virtual capital and the gross exposure after the pass, for the report. A pass is not
        stopped by a number it could not read."""
        try:
            positions = list(self.broker.get_positions())
            equity = self._virtual_equity(self.broker.get_account(), now)
            gross = sum((_decimal(p.market_value, "market value") for p in positions), Decimal(0))
            self._publish(equity, len(positions), gross)
            return {
                "virtual_equity": str(equity),
                "positions": len(positions),
                "gross": str(gross),
                "gross_pct": str(gross / equity) if equity > 0 else None,
            }
        except Exception as e:
            logger.debug(f"Could not read the numbers of the pass: {e}")
            return {}

    def _publish(self, equity: Decimal, positions: int, gross: Decimal) -> None:
        """The same numbers for Grafana: the VIRTUAL capital, not the million the account holds."""
        self._account_published = time.monotonic()
        if self._peak_capital is None:
            known = self.audit_repo.highest(CYCLE_EVENT, "virtual_equity")
            self._peak_capital = float(equity) if known is None else known
        self._peak_capital = max(self._peak_capital, float(equity))
        metrics.account(
            float(equity),
            positions,
            float(gross / equity) if equity > 0 else 0.0,
            self._peak_capital,
        )

    def _publish_account(self, now: datetime) -> None:
        """Publishes the account's numbers, at most once a minute."""
        if time.monotonic() - self._account_published >= ACCOUNT_EVERY_SECONDS:
            self._account_published = (
                time.monotonic()
            )  # also when it fails: once a minute is enough
            self._numbers(now)

    def _run_entries(self, now: datetime, expected_bar_start: datetime) -> EntriesReport:
        """The pass itself: bars, signals, the Oracle, sizes, orders."""
        if self.halted():
            logger.info("Fractional entries are halted (the marker file exists); none this pass.")
            return EntriesReport(skipped="halted")
        try:
            bars_15m, bars_1h = self.data.load_universe(
                self.watchlist, now, self.settings.lookback_days, self.settings.htf_lookback_days
            )
        except Exception as e:
            logger.error(f"Failed to load market data: {e}")
            return EntriesReport(skipped="market data unavailable", retry_later=True)
        newest = max((df.index[-1] for df in bars_15m.values()), default=None)
        if newest is None or pd.Timestamp(newest) < pd.Timestamp(expected_bar_start):
            logger.warning(
                f"The bar that started at {expected_bar_start:%H:%M} is not available yet "
                f"(newest: {newest})."
            )
            return EntriesReport(skipped="bar not available yet", retry_later=True)

        late = self.late_bars.look(bars_15m, bars_1h, expected_bar_start, now)
        signals = generate_signals(bars_15m, bars_1h, self.strategy_config, now)
        try:
            positions = self.broker.get_positions()
            orders = self.broker.get_open_orders()
        except Exception as e:
            logger.error(f"Could not read positions and orders; no entries this pass: {e}")
            return EntriesReport(
                skipped="positions unavailable",
                signals=len(signals),
                retry_later=True,
                late_symbols=late[0],
                late_signals=late[1],
            )
        active = {p.symbol for p in positions} | {o.symbol for o in orders}
        signals = filter_signals(signals, active)

        report = EntriesReport(signals=len(signals), late_symbols=late[0], late_signals=late[1])
        for signal in signals:
            symbol = signal.symbol
            bars = HeldSignal(signal, {symbol: bars_15m[symbol]}, {symbol: bars_1h[symbol]})
            outcome = self._try_to_enter(bars, now)
            if outcome is Outcome.ORDERED:
                report.submitted += 1
            elif outcome is Outcome.HELD:
                report.held += 1
                self._held[signal.signal_id or ""] = bars
            else:
                self._release(signal.signal_id or "")
                report.errors += outcome is None
        return report

    def _try_to_enter(self, held: HeldSignal, now: datetime) -> Optional[Outcome]:
        """What became of the signal; None if it broke. One broken signal must not stop the others."""
        symbol = held.signal.symbol
        try:
            return self._enter(held.signal, held.bars_15m, held.bars_1h, now)
        except HardCapExceeded as e:
            logger.error(f"HARD CAP for {symbol}: {e}")
            self._alert("hardcap", "Fractional order above the hard ceiling", str(e), now)
        except Exception as e:
            logger.error(f"Error entering {symbol}: {e}")
        return None

    def _release(self, signal_id: str) -> None:
        """Forgets a signal that no longer waits."""
        self._held.pop(signal_id, None)
        if self.question is not None:
            self.question.forget(signal_id)

    def _enter(
        self,
        signal: Any,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        now: datetime,
    ) -> Outcome:
        """One signal to a DAY limit order, past the Oracle if there is one. A refusal is journalled with
        its reason. The cheap checks come first: the model is not asked about a signal that has no place."""
        symbol = signal.symbol

        def refuse(reason: str) -> Outcome:
            logger.info(f"Not entering {symbol}: {reason}")
            self._journal(
                "fractional_refused",
                {"symbol": symbol, "signal_id": signal.signal_id, "reason": reason},
                now,
            )
            return Outcome.DROPPED

        if signal.expires_at is not None and signal.expires_at < now:
            return refuse("the signal has expired")

        asset = self.broker.get_asset(symbol)
        if not (asset.tradable and asset.fractionable):
            return refuse("the asset is not tradable or not fractionable")

        reference = Decimal(str(bars_15m[symbol].iloc[-1]["close"]))
        try:
            price = self._usable_price(symbol, reference)
        except UnusableLivePrice as e:
            if self.question is None:
                return refuse(f"no usable live price: {e}")
            # As in the live loop: a quiet stock prints again in a minute.
            logger.warning(f"No entry for {symbol} yet: {e}")
            return Outcome.HELD

        try:
            sized, equity, open_gross, positions, account = self._size(symbol, price, now)
            if self.question is not None:
                answer = self.question.put(
                    signal,
                    bars_15m,
                    bars_1h,
                    price,
                    # Not `now`, the start of the pass: the download takes about a minute here, and a
                    # HOLD asked about again too early gets the backend's cached answer.
                    max(now, self._clock()),
                    equity=equity,
                    day_start_equity=self._day_start_equity(account, now),
                    positions=positions,
                )
                if answer is None:
                    return Outcome.HELD
                self._journal(
                    "fractional_oracle",
                    {
                        "symbol": symbol,
                        "signal_id": signal.signal_id,
                        "verdict": answer.verdict.value,
                        "failed": answer.failed,
                    },
                    now,
                )
                if answer.verdict is OracleVerdict.VETO:
                    return Outcome.DROPPED
                if answer.verdict is not OracleVerdict.APPROVE or answer.failed:
                    return Outcome.HELD
                # The model takes seconds: the signal, the price and the account are looked at again.
                if signal.expires_at is not None and signal.expires_at < self._clock():
                    return refuse("the signal expired while the Oracle was asked")
                asked_at_price = price
                try:
                    price = self._usable_price(symbol, reference)
                except UnusableLivePrice as e:
                    # The APPROVE is on record: the next tick gets it from there, without a new question.
                    logger.warning(f"{symbol} is approved, but has no usable price now: {e}")
                    return Outcome.HELD
                logger.info(f"{symbol}: {asked_at_price} when the Oracle was asked, {price} now.")
                sized, equity, open_gross, positions, account = self._size(symbol, price, now)
        except HardCapExceeded:
            raise
        except Refused as e:
            return refuse(str(e))

        client_order_id = f"frac-{signal.signal_id}"[:128]
        request = LimitOrderRequest(
            symbol=symbol,
            qty=float(sized.quantity),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            limit_price=float(sized.limit_price),
            client_order_id=client_order_id,
        )
        order = self._submit_entry(request, now)
        self._peaks.pop(symbol, None)  # those of an earlier position in the same stock
        self._looks.pop(symbol, None)
        self._journal(
            "fractional_entry",
            {
                "symbol": symbol,
                "signal_id": signal.signal_id,
                "order_id": str(order.id),
                "client_order_id": client_order_id,
                "quantity": str(sized.quantity),
                "limit_price": str(sized.limit_price),
                "notional": str(sized.notional),
                "planned_risk": str(sized.planned_risk),
                "virtual_equity": str(equity),
                "gross_after_pct": str((open_gross + sized.notional) / equity),
                "reference_close": str(reference),
                "live_price": str(price),
            },
            now,
        )
        logger.info(
            f"Fractional entry {symbol}: {sized.quantity} at limit {sized.limit_price} "
            f"({sized.notional:.2f} dollars)."
        )
        if self._after_entry(order, sized.limit_price, reference, now) == "rejected":
            # Sent, but not an entry: Alpaca refused it at once (the report must not count it)
            logger.warning(f"Alpaca rejected the fractional entry {symbol} ({order.id}).")
            self._journal(
                "fractional_entry_rejected",
                {
                    "symbol": symbol,
                    "signal_id": signal.signal_id,
                    "order_id": str(order.id),
                    "client_order_id": client_order_id,
                },
                now,
            )
            return Outcome.DROPPED
        return Outcome.ORDERED

    def _submit_entry(self, request: LimitOrderRequest, now: datetime) -> Any:
        """Sends the entry. No answer does not mean no order (a timeout, a server error): Alpaca is asked
        for it by our own id. If that says nothing either, the entry fails here, and an order that does
        stand is still looked after: every tick cancels what is too old and protects what was bought."""
        try:
            return self.broker.submit_order(request)
        except Exception as e:
            if not _may_pass(e):
                raise
            logger.error(f"No answer to the entry {request.symbol}; asking whether it stands: {e}")
            # On record before the question: the peak of an earlier position must not outlive it.
            self._journal(
                ENTRY_UNANSWERED_EVENT,
                {
                    "symbol": request.symbol,
                    "client_order_id": request.client_order_id,
                    "message": str(e),
                },
                now,
            )
            self._sleep(CANCEL_POLL_SECONDS)
            return self.broker.get_order_by_client_id(request.client_order_id)

    def _usable_price(self, symbol: str, reference: Decimal) -> Decimal:
        """The last trade if an entry can be planned around it, or `UnusableLivePrice`."""
        return check_live_price(
            self._live_price(symbol),
            reference_close=reference,
            now=datetime.now(timezone.utc),
            max_age_seconds=self.settings.live_price_max_age_seconds,
            max_deviation_pct=Decimal(str(self.settings.live_price_max_deviation_pct)),
        )

    def _live_price(self, symbol: str) -> Any:
        """The last trade. When signals can wait, a price that cannot be read is one that is not there
        yet (`check_live_price` says so); without an Oracle it is an error of the pass, as it was."""
        try:
            return self.data.fetch_latest_prices([symbol]).get(symbol)
        except Exception as e:
            if self.question is None:
                raise
            logger.error(f"Could not fetch a live price for {symbol}: {e}")
            return None

    def _day_start_equity(self, account: Any, now: datetime) -> Optional[Decimal]:
        """The virtual capital at the last close, for the day's result the model is told; None if
        Alpaca does not say."""
        last = getattr(account, "last_equity", None)
        if last is None:
            return None
        return virtual_equity(
            Decimal(str(self.settings.fractional_budget_usd)),
            Decimal(str(last)),
            self.baseline_equity(now),
        )

    def _size(
        self, symbol: str, price: Decimal, now: datetime
    ) -> tuple[Sized, Decimal, Decimal, list[Any], Any]:
        """The entry the account has room for at this moment, or `Refused`: the size, the virtual capital
        and the gross exposure it was sized on, the positions and the account."""
        account = self.broker.get_account()
        positions = list(self.broker.get_positions())
        orders = list(self.broker.get_open_orders())
        pending = [o for o in orders if enum_text(o.side) == "buy"]
        if any(o.symbol == symbol for o in pending) or any(p.symbol == symbol for p in positions):
            raise Refused("a position or an entry for the symbol exists")

        stop_pct = Decimal(str(self.settings.stop_loss_pct))
        open_gross = sum((_decimal(p.market_value, "market value") for p in positions), Decimal(0))
        open_risk = sum(
            (
                _decimal(p.avg_entry_price, "entry price") * stop_pct * _decimal(p.qty, "quantity")
                for p in positions
            ),
            Decimal(0),
        )
        for o in pending:
            # Not `price`: until 2026-12-27 this loop overwrote the price of the stock being sized, so an
            # entry was planned around the limit of ANOTHER stock whenever one was still open.
            its_limit = _decimal(o.limit_price, "limit price")
            quantity = _decimal(o.qty, "quantity")
            open_gross += its_limit * quantity
            open_risk += its_limit * stop_pct * quantity

        equity = self._virtual_equity(account, now)
        sized = size_entry(
            equity=equity,
            reference_price=price,
            open_positions=len(positions) + len(pending),
            open_gross=open_gross,
            open_risk=open_risk,
            max_positions=self.settings.max_open_positions,
            position_size_pct=Decimal(str(self.settings.position_size_pct)),
            max_gross_pct=Decimal(str(self.settings.max_gross_exposure_pct)),
            max_trade_risk_pct=Decimal(str(self.settings.max_planned_risk_per_trade_pct)),
            max_total_risk_pct=Decimal(str(self.settings.max_total_planned_open_risk_pct)),
            limit_buffer_pct=Decimal(str(self.settings.entry_limit_buffer_pct)),
            stop_loss_pct=stop_pct,
            take_profit_pct=Decimal(str(self.settings.take_profit_pct)),
            max_order_notional=Decimal(str(self.settings.fractional_max_order_usd)),
        )
        return sized, equity, open_gross, positions, account

    def _after_entry(self, order: Any, limit: Decimal, reference: Decimal, now: datetime) -> str:
        """Waits a little for the fill, so that the stop goes on at once, and journals the fill.
        Returns the order's status when the wait ended."""
        fresh = order
        first_seen: Optional[datetime] = None  # when a part of it was first seen filled
        for _ in range(FILL_POLLS):
            self._sleep(FILL_POLL_SECONDS)
            fresh = self.broker.get_order_by_id(str(order.id))
            if first_seen is None and Decimal(str(getattr(fresh, "filled_qty", None) or "0")) > 0:
                first_seen = self._clock()
            if enum_text(fresh.status) in DONE_STATUSES:
                break
        filled = _decimal(getattr(fresh, "filled_qty", None) or "0", "filled quantity")
        if filled > 0:
            average = _decimal(fresh.filled_avg_price, "fill price")
            self._journal(
                "fractional_fill",
                {
                    "symbol": order.symbol,
                    "order_id": str(order.id),
                    "status": enum_text(fresh.status),
                    "filled_qty": str(filled),
                    "filled_avg_price": str(average),
                    "limit_price": str(limit),
                    "reference_close": str(reference),
                    "versus_limit_pct": str((average / limit - 1) * 100),
                    "versus_reference_pct": str((average / reference - 1) * 100),
                },
                now,
            )
            # Alpaca gives the time only once all of it has filled
            filled_at = getattr(fresh, "filled_at", None) or first_seen
            if filled_at is not None:
                moment = filled_at if filled_at.tzinfo else filled_at.replace(tzinfo=timezone.utc)
                # Not `now`: that is the start of the pass, a minute or more before the order went out
                # (until 2026-12-22 the gap was counted from it). Alpaca's clock may be a little ahead.
                self._unprotected_since.setdefault(order.symbol, min(moment, self._clock()))
            self._manage_positions(self._clock())
        return enum_text(fresh.status)

    # ------------------------------------------------------------------ housekeeping

    def revisit_held(self, now: datetime) -> int:
        """Looks again at every signal that waits (a HOLD, no answer, no usable price) while it is
        valid. Returns how many were bought. Called on every tick that did not look for new entries."""
        if not self._held or self.halted():
            return 0  # halted: they stay held, and go on if they are still valid at the resume
        ordered = 0
        for signal_id, held in list(self._held.items()):
            signal = held.signal
            if signal.expires_at is not None and signal.expires_at <= now:
                logger.info(f"Held signal {signal.symbol} expired while it waited; dropped.")
                self._journal(
                    "fractional_held_expired",
                    {"symbol": signal.symbol, "signal_id": signal.signal_id},
                    now,
                )
                self._release(signal_id)
                continue
            outcome = self._try_to_enter(held, now)
            if outcome is None or outcome is Outcome.HELD:
                continue  # one that broke (no network, ...) is tried again too, as in the live loop
            self._release(signal_id)
            ordered += outcome is Outcome.ORDERED
        return ordered

    def run_housekeeping(self, now: datetime) -> None:
        """Between the bars: stale entries, the positions, the numbers; one step's failure does not
        stop the others."""
        steps: tuple[tuple[str, Callable[[], None]], ...] = (
            ("cancel stale entries", lambda: self._cancel_stale_entries(now)),
            ("manage positions", lambda: self._manage_positions(now)),
            ("publish account", lambda: self._publish_account(now)),
            ("publish halt", lambda: metrics.halted(self.halted())),
        )
        for name, step in steps:
            try:
                step()
            except Exception:
                logger.exception(f"Fractional housekeeping step failed: {name}")

    def _cancel_stale_entries(self, now: datetime) -> None:
        """Cancels the entries that have waited too long."""
        for order in self.broker.get_open_orders():
            if enum_text(order.side) != "buy":
                continue
            placed = _when(order)
            if placed is None or now - placed < ENTRY_MAX_AGE:
                continue
            try:
                self.broker.cancel_order_by_id(str(order.id))
            except Exception as e:
                logger.warning(f"Could not cancel the stale entry {order.symbol}: {e}")
                continue
            self._journal(
                "fractional_entry_cancelled",
                {
                    "symbol": order.symbol,
                    "order_id": str(order.id),
                    "age_minutes": (now - placed).total_seconds() / 60,
                },
                now,
            )

    def _manage_positions(self, now: datetime) -> None:
        """Every position: sold if it is at its target, otherwise given the stop it lacks, or with a
        trailing stop the higher one it has earned."""
        market_open = bool(self.broker.get_clock().is_open)
        positions = list(self.broker.get_positions())
        orders = list(self.broker.get_open_orders())
        rests = [
            o
            for o in orders
            if enum_text(o.side) == "buy" and o.symbol in {p.symbol for p in positions}
        ]
        still_buying = {o.symbol for o in rests if not self._cancel_entry_rest(o, now)}
        if rests:  # more may have filled before the cancellation
            positions = list(self.broker.get_positions())
            orders = list(self.broker.get_open_orders())
        cover = stop_cover(orders)
        stop_pct = Decimal(str(self.settings.stop_loss_pct))
        target_pct = Decimal(str(self.settings.take_profit_pct))
        held: set[str] = set()
        for position in positions:
            symbol = position.symbol
            held.add(symbol)
            quantity = _decimal(position.qty, f"the quantity of {symbol}")
            if quantity <= 0:
                logger.warning(f"{symbol} is not a long position ({quantity}); left alone.")
                continue
            average = _decimal(position.avg_entry_price, f"the entry price of {symbol}")
            price = _decimal(position.current_price, f"the price of {symbol}")
            peak = (
                self._peak(symbol, average, price, market_open, now) if self.trailing else average
            )
            sellable = symbol not in still_buying
            if (
                not self.trailing
                and market_open
                and sellable
                and price >= target_price_for(average, target_pct)
            ):
                self._market_sell(
                    symbol,
                    quantity,
                    "fractional_target_sold",
                    {"average_entry": str(average), "price": str(price)},
                    now,
                )
                continue
            missing = quantity - cover.get(symbol, Decimal(0))
            if missing <= QUANTITY_TOLERANCE:
                self._unprotected_since.pop(symbol, None)
                if self.trailing and market_open:
                    stops = live_stops_of(orders, symbol)
                    self._raise_stops(symbol, average, peak, price, stops, stop_pct, now)
                continue
            self._note_unprotected(symbol, quantity, missing, market_open, now)
            if sellable:
                self._protect(
                    symbol, quantity, average, peak, price, missing, stop_pct, market_open, now
                )
        kept: tuple[dict[str, Any], ...] = (self._unprotected_since, self._peaks, self._looks)
        for by_symbol in kept:
            for symbol in set(by_symbol) - held:
                del by_symbol[symbol]
        # What stood without a stop with the market open and still does, now that all have been seen to
        metrics.protection_checked(len(self._unprotected_since))

    def _peak(
        self, symbol: str, average: Decimal, price: Decimal, market_open: bool, now: datetime
    ) -> Decimal:
        """The highest price of the position since its entry, starting from the entry price. It moves only
        with the market open and only to a price that two looks in a row have seen; it never falls."""
        ratio = self._peaks.get(symbol)
        if ratio is None:
            ratio = self._journalled_peak(symbol, now)
        if market_open:
            look = price / average
            before = self._looks.get(symbol)
            if before is None:
                self._looks[symbol] = (now, look)
            elif now - before[0] >= LOOK_GAP:
                ratio = max(ratio, min(before[1], look))
                self._looks[symbol] = (now, look)
        self._peaks[symbol] = ratio
        return average * ratio

    def _journalled_peak(self, symbol: str, now: datetime) -> Decimal:
        """The peak after a restart, as a ratio to the entry price: the highest one a stop of this
        position was placed or raised by (at most MIN_STOP_RAISE under the real one)."""

        def of(event: str, since: datetime) -> list[tuple[datetime, dict[str, Any]]]:
            rows = self.audit_repo.events(event, since, now + timedelta(days=1))
            return [(when, d) for when, d in rows if d.get("symbol") == symbol]

        entries = [*of("fractional_entry", EPOCH), *of(ENTRY_UNANSWERED_EVENT, EPOCH)]
        entered = max((when for when, _ in entries), default=EPOCH)
        return max(
            (
                Decimal(d["peak"]) / Decimal(d["average_entry"])
                for event in ("fractional_stop_placed", "fractional_stop_raised")
                for _, d in of(event, entered)
                if d.get("peak")
            ),
            default=Decimal(1),
        )

    def _raise_stops(
        self,
        symbol: str,
        average: Decimal,
        peak: Decimal,
        price: Decimal,
        stops: list[Any],
        stop_pct: Decimal,
        now: datetime,
    ) -> None:
        """Moves the standing stops up to where the peak puts them, by replacing their price: the old
        stop stands until the new one does. A refusal leaves the old one, so nothing is unprotected."""
        if now < self._raise_after.get(symbol, EPOCH):
            return
        stop = stop_price_for(peak, stop_pct)
        if price <= stop:
            return  # Alpaca would refuse it; the stop that stands does its work
        for order in stops:
            standing = _decimal(order.stop_price, f"the stop price of {symbol}")
            # Alpaca replaces only an order it has fully taken in
            if enum_text(order.status) != "new" or stop < standing * (1 + MIN_STOP_RAISE):
                continue
            details = {
                "symbol": symbol,
                "quantity": str(order.qty),
                "from_stop": str(standing),
                "stop_price": str(stop),
                "average_entry": str(average),
                "peak": str(peak),
                "price": str(price),
            }
            try:
                raised = self.broker.replace_stop_price(str(order.id), float(stop))
            except Exception as e:
                self._note_raise_refused(symbol, str(order.id), e, details, now)
                continue
            self._journal("fractional_stop_raised", {**details, "order_id": str(raised.id)}, now)
            logger.info(f"Stop for {symbol} raised from {standing} to {stop}.")

    def _note_raise_refused(
        self, symbol: str, order_id: str, error: Exception, details: dict[str, Any], now: datetime
    ) -> None:
        """Records a stop that was not raised, and when to try again."""
        passing = _may_pass(error)
        self._raise_after[symbol] = now + (TRANSIENT_RETRY if passing else REFUSED_RETRY)
        try:
            status = enum_text(self.broker.get_order_by_id(order_id).status)
        except Exception:
            status = "unknown"
        if status in (*DONE_STATUSES, "replaced"):
            # The stop has just filled or gone: the next tick sees what is left of the position
            logger.info(f"The stop of {symbol} is {status}; it was not raised.")
            return
        self._journal(
            "fractional_stop_raise_refused",
            {**details, "status": status, "no_answer": passing, "message": str(error)},
            now,
        )
        logger.warning(f"Could not raise the stop of {symbol}; the old one stands: {error}")

    def _cancel_entry_rest(self, order: Any, now: datetime) -> bool:
        """Cancels what is still open of a purchase that has filled in part, and waits for it. False:
        it still stands, so Alpaca would refuse to sell the symbol; the next tick tries again."""
        order_id = str(order.id)
        fresh = order
        try:
            try:
                self.broker.cancel_order_by_id(order_id)
            except Exception as e:  # filled or being cancelled already: its status will tell
                logger.warning(f"Could not cancel the rest of the entry {order.symbol}: {e}")
            for _ in range(CANCEL_POLLS):
                fresh = self.broker.get_order_by_id(order_id)
                if enum_text(fresh.status) in DONE_STATUSES:
                    break
                self._sleep(CANCEL_POLL_SECONDS)
        except Exception as e:  # the other positions still have to be looked after
            logger.warning(f"Could not read the entry {order.symbol} after its cancellation: {e}")
        if enum_text(fresh.status) not in DONE_STATUSES:
            self._journal(
                "fractional_entry_rest_waiting",
                {"symbol": order.symbol, "order_id": order_id, "status": enum_text(fresh.status)},
                now,
            )
            logger.warning(
                f"The rest of the entry {order.symbol} still stands; no stop goes on yet."
            )
            return False
        if enum_text(fresh.status) != "filled":
            self._journal(
                "fractional_entry_rest_cancelled",
                {
                    "symbol": order.symbol,
                    "order_id": order_id,
                    "quantity": str(fresh.qty),
                    "filled_qty": str(fresh.filled_qty),
                    "filled_avg_price": str(fresh.filled_avg_price),
                },
                now,
            )
            logger.info(f"Entry {order.symbol}: {fresh.filled_qty} of {fresh.qty}, rest cancelled.")
        return True

    def _note_unprotected(
        self, symbol: str, quantity: Decimal, missing: Decimal, market_open: bool, now: datetime
    ) -> None:
        """Counts the time without a stop while the market is open; after five minutes the entries stop."""
        since = self._unprotected_since.get(symbol)
        if market_open and since is None:
            since = now
            self._unprotected_since[symbol] = now
            self._journal(
                "fractional_unprotected",
                {"symbol": symbol, "quantity": str(quantity), "missing": str(missing)},
                now,
            )
            logger.warning(f"{symbol} has no standing stop for {missing} of {quantity}.")
        if (
            market_open
            and since is not None
            and now - since > UNPROTECTED_HALT_AFTER
            and not self.halted()
        ):
            self.halt(f"{symbol} has had no stop for more than 5 minutes with the market open", now)

    def _protect(
        self,
        symbol: str,
        quantity: Decimal,
        average: Decimal,
        peak: Decimal,  # the average itself without a trailing stop
        price: Decimal,
        missing: Decimal,
        stop_pct: Decimal,
        market_open: bool,
        now: datetime,
    ) -> None:
        """Sees that a position has its stop: places the part that is missing, unless a refusal is
        too recent."""
        since = self._unprotected_since.get(symbol)
        if now < self._retry_after.get(symbol, EPOCH):
            return
        try:
            stop = stop_price_for(peak, stop_pct)
        except Refused as e:
            self._journal("fractional_stop_refused", {"symbol": symbol, "message": str(e)}, now)
            self._retry_after[symbol] = now + REFUSED_RETRY
            return
        if market_open and price <= stop:
            # The price is already through the stop: Alpaca would refuse it, and it is what the
            # stop would have done anyway.
            self._market_sell(
                symbol,
                quantity,
                "fractional_stop_sold",
                {"average_entry": str(average), "price": str(price), "stop": str(stop)},
                now,
            )
            return
        try:
            self.broker.submit_order(
                StopOrderRequest(
                    symbol=symbol,
                    qty=float(missing),
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                    stop_price=float(stop),
                )
            )
        except Exception as e:
            through = PRICE_THROUGH_STOP in str(e)
            soon = _may_pass(e) or (through and market_open)  # a sale must not wait five minutes
            self._retry_after[symbol] = now + (TRANSIENT_RETRY if soon else REFUSED_RETRY)
            self._journal(
                "fractional_stop_refused",
                {
                    "symbol": symbol,
                    "quantity": str(missing),
                    "stop": str(stop),
                    "message": str(e),
                    "market_open": market_open,
                },
                now,
            )
            if through:
                # Alpaca sees the price at or under the stop, whatever we were told a moment ago: with the
                # market open it is sold (section 2), with it closed the stop is tried again until the open.
                logger.warning(f"{symbol} is already through its stop of {stop}: {e}")
                if market_open:
                    self._market_sell(
                        symbol,
                        quantity,
                        "fractional_stop_sold",
                        {"average_entry": str(average), "price": str(price), "stop": str(stop)},
                        now,
                    )
                return
            logger.error(f"Could not place the stop for {symbol}: {e}")
            self._alert(
                f"stop:{symbol}",
                "Fractional stop could not be placed",
                f"{symbol}: {e} (market {'open' if market_open else 'closed'})",
                now,
            )
            return
        # Alpaca has taken the stop at this moment; `now` is from before the account was read.
        gap = None if since is None else max((self._clock() - since).total_seconds(), 0.0)
        self._journal(
            "fractional_stop_placed",
            {
                "symbol": symbol,
                "quantity": str(missing),
                "stop_price": str(stop),
                "market_open": market_open,
                "gap_seconds": gap,
                "covered_before": str(quantity - missing),
                "average_entry": str(average),
                "peak": str(peak),
            },
            now,
        )
        logger.info(f"Stop for {symbol}: {missing} at {stop}.")
        self._unprotected_since.pop(symbol, None)

    def _market_sell(
        self, symbol: str, quantity: Decimal, event: str, details: dict[str, Any], now: datetime
    ) -> None:
        """Cancels the standing stops of the symbol, waits until they let go of the quantity, and
        sells all of it at market. A stop that has not let go by the end of the wait leaves the
        position as it is: the next tick tries again."""
        for stop in live_stops_of(self.broker.get_open_orders(), symbol):
            try:
                self.broker.cancel_order_by_id(str(stop.id))
            except Exception as e:
                logger.warning(f"Could not cancel the stop of {symbol}: {e}")
        for _ in range(CANCEL_POLLS):
            holding = [
                o
                for o in self.broker.get_open_orders()
                if o.symbol == symbol and enum_text(o.side) == "sell"
            ]
            if not holding:
                break
            self._sleep(CANCEL_POLL_SECONDS)
        else:
            self._journal("fractional_sale_waiting", {"symbol": symbol, "event": event}, now)
            logger.warning(f"The stop of {symbol} has not been cancelled yet; selling next tick.")
            return
        try:
            order = self.broker.submit_order(
                MarketOrderRequest(
                    symbol=symbol,
                    qty=float(quantity),
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                )
            )
        except Exception as e:
            self._journal(
                "fractional_sale_refused",
                {"symbol": symbol, "event": event, "message": str(e)},
                now,
            )
            logger.error(f"Could not sell {symbol}: {e}")
            self._alert(f"sale:{symbol}", "Fractional sale refused", f"{symbol}: {e}", now)
            return
        self._journal(
            event,
            {"symbol": symbol, "quantity": str(quantity), "order_id": str(order.id), **details},
            now,
        )
        logger.info(f"Sold {symbol} ({event}): {quantity}.")
        self._unprotected_since.pop(symbol, None)
