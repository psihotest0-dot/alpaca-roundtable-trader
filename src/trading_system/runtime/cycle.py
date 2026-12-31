"""One pass of the trading loop, with everything it needs handed in (task 1.7).

`TradingCycle` knows what to do in one step and nothing about when: `run_entries` turns the
newest closed bar into orders, `run_housekeeping` keeps the books and the protection in order.
`runtime.runner.Runner` decides when to call them. Because the dependencies are arguments, a
test can run a step against fakes without a loop, a thread or a sleep.
"""

import logging
import time
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Optional

import pandas as pd

from trading_system.broker.order_mapping import to_broker_order
from trading_system.data.live_price import UnusableLivePrice, check_live_price
from trading_system.domain.enums import OracleVerdict
from trading_system.domain.models import (
    AccountSnapshot,
    BrokerOrder,
    OracleDecision,
    PositionSnapshot,
    StrategySignal,
    TradingState,
)
from trading_system.oracle.contract import OracleNews, OracleRequest
from trading_system.oracle.events import events_for
from trading_system.oracle.facts import FACTS_EVENT, facts_of
from trading_system.oracle.inputs import build_oracle_request
from trading_system.observability import metrics
from trading_system.oracle.news_input import select_news
from trading_system.risk.daily_equity import with_daily_start_equity
from trading_system.runtime.late_bars import LateBars
from trading_system.runtime.reconciliation import reconcile_orders, record_fills
from trading_system.strategy.config import StrategyConfig
from trading_system.strategy.trend import filter_signals, generate_signals

logger = logging.getLogger(__name__)

# How far back the first look for fills goes when the system starts: at least this, and further when the
# last fill on record is older (the PC may have been off for longer; `fills_known_until`).
FILLS_LOOKBACK = timedelta(days=2)
# How often the housekeeping publishes the account's numbers for the metrics (two broker reads).
ACCOUNT_EVERY_SECONDS = 60.0
# When the model is asked again about a signal it put on HOLD (decisions.md, 2026-12-22). A signal
# expires when the next bar closes, so its bars, indicators and volume never change while it lives:
# asked again on the same facts, the model can only draw another answer. The one thing that moves is the
# price, so the question is put again once the price has come back towards the closed bar by this much.
HOLD_PRICE_STEP_PCT = Decimal("0.2")
# The backend repeats a HOLD from its cache for 3 minutes; an earlier question would get the old answer.
HOLD_ASK_AGAIN_AFTER = timedelta(minutes=4)


@dataclass
class EntriesReport:
    """What a pass over the newest bar did."""

    skipped: Optional[str] = None  # why nothing was done, if nothing was
    retry_later: bool = False  # True: nothing was decided because of a gap that may close
    signals: int = 0
    submitted: int = 0
    held: int = 0  # signals that wait; they are looked at again each tick
    errors: int = 0  # signals that broke in risk or execution: no order, and the cause is a bug
    # Of runtime/late_bars.py: symbols without the newest bar, and signals on bars that came too late
    late_symbols: int = 0
    late_signals: int = 0


class Outcome(Enum):
    """What became of one signal on one pass."""

    ORDERED = "ordered"  # an order went to the broker
    DROPPED = "dropped"  # final: vetoed, no usable price, rejected by risk, ...
    HELD = "held"  # not now (the Oracle's HOLD, no answer, no usable price): looked at again


@dataclass
class HeldSignal:
    """A signal that waits for an answer, with the bars it came from."""

    signal: StrategySignal
    # What the signal was generated from, for asking again.
    bars_15m: dict[str, pd.DataFrame]
    bars_1h: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class ModelHold:
    """The model's own HOLD on a signal: when it was asked, and how far the price then was from the
    closed bar (percent, whatever the direction)."""

    asked_at: datetime
    away_pct: Decimal


def _away_pct(price: Decimal, bar_close: Decimal) -> Decimal:
    """How far the price is from the bar's close, in per cent."""
    return abs(price - bar_close) / bar_close * 100


def _amount(value: Any, what: str) -> Decimal:
    """A number Alpaca sends as text. Every field of its models can come back empty (the paper
    account leaves several empty), and an empty amount is not zero: the cycle stops with a
    message that says which one, instead of a bare error from `Decimal(str(None))`."""
    if value is None:
        raise ValueError(f"Alpaca did not return {what}")
    return Decimal(str(value))


def ensure_daily_start_equity(
    broker: Any, state_repo: Any, state: Optional[TradingState], now: datetime
) -> TradingState:
    """`state` with today's start-of-day equity, recorded once per trading day.

    Without it the risk engine rejected every signal ("Missing daily start equity"), so
    the system could never open a position. Failure to record it is logged, not fatal:
    the risk engine then rejects entries (fail closed) and the next cycle tries again."""
    state = state if state is not None else TradingState()
    try:
        account = broker.get_account()
        previous_close = getattr(account, "last_equity", None)
        updated = with_daily_start_equity(
            state,
            now=now,
            equity=Decimal(str(account.equity)),
            previous_close_equity=Decimal(str(previous_close)) if previous_close else None,
        )
        if updated is not state and updated.daily_start_equity and updated.daily_equity_date:
            state_repo.save_daily_start_equity(
                updated.daily_start_equity, updated.daily_equity_date
            )
            logger.info(
                f"Daily start equity for {updated.daily_equity_date.date()}: "
                f"{updated.daily_start_equity}"
            )
        return updated
    except Exception as e:
        logger.error(f"Could not record the daily start equity: {e}")
        return state


class TradingCycle:
    """One pass of the trading loop, from the closed bar to the orders."""

    def __init__(
        self,
        *,
        settings: Any,
        broker: Any,
        data: Any,
        risk_engine: Any,
        execution: Any,
        signal_repo: Any,
        order_repo: Any,
        state_repo: Any,
        strategy_config: StrategyConfig,
        oracle: Any = None,
        risk_repo: Any = None,
        audit_repo: Any = None,
        alerts: Any = None,
        news: Any = None,
        context: Any = None,
        bars: Any = None,
    ) -> None:
        self.settings = settings
        self.broker = broker
        self.data = data
        # Where the bars of a pass come from: an object with `load_universe` like AlpacaData's (the
        # candle store, data/live_bars.py); None: `data` downloads the whole window every pass.
        self.bars = bars
        self.risk_engine = risk_engine
        self.execution = execution
        self.signal_repo = signal_repo
        self.order_repo = order_repo
        self.state_repo = state_repo
        self.strategy_config = strategy_config
        self.oracle = oracle
        self.risk_repo = risk_repo
        self._account_published = float("-inf")  # time.monotonic() of the last publish
        self._peak_equity: Optional[float] = None  # read from the journal at the first publish
        self.audit_repo = audit_repo
        self.alerts = alerts
        self.news = news  # the news cache (storage/news.py); None: the Oracle is given no news
        # The signal-context recorder (research/context.py, plan section 16.1); None: nothing is recorded.
        self.context = context
        self._fills_after: Optional[datetime] = None
        self.late_bars = LateBars("live", strategy_config, audit_repo)
        self._held: dict[str, HeldSignal] = {}
        self._model_holds: dict[str, ModelHold] = {}  # by signal_id; only for signals in `_held`

    @property
    def watchlist(self) -> list[str]:
        """The symbols this loop trades."""
        return list(self.settings.watchlist_symbols)

    # ------------------------------------------------------------------ entries

    def run_entries(self, now: datetime, expected_bar_start: datetime) -> EntriesReport:
        """One pass over the newest bar, recorded: the outcome goes into the journal, and an
        error in a signal raises an alert. (The pass itself is `_run_entries`.)"""
        try:
            report = self._run_entries(now, expected_bar_start)
        except Exception as e:
            self._journal(now, expected_bar_start, EntriesReport(errors=1, skipped=f"crashed: {e}"))
            self._alert("Entry look-up crashed", f"{type(e).__name__}: {e}")
            raise
        self._journal(now, expected_bar_start, report)
        self._publish_account()
        if report.errors:
            self._alert(
                "Signals broke before they became orders",
                f"{report.errors} of {report.signals} signals failed in risk or execution on the "
                f"bar of {expected_bar_start:%H:%M} UTC; no order was placed for them. "
                "See the error lines in the log.",
            )
        return report

    def _publish_account(self, *, force: bool = True) -> None:
        """The account's numbers for the metrics (equity, open positions, gross exposure): after each
        look for entries, and from the housekeeping at most once a minute (`force=False`) so that
        they are real also while the market is closed. Two reads from the broker; whatever goes wrong
        is a missing number and nothing else: the metrics must not be able to stop the trading."""
        if not force and time.monotonic() - self._account_published < ACCOUNT_EVERY_SECONDS:
            return
        self._account_published = time.monotonic()
        try:
            equity = float(_amount(self.broker.get_account().equity, "the account's equity"))
            positions = self.broker.get_positions()
            gross = sum(abs(float(p.market_value)) for p in positions)
            metrics.account(
                equity, len(positions), gross / equity if equity else 0.0, self._peak(equity)
            )
        except Exception as e:
            logger.debug(f"Could not publish the account's metrics: {e}")

    def _peak(self, equity: float) -> Optional[float]:
        """The highest equity the account has had: by the journal, which has one number per look for
        entries since the first one, and by what this process has seen itself. None while the journal
        cannot be read: "not known" must not look like "at its highest"."""
        if self._peak_equity is None:
            if self.audit_repo is None:
                return None
            try:
                self._peak_equity = self.audit_repo.highest("entries_cycle", "equity") or equity
            except Exception as e:
                logger.warning(f"Could not read the account's highest equity: {e}")
                return None
        self._peak_equity = max(self._peak_equity, equity)
        return self._peak_equity

    def _journal(self, now: datetime, bar_start: datetime, report: EntriesReport) -> None:
        """Writes what the pass did to the journal; a failure costs only the record."""
        if self.audit_repo is None:
            return
        try:
            self.audit_repo.record(
                "entries_cycle",
                {
                    "bar_start": bar_start.isoformat(),
                    "skipped": report.skipped,
                    "retry_later": report.retry_later,
                    "signals": report.signals,
                    "submitted": report.submitted,
                    "held": report.held,
                    "errors": report.errors,
                    "late_symbols": report.late_symbols,
                    "late_signals": report.late_signals,
                    # The account's equity at this pass: the daily report reads the day's
                    # course from these (nothing else records it between the two baselines).
                    "equity": self._equity_now(),
                },
                when=now,
            )
        except Exception as e:  # a journal that cannot be written must not stop the trading
            logger.warning(f"Could not journal the entry look-up: {e}")

    def _equity_now(self) -> Optional[str]:
        """The equity for the journal, or None."""
        try:
            return str(_amount(self.broker.get_account().equity, "the account's equity"))
        except Exception:  # the journal is better with a gap than with no entry
            return None

    def _alert(self, title: str, message: str) -> None:
        """A CRITICAL log line, and a journal entry that outlives the log."""
        if self.alerts is not None:
            self.alerts.send_alert(title, message)
        if self.audit_repo is not None:
            try:
                self.audit_repo.record("alert", {"title": title, "message": message})
            except Exception as e:
                logger.warning(f"Could not journal the alert: {e}")

    def _run_entries(self, now: datetime, expected_bar_start: datetime) -> EntriesReport:
        """Signals from the newest closed bar, through risk, into orders.

        `expected_bar_start` is the start of the bar that should be the newest by now. If the
        data does not have it yet, nothing is decided (a signal from the previous bar would be
        a stale one) and the report says so."""
        state = ensure_daily_start_equity(
            self.broker, self.state_repo, self.state_repo.get_state(), now
        )
        if state.is_trading_halted:
            logger.info(f"Trading is halted ({state.halt_reason}); no entries this cycle.")
            return EntriesReport(skipped="halted")

        logger.info("Fetching market data...")
        try:
            source = self.bars if self.bars is not None else self.data
            bars_15m, bars_1h = source.load_universe(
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
        logger.info("Generating strategy signals...")
        signals = generate_signals(bars_15m, bars_1h, self.strategy_config, now)

        try:
            positions = self.broker.get_positions()
            open_orders = self.broker.get_open_orders()
        except Exception as e:
            # Without them there is no telling which symbols are already held: no entries.
            logger.error(f"Could not read positions and orders; no entries this cycle: {e}")
            return EntriesReport(
                skipped="positions unavailable",
                signals=len(signals),
                retry_later=True,
                late_symbols=late[0],
                late_signals=late[1],
            )

        active_symbols = {p.symbol for p in positions} | {o.symbol for o in open_orders}
        signals = filter_signals(signals, active_symbols)
        logger.info(f"Generated {len(signals)} valid signals.")

        report = EntriesReport(signals=len(signals), late_symbols=late[0], late_signals=late[1])
        for signal in signals:
            try:
                outcome = self._enter(signal, state, bars_15m, bars_1h, now)
            except Exception as e:
                logger.error(f"Error in risk evaluation / execution for {signal.symbol}: {e}")
                report.errors += 1
                continue
            if outcome is Outcome.ORDERED:
                report.submitted += 1
            elif outcome is Outcome.HELD:
                report.held += 1
                self._held[signal.signal_id or ""] = HeldSignal(signal, bars_15m, bars_1h)
        # After the orders, never before: the context may read a web page (the earnings calendar),
        # and nothing it does may delay or change an order.
        self._journal_context(signals, bars_15m, now)
        return report

    def _journal_context(
        self, signals: list[StrategySignal], bars_15m: dict[str, pd.DataFrame], now: datetime
    ) -> None:
        """The state of the world at each signal, into the journal (plan section 16.1). Best effort."""
        if self.context is None or not signals:
            return
        try:
            self.context.record(signals, bars_15m, now)
        except Exception as e:  # the recorder does not raise; this is a second wall
            logger.warning(f"Could not journal the signal contexts: {e}")

    def revisit_held(self, now: datetime) -> int:
        """Looks again at every signal that waits, while the signal is still valid. Returns how many
        signals were ordered. Called on every tick of the runner that did not look for new entries.
        A signal the model put on HOLD is not put to it again before the price has moved
        (`_worth_asking`); one that got no answer, or had no usable price, is tried every time."""
        if not self._held:
            return 0
        state = ensure_daily_start_equity(
            self.broker, self.state_repo, self.state_repo.get_state(), now
        )
        if state.is_trading_halted:
            return 0  # they stay held; a resumed system carries on with them if still valid
        ordered = 0
        for signal_id, held in list(self._held.items()):
            signal = held.signal
            if signal.expires_at is not None and signal.expires_at <= now:
                logger.info(f"Held signal {signal.symbol} expired while it waited; dropped.")
                self._release(signal_id)
                continue
            try:
                outcome = self._enter(signal, state, held.bars_15m, held.bars_1h, now)
            except Exception as e:
                logger.error(f"Error re-examining held signal {signal.symbol}: {e}")
                continue
            if outcome is not Outcome.HELD:
                self._release(signal_id)
            if outcome is Outcome.ORDERED:
                ordered += 1
        return ordered

    def _release(self, signal_id: str) -> None:
        """Forgets a signal that no longer waits."""
        self._held.pop(signal_id, None)
        self._model_holds.pop(signal_id, None)

    def _worth_asking(self, signal: StrategySignal, away_pct: Decimal, now: datetime) -> bool:
        """False while a signal the model has put on HOLD looks to it as it did then."""
        hold = self._model_holds.get(signal.signal_id or "")
        if hold is None:
            return True
        if (
            now - hold.asked_at >= HOLD_ASK_AGAIN_AFTER
            and hold.away_pct - away_pct >= HOLD_PRICE_STEP_PCT
        ):
            return True
        logger.info(
            f"{signal.symbol} stays on hold, the Oracle is not asked again: the price is "
            f"{away_pct:.2f} % from the closed bar ({hold.away_pct:.2f} % at its HOLD)."
        )
        return False

    def _enter(
        self,
        signal: StrategySignal,
        state: TradingState,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        now: datetime,
    ) -> Outcome:
        """One signal through live price, risk (a first look, when there is an Oracle), Oracle,
        risk and execution. The cheap checks come first: no Oracle call is spent on a signal that
        cannot be traded at a usable price or that risk would refuse."""
        logger.info(f"Processing signal: {signal.symbol} {signal.direction.value}")
        try:
            self.signal_repo.save_signal(signal)
        except Exception as e:
            logger.error(f"Failed to save signal: {e}")

        # The entry is planned around the last trade. The bar close is up to 15 minutes old
        # and only serves as the yardstick for a bad print.
        bar_close = Decimal(str(bars_15m[signal.symbol].iloc[-1]["close"]))
        price = self._usable_price(signal.symbol, bar_close)
        if price is None:
            return Outcome.HELD

        if self.oracle:
            away_pct = _away_pct(price, bar_close)
            if not self._worth_asking(signal, away_pct, now):
                return Outcome.HELD
            # The order is: a cheap look by risk, then the Oracle, then risk again on a fresh
            # snapshot. The model is slow and is not asked about a trade that risk would refuse
            # anyway; and what it sees of the account is what the pre-check saw.
            account, positions, active_orders = self._snapshot(now)
            pre, _ = self.risk_engine.evaluate_signal(
                signal=signal,
                account=account,
                positions=positions,
                active_orders=active_orders,
                current_price=price,
                state=state,
            )
            if not pre.approved:
                # This is the only evaluation the signal gets, so it is the one on record. An
                # approval is not recorded here: the final evaluation below is.
                logger.info(f"Risk refuses {signal.symbol} before the Oracle: {pre.reasoning}")
                self._save_risk_decision(pre)
                return Outcome.DROPPED
            answer = self._ask_oracle(
                signal, state, bars_15m, bars_1h, price, now, account, positions
            )
            if answer.verdict is OracleVerdict.VETO:
                return Outcome.DROPPED
            if answer.verdict is OracleVerdict.HOLD:
                if not answer.failed:  # no answer is not a HOLD of the model: ask on the next tick
                    self._model_holds[signal.signal_id or ""] = ModelHold(now, away_pct)
                return Outcome.HELD
            # The model may have taken ten seconds, and the entry limit sits a tenth of a percent above
            # this price: it is read again. If there is none now, the signal waits like any other; its
            # APPROVE is on record and is not asked for again.
            price = self._usable_price(signal.symbol, bar_close)
            if price is None:
                return Outcome.HELD

        logger.info("Evaluating risk...")
        account, positions, active_orders = self._snapshot(now)
        decision, intent = self.risk_engine.evaluate_signal(
            signal=signal,
            account=account,
            positions=positions,
            active_orders=active_orders,
            current_price=price,
            state=state,
        )
        logger.info(f"Risk decision: {decision.approved} ({decision.reasoning})")
        self._save_risk_decision(decision)
        if not (decision.approved and intent):
            metrics.rejected(decision.reasoning)
            return Outcome.DROPPED

        logger.info(f"Executing order intent for {intent.symbol}...")
        return (
            Outcome.ORDERED if self.execution.submit_order(intent) is not None else Outcome.DROPPED
        )

    def _usable_price(self, symbol: str, bar_close: Decimal) -> Optional[Decimal]:
        """The last trade if an entry can be planned around it, else None. None is not final: a quiet
        symbol prints again in a minute. The signal is tried on the next tick and lapses with its own
        expiry if the price never becomes usable."""
        try:
            live = self.data.fetch_latest_prices([symbol]).get(symbol)
        except Exception as e:
            logger.error(f"Could not fetch a live price for {symbol}: {e}")
            live = None
        try:
            price = check_live_price(
                live,
                reference_close=bar_close,
                now=datetime.now(timezone.utc),
                max_age_seconds=self.settings.live_price_max_age_seconds,
                max_deviation_pct=Decimal(str(self.settings.live_price_max_deviation_pct)),
            )
        except UnusableLivePrice as e:
            logger.warning(f"No entry for {symbol} yet: {e}")
            return None
        logger.info(f"Live price for {symbol}: {price} (last bar close {bar_close})")
        return price

    def _save_risk_decision(self, decision: Any) -> None:
        """Keeps the decision; a failure costs only the record."""
        if self.risk_repo is None:
            return
        try:
            self.risk_repo.save(decision)
        except Exception as e:  # the decision still stands; only its record is missing
            logger.warning(f"Could not save the risk decision: {e}")

    def _ask_oracle(
        self,
        signal: StrategySignal,
        state: TradingState,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        price: Decimal,
        now: datetime,
        account: AccountSnapshot,
        positions: list[PositionSnapshot],
    ) -> OracleDecision:
        """The Oracle's verdict on a signal, told the account as `_enter` has just seen it. A
        provider is meant never to raise; if one does, that is a HOLD marked as a failure, not
        a veto: an Oracle that could not answer has said nothing about the signal."""
        logger.info("Querying Oracle...")
        daily_pnl_pct = None
        if state.daily_start_equity:
            daily_pnl_pct = round(
                float((account.equity - state.daily_start_equity) / state.daily_start_equity * 100),
                3,
            )
        news = self._news_for(signal, now)
        request = build_oracle_request(
            signal,
            bars_15m[signal.symbol],
            bars_1h[signal.symbol],
            self.strategy_config,
            live_price=price,
            news=news or [],
            context={
                "equity": float(account.equity),
                "daily_pnl_pct": daily_pnl_pct,
                "open_positions": len(positions),
                "max_open_positions": self.settings.max_open_positions,
                "stop_loss_pct": self.settings.stop_loss_pct * 100,
                "take_profit_pct": self.settings.take_profit_pct * 100,
            },
        )
        bar_close = Decimal(str(bars_15m[signal.symbol].iloc[-1]["close"]))
        self._journal_facts(request, bar_close, price, now, news_known=news is not None)
        try:
            decision: OracleDecision = self.oracle.evaluate(request)
        except Exception as e:
            decision = OracleDecision(
                signal_id=signal.signal_id or "",
                verdict=OracleVerdict.HOLD,
                reason=f"The Oracle raised: {e}",
                provider=getattr(self.oracle, "name", ""),
                failed=True,
            )
        log = logger.warning if decision.failed else logger.info
        log(
            f"Oracle {decision.provider or '?'} on {signal.symbol}: {decision.verdict.value}"
            f"{' (no answer)' if decision.failed else ''} - {decision.reason}"
        )
        return decision

    def _journal_facts(
        self,
        request: OracleRequest,
        bar_close: Decimal,
        price: Decimal,
        now: datetime,
        *,
        news_known: bool,
    ) -> None:
        """One row of what is true at this question (docs/oracle-provider-task.md, section 5.5),
        written before the answer. A record and never a condition: whatever breaks here, the
        question is still put."""
        if self.audit_repo is None:
            return
        symbol = request.signal.symbol
        events = None
        if self.news is not None:
            try:
                events = events_for(self.news, symbol, now)
            except Exception as e:  # "unknown" in the row, never "clean"
                logger.warning(f"Could not read the event register for {symbol}: {e}")
        try:
            details = facts_of(
                request,
                bar_close=bar_close,
                price=price,
                asked_at=datetime.now(timezone.utc),
                news_known=news_known,
                events=events,
            )
            self.audit_repo.record(FACTS_EVENT, details, when=now)
        except Exception as e:
            logger.warning(f"Could not journal the facts of the question about {symbol}: {e}")

    def _news_for(self, signal: StrategySignal, now: datetime) -> Optional[list[OracleNews]]:
        """The news the Oracle may see about the signal's stock, and a line in the journal of
        which articles it was shown (so that its verdicts can be judged against them later). News
        is a help and never a condition: a cache that cannot be read means no news, not no signal.
        None: there is no cache or it could not be read, so nobody knows whether there is news."""
        if self.news is None:
            return None
        try:
            news = select_news(self.news, signal.symbol, now)
        except Exception as e:
            logger.warning(f"Could not read the news for {signal.symbol}; asking without it: {e}")
            return None
        if news and self.audit_repo is not None:
            try:
                self.audit_repo.record(
                    "oracle_news",
                    {
                        "signal_id": signal.signal_id,
                        "symbol": signal.symbol,
                        "article_ids": [n.article_id for n in news],
                        "newest": max(n.published_at for n in news).isoformat(),
                    },
                    when=now,
                )
            except Exception as e:  # the journal is better with a gap than with no Oracle
                logger.warning(f"Could not journal the news given to the Oracle: {e}")
        return news

    def _snapshot(
        self, now: datetime
    ) -> tuple[AccountSnapshot, list[PositionSnapshot], list[BrokerOrder]]:
        """The account as it is right now. Taken per signal: an order placed for the previous
        signal of this cycle must count towards the limits of the next one."""
        account = self.broker.get_account()
        snapshot = AccountSnapshot(
            equity=_amount(account.equity, "the account's equity"),
            cash=_amount(account.cash, "the account's cash"),
            buying_power=_amount(account.buying_power, "the account's buying power"),
            # Not read: Alpaca stopped sending the day-trade fields on 2026-07-06 (FINRA's
            # intraday-margin change); alpaca-py 0.45 deprecates them and its next release removes
            # them, so reading one would one day break every snapshot. Unknown stays None, not 0.
            day_trade_count=None,
            updated_at=now,
        )
        positions = [
            PositionSnapshot(
                symbol=p.symbol,
                quantity=_amount(p.qty, f"the quantity of {p.symbol}"),
                market_value=_amount(p.market_value, f"the market value of {p.symbol}"),
                average_entry_price=_amount(
                    p.avg_entry_price, f"the average entry price of {p.symbol}"
                ),
                unrealized_pl=_amount(p.unrealized_pl, f"the unrealized P&L of {p.symbol}"),
            )
            for p in self.broker.get_positions()
        ]
        active_orders = [to_broker_order(o) for o in self.broker.get_open_orders()]
        return snapshot, positions, active_orders

    # ------------------------------------------------------------ housekeeping

    def run_housekeeping(self, now: datetime) -> None:
        """What has to happen whether or not anything is traded, and also while trading is
        halted: orders brought up to date from the broker, stale entries cancelled, positions
        without a stop found, fills recorded. A halt stops new entries; it must not stop
        anyone from watching the ones that exist."""
        steps = (
            ("publish account", lambda: self._publish_account(force=False)),
            ("reconcile orders", lambda: self._reconcile(now)),
            ("cancel stale entries", self.execution.check_bounded_entry_expiry),
            ("check protection", self.execution.emergency_check_unprotected_positions),
            ("record fills", lambda: self._record_fills(now)),
            ("publish halt", self._publish_halt),
        )
        for name, step in steps:
            try:
                step()
            except Exception:
                logger.exception(f"Housekeeping step failed: {name}")

    def _publish_halt(self) -> None:
        """Whether trading is halted, for the metrics. Read again on every tick: `resume-entries` and
        `pause-entries` run in a process of their own."""
        state = self.state_repo.get_state()
        metrics.halted(state is not None and state.is_trading_halted)

    def _reconcile(self, now: datetime) -> None:
        """Refreshes our orders from the broker."""
        report = reconcile_orders(self.broker, self.execution, self.order_repo, now)
        if report.failed:
            logger.warning(f"Could not refresh {len(report.failed)} order(s): {report.failed}")
        else:
            metrics.reconciled()

    def _record_fills(self, now: datetime) -> None:
        """Stores the new fills, from the last one on record."""
        after = self._fills_after
        if after is None:
            known = self.order_repo.fills_known_until()
            after = min(now - FILLS_LOOKBACK, known or now)
        _, self._fills_after = record_fills(self.broker, self.order_repo, after)
