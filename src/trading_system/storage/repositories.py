"""Repositories over the SQLAlchemy models.

Every public method runs in its own short transaction: it opens a session, does
its work, commits, and closes the session, even when it fails. Nothing here keeps
a session (and with it a SQLite write lock) open between calls, so a halt or an
order record is durable the moment the method returns, and one failed write can
never leave a half-broken session behind for the next caller.
"""

import json
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional, Sequence, cast

import pandas as pd
from sqlalchemy import Float, delete, func, insert, select
from sqlalchemy import cast as sql_cast
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from trading_system.common.times import aware, to_utc
from ..data.bars import normalize_bars
from ..domain.enums import OracleVerdict, OrderSide, OrderStatus, OrderType
from ..domain.models import (
    BrokerOrder,
    OracleDecision,
    OrderIntent,
    RiskDecision,
    StrategySignal,
    TradingState,
)
from .models import (
    AuditEventModel,
    BrokerOrderModel,
    FillModel,
    MarketBarModel,
    OracleDecisionModel,
    OrderIntentModel,
    RiskDecisionModel,
    RuntimeStateModel,
    StrategySignalModel,
)

SessionFactory = sessionmaker[Session]

# runtime_state is a singleton table: the one row has this id.
_STATE_ROW_ID = 1

# An order in one of these statuses will not change any more.
_FINAL_STATUSES = (
    OrderStatus.FILLED,
    OrderStatus.CANCELED,
    OrderStatus.REJECTED,
    OrderStatus.EXPIRED,
)


class SignalRepository:
    """Keeps the signals, once each."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def save_signal(self, signal: StrategySignal) -> bool:
        """Saves a signal. Returns True if saved, False if it already exists (duplicate)."""
        model = StrategySignalModel(
            signal_id=signal.signal_id,
            version=signal.version,
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            closed_bar_timestamp=signal.closed_bar_timestamp,
            direction=signal.direction,
            confidence=signal.confidence,
        )
        try:
            with self._session_factory.begin() as session:
                session.add(model)
        except IntegrityError:
            return False
        return True


class RiskDecisionRepository:
    """Why a signal was traded or not. The decision is the only place that says it: the log
    says it once and rotates away."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def save(self, decision: RiskDecision) -> None:
        """Needs the signal to be saved first (the table points at it)."""
        with self._session_factory.begin() as session:
            session.add(
                RiskDecisionModel(
                    signal_id=decision.signal_id,
                    approved=decision.approved,
                    reasoning=decision.reasoning,
                    suggested_quantity=decision.suggested_quantity,
                    suggested_limit_price=decision.suggested_limit_price,
                    decision_timestamp=decision.decision_timestamp,
                )
            )


class AuditRepository:
    """A journal of what the system did, one JSON object per event. Small and append-only: the
    reports read it, and the metrics take the account's highest equity from it."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def record(
        self, event_type: str, details: dict[str, Any], *, when: Optional[datetime] = None
    ) -> None:
        """Writes one event to the journal."""
        with self._session_factory.begin() as session:
            session.add(
                AuditEventModel(
                    event_type=event_type,
                    details=json.dumps(details, default=str, sort_keys=True),
                    timestamp=when or datetime.now(timezone.utc),
                )
            )

    def events(
        self, event_type: str, start: datetime, end: datetime
    ) -> list[tuple[datetime, dict[str, Any]]]:
        """(when, details) of the events of a type in [start, end), oldest first."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(AuditEventModel)
                .where(
                    AuditEventModel.event_type == event_type,
                    # The stubs type a comparison on this old-style Column as a bool.
                    AuditEventModel.timestamp >= start,  # type: ignore[arg-type]
                    AuditEventModel.timestamp < end,  # type: ignore[arg-type]
                )
                .order_by(AuditEventModel.id)
            ).all()
            return [(to_utc(cast(datetime, r.timestamp)), json.loads(str(r.details))) for r in rows]

    def highest(self, event_type: str, field: str) -> Optional[float]:
        """The largest number `field` has had in the details of the events of a type (it may be kept
        as text), or None if no event has one."""
        number = sql_cast(func.json_extract(AuditEventModel.details, f"$.{field}"), Float)
        with self._session_factory() as session:
            found = session.scalar(
                select(func.max(number)).where(AuditEventModel.event_type == event_type)
            )
        return None if found is None else float(found)


class OrderRepository:
    """Keeps the order intents, the orders and their fills."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def save_intent(self, intent: OrderIntent) -> int:
        """Saves an order intent and returns its id."""
        model = OrderIntentModel(
            signal_id=intent.signal_id,
            symbol=intent.symbol,
            side=intent.side,
            type=intent.type,
            quantity=intent.quantity,
            limit_price=intent.limit_price,
            stop_price=intent.stop_price,
            take_profit_price=intent.take_profit_price,
            intent_timestamp=intent.intent_timestamp,
        )
        with self._session_factory.begin() as session:
            session.add(model)
            session.flush()
            return int(cast(int, model.id))

    def save_broker_order(self, order: BrokerOrder) -> None:
        """Inserts the order, or updates it when this client_order_id is already stored.

        That is how the in-flight placeholder (no broker id yet) turns into the
        confirmed order without creating a second row."""
        model = BrokerOrderModel(
            broker_id=order.broker_id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            type=order.type,
            status=order.status,
            quantity=order.quantity,
            filled_quantity=order.filled_quantity,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            created_at=order.created_at,
            updated_at=order.updated_at,
        )
        with self._session_factory.begin() as session:
            session.merge(model)

    def list_unsettled_orders(self) -> list[BrokerOrder]:
        """Orders that may still change at the broker: every status but the final ones."""
        with self._session_factory() as session:
            rows = (
                session.query(BrokerOrderModel)
                .filter(BrokerOrderModel.status.notin_(_FINAL_STATUSES))
                .order_by(BrokerOrderModel.created_at)
                .all()
            )
            return [
                BrokerOrder(
                    client_order_id=cast(str, row.client_order_id),
                    broker_id=cast(Optional[str], row.broker_id),
                    symbol=cast(str, row.symbol),
                    side=cast(OrderSide, row.side),
                    type=cast(OrderType, row.type),
                    status=cast(OrderStatus, row.status),
                    quantity=cast(Decimal, row.quantity),
                    filled_quantity=cast(Decimal, row.filled_quantity),
                    limit_price=cast(Optional[Decimal], row.limit_price),
                    stop_price=cast(Optional[Decimal], row.stop_price),
                    created_at=cast(datetime, row.created_at),
                    updated_at=cast(datetime, row.updated_at),
                )
                for row in rows
            ]

    def save_fill(
        self,
        broker_order_id: str,
        execution_id: str,
        price: float,
        quantity: float,
        timestamp: datetime,
    ) -> bool:
        """Saves a fill. Returns True if saved, False if it already exists."""
        model = FillModel(
            broker_order_id=broker_order_id,
            broker_execution_id=execution_id,
            price=price,
            quantity=quantity,
            timestamp=timestamp,
        )
        try:
            with self._session_factory.begin() as session:
                session.add(model)
        except IntegrityError:
            return False
        return True

    def fills_known_until(self) -> Optional[datetime]:
        """Up to when the record of the executions is complete, as far as the record itself can tell: the
        newest stored fill, or before the first one the oldest order that was really sent. None: no order
        ever went to a broker, so no fill can be missing."""
        with self._session_factory() as session:
            newest: Optional[datetime] = session.scalar(select(func.max(FillModel.timestamp)))
            if newest is None:
                newest = session.scalar(
                    select(func.min(BrokerOrderModel.created_at)).where(
                        BrokerOrderModel.broker_id.is_not(None),
                        BrokerOrderModel.broker_id.not_like("dry_run_%"),
                    )
                )
        return None if newest is None else aware(newest)


class OracleDecisionRepository:
    """What the Oracle said, answer by answer."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def save(self, decision: OracleDecision) -> None:
        """Keeps one answer."""
        model = OracleDecisionModel(
            signal_id=decision.signal_id,
            verdict=decision.verdict,
            reasoning=decision.reason,
            confidence=decision.confidence,
            provider=decision.provider,
            failed=decision.failed,
            decision_timestamp=decision.decision_timestamp,
            mode=decision.mode,
            error_kind=decision.error_kind,
            request_id=decision.request_id,
            model=decision.model,
            prompt_version=decision.prompt_version,
        )
        with self._session_factory.begin() as session:
            session.add(model)

    def final_decision_for(self, signal_id: str) -> Optional[OracleDecision]:
        """The latest APPROVE or VETO for the signal. A HOLD, and an answer that never came,
        are not decisions and are never returned."""
        with self._session_factory() as session:
            row = (
                session.query(OracleDecisionModel)
                .filter(
                    OracleDecisionModel.signal_id == signal_id,
                    OracleDecisionModel.failed.is_(False),
                    OracleDecisionModel.verdict.in_((OracleVerdict.APPROVE, OracleVerdict.VETO)),
                )
                .order_by(OracleDecisionModel.id.desc())
                .first()
            )
            return None if row is None else self._decision(row)

    def replay_export(self) -> dict[str, dict[str, Any]]:
        """One entry per signal the Oracle was asked about, for the backtest's `--replay-oracle`:
        its final decision, or, if it never made one (HOLD until the signal lapsed, or no answer),
        the latest answer.

        `approved` is what happened to the signal. Where the verdict counted (active mode, or
        rows from before there was a mode) a signal without a final word was not traded:
        `approved` false. In shadow mode the loop traded every signal whatever the model said,
        so one without a final word (HOLD, or no answer because the backend was down) is
        `approved` true: an outage is not a veto, and must not be played as one."""
        with self._session_factory() as session:
            rows = session.query(OracleDecisionModel).order_by(OracleDecisionModel.id).all()
            latest: dict[str, OracleDecision] = {}
            for row in rows:
                decision = self._decision(row)
                held_before = latest.get(decision.signal_id)
                is_final = decision.verdict is not OracleVerdict.HOLD
                if is_final or held_before is None or held_before.verdict is OracleVerdict.HOLD:
                    latest[decision.signal_id] = decision
        return {
            signal_id: {
                "approved": d.approved or (d.mode == "shadow" and d.verdict is OracleVerdict.HOLD),
                "verdict": d.verdict.value,
                "final": d.verdict is not OracleVerdict.HOLD,
                "reason": d.reason,
                "provider": d.provider,
                "decided_at": d.decision_timestamp.isoformat(),
                # For telling a model's answer from an outage when the file is judged: in
                # shadow mode a "failed" row is no evidence about the model, not a veto.
                "mode": d.mode,
                "failed": d.failed,
                "model": d.model,
                "prompt_version": d.prompt_version,
            }
            for signal_id, d in latest.items()
        }

    @staticmethod
    def _decision(row: OracleDecisionModel) -> OracleDecision:
        """The row as a decision, its time in UTC."""
        moment = cast(datetime, row.decision_timestamp)
        if moment.tzinfo is None:  # SQLite hands back naive datetimes; they were stored as UTC
            moment = moment.replace(tzinfo=timezone.utc)
        return OracleDecision(
            signal_id=cast(str, row.signal_id),
            verdict=cast(OracleVerdict, row.verdict),
            reason=cast(str, row.reasoning),
            confidence=cast(Optional[float], row.confidence),
            provider=cast(str, row.provider),
            failed=cast(bool, row.failed),
            decision_timestamp=moment,
            mode=cast(str, row.mode or ""),
            error_kind=cast(Optional[str], row.error_kind),
            request_id=cast(Optional[str], row.request_id),
            model=cast(Optional[str], row.model),
            prompt_version=cast(Optional[str], row.prompt_version),
        )


class MarketBarRepository:
    """Closed candles by symbol and timeframe (Phase 3.2). Frames go in and come out in the
    canonical shape of data.bars, so the strategy and the backtest read them like any other
    bars. Times are stored as UTC."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def replace(
        self,
        symbol: str,
        timeframe: str,
        bars: pd.DataFrame,
        *,
        adjustment: str,
        fetched_at: datetime,
        everything: bool = False,
    ) -> int:
        """Stores the bars, replacing what is stored for the same instants (a bar that was
        corrected later wins). With `everything` all stored rows of the symbol and timeframe
        go first, in the same transaction: the history is replaced, not extended. Returns the
        number of rows written."""
        frame = normalize_bars(bars)
        rows = [
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "bar_start": moment.to_pydatetime(),
                "open": float(o),
                "high": float(h),
                "low": float(low),
                "close": float(c),
                "volume": float(v),
                "vwap": _optional(vwap),
                "trade_count": _optional_int(tc),
                "adjustment": adjustment,
                "fetched_at": to_utc(fetched_at),
            }
            for moment, o, h, low, c, v, vwap, tc in zip(
                frame.index,
                *(frame[name] for name in ("open", "high", "low", "close", "volume")),
                frame["vwap"] if "vwap" in frame else [None] * len(frame),
                frame["trade_count"] if "trade_count" in frame else [None] * len(frame),
            )
        ]
        with self._session_factory.begin() as session:
            same_series = (
                MarketBarModel.symbol == symbol,
                MarketBarModel.timeframe == timeframe,
            )
            if everything:
                session.execute(delete(MarketBarModel).where(*same_series))
            elif rows:
                session.execute(
                    delete(MarketBarModel).where(
                        *same_series,
                        MarketBarModel.bar_start >= rows[0]["bar_start"],
                        MarketBarModel.bar_start <= rows[-1]["bar_start"],
                    )
                )
            if rows:
                session.execute(insert(MarketBarModel), rows)
        return len(rows)

    def load(
        self,
        symbols: Sequence[str],
        timeframe: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> dict[str, pd.DataFrame]:
        """The stored bars of each symbol that has any, from `start` (inclusive) to `end`
        (exclusive); either may be left open."""
        query: Any = select(
            MarketBarModel.symbol,
            MarketBarModel.bar_start,
            MarketBarModel.open,
            MarketBarModel.high,
            MarketBarModel.low,
            MarketBarModel.close,
            MarketBarModel.volume,
            MarketBarModel.vwap,
            MarketBarModel.trade_count,
        ).where(MarketBarModel.symbol.in_(list(symbols)), MarketBarModel.timeframe == timeframe)
        if start is not None:
            query = query.where(MarketBarModel.bar_start >= to_utc(start))
        if end is not None:
            query = query.where(MarketBarModel.bar_start < to_utc(end))
        with self._session_factory() as session:
            rows = session.execute(query.order_by(MarketBarModel.bar_start)).all()
        if not rows:
            return {}

        frame = pd.DataFrame(rows, columns=list(rows[0]._fields))
        frame["bar_start"] = pd.to_datetime(frame["bar_start"], utc=True)  # SQLite: naive UTC
        return {
            str(symbol): normalize_bars(part.drop(columns="symbol").set_index("bar_start"))
            for symbol, part in frame.groupby("symbol")
        }

    def delete_before(self, moment: datetime) -> int:
        """Deletes the bars of every symbol and timeframe that start before `moment`; returns how many.
        Only for a store that is a cache of the live loop (data/live_bars.py): the bars of the
        observation store are what the registered experiments are judged on."""
        with self._session_factory.begin() as session:
            done = session.execute(
                delete(MarketBarModel).where(
                    MarketBarModel.bar_start < to_utc(moment)  # type: ignore[arg-type]
                )
            )
            return int(cast(Any, done).rowcount)

    def span(self, symbol: str, timeframe: str) -> Optional[tuple[datetime, datetime]]:
        """The first and the last stored bar start, or None if nothing is stored."""
        first: Optional[datetime]
        last: Optional[datetime]
        with self._session_factory() as session:
            first, last = session.execute(
                select(
                    func.min(MarketBarModel.bar_start), func.max(MarketBarModel.bar_start)
                ).where(MarketBarModel.symbol == symbol, MarketBarModel.timeframe == timeframe)
            ).one()
        if first is None or last is None:
            return None
        return aware(first), aware(last)

    def has_other_adjustment(self, symbol: str, timeframe: str, adjustment: str) -> bool:
        """True if any stored bar of the series was downloaded on another price basis."""
        with self._session_factory() as session:
            return (
                session.execute(
                    select(MarketBarModel.bar_start)
                    .where(
                        MarketBarModel.symbol == symbol,
                        MarketBarModel.timeframe == timeframe,
                        MarketBarModel.adjustment != adjustment,
                    )
                    .limit(1)
                ).first()
                is not None
            )


def _optional(value: Any) -> Optional[float]:
    """A missing value in a data frame is NaN (or None); the database wants NULL."""
    return None if value is None or pd.isna(value) else float(value)


def _optional_int(value: Any) -> Optional[int]:
    """The value as a whole number, or None."""
    number = _optional(value)
    return None if number is None else int(number)


class StateRepository:
    """Keeps the one row of runtime state."""

    def __init__(self, session_factory: SessionFactory):
        self._session_factory = session_factory

    def get_state(self) -> TradingState:
        """Returns the runtime state, creating the default row on the very first call."""
        state = self._read()
        if state is not None:
            return state

        # First run. The row is created in its own transaction, and a concurrent
        # creator (another process) is not an error: whoever lost the race re-reads.
        try:
            with self._session_factory.begin() as session:
                session.add(RuntimeStateModel(id=_STATE_ROW_ID))
        except IntegrityError:
            pass
        state = self._read()
        if state is None:  # pragma: no cover - the row exists or the insert above raised
            raise RuntimeError("runtime_state row could not be created")
        return state

    def save_state(self, state: TradingState) -> None:
        """Writes the state over the old one."""
        with self._session_factory.begin() as session:
            model = session.get(RuntimeStateModel, _STATE_ROW_ID)
            if model is None:
                model = RuntimeStateModel(id=_STATE_ROW_ID)
                session.add(model)

            model.is_trading_halted = state.is_trading_halted  # type: ignore
            model.halt_reason = state.halt_reason  # type: ignore
            model.daily_start_equity = state.daily_start_equity  # type: ignore
            model.daily_equity_date = state.daily_equity_date  # type: ignore

    def save_daily_start_equity(self, equity: Decimal, equity_date: datetime) -> None:
        """Records the start-of-day equity and its trading day, touching nothing else.

        A full save_state() writes every column from a possibly stale copy. If the
        orchestrator did that while `pause-entries` ran in another process, the halt
        could be overwritten with "not halted". These two columns are all this updates."""
        with self._session_factory.begin() as session:
            model = session.get(RuntimeStateModel, _STATE_ROW_ID)
            if model is None:
                model = RuntimeStateModel(id=_STATE_ROW_ID)
                session.add(model)
            model.daily_start_equity = equity  # type: ignore
            model.daily_equity_date = equity_date  # type: ignore

    def _read(self) -> Optional[TradingState]:
        """The state, or None before the first run."""
        with self._session_factory.begin() as session:
            model = session.get(RuntimeStateModel, _STATE_ROW_ID)
            if model is None:
                return None
            # Build the domain object while the session is still open: after commit
            # the model's attributes are expired and the model is detached.
            return TradingState(
                is_trading_halted=bool(model.is_trading_halted),
                halt_reason=str(model.halt_reason) if model.halt_reason else None,
                daily_start_equity=cast(Optional[Decimal], model.daily_start_equity),
                daily_equity_date=cast(Optional[datetime], model.daily_equity_date),
                last_updated=cast(datetime, model.last_updated),
            )
