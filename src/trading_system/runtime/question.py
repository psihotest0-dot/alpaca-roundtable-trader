"""The question half of the live cycle, for a loop that places its orders some other way.

The fractional paper trial (docs/fractional-paper-trial.md, section 7) asks the Oracle about its signals
exactly as `run --paper` does: the same facts, the same news, the same journal rows, the same rule on
when a HOLD is worth asking about again. So it uses the same code, as the observer does: a `TradingCycle`
built without a risk engine and without an execution engine, the two things an order would need.
"""

import logging
from datetime import datetime
from decimal import Decimal
from typing import Any, Optional

import pandas as pd

from trading_system.domain.enums import OracleVerdict
from trading_system.domain.models import (
    AccountSnapshot,
    OracleDecision,
    StrategySignal,
    TradingState,
)
from trading_system.runtime.cycle import EntriesReport, ModelHold, TradingCycle, _away_pct
from trading_system.strategy.config import StrategyConfig

logger = logging.getLogger(__name__)


class SignalQuestion(TradingCycle):
    """Asks the Oracle about a signal by the live loop's rules, for a loop of another kind."""

    def __init__(
        self,
        *,
        settings: Any,
        oracle: Any,
        signal_repo: Any,
        audit_repo: Any,
        strategy_config: StrategyConfig,
        news: Any = None,
    ) -> None:
        if oracle is None:
            raise ValueError("There is nobody to ask: the Oracle is switched off.")
        super().__init__(
            settings=settings,
            broker=None,  # it reads no account: the caller says what the account looks like
            data=None,
            risk_engine=None,  # no order can be sized ...
            execution=None,  # ... or sent
            signal_repo=signal_repo,
            order_repo=None,
            state_repo=None,
            strategy_config=strategy_config,
            oracle=oracle,
            audit_repo=audit_repo,
            news=news,
        )

    def put(
        self,
        signal: StrategySignal,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        price: Decimal,
        now: datetime,
        *,
        equity: Decimal,
        day_start_equity: Optional[Decimal],
        positions: list[Any],
    ) -> Optional[OracleDecision]:
        """The model's word on the signal, or None: it has put the signal on HOLD and nothing it could
        see has changed since, so it is not asked again now."""
        away_pct = _away_pct(price, Decimal(str(bars_15m[signal.symbol].iloc[-1]["close"])))
        if not self._worth_asking(signal, away_pct, now):
            return None
        try:
            self.signal_repo.save_signal(signal)  # the recorded answer refers to it
        except Exception as e:
            logger.error(f"Failed to save signal: {e}")
        answer = self._ask_oracle(
            signal,
            TradingState(daily_start_equity=day_start_equity),
            bars_15m,
            bars_1h,
            price,
            now,
            AccountSnapshot(equity=equity, cash=equity, buying_power=equity, updated_at=now),
            positions,
        )
        if answer.verdict is OracleVerdict.HOLD and not answer.failed:
            self._model_holds[signal.signal_id or ""] = ModelHold(now, away_pct)
        return answer

    def forget(self, signal_id: str) -> None:
        """The signal is finished: bought, vetoed, refused or expired."""
        self._release(signal_id)

    # It is never run as a loop.

    def run_entries(self, now: datetime, expected_bar_start: datetime) -> EntriesReport:
        """Not supported: this class only asks."""
        raise NotImplementedError("SignalQuestion only asks; it looks for no entries.")

    def run_housekeeping(self, now: datetime) -> None:
        """Not supported: this class only asks."""
        raise NotImplementedError("SignalQuestion only asks; it keeps no positions.")
