"""What was true when the Oracle was asked (docs/oracle-provider-task.md, section 5.5; registered
2026-12-22): one `oracle_facts` row in the journal per question, written before the answer is waited
for, so that no answer can colour it.

A record only. Nothing here changes the question, the prompt, the period or an order. The rule the
model is compared with (`oracle/yardstick.py`) and any later rule on the news read these rows, because
the live price of the question is kept nowhere else.
"""

from datetime import datetime
from decimal import Decimal
from typing import Any, Optional, Sequence

from trading_system.oracle.contract import OracleRequest
from trading_system.oracle.events import READER, Event, status_of

FACTS_EVENT = "oracle_facts"


def signed_away_pct(price: Decimal, bar_close: Decimal) -> Optional[float]:
    """How far the live price is from the closed bar, in per cent, with its sign (minus: it fell)."""
    if not bar_close:
        return None
    return round(float((price - bar_close) / bar_close * 100), 4)


def facts_of(
    request: OracleRequest,
    *,
    bar_close: Decimal,
    price: Decimal,
    asked_at: datetime,
    news_known: bool,
    events: Optional[Sequence[Event]],
) -> dict[str, Any]:
    """The journal row of one question. `news_known` false: the store was not read, which is not the
    same as "no news". `events` None: the register could not be read, and its status is "unknown"."""
    signal = request.signal
    return {
        "signal_id": signal.signal_id,
        "symbol": signal.symbol,
        "closed_bar": signal.closed_bar_timestamp.isoformat(),
        "asked_at": asked_at.isoformat(),
        "bar_close": str(bar_close),
        "live_price": str(price),
        "away_pct": signed_away_pct(price, bar_close),
        "volume_ratio": request.volume_ratio,
        "news": len(request.news),  # how many articles the model is shown, zero included
        "news_known": news_known,
        "register": {
            "reader": READER,
            "status": status_of(events).value,
            "events": [event.as_details(asked_at) for event in events or ()],
        },
    }
