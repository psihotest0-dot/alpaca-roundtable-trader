"""The bot's door to Alpaca's trading API; paper accounts only."""

import logging
import datetime
from collections.abc import Sequence
from typing import Any

from alpaca.trading.client import TradingClient

from trading_system.common.alpaca_client import keys_of, with_timeout
from trading_system.common.retry import retry_read_request
from trading_system.config import Settings

logger = logging.getLogger(__name__)

_FILLS_PAGE_SIZE = 100
# Alpaca returns at most 50 orders unless asked for more, and 500 is its maximum
_OPEN_ORDERS_LIMIT = 500
_ORDERS_LIMIT = 500


class AlpacaBroker:
    """Alpaca's trading client with timeouts; reads are tried again, orders are sent once."""

    def __init__(self, settings: Settings) -> None:
        if not settings.is_paper:
            raise ValueError("Live trading is not supported. IS_PAPER must be True.")

        self.settings = settings
        self.client = with_timeout(TradingClient(*keys_of(settings), paper=True))

    @retry_read_request()
    def get_clock(self) -> Any:
        """The market clock: open or closed, and the next change."""
        return self.client.get_clock()

    @retry_read_request()
    def get_account(self) -> Any:
        """The account: equity, cash, buying power."""
        return self.client.get_account()

    @retry_read_request()
    def get_positions(self) -> Any:
        """All open positions."""
        return self.client.get_all_positions()

    @retry_read_request()
    def get_open_orders(self) -> Any:
        """All open orders, legs nested under their parent.

        Without a limit Alpaca returns only 50, so the risk and protection checks would see a
        cut list on a busy account; 500 is the most it gives. A full page is logged, because
        then orders may still be missing."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        req = GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            nested=True,  # includes child orders
            limit=_OPEN_ORDERS_LIMIT,
        )
        orders = self.client.get_orders(filter=req)
        if len(orders) >= _OPEN_ORDERS_LIMIT:
            logger.warning(
                f"Open orders reached the request limit of {_OPEN_ORDERS_LIMIT}; "
                "the list may be incomplete"
            )
        return orders

    @retry_read_request()
    def get_recent_orders_for_symbol(self, symbol: str, limit: int = 50) -> Any:
        """The latest orders of any status for one symbol, legs nested under their parent.

        Unlike get_open_orders this also returns a filled bracket parent, whose stop leg stays
        `held` and is therefore missing from every list of open orders."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        req = GetOrdersRequest(
            status=QueryOrderStatus.ALL, symbols=[symbol], nested=True, limit=limit
        )
        return self.client.get_orders(filter=req)

    @retry_read_request()
    def get_recent_orders_for_symbols(self, symbols: Sequence[str]) -> Any:
        """The same for several symbols in ONE request: the newest 500 orders of them all together, so
        an order that is not among them may still exist (get_recent_orders_for_symbol asks for one)."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        req = GetOrdersRequest(
            status=QueryOrderStatus.ALL, symbols=list(symbols), nested=True, limit=_ORDERS_LIMIT
        )
        return self.client.get_orders(filter=req)

    @retry_read_request()
    def get_orders_since(self, after: datetime.datetime) -> Any:
        """The newest 500 orders of any status submitted after `after`, legs nested under their parent
        (the `held` stop of a filled bracket is among them, as in no list of open orders)."""
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus

        req = GetOrdersRequest(
            status=QueryOrderStatus.ALL, after=after, nested=True, limit=_ORDERS_LIMIT
        )
        return self.client.get_orders(filter=req)

    @retry_read_request()
    def get_fills(self, after: datetime.datetime) -> list[dict[str, Any]]:
        """The executions (fills) since `after`, oldest first, as Alpaca reports them:
        dicts with id, order_id, price, qty, side, symbol, type and transaction_time.

        alpaca-py has no method for GET /account/activities/FILL, hence the raw call."""
        fills: list[dict[str, Any]] = []
        params: dict[str, Any] = {
            "after": after.astimezone(datetime.timezone.utc).isoformat(),
            "direction": "asc",
            "page_size": _FILLS_PAGE_SIZE,
        }
        while True:
            page = self.client.get("/account/activities/FILL", params)
            fills.extend(page)
            if len(page) < _FILLS_PAGE_SIZE:
                return fills
            params["page_token"] = page[-1]["id"]

    @retry_read_request()
    def get_portfolio_history(self, days: int = 30) -> Any:
        """Alpaca's own end-of-day equity of the account for the last `days` days (one point
        per trading day; see observability/equity_check.py for what its stamps mean)."""
        from alpaca.trading.requests import GetPortfolioHistoryRequest

        return self.client.get_portfolio_history(
            GetPortfolioHistoryRequest(period=f"{days}D", timeframe="1D")
        )

    @retry_read_request()
    def get_order_by_id(self, order_id: str) -> Any:
        """One order by Alpaca's id."""
        return self.client.get_order_by_id(order_id=order_id)

    @retry_read_request()
    def get_order_by_client_id(self, client_order_id: str) -> Any:
        """One order by our own id."""
        return self.client.get_order_by_client_id(client_id=client_order_id)

    @retry_read_request()
    def get_asset(self, symbol: str) -> Any:
        """What Alpaca knows of a symbol: tradable, fractionable, the price step."""
        return self.client.get_asset(symbol_or_asset_id=symbol)

    @retry_read_request()
    def get_calendar(
        self, start: "datetime.date | None" = None, end: "datetime.date | None" = None
    ) -> Any:
        """The trading days and their hours between two dates."""
        from alpaca.trading.requests import GetCalendarRequest

        req = GetCalendarRequest(start=start, end=end)
        return self.client.get_calendar(filters=req)

    def submit_order(self, order_data: Any) -> Any:
        """Sends an order to Alpaca."""
        logger.info("Initiating Alpaca order submission")
        result = self.client.submit_order(order_data=order_data)
        logger.info("Successfully completed Alpaca order submission")
        return result

    def cancel_order_by_id(self, order_id: str) -> None:
        """Asks Alpaca to cancel an order."""
        logger.info(f"Initiating Alpaca order cancellation for order_id={order_id}")
        self.client.cancel_order_by_id(order_id=order_id)
        logger.info(f"Successfully completed Alpaca order cancellation for order_id={order_id}")
        return None

    def replace_stop_price(self, order_id: str, stop_price: float) -> Any:
        """Moves a standing stop order to another price without cancelling it: Alpaca puts a new order
        in its place (the old one becomes `replaced`), or refuses and leaves the old one standing."""
        from alpaca.trading.requests import ReplaceOrderRequest

        return self.client.replace_order_by_id(order_id, ReplaceOrderRequest(stop_price=stop_price))
