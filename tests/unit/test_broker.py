from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from alpaca.trading.enums import QueryOrderStatus

from trading_system.broker.alpaca_broker import AlpacaBroker
from trading_system.config import Settings


@pytest.fixture
def settings():
    return Settings(alpaca_api_key="test_key", alpaca_secret_key="test_secret", is_paper=True)


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_broker_init(mock_client, settings):
    _ = AlpacaBroker(settings)
    mock_client.assert_called_once_with("test_key", "test_secret", paper=True)


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_broker_live_trading_prevented(mock_client):
    settings = Settings(alpaca_api_key="test_key", alpaca_secret_key="test_secret", is_paper=True)
    settings.is_paper = False  # Pydantic settings block this on init, but simulating just in case
    with pytest.raises(ValueError, match="Live trading is not supported"):
        AlpacaBroker(settings)


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_account(mock_client, settings):
    mock_instance = mock_client.return_value
    mock_instance.get_account.return_value = {"id": "123"}
    broker = AlpacaBroker(settings)

    assert broker.get_account() == {"id": "123"}
    mock_instance.get_account.assert_called_once()


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_open_orders(mock_client, settings):
    mock_instance = mock_client.return_value
    mock_instance.get_orders.return_value = [{"id": "order1"}]
    broker = AlpacaBroker(settings)

    orders = broker.get_open_orders()
    assert orders == [{"id": "order1"}]

    # Check that it asks for open and nested
    call_args = mock_instance.get_orders.call_args
    req = call_args.kwargs["filter"]
    assert req.status == QueryOrderStatus.OPEN
    assert req.nested is True
    # Alpaca's default is 50 orders: the checks must not work from a cut list
    assert req.limit == 500


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_open_orders_warns_when_the_limit_is_reached(mock_client, settings, caplog):
    mock_client.return_value.get_orders.return_value = [{"id": str(i)} for i in range(500)]
    broker = AlpacaBroker(settings)

    with caplog.at_level("WARNING", logger="trading_system.broker.alpaca_broker"):
        orders = broker.get_open_orders()

    assert len(orders) == 500
    assert "request limit of 500" in caplog.text


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_open_orders_is_quiet_below_the_limit(mock_client, settings, caplog):
    mock_client.return_value.get_orders.return_value = [{"id": str(i)} for i in range(499)]
    broker = AlpacaBroker(settings)

    with caplog.at_level("WARNING", logger="trading_system.broker.alpaca_broker"):
        broker.get_open_orders()

    assert "request limit" not in caplog.text


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_the_lists_of_orders_ask_for_every_status_nested_and_for_the_most_alpaca_gives(
    mock_client, settings
):
    get_orders = mock_client.return_value.get_orders
    broker = AlpacaBroker(settings)
    after = datetime(2026, 12, 1, tzinfo=timezone.utc)

    broker.get_orders_since(after)
    broker.get_recent_orders_for_symbols(["KO", "PG"])

    since, of_symbols = (call.kwargs["filter"] for call in get_orders.call_args_list)
    assert since.after == after and of_symbols.symbols == ["KO", "PG"]
    for request in (since, of_symbols):
        assert (request.status, request.nested, request.limit) == (QueryOrderStatus.ALL, True, 500)


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_portfolio_history_asks_for_daily_points_over_the_days_given(mock_client, settings):
    mock_instance = mock_client.return_value
    broker = AlpacaBroker(settings)

    broker.get_portfolio_history(14)

    request = mock_instance.get_portfolio_history.call_args.args[0]
    assert request.period == "14D"
    assert request.timeframe == "1D"


@patch("trading_system.broker.alpaca_broker.TradingClient")
def test_get_clock(mock_client, settings):
    mock_instance = mock_client.return_value
    mock_instance.get_clock.return_value = {"is_open": True}
    broker = AlpacaBroker(settings)

    assert broker.get_clock() == {"is_open": True}
