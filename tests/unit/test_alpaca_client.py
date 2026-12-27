"""No request to Alpaca may wait for ever (common/alpaca_client.py): alpaca-py sets no timeout."""

import socket
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from alpaca.trading.client import TradingClient
from pydantic import SecretStr

from trading_system.broker.alpaca_broker import AlpacaBroker
from trading_system.common import alpaca_client
from trading_system.common.alpaca_client import _TimeoutAdapter, keys_of, with_timeout
from trading_system.common.retry import is_transient_error
from trading_system.config import Settings
from trading_system.data.alpaca_data import AlpacaData
from trading_system.data.corporate_actions import CorporateActionsFeed
from trading_system.data.crypto import CryptoDailyFeed
from trading_system.data.news import NewsFeed

SETTINGS = Settings(alpaca_api_key="k", alpaca_secret_key="s", _env_file=None)  # type: ignore[call-arg,arg-type]


@pytest.fixture
def silent_server() -> Iterator[str]:
    """Takes a connection and never says a word, like a server behind a line that has died."""
    listener = socket.create_server(("127.0.0.1", 0))
    taken: list[socket.socket] = []
    done = threading.Event()

    def serve() -> None:
        while not done.is_set():
            try:
                taken.append(listener.accept()[0])
            except OSError:
                return

    threading.Thread(target=serve, daemon=True).start()
    yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    done.set()
    listener.close()
    for connection in taken:
        connection.close()


@pytest.mark.parametrize("call", ["read", "order"])
def test_a_server_that_never_answers_ends_in_a_timeout(
    silent_server: str, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    monkeypatch.setattr(alpaca_client, "READ_TIMEOUT", 0.3)
    client = with_timeout(TradingClient("k", "s", paper=True, url_override=silent_server))
    started = time.monotonic()

    with pytest.raises(requests.exceptions.Timeout) as error:
        if call == "read":
            client.get_account()
        else:
            client.post("/orders", {"symbol": "AAPL"})

    assert time.monotonic() - started < 5
    assert is_transient_error(error.value)  # a read is tried again


def test_a_timeout_that_was_asked_for_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    given: list[Any] = []
    monkeypatch.setattr(
        requests.adapters.HTTPAdapter,
        "send",
        lambda self, request, stream, timeout, *rest: given.append(timeout),
    )
    adapter = _TimeoutAdapter()

    adapter.send(requests.PreparedRequest())
    adapter.send(requests.PreparedRequest(), timeout=3)

    assert given == [(alpaca_client.CONNECT_TIMEOUT, alpaca_client.READ_TIMEOUT), 3]


@pytest.mark.parametrize(
    "owner",
    [
        lambda: AlpacaBroker(SETTINGS),
        lambda: AlpacaData(SETTINGS),
        lambda: NewsFeed(SETTINGS),
        lambda: CorporateActionsFeed(SETTINGS),
        CryptoDailyFeed,
    ],
    ids=["broker", "bars and prices", "news", "corporate actions", "crypto"],
)
def test_every_client_of_the_program_has_the_timeout(owner: Any) -> None:
    session = owner().client._session

    assert isinstance(session.get_adapter("https://paper-api.alpaca.markets/v2"), _TimeoutAdapter)


def test_the_keys_are_read_from_a_secret_or_from_plain_text() -> None:
    plain = SimpleNamespace(alpaca_api_key="id", alpaca_secret_key=SecretStr("hidden"))

    assert keys_of(plain) == ("id", "hidden")
