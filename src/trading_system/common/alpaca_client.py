"""What every alpaca-py client of the program needs and the library does not give (2026-12-27).

alpaca-py sends its requests without a timeout: a connection that dies without a word (the PC slept, the
router restarted) leaves the caller waiting for ever, and with it a trading loop that has stops to place.
`with_timeout` gives every request of a client a limit; after it the call fails with
`requests.exceptions.Timeout`, which `common/retry.py` counts as a fault that may pass (reads are tried
again; an order is not, its sender asks Alpaca by our own order id whether it was taken).
"""

from typing import Any, Optional, TypeVar

from pydantic import SecretStr
from requests import PreparedRequest, Response
from requests.adapters import HTTPAdapter

# Seconds to connect, and seconds of silence while waiting for the answer. The longest silence of a
# healthy call is a page of 10,000 bars being put together, a few seconds.
CONNECT_TIMEOUT = 10.0
READ_TIMEOUT = 30.0

C = TypeVar("C")


class _TimeoutAdapter(HTTPAdapter):
    """The transport of a session, with a timeout for the requests that were given none."""

    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> Response:
        """Sends the request, with our limits when the caller set none."""
        limit = (CONNECT_TIMEOUT, READ_TIMEOUT) if timeout is None else timeout
        return super().send(request, stream, limit, verify, cert, proxies)


def with_timeout(client: C) -> C:
    """The same alpaca-py client, whose requests cannot wait for ever."""
    session: Any = getattr(client, "_session")
    for scheme in ("https://", "http://"):
        session.mount(scheme, _TimeoutAdapter())
    return client


def reveal(key: Any) -> Optional[str]:
    """The text of a key that the settings keep as a secret."""
    return key.get_secret_value() if isinstance(key, SecretStr) else key


def keys_of(settings: Any) -> tuple[Optional[str], Optional[str]]:
    """The account's key id and secret, the first two arguments of every alpaca-py client."""
    return reveal(settings.alpaca_api_key), reveal(settings.alpaca_secret_key)
