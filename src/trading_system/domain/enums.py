"""The fixed words of the domain: directions, order sides, types and states, the Oracle's
answers."""

from enum import Enum


class SignalDirection(str, Enum):
    """What a signal wants; risk lets only LONG through."""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class OracleVerdict(str, Enum):
    """The only three things the Oracle can say about a signal."""

    APPROVE = "APPROVE"  # yes: the signal may go on to risk
    VETO = "VETO"  # no, and final for this signal
    HOLD = "HOLD"  # not now: ask again if the price comes back (runtime/cycle.py)


class OrderSide(str, Enum):
    """Buy or sell."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """The kinds of order."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"
    TRAILING_STOP = "TRAILING_STOP"


class OrderStatus(str, Enum):
    """The life of an order, from before it is sent to its end."""

    CREATED = "CREATED"
    RISK_APPROVED = "RISK_APPROVED"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    UNKNOWN_REQUIRES_RECONCILIATION = "UNKNOWN_REQUIRES_RECONCILIATION"
