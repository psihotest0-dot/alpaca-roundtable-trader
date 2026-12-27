"""Small pieces of text that several modules write or read in the same way."""

import math
from typing import Any


def enum_text(value: Any) -> str:
    """ "filled" for alpaca-py's OrderStatus.FILLED as well as for "filled" or "FILLED"."""
    return str(getattr(value, "value", value)).lower()


def percent(value: float, digits: int = 2) -> str:
    """A share as a signed percentage; "n/a" when it could not be computed."""
    return "n/a" if not math.isfinite(value) else f"{value * 100:+.{digits}f}%"


def t_text(value: float) -> str:
    """A t statistic; "n/a" when it could not be computed."""
    return "n/a" if not math.isfinite(value) else f"{value:.1f}"
