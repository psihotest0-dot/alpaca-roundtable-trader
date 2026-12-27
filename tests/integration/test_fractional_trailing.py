"""The trailing stop without a target of the fractional trial (docs/fractional-paper-trial.md, section 7):
the loop raises the standing stop after the highest price, never lowers it, and is never without one."""

import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderStatus

from tests.integration.test_fractional_cycle import (
    NOW,
    REFUSED,
    THROUGH,
    SecondAccount,
    _entries,
    _events,
)
from tests.integration.test_fractional_cycle import make_cycle as make_cycle  # a fixture
from trading_system.broker.alpaca_broker import AlpacaBroker
from trading_system.fractional.report import build, format_report
from trading_system.storage.repositories import AuditRepository

MINUTE = timedelta(minutes=1)


class Trailing:
    """One AAPL position bought at 100 dollars, looked at once a minute."""

    def __init__(self, setup: Any) -> None:
        self.setup, self.cycle, self.broker = setup, setup.cycle, setup.broker
        self.now: datetime = NOW

    def look(self, *prices: Any, after: timedelta = MINUTE) -> None:
        for price in prices:
            self.now += after
            self.broker.set_price("AAPL", price)
            self.cycle.run_housekeeping(self.now)

    @property
    def stop(self) -> Decimal:
        (order,) = self.broker.stops("AAPL")
        return Decimal(str(order.stop_price))


@pytest.fixture
def held(make_cycle: Any) -> Any:
    def _make(broker: SecondAccount | None = None, **options: Any) -> Trailing:
        setup = make_cycle(watchlist="AAPL", broker=broker, fractional_exit="trailing", **options)
        if broker is None:
            setup.broker.add_position("AAPL", "0.2", "100")
        return Trailing(setup)

    return _make


def test_the_stop_starts_under_the_entry_and_follows_the_price_up_past_the_old_target(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.look("100")
    assert t.stop == Decimal("96")

    t.look("103", "103")
    assert t.stop == Decimal("98.88")
    t.look("107", "108")  # over +5 %: the first run would have sold

    assert t.stop == Decimal("102.72")  # 4 % under 107, the price two looks have seen
    assert _events(session_factory, "fractional_target_sold") == []
    assert t.broker.cancelled == []  # never cancelled, so never without a stop
    assert [type(r).__name__ for r in t.broker.requests] == ["StopOrderRequest"]
    raises = _events(session_factory, "fractional_stop_raised")
    assert [(r["from_stop"], r["stop_price"]) for r in raises] == [
        ("96.0", "98.88"),
        ("98.88", "102.72"),
    ]
    assert Decimal(raises[-1]["peak"]) == 107 and raises[-1]["quantity"] == "0.2"


def test_the_stop_never_falls(held: Any) -> None:
    t = held()
    t.look("100", "110", "110")
    assert t.stop == Decimal("105.6")

    t.look("108", "106", "105.7", "107")

    assert t.stop == Decimal("105.6") and len(t.broker.replacements) == 1


def test_a_price_seen_only_once_does_not_move_the_stop(held: Any) -> None:
    t = held()
    t.look("100", "150", "101")

    assert t.stop == Decimal("96.96")  # after 101, not after a bad print of 150


def test_two_looks_within_the_same_half_minute_are_one(held: Any) -> None:
    t = held()
    t.look("100")
    t.look("150", after=MINUTE)
    t.look("150", after=timedelta(seconds=5))  # an entry in another stock looks at everything again
    assert t.stop == Decimal("96")

    t.look("102", after=timedelta(seconds=30))
    assert t.stop == Decimal("97.92")


@pytest.mark.parametrize(("price", "stop"), [("100.4", "96"), ("100.6", "96.57")])
def test_the_stop_moves_only_by_half_a_percent_or_more(held: Any, price: str, stop: str) -> None:
    t = held()
    t.look("100", price, price)

    assert t.stop == Decimal(stop)


def test_an_entry_that_got_no_answer_does_not_take_over_the_peak_of_an_older_position(
    held: Any, session_factory: Any
) -> None:
    """The stop would go on far above the market, and the new position would be sold at once."""
    t = held()
    t.look("100", "120", "120")  # the older position: its peak is 20 % over its entry
    journal = AuditRepository(session_factory)
    journal.record(
        "fractional_entry_unanswered", {"symbol": "AAPL"}, when=t.now + timedelta(hours=1)
    )
    again = held(SecondAccount())  # the loop started anew, with a new position it never saw filled
    again.broker.add_position("AAPL", "0.2", "130")

    again.cycle.run_housekeeping(t.now + timedelta(hours=2))

    assert again.stop == Decimal("124.8")  # 4 % under its own entry
    assert _events(session_factory, "fractional_stop_sold") == []


def test_with_the_market_closed_nothing_moves_and_the_new_stop_of_the_night_is_under_the_peak(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.look("100", "110", "110", "110.3", "110.3")
    assert t.stop == Decimal("105.6")  # 110.3 is under half a percent more
    t.broker.market_open = False
    t.broker.expire_day_orders()

    t.look("120", "120", "120")

    assert t.stop == Decimal("105.88")  # 4 % under 110.3
    (_, night) = _events(session_factory, "fractional_stop_placed")
    assert night["market_open"] is False and Decimal(night["peak"]) == Decimal("110.3")
    t.broker.market_open = True
    t.look("116")  # the first look of the day: 120 was seen only while the market was closed
    assert t.stop == Decimal("105.88")


def test_the_peak_survives_a_restart(held: Any, make_cycle: Any) -> None:
    t = held()
    t.look("100", "110", "110")
    t.broker.expire_day_orders()

    after = held(t.broker)
    after.now = t.now
    after.look("107")

    assert after.stop == Decimal("105.6")


def test_a_second_position_in_the_stock_starts_from_its_own_entry(
    held: Any, session_factory: Any
) -> None:
    broker = SecondAccount()
    broker.fill_entries = True
    t = held(broker)
    broker.add_position("AAPL", "0.2", "100")
    t.now = NOW - timedelta(hours=1)
    t.look("100", "150", "150")
    broker.positions.clear()
    broker.expire_day_orders()

    assert _entries(t.setup).submitted == 1

    limit = Decimal(str(broker.positions["AAPL"].avg_entry_price))
    assert limit * Decimal("0.959") < t.stop <= limit * Decimal("0.96")
    broker.expire_day_orders()
    restarted = held(broker)  # the peak read from the journal is this position's too
    restarted.cycle.run_housekeeping(NOW + MINUTE)
    assert limit * Decimal("0.959") < restarted.stop <= limit * Decimal("0.96")
    assert build(AuditRepository(session_factory), NOW).stops_lowered == 0


def test_a_split_does_not_put_the_stop_above_the_market(held: Any, session_factory: Any) -> None:
    t = held()
    t.look("100", "110", "110")
    t.broker.expire_day_orders()
    t.broker.add_position("AAPL", "0.4", "50", "55")  # two for one

    t.look("55")

    assert t.stop == Decimal("52.8")
    assert _events(session_factory, "fractional_stop_sold") == []
    assert build(AuditRepository(session_factory), NOW).stops_lowered == 0


def test_a_refused_raise_leaves_the_old_stop_and_is_tried_again_after_five_minutes(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.broker.replace_error = REFUSED
    t.look("100", "110", "110", "110")

    assert t.stop == Decimal("96") and len(t.broker.replacements) == 1
    (refusal,) = _events(session_factory, "fractional_stop_raise_refused")
    assert refusal["stop_price"] == "105.60" and "refused" in refusal["message"]
    # the only moment without a stop is the one before its first
    assert len(_events(session_factory, "fractional_unprotected")) == 1
    report = build(AuditRepository(session_factory), NOW)
    assert report.raises_refused == 1 and report.unexplained_refusals == 1

    t.broker.replace_error = None
    t.look("110", after=timedelta(minutes=5))
    assert t.stop == Decimal("105.6")


def test_a_raise_that_met_no_network_is_tried_again_after_a_minute_and_is_no_refusal(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.broker.replace_error = ConnectionError("no network")
    t.look("100", "110", "110")
    t.broker.replace_error = None

    t.look("110")

    assert t.stop == Decimal("105.6")
    report = build(AuditRepository(session_factory), NOW)
    assert report.raises_refused == 1 and report.unexplained_refusals == 0


def test_a_price_already_under_the_new_stop_is_left_to_the_standing_one(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.broker.replace_error = THROUGH  # it fell between our look and Alpaca's
    t.look("100", "110", "110")
    report = build(AuditRepository(session_factory), NOW)
    assert report.raises_refused == 1 and report.unexplained_refusals == 0
    t.broker.replace_error = None

    t.look("105", after=timedelta(minutes=6))

    assert t.stop == Decimal("96") and len(t.broker.replacements) == 1  # not even asked for
    assert "AAPL" in t.broker.positions


def test_a_stop_that_fills_while_it_is_raised_is_not_a_refusal(
    held: Any, session_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = held()
    t.look("100", "110")

    def too_late(order_id: str, _price: float) -> Any:
        order = t.broker.orders[uuid.UUID(order_id)]
        t.broker.orders[order.id] = order.model_copy(update={"status": OrderStatus.FILLED})
        raise REFUSED

    monkeypatch.setattr(t.broker, "replace_stop_price", too_late)
    t.look("110")

    assert _events(session_factory, "fractional_stop_raise_refused") == []


def test_a_stop_alpaca_has_not_fully_taken_in_is_not_replaced_yet(held: Any) -> None:
    t = held()
    t.look("100")
    (order,) = t.broker.stops("AAPL")
    t.broker.orders[order.id] = order.model_copy(update={"status": OrderStatus.ACCEPTED})

    t.look("110", "110")

    assert t.broker.replacements == []


def test_a_stop_being_replaced_still_counts_as_standing(held: Any) -> None:
    t = held()
    t.look("100")
    (order,) = t.broker.stops("AAPL")
    t.broker.get_open_orders = lambda: [
        order.model_copy(update={"status": OrderStatus.PENDING_REPLACE})
    ]

    t.look("110", "110")

    assert len(t.broker.requests) == 1 and t.broker.replacements == []


def test_a_position_without_a_stop_and_already_under_it_is_sold(
    held: Any, session_factory: Any
) -> None:
    t = held()
    t.look("100", "110", "110")
    t.broker.expire_day_orders()

    t.look("105")  # over the entry, under 4 % from the peak

    (sale,) = _events(session_factory, "fractional_stop_sold")
    assert sale["stop"] == "105.60" and t.broker.positions == {}


def test_a_stop_lower_than_the_one_before_fails_the_run(session_factory: Any) -> None:
    audit = AuditRepository(session_factory)

    def stop(event: str, price: str, minutes: int) -> None:
        details = {"symbol": "AAPL", "stop_price": price, "average_entry": "100", "peak": "104"}
        audit.record(event, details, when=NOW + timedelta(minutes=minutes))

    stop("fractional_stop_placed", "96.00", 0)
    stop("fractional_stop_raised", "99.84", 1)
    stop("fractional_stop_placed", "99.83", 2)  # a cent of rounding
    assert build(audit, NOW).stops_lowered == 0
    stop("fractional_stop_placed", "96.00", 3)

    report = build(audit, NOW)

    assert report.stops_lowered == 1
    assert "1 stop(s) placed lower than the one before" in report.failures()


def test_the_report_of_the_second_run_tells_how_often_the_stop_was_raised(
    held: Any, session_factory: Any
) -> None:
    AuditRepository(session_factory).record(
        "fractional_baseline", {"equity": "1", "budget": "500", "oracle": "active"}, when=NOW
    )
    t = held()
    t.look("100", "110", "110")

    text = format_report(build(AuditRepository(session_factory), NOW))

    assert "trailing stop: raised 1 time(s); " in text
    assert "raises that did not go through (the old stop stood): 0" in text


def test_the_broker_replaces_only_the_price_of_the_stop() -> None:
    sent: list[Any] = []
    broker = AlpacaBroker.__new__(AlpacaBroker)
    broker.client = SimpleNamespace(  # type: ignore[assignment]
        replace_order_by_id=lambda order_id, request: sent.append(
            (order_id, request.model_dump(exclude_none=True))
        )
    )

    broker.replace_stop_price("an-id", 98.88)

    assert sent == [("an-id", {"stop_price": 98.88})]
