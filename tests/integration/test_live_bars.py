"""The live loop's bars from its candle store (data/live_bars.py): the same frames a download gives."""

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from tests.fixtures.fakes import FakeHistoryClient, asked
from tests.integration.test_market_bars import candles
from trading_system.data.alpaca_data import AlpacaData
from trading_system.data.history import OVERLAP
from trading_system.data.live_bars import StoredBars
from trading_system.runtime.orchestrator import Orchestrator
from trading_system.storage.repositories import MarketBarRepository

UTC = timezone.utc
LAST_BAR = datetime(2026, 11, 2, 21, 0, tzinfo=UTC)
NOW = datetime(2026, 11, 2, 21, 7, tzinfo=UTC)  # the 21:00 bar is still forming
EARLIER = NOW - timedelta(days=3)
SYMBOLS = ["AAPL", "MSFT", "NVDA"]


def client(days: int = 40) -> FakeHistoryClient:
    """`days` of bars of every symbol up to LAST_BAR; a request sees only what is in its range."""
    return FakeHistoryClient(
        {
            15: {s: candles(LAST_BAR, days * 96, 15, base=100 + i) for i, s in enumerate(SYMBOLS)},
            60: {s: candles(LAST_BAR, days * 24, 60, base=100 + i) for i, s in enumerate(SYMBOLS)},
        }
    )


@pytest.fixture
def make_data(settings: Any) -> Any:
    def _make(fake: FakeHistoryClient) -> AlpacaData:
        data = AlpacaData(settings)
        data.client = fake
        return data

    return _make


@pytest.fixture
def store(session_factory: Any) -> MarketBarRepository:
    return MarketBarRepository(session_factory)


def assert_same(got: tuple[dict, dict], expected: tuple[dict, dict]) -> None:
    for got_frames, expected_frames in zip(got, expected):
        assert sorted(got_frames) == sorted(expected_frames)
        for symbol, frame in expected_frames.items():
            # What the strategy and the Oracle's request read: prices, volume, the bar's start. Only
            # the index's `freq` is left out: the fake's bars carry one from pd.date_range, Alpaca's
            # never do.
            read = ["open", "high", "low", "close", "volume", "timestamp"]
            pd.testing.assert_frame_equal(got_frames[symbol][read], frame[read], check_freq=False)
            # Nothing reads these two; the store keeps trade_count as an integer, a download as a
            # float, and the values are the same.
            pd.testing.assert_frame_equal(
                got_frames[symbol][["vwap", "trade_count"]],
                frame[["vwap", "trade_count"]],
                check_dtype=False,
                check_freq=False,
            )


def test_the_first_pass_gives_what_a_download_gives(make_data: Any, store: Any) -> None:
    data = make_data(client())

    got = StoredBars(data, store).load_universe(SYMBOLS, NOW, 30, 30)

    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))
    assert all(len(frame) > 0 for frame in got[0].values())


def test_a_later_pass_downloads_only_the_overlap_and_still_gives_what_a_download_gives(
    make_data: Any, store: Any
) -> None:
    fake = client()
    data = make_data(fake)
    bars = StoredBars(data, store)
    bars.load_universe(SYMBOLS, EARLIER, 30, 30)
    fake.requests.clear()

    got = bars.load_universe(SYMBOLS, NOW, 30, 30)

    # Two requests (one per timeframe), each from the newest stored bar less the overlap.
    assert len(fake.requests) == 2
    for request in fake.requests:
        assert asked(request.start) >= EARLIER - OVERLAP - timedelta(hours=2)
    fake.requests.clear()
    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))


def test_a_dividend_that_re_adjusts_the_past_is_taken_in(make_data: Any, store: Any) -> None:
    fake = client()
    data = make_data(fake)
    bars = StoredBars(data, store)
    bars.load_universe(SYMBOLS, EARLIER, 30, 30)
    fake.readjust("MSFT", 0.98, before=EARLIER)

    got = bars.load_universe(SYMBOLS, NOW, 30, 30)

    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))


def test_only_the_window_is_read_back_even_with_more_stored(make_data: Any, store: Any) -> None:
    data = make_data(client(days=40))
    StoredBars(data, store).load_universe(SYMBOLS, NOW, 40, 40)  # 40 days stored

    got = StoredBars(data, store).load_universe(SYMBOLS, NOW, 30, 30)

    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))
    assert got[0]["AAPL"].index[0] >= NOW - timedelta(days=30)


def test_a_failed_update_raises_and_nothing_stale_is_handed_on(make_data: Any, store: Any) -> None:
    data = make_data(client())
    bars = StoredBars(data, store)
    bars.load_universe(SYMBOLS, EARLIER, 30, 30)

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("Alpaca is down")

    with pytest.raises(ConnectionError):
        StoredBars(data, store, updater=broken).load_universe(SYMBOLS, NOW, 30, 30)


def test_the_pass_logs_where_its_time_goes(
    make_data: Any, store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="trading_system.data.live_bars"):
        StoredBars(make_data(client()), store).load_universe(SYMBOLS, NOW, 30, 30)

    (line,) = [r.getMessage() for r in caplog.records if "Market data fetched" in r.getMessage()]
    assert "from the store" in line and "(3 symbols)" in line


def test_the_live_loop_reads_the_store_unless_the_setting_is_off(make_settings: Any) -> None:
    on = Orchestrator(make_settings())._stored_bars(object())
    off = Orchestrator(make_settings(live_bars_from_store=False))._stored_bars(object())

    assert isinstance(on, StoredBars)
    assert off is None


def test_a_pass_of_the_live_loop_fills_its_own_store(run_cycle: Any, session_factory: Any) -> None:
    run = run_cycle()

    stored = MarketBarRepository(session_factory).load(["AAPL"], "15m")
    assert run.report.signals == 1
    assert len(stored["AAPL"]) > 0


def test_a_failed_update_is_a_pass_to_try_again(run_cycle: Any) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("Alpaca is down")

    run = run_cycle(tweak=lambda cycle: setattr(cycle.bars, "_updater", broken))

    assert run.report.skipped == "market data unavailable"
    assert run.report.retry_later


def test_the_old_bars_go_once_a_day_and_the_frames_stay_the_same(
    make_data: Any, store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    data = make_data(client(days=60))
    StoredBars(data, store).load_universe(SYMBOLS, NOW, 60, 60)  # 60 days stored
    deletions: list[datetime] = []
    delete_before = store.delete_before
    store.delete_before = lambda moment: deletions.append(moment) or delete_before(moment)
    bars = StoredBars(data, store, keep_days=45)

    with caplog.at_level("INFO", logger="trading_system.data.live_bars"):
        got = bars.load_universe(SYMBOLS, NOW, 30, 30)
        bars.load_universe(SYMBOLS, NOW + timedelta(minutes=15), 30, 30)

    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))
    assert deletions == [NOW - timedelta(days=45)]
    for timeframe in ("15m", "1h"):
        first, last = store.span("AAPL", timeframe)
        assert NOW - timedelta(days=45) <= first < NOW - timedelta(days=44)
        assert last > NOW - timedelta(hours=3)
    assert "older than 45 days deleted" in caplog.text

    bars.load_universe(SYMBOLS, NOW + timedelta(days=1), 30, 30)
    assert len(deletions) == 2


def test_nothing_is_deleted_unless_asked(make_data: Any, store: Any) -> None:
    data = make_data(client(days=60))
    bars = StoredBars(data, store)
    bars.load_universe(SYMBOLS, NOW, 60, 60)

    bars.load_universe(SYMBOLS, NOW, 30, 30)

    assert store.span("AAPL", "15m")[0] < NOW - timedelta(days=59)


def test_a_deletion_that_fails_does_not_cost_the_pass(
    make_data: Any, store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def locked(_moment: datetime) -> int:
        raise OSError("database is locked")

    data = make_data(client())
    store.delete_before = locked

    got = StoredBars(data, store, keep_days=45).load_universe(SYMBOLS, NOW, 30, 30)

    assert_same(got, data.load_universe(SYMBOLS, NOW, 30, 30))
    assert "The old bars were not deleted: OSError" in caplog.text


def test_the_setting_reaches_the_store(make_settings: Any) -> None:
    kept = Orchestrator(make_settings(live_bars_keep_days=90))._stored_bars(object())

    assert kept._keep_days == 90
