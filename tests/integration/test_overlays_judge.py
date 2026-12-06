"""Variants 21, 22 and 23 (research/overlays.py), on signals and bars made up with a known truth.

The views are tested on trades with a hand-made context; the judge, on journalled signals whose bars
and `signal_context` are made up, through the real play-out."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from tests.fixtures.sessions import session_bar
from tests.integration.test_atr_exit_judge import BASE, DAYS, NOW, World, _from_closes
from trading_system.domain.enums import SignalDirection
from trading_system.domain.models import StrategySignal
from trading_system.research import overlays as module
from trading_system.research.candidates import CONTROL, JUDGEMENT_EVENT, journal_signal
from trading_system.research.context import SIGNAL_CONTEXT
from trading_system.research.overlays import (
    DIP,
    EARNINGS,
    FIRST_LOOK_T,
    MIN_OTHER_SIDE,
    RISK_PARITY,
    SECOND_LOOK_T,
    STRESS_DIP,
    Row,
    earnings_view,
    format_overlays,
    judge_overlays,
    risk_parity_view,
    stress_view,
)
from trading_system.storage.research import open_observe_store

UTC = timezone.utc
WIN_PATHS = [_from_closes([d * k for k in range(1, 26)]) for d in (0.05, 0.08, 0.11, 0.14, 0.17)]
LOSS = _from_closes([-1.0 * k for k in range(1, 12)])  # through the 4 % stop


@pytest.fixture
def observe_store(tmp_path: Path, db_url: str) -> Any:
    return open_observe_store(f"sqlite:///{(tmp_path / 'observe.db').as_posix()}", db_url)


@pytest.fixture
def world(session_factory: Any, observe_store: Any, make_settings: Any) -> World:
    return World(session_factory, observe_store, make_settings())


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """The logic of the looks on a few dozen trades; one test uses the registered numbers."""
    monkeypatch.setattr(module, "MIN_TRADES", 20)
    monkeypatch.setattr(module, "MIN_RUN_DAYS", 5)
    monkeypatch.setattr(module, "MIN_OTHER_SIDE", 5)


def _row(day: int, value: float = 0.01, **context: Any) -> Row:
    entry = pd.Timestamp(session_bar(BASE, day, 0)) + pd.Timedelta(minutes=15)
    return Row(entry, value, False, False, context)


# ------------------------------------------------------------------- what was registered


def test_the_numbers_in_the_code_are_the_ones_registered_before_any_code() -> None:
    assert (FIRST_LOOK_T, SECOND_LOOK_T, MIN_OTHER_SIDE) == (2.7, 3.0, 30)
    assert (module.WEIGHT_MIN, module.WEIGHT_MAX, module.STRESS_PERCENTILE) == (1 / 3, 3.0, 67.0)
    assert (EARNINGS, RISK_PARITY, STRESS_DIP) == (
        "trend_cross_no_earnings",
        "trend_cross_risk_parity",
        "dip_in_uptrend_stress",
    )


# --------------------------------------------------------------------------------- the views


def test_variant_21_keeps_the_calendar_known_trades_without_a_report_and_leaves_out_the_rest() -> (
    None
):
    rows = [
        _row(0, earnings_known=True, earnings_in_2_sessions=False),
        _row(1, earnings_known=True, earnings_in_2_sessions=True),  # avoided
        _row(2, earnings_known=False, earnings_in_2_sessions=False),  # calendar unknown
        _row(3),  # no context at all
    ]

    view = earnings_view(rows)

    assert len(view.candidate) == 1
    assert len(view.comparison) == 2  # every trade with a known calendar
    assert (view.left_out, view.other_side, view.paired) == (2, 1, False)


def test_variant_22_weights_by_inverse_atr_with_mean_one_and_pairs_the_same_trades() -> None:
    rows = [
        _row(0, 0.02, atr_pct=0.5),
        _row(1, 0.02, atr_pct=1.0),
        _row(2, 0.02, atr_pct=1.0),
        _row(3, 0.02, atr_pct=2.0),
        _row(4, 0.02),  # no ATR: left out
        _row(5, 0.02, atr_pct=0.0),  # not usable
    ]

    view = risk_parity_view(rows)

    # 1/ATR: 2, 1, 1, 0.5, mean 1.125
    expected = [2 / 1.125, 1 / 1.125, 1 / 1.125, 0.5 / 1.125]
    assert [round(p.value / 0.02, 6) for p in view.candidate] == [round(w, 6) for w in expected]
    assert all(p.value == 0.02 for p in view.comparison)
    assert (view.paired, view.left_out) == (True, 2)
    assert [p.entry for p in view.candidate] == [p.entry for p in view.comparison]


def test_variant_22_keeps_each_weight_within_a_third_and_three() -> None:
    rows = [_row(d, 0.01, atr_pct=1.0) for d in range(30)] + [
        _row(30, 0.01, atr_pct=0.001),  # would weigh far more than 3
        _row(31, 0.01, atr_pct=500.0),  # would weigh far less than a third
    ]

    weights = [p.value / 0.01 for p in risk_parity_view(rows).candidate]

    assert max(weights) == pytest.approx(3.0) and min(weights) == pytest.approx(1 / 3)


def test_variant_23_puts_the_line_at_the_67th_percentile_and_67_is_stress() -> None:
    rows = [
        _row(0, spy_vol20_pctile=66.99),
        _row(1, spy_vol20_pctile=67.0),
        _row(2, spy_vol20_pctile=95.0),
        _row(3, spy_vol20_pctile=None),  # SPY history too short
        _row(4),
    ]

    view = stress_view(rows)

    assert (len(view.candidate), len(view.comparison), view.left_out) == (2, 1, 2)


def test_the_difference_is_welchs_t_for_21_and_23_and_a_paired_t_for_22() -> None:
    from trading_system.backtest.analysis import t_statistic, welch_t

    candidate = [0.02, 0.01, 0.03, 0.02, 0.015, 0.025]
    other = [0.0, 0.01, -0.01, 0.02, 0.005, -0.02, 0.03, 0.0]
    unpaired = module.View(
        [module.Point(_row(i).entry, v, False, False) for i, v in enumerate(candidate)],
        [module.Point(_row(i).entry, v, False, False) for i, v in enumerate(other)],
        False, 0, None, "x",
    )  # fmt: skip
    assert module._detail(unpaired).difference_t == pytest.approx(welch_t(candidate, other))

    same = [0.0, 0.01, -0.01, 0.02, 0.005, -0.02]
    paired = module.View(
        [module.Point(_row(i).entry, v, False, False) for i, v in enumerate(candidate)],
        [module.Point(_row(i).entry, v, False, False) for i, v in enumerate(same)],
        True, 0, None, "x",
    )  # fmt: skip
    expected = t_statistic([c - o for c, o in zip(candidate, same)])
    assert module._detail(paired).difference_t == pytest.approx(expected)


# ---------------------------------------------------------------------- the judge, end to end


def _journal(
    world: World, strategy: str, path: Any, *, day: int, slot: int, **context: Any
) -> None:
    world.count += 1
    symbol = f"S{world.count:04d}"
    closed = session_bar(BASE, day, slot).to_pydatetime()
    signal = StrategySignal(
        version=f"{strategy}-1",
        symbol=symbol,
        timeframe="15m",
        closed_bar_timestamp=closed,
        direction=SignalDirection.LONG,
    )
    journal_signal(world.audit, strategy, signal, closed + timedelta(minutes=1))
    world._bars(symbol, closed, 1.0, path, 60)
    if context:
        world.audit.record(
            SIGNAL_CONTEXT,
            {"symbol": symbol, "closed_bar": session_bar(BASE, day, slot).isoformat(), **context},
            when=NOW,
        )


def _earnings_world(world: World, kept: int, avoided: int) -> None:
    """`kept` winning trades with no report; `avoided` losing ones with a report in two sessions."""
    for i in range(kept):
        _journal(
            world, CONTROL, WIN_PATHS[i % 5], day=i % DAYS, slot=i // DAYS,
            earnings_known=True, earnings_in_2_sessions=False, atr_pct=1.0,
        )  # fmt: skip
    for i in range(avoided):
        _journal(
            world, CONTROL, LOSS, day=(i * 3 + 1) % DAYS, slot=3 + i // DAYS,
            earnings_known=True, earnings_in_2_sessions=True, atr_pct=1.0,
        )  # fmt: skip
    world.run_days()


def _looks(world: World, name: str) -> list[dict[str, Any]]:
    return [
        d
        for _, d in world.audit.events(
            JUDGEMENT_EVENT, datetime(2000, 1, 1, tzinfo=UTC), NOW + timedelta(days=1)
        )
        if d.get("candidate") == name
    ]


def _find(results: Any, name: str) -> Any:
    return next(r for r in results if r.name == name)


def test_below_the_minimum_only_counts_are_shown_and_no_return_is_computed(world: World) -> None:
    _earnings_world(world, kept=40, avoided=40)

    with patch.object(module, "_detail", side_effect=AssertionError("computed a return")):
        results = judge_overlays(world.audit, world.store, world.settings, NOW)

    r = _find(results, EARNINGS)
    assert (r.verdict, r.detail, r.candidate_trades) == ("no verdict", None, 40)
    assert "Nothing is computed below the minimum" in r.reason and _looks(world, EARNINGS) == []
    assert "no verdict" in format_overlays(results)


def test_a_filter_that_avoids_the_losers_helps_and_the_look_is_journalled_once(
    world: World, small: None
) -> None:
    _earnings_world(world, kept=40, avoided=12)

    first = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)

    assert first.verdict == "helps", first.reason
    d = first.detail
    assert (
        d.mean > 0 and d.difference > 0 and d.difference_t >= 1.0 and all(h > 0 for h in d.halves)
    )
    assert d.worst[0] > d.worst[1]  # the kept side has the milder worst trade
    (look,) = _looks(world, EARNINGS)
    assert look["look"] == 1 and look["verdict"] == "helps" and look["trades"] == 40
    # a second run, same sample: the second look wants twice the trades, none are there yet
    second = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)
    assert second.verdict == "no verdict" and "(need 80)" in second.reason
    assert len(_looks(world, EARNINGS)) == 1


def test_the_other_side_needs_thirty_trades_before_anything_is_compared(
    world: World, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "MIN_OTHER_SIDE", 30)
    _earnings_world(world, kept=40, avoided=12)

    r = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)

    assert r.verdict == "no verdict" and "other side has 12" in r.reason and r.detail is None
    assert _looks(world, EARNINGS) == []


def test_a_filter_that_removes_nothing_worse_is_not_shown_to_help(
    world: World, small: None
) -> None:
    for i in range(40):  # the same winners on both sides: the report changes nothing
        _journal(
            world, CONTROL, WIN_PATHS[i % 5], day=i % DAYS, slot=i // DAYS,
            earnings_known=True, earnings_in_2_sessions=bool(i % 4 == 0), atr_pct=1.0,
        )  # fmt: skip
    world.run_days()

    r = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)

    assert r.verdict == "not shown to help" and "difference to the comparison" in r.reason
    assert len(_looks(world, EARNINGS)) == 1  # a look was taken and cannot be repeated


def test_signals_without_a_context_are_counted_and_left_out(world: World, small: None) -> None:
    _earnings_world(world, kept=25, avoided=8)
    for i in range(7):  # signals the context never saw
        _journal(world, CONTROL, WIN_PATHS[0], day=40 + i % 5, slot=0)

    r = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)

    assert r.left_out == 7 and r.base_trades == 40 and r.candidate_trades == 25


def test_variant_22_is_judged_against_the_same_trades_at_equal_weight(
    world: World, small: None
) -> None:
    for i in range(40):  # calmer stocks win more: the inverse-ATR weight puts more on them
        calm = i % 2 == 0
        _journal(
            world, CONTROL, WIN_PATHS[(i // 2) % 5] if calm else LOSS, day=i % DAYS, slot=i // DAYS,
            atr_pct=0.5 if calm else 2.0,
        )  # fmt: skip
    world.run_days()

    r = _find(judge_overlays(world.audit, world.store, world.settings, NOW), RISK_PARITY)

    assert r.detail is not None and r.detail.difference > 0 and r.candidate_trades == 40
    assert r.detail.spread[0] != r.detail.spread[1]
    assert r.verdict in ("helps", "not shown to help")


def test_variant_23_reads_the_dip_trades_not_the_controls(world: World, small: None) -> None:
    for i in range(30):
        _journal(world, DIP, WIN_PATHS[i % 5], day=i % DAYS, slot=i // DAYS, spy_vol20_pctile=80.0)
    for i in range(10):
        _journal(
            world, DIP, LOSS, day=(i * 3 + 1) % DAYS, slot=3 + i // DAYS, spy_vol20_pctile=30.0
        )
    _earnings_world(world, kept=5, avoided=0)  # control trades must not leak into 23

    results = judge_overlays(world.audit, world.store, world.settings, NOW)

    r = _find(results, STRESS_DIP)
    assert (r.candidate_trades, r.comparison_trades, r.base_trades) == (30, 10, 40)
    assert r.verdict == "helps", r.reason


def test_a_third_look_is_never_taken(world: World, small: None) -> None:
    _earnings_world(world, kept=40, avoided=12)
    judge_overlays(world.audit, world.store, world.settings, NOW)
    for look in (2,):  # a second look was taken earlier, as the journal says
        world.audit.record(
            JUDGEMENT_EVENT,
            {"candidate": EARNINGS, "look": look, "verdict": "x", "trades": 40},
            when=NOW,
        )

    r = _find(judge_overlays(world.audit, world.store, world.settings, NOW), EARNINGS)

    assert r.verdict == "no more looks"
