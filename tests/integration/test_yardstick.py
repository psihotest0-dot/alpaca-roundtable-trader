"""Questions C and D (oracle/yardstick.py): the move against SPY after the answer, the simple rule, the
day-clustered t, and the discipline (counts only below the minimum, two looks, a control) -- on signals,
facts and bars made up with a known truth."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tests.fixtures.sessions import session_bar
from trading_system.cli import main
from trading_system.domain.enums import OracleVerdict, SignalDirection
from trading_system.domain.models import OracleDecision, StrategySignal
from trading_system.oracle import yardstick as module
from trading_system.oracle.facts import FACTS_EVENT
from trading_system.oracle.judge import JUDGEMENT_EVENT
from trading_system.oracle.yardstick import (
    MIN_DAYS,
    MIN_PER_GROUP,
    SESSION_BARS,
    YardstickJudgement,
    clustered,
    format_near_move,
    format_rule_question,
    judge_yardstick,
    rule_takes,
)
from trading_system.storage.repositories import (
    AuditRepository,
    OracleDecisionRepository,
    SignalRepository,
)
from trading_system.storage.research import open_observe_store

UTC = timezone.utc
FIRST = datetime(2026, 11, 9, 15, 0, tzinfo=UTC)  # a Monday, after START
NOW = datetime(2027, 3, 1, tzinfo=UTC)
CLOCK = pd.DatetimeIndex([session_bar(FIRST, day, slot) for day in range(60) for slot in range(26)])
TAKE = {"away_pct": 0.05, "volume_ratio": 1.2}  # the rule takes it
SKIP = {"away_pct": -0.35, "volume_ratio": 1.2}  # the rule skips it


@pytest.fixture
def store(tmp_path: Path, db_url: str) -> Any:
    return open_observe_store(f"sqlite:///{(tmp_path / 'observe.db').as_posix()}", db_url)


def _frame(index: pd.DatetimeIndex, opens: Any, closes: Any) -> pd.DataFrame:
    top, bottom = np.maximum(opens, closes), np.minimum(opens, closes)
    return pd.DataFrame(
        {"open": opens, "high": top, "low": bottom, "close": closes, "volume": 1000.0},
        index=index.rename("timestamp"),
    )


class World:
    def __init__(self, session_factory: Any, store: Any) -> None:
        self.factory, self.store = session_factory, store
        self.signals = SignalRepository(session_factory)
        self.answers = OracleDecisionRepository(session_factory)
        self.audit = AuditRepository(session_factory)
        self.count = 0
        self.label = "a" * 12
        self.market(0.0)

    def put(self, symbol: str, frame: pd.DataFrame) -> None:
        self.store.replace(symbol, "15m", frame, adjustment="all", fetched_at=NOW, everything=True)

    def market(self, per_bar: float) -> None:
        closes = 500.0 * (1 + per_bar) ** np.arange(1, len(CLOCK) + 1)
        opens = np.concatenate([[500.0], closes[:-1]])
        self.put("SPY", _frame(CLOCK, opens, closes))

    def add(
        self,
        verdict: str,
        facts: dict[str, Any] | None,
        move: float | None = 0.0,
        *,
        day: int = 0,
        slot: int = 4,
        failed: bool = False,
        mode: str = "shadow",
        bars: Callable[[pd.DatetimeIndex], pd.DatetimeIndex] = lambda index: index,
    ) -> StrategySignal:
        """A signal on the bar `slot` of weekday `day`, asked and answered a minute or two after its
        close, so that the yardstick starts at bar `slot + 2`. `move`: what the stock does over the
        session from there, all of it on the start bar (None: no bars at all)."""
        self.count += 1
        symbol = f"T{self.count:03d}"
        closed = session_bar(FIRST, day, slot)
        asked = closed + pd.Timedelta(minutes=16)
        signal = StrategySignal(
            version="trend_cross-1",
            symbol=symbol,
            timeframe="15m",
            closed_bar_timestamp=closed,
            direction=SignalDirection.LONG,
            signal_id=f"sig-{self.count}-{symbol}",
        )
        self.signals.save_signal(signal)
        if facts is not None:
            self.facts(signal, asked, facts)
        self.answer(signal, verdict, asked + pd.Timedelta(seconds=20), failed=failed, mode=mode)
        if move is not None:
            first = CLOCK.get_loc(closed) + 2
            closes = np.where(np.arange(len(CLOCK)) < first, 100.0, 100.0 * (1 + move))
            opens = np.where(np.arange(len(CLOCK)) <= first, 100.0, 100.0 * (1 + move))
            frame = _frame(CLOCK, opens, closes)
            # Only the bars around the session that is measured: every bar stored costs time.
            near = CLOCK[max(first - 6, 0) : first + SESSION_BARS + 2]
            self.put(symbol, frame.loc[bars(CLOCK).intersection(near)])
        return signal

    def facts(self, signal: StrategySignal, asked: pd.Timestamp, facts: dict[str, Any]) -> None:
        row = {"signal_id": signal.signal_id, "asked_at": asked.isoformat(), **facts}
        row.setdefault("register", {"status": "clean"})
        self.audit.record(FACTS_EVENT, row, when=asked.to_pydatetime())

    def answer(
        self,
        signal: StrategySignal,
        verdict: str,
        when: pd.Timestamp,
        *,
        failed: bool = False,
        mode: str = "shadow",
    ) -> None:
        self.answers.save(
            OracleDecision(
                signal_id=signal.signal_id or "",
                verdict=OracleVerdict.HOLD if failed else OracleVerdict(verdict),
                failed=failed,
                provider="backend",
                mode=mode,
                model=None if failed else "gemma",
                prompt_version=None if failed else self.label,
                decision_timestamp=when.to_pydatetime(),
            )
        )

    def judge(self, now: datetime = NOW) -> tuple[YardstickJudgement, YardstickJudgement]:
        return judge_yardstick(self.factory, self.answers, self.store, self.audit, now)

    def looks(self) -> list[dict[str, Any]]:
        found = self.audit.events(
            JUDGEMENT_EVENT, datetime(2000, 1, 1, tzinfo=UTC), NOW + timedelta(days=1)
        )
        return [details for _, details in found]

    def fill(
        self, pairs: int, *, model: float, rule: float, days: int = MIN_DAYS, noise: float = 0.01
    ) -> None:
        """`pairs` signals only the model takes, moving by about `model`, and as many only the rule
        takes, moving by about `rule`, spread over the days. The noise is the same for both groups."""
        rng = np.random.default_rng(5)
        for i in range(pairs):
            for verdict, facts, mean in (("APPROVE", SKIP, model), ("HOLD", TAKE, rule)):
                self.add(verdict, facts, mean + noise * rng.standard_normal(), day=i % days)


@pytest.fixture
def world(session_factory: Any, store: Any) -> World:
    return World(session_factory, store)


# -------------------------------------------------------------------------------- the rule


@pytest.mark.parametrize(
    ("away", "volume", "takes"),
    [
        (0.0, 1.0, True),
        (0.2, 0.5, True),  # both thresholds are still inside
        (-0.2, 0.5, True),
        (0.21, 1.0, False),
        (-0.21, 1.0, False),  # either direction
        (0.0, 0.49, False),
        (None, 1.0, None),
        (0.0, None, None),
    ],
)
def test_the_simple_rule(away: Any, volume: Any, takes: Any) -> None:
    assert rule_takes({"away_pct": away, "volume_ratio": volume}) is takes


# --------------------------------------------------------------------------- the yardstick


def _placed(world: World) -> tuple[Any, Any]:
    sample = module.read_sample(world.factory, world.answers, world.audit, NOW)
    yard = module.Yardstick(world.store, sample.asked[0].decided_at - module.READ_BEFORE)
    return yard, yard.place(sample.asked)


def test_it_starts_after_the_answer_lasts_a_session_and_subtracts_the_market(world: World) -> None:
    """The stock falls 2 % on the bar in which the model is asked: that is before the start and is not
    in the move. From the start it gains 3 % while SPY goes up 0.01 % a bar."""
    world.market(0.0001)
    signal = world.add("APPROVE", TAKE, None, slot=20)
    start = CLOCK.get_loc(session_bar(FIRST, 0, 20)) + 2
    closes = np.full(len(CLOCK), 98.0 * 1.03)
    closes[: start - 1], closes[start - 1] = 100.0, 98.0
    closes[start + SESSION_BARS :] = 50.0  # after the end: must not be seen
    opens = np.concatenate([[100.0], closes[:-1]])
    world.put(signal.symbol, _frame(CLOCK, opens, closes))

    yard, placement = _placed(world)

    (placed,) = placement.ready
    assert yard.clock[placed.first] == session_bar(FIRST, 0, 22)
    assert yard.move(placed, SESSION_BARS) == pytest.approx(0.03 - (1.0001**26 - 1), abs=1e-9)
    assert yard.move(placed, 4) == pytest.approx(0.03 - (1.0001**4 - 1), abs=1e-9)


def test_an_answer_after_the_last_bar_starts_the_next_day(world: World) -> None:
    world.add("APPROVE", TAKE, None, slot=0)  # only so that the clock begins on the first day
    signal = world.add("APPROVE", TAKE, None, day=1, slot=25)
    world.put(signal.symbol, _frame(CLOCK, np.full(len(CLOCK), 9.0), np.full(len(CLOCK), 9.0)))

    yard, placement = _placed(world)

    (placed,) = placement.ready
    assert yard.clock[placed.first] == session_bar(FIRST, 2, 0)
    assert placed.day == session_bar(FIRST, 2, 0).date()


def test_bars_outside_the_session_are_neither_clock_nor_price(world: World) -> None:
    signal = world.add("APPROVE", TAKE, 0.02, slot=24)  # asked after 15:45: starts tomorrow
    early = pd.DatetimeIndex([session_bar(FIRST, 1, 0) - pd.Timedelta(minutes=15)])
    for symbol in ("SPY", signal.symbol):
        world.store.replace(
            symbol, "15m", _frame(early, np.array([7.0]), np.array([7.0])),
            adjustment="all", fetched_at=NOW,
        )  # fmt: skip

    yard, placement = _placed(world)

    (placed,) = placement.ready
    assert yard.clock[placed.first] == session_bar(FIRST, 1, 0)
    assert yard.move(placed, SESSION_BARS) == pytest.approx(0.02)


def test_a_missing_start_is_left_out_and_a_missing_end_means_the_last_close(world: World) -> None:
    start = CLOCK.get_loc(session_bar(FIRST, 0, 4)) + 2
    end = start + SESSION_BARS - 1
    world.add("APPROVE", TAKE, 0.02, bars=lambda index: index.delete(start))
    world.add("APPROVE", TAKE, 0.02, bars=lambda index: index.delete([end - 1, end]))

    yard, placement = _placed(world)

    assert placement.no_start == 1 and placement.waiting == 0
    (placed,) = placement.ready
    assert yard.move(placed, SESSION_BARS) == pytest.approx(0.02)


def test_a_session_that_has_not_passed_or_was_not_fetched_waits(world: World) -> None:
    start = CLOCK.get_loc(session_bar(FIRST, 0, 4)) + 2
    world.add("APPROVE", TAKE, 0.02)
    world.add("APPROVE", TAKE, 0.02, bars=lambda index: index[: start + SESSION_BARS - 1])
    world.add("APPROVE", TAKE, 0.02, bars=lambda index: index[: start - 1])
    world.add("APPROVE", TAKE, 0.02, day=59, slot=4)  # the clock itself ends before it

    _, placement = _placed(world)

    assert (len(placement.ready), placement.waiting, placement.no_start) == (1, 3, 0)


# ------------------------------------------------------------------------------ the sample


def test_only_signals_with_a_reply_and_a_row_of_facts_count(world: World) -> None:
    world.add("APPROVE", None, 0.01)  # from before the recording: not in, and not "missing"
    world.add("APPROVE", TAKE, 0.01, day=1)
    world.add("VETO", SKIP, 0.01, day=1)
    world.add("HOLD", TAKE, 0.01, day=1)
    world.add("HOLD", TAKE, 0.01, day=1, failed=True)  # an outage: against the availability only
    world.add("APPROVE", TAKE, 0.01, day=1, mode="active")
    world.add("APPROVE", None, 0.01, day=2)  # the journal failed

    c, d = world.judge()

    assert (c.sample.counts.asked, c.sample.counts.no_reply, c.sample.without_facts) == (4, 1, 1)
    assert (d.taken, d.other) == (1, 2)
    assert (c.taken, c.other, c.disagreements) == (1, 2, 1)
    assert c.sample.statuses == {"clean": 4}


def test_a_row_without_the_rules_numbers_is_out_of_c_and_in_d(world: World) -> None:
    world.add("APPROVE", {"away_pct": 0.1, "volume_ratio": None}, 0.01)
    world.add("APPROVE", TAKE, 0.01)

    c, d = world.judge()

    assert c.rule_unknown == 1 and c.taken == 1 and d.taken == 2
    assert "the rule has no number for 1" in format_rule_question(c)


def test_a_signal_asked_twice_is_judged_by_the_facts_of_its_last_answer(world: World) -> None:
    signal = world.add("HOLD", SKIP, 0.01)
    again = session_bar(FIRST, 0, 4) + pd.Timedelta(minutes=21)
    world.facts(signal, again, TAKE)
    world.answer(signal, "APPROVE", again + pd.Timedelta(seconds=20))
    world.facts(signal, again + pd.Timedelta(minutes=5), SKIP)  # a question with no answer yet

    c, _ = world.judge()

    assert (c.taken, c.other, c.disagreements) == (1, 1, 0)


# ---------------------------------------------------------------------------- no peeking


def _no_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any) -> float:
        raise AssertionError("a move was computed below the minimum")

    monkeypatch.setattr(module.Yardstick, "move", refuse)


@pytest.mark.parametrize(
    ("pairs", "days"), [(MIN_PER_GROUP - 1, MIN_DAYS), (MIN_PER_GROUP, MIN_DAYS - 1)]
)
def test_below_the_minimum_no_move_is_computed(
    world: World, monkeypatch: pytest.MonkeyPatch, pairs: int, days: int
) -> None:
    world.fill(pairs, model=0.05, rule=-0.05, days=days)
    _no_moves(monkeypatch)

    for judgement in world.judge():
        assert judgement.verdict == "no verdict" and judgement.look is None
        assert "no look was used" in judgement.reason
    assert world.looks() == []


def test_c_needs_disagreements_not_only_groups(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model and the rule take the same sixty signals: both groups are full, and there is nothing
    to compare."""
    for i in range(MIN_PER_GROUP):
        world.add("APPROVE", TAKE, 0.01, day=i % MIN_DAYS)
    _no_moves(monkeypatch)

    c, _ = world.judge()

    assert (c.taken, c.other, c.disagreements) == (60, 60, 0) and c.verdict == "no verdict"
    assert "60 disagreements" in c.reason


def test_too_many_outages_give_no_verdict(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.fill(MIN_PER_GROUP, model=0.05, rule=-0.05)
    for i in range(31):  # 120 of 151 answered: 79 %
        world.add("HOLD", TAKE, None, failed=True, day=i % MIN_DAYS)
    _no_moves(monkeypatch)

    c, d = world.judge()

    assert "availability 79%" in c.reason and "availability 79%" in d.reason
    assert world.looks() == []


# ------------------------------------------------------------------------------ verdicts


def test_a_model_that_knows_more_than_the_rule(world: World) -> None:
    world.fill(MIN_PER_GROUP, model=0.02, rule=0.0)

    c, d = world.judge()

    assert c.verdict == "the model is better" and d.verdict == "the model knows something"
    assert c.look is not None and d.look is not None
    assert c.look.session.edge == pytest.approx(0.02, abs=0.005) and c.look.session.t > 2.4
    assert set(c.look.described) == {4, 16}
    looks = world.looks()
    assert [entry["question"] for entry in looks] == ["C", "D"]
    assert looks[0]["rule"] == "price-volume-1" and looks[0]["disagreements"] == 120
    assert looks[0]["period"] == "gemma|" + "a" * 12
    assert "This was a LOOK" in format_rule_question(c) and "This was a LOOK" in format_near_move(d)


def test_a_rule_that_is_better_than_the_model(world: World) -> None:
    world.fill(MIN_PER_GROUP, model=0.0, rule=0.02)

    c, d = world.judge()

    assert c.verdict == "the rule is better" and d.verdict == "the wrong way round"


def test_no_difference_is_noise(world: World) -> None:
    world.fill(MIN_PER_GROUP, model=0.01, rule=0.01)

    c, d = world.judge()

    assert c.verdict == d.verdict == "cannot be told from noise"


def test_a_difference_that_changes_sign_between_the_halves_is_noise(world: World) -> None:
    for day in range(MIN_DAYS):
        for i in range(3):
            up = 0.03 if day < 14 else -0.021
            world.add("APPROVE", SKIP, up + 0.001 * i, day=day)
            world.add("HOLD", TAKE, -up + 0.001 * i, day=day)

    c, _ = world.judge()

    assert c.look is not None and c.look.session.t >= 2.4
    assert c.look.first_half > 0 > c.look.second_half
    assert c.verdict == "cannot be told from noise"


def test_a_suspect_control_overrides_the_verdict(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.fill(MIN_PER_GROUP, model=0.02, rule=0.0)
    monkeypatch.setattr(module, "CONTROL_MAX_T", 0.0)

    c, d = world.judge()

    assert c.verdict == d.verdict == "control suspect"


def test_two_looks_the_second_at_double_the_minimum_then_no_more(world: World) -> None:
    world.fill(MIN_PER_GROUP, model=0.02, rule=0.0)
    world.judge()
    again, _ = world.judge()
    assert again.verdict == "no verdict" and "need 120" in again.reason and "40" in again.reason

    world.fill(MIN_PER_GROUP, model=0.02, rule=0.0, days=2 * MIN_DAYS)
    second, _ = world.judge()
    assert second.look is not None and second.looks_before == 1
    third, _ = world.judge()
    assert third.verdict == "no more looks" and third.look is None
    assert [entry["look"] for entry in world.looks()] == [1, 1, 2, 2]


def test_another_prompt_label_is_another_period(world: World) -> None:
    world.fill(MIN_PER_GROUP, model=0.02, rule=0.0)
    world.label = "b" * 12
    world.add("APPROVE", TAKE, 0.01, day=MIN_DAYS + 1)

    c, d = world.judge()

    assert (c.taken, d.taken, d.other) == (1, 1, 0) and world.looks() == []


# -------------------------------------------------------------------------- the statistics


def test_the_signals_of_one_day_are_one_observation() -> None:
    """Ten days, the same numbers once and then five times over on the same days: more signals of the
    same day say nothing new, so the t stays where it was."""
    rng = np.random.default_rng(1)
    days = [datetime(2026, 11, 9).date() + timedelta(days=i) for i in range(10)] * 2
    taken = np.array([True] * 10 + [False] * 10)
    moves = np.where(taken, 0.01, 0.0) + 0.01 * rng.standard_normal(20)

    once = clustered(moves, taken, ~taken, days)
    copied = clustered(np.tile(moves, 5), np.tile(taken, 5), np.tile(~taken, 5), days * 5)

    assert copied.edge == pytest.approx(once.edge) and copied.t == pytest.approx(once.t)


def test_what_both_sides_took_does_not_move_the_difference_of_equal_groups() -> None:
    days = [datetime(2026, 11, 9).date() + timedelta(days=i) for i in range(4)]
    moves = np.array([0.02, 0.00, 0.50, 0.50])
    taken, other = np.array([True, False, True, True]), np.array([False, True, True, True])

    assert clustered(moves, taken, other, days).edge == pytest.approx(0.02 / 3)


def test_the_t_of_pure_noise_has_the_spread_of_a_t() -> None:
    """Two thousand made-up samples with a shared move per day and overlapping groups: a |t| of 2 or
    more comes up in about one of twenty, as it should, and not in one of three."""
    rng = np.random.default_rng(3)
    names = np.repeat(np.arange(40), 5)
    days = [datetime(2026, 11, 9).date() + timedelta(days=int(i)) for i in names]
    high = 0
    for _ in range(2000):
        moves = 0.02 * rng.standard_normal(40)[names] + 0.03 * rng.standard_normal(200)
        taken, other = rng.random(200) < 0.6, rng.random(200) < 0.5
        high += abs(clustered(moves, taken, other, days).t) >= 2
    assert 0.03 < high / 2000 < 0.08


# ----------------------------------------------------------------------------- the command


def test_the_command_prints_c_and_d_after_a_and_b(
    world: World, make_settings: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    world.add("APPROVE", TAKE, 0.01)
    world.add("HOLD", TAKE, 0.01)
    settings = make_settings(
        observe_database_url=f"sqlite:///{(tmp_path / 'observe.db').as_posix()}"
    )

    with patch("trading_system.cli.Settings", return_value=settings):
        assert main(["judge-oracle"]) == 0

    out = capsys.readouterr().out
    assert out.index("Question B") < out.index("Question C") < out.index("Question D")
    assert "the model and the rule agree on 1 of 2" in out
    assert "difference" not in out and "%" not in out.split("Question C")[1]  # counts only
