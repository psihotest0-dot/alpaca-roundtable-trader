"""The `oracle_facts` row (docs/oracle-provider-task.md, section 5.5): one per question, written before
the answer, with "no news" told apart from "not read", and never in the way of a signal."""

import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.news import news_item
from tests.fixtures.oracles import ScriptedOracle
from trading_system.domain.enums import OracleVerdict
from trading_system.oracle.facts import FACTS_EVENT
from trading_system.storage.news import NewsRepository, open_news_store
from trading_system.storage.repositories import AuditRepository

UTC = timezone.utc
RunCycle = Callable[..., SimpleNamespace]


@pytest.fixture
def repo(tmp_path: Any, db_url: str) -> NewsRepository:
    return open_news_store(f"sqlite:///{(tmp_path / 'news.db').as_posix()}", db_url)


def _facts(session_factory: Any) -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    found = AuditRepository(session_factory).events(
        FACTS_EVENT, now - timedelta(minutes=5), now + timedelta(minutes=5)
    )
    return [details for _, details in found]


def _use(repo: Any) -> Callable[[Any], None]:
    return lambda cycle: setattr(cycle, "news", repo)


def test_the_row_says_what_the_model_was_asked_with(
    run_cycle: RunCycle, repo: NewsRepository, session_factory: Any
) -> None:
    now = datetime.now(UTC)
    repo.save(
        [
            news_item(1, ["AAPL"], now - timedelta(hours=1), headline="Apple Opens a Store"),
            news_item(
                2, ["AAPL"], now - timedelta(hours=30), headline="Apple Cuts 2027 Sales Forecast"
            ),
        ],
        seen_at=now - timedelta(minutes=30),
    )
    oracle = ScriptedOracle(OracleVerdict.APPROVE)

    run_cycle(oracle=oracle, live_price_factor=0.997, tweak=_use(repo))

    (request,), (row,) = oracle.requests, _facts(session_factory)
    assert row["signal_id"] == request.signal.signal_id and row["symbol"] == "AAPL"
    assert row["live_price"] == str(request.live_price)
    assert float(row["bar_close"]) == pytest.approx(request.technicals["close"], abs=1e-3)
    assert row["away_pct"] == pytest.approx(-0.3, abs=0.01)  # with its sign: the price fell
    assert row["volume_ratio"] == request.volume_ratio
    assert row["news"] == 2 and row["news_known"] is True
    assert datetime.fromisoformat(row["asked_at"]) >= now
    register = row["register"]
    assert register["reader"] == "rules-1" and register["status"] == "bad_event"
    (event,) = register["events"]
    assert event["type"] == "guidance_cut" and event["age_hours"] == 30
    assert event["quote"] == "Cuts 2027 Sales Forecast" and event["article_id"] == 2


def test_no_news_is_zero_and_known(
    run_cycle: RunCycle, repo: NewsRepository, session_factory: Any
) -> None:
    run_cycle(oracle=ScriptedOracle(OracleVerdict.APPROVE), tweak=_use(repo))

    (row,) = _facts(session_factory)
    assert row["news"] == 0 and row["news_known"] is True
    assert row["register"]["status"] == "clean" and row["register"]["events"] == []


class _Broken:
    def for_symbol(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("database is locked")


@pytest.mark.parametrize("store", [None, _Broken()])
def test_a_store_that_was_not_read_is_unknown_never_clean(
    run_cycle: RunCycle, session_factory: Any, store: Any
) -> None:
    cycle = run_cycle(oracle=ScriptedOracle(OracleVerdict.APPROVE), tweak=_use(store))

    (row,) = _facts(session_factory)
    assert row["news"] == 0 and row["news_known"] is False
    assert row["register"]["status"] == "unknown"
    assert cycle.report.submitted == 1


def test_the_row_is_there_before_the_answer(run_cycle: RunCycle, session_factory: Any) -> None:
    seen: list[int] = []

    class Looking(ScriptedOracle):
        def evaluate(self, request: Any) -> Any:
            seen.append(len(_facts(session_factory)))
            return super().evaluate(request)

    run_cycle(oracle=Looking(OracleVerdict.VETO))

    assert seen == [1] and len(_facts(session_factory)) == 1


def test_a_journal_that_cannot_be_written_never_stops_the_question(
    run_cycle: RunCycle, session_factory: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def break_the_journal(cycle: Any) -> None:
        def refuse(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("disk full")

        monkey = SimpleNamespace(record=refuse)
        cycle.audit_repo = monkey

    oracle = ScriptedOracle(OracleVerdict.APPROVE)
    with caplog.at_level(logging.WARNING):
        run_cycle(oracle=oracle, tweak=break_the_journal)

    assert len(oracle.requests) == 1
    assert "Could not journal the facts of the question about AAPL" in caplog.text


def test_without_an_oracle_there_is_no_question_and_no_row(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    run_cycle(oracle=None)

    assert _facts(session_factory) == []
