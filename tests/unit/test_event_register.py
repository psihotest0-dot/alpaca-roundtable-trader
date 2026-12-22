"""The event register (oracle/events.py): what a headline says happened, to whom, and the one status a
stock gets from it. The headlines are real ones or real ones with another name."""

from datetime import datetime, timedelta, timezone

import pytest

from trading_system.oracle.events import (
    RULES,
    Event,
    EventType,
    Status,
    names_of,
    read_article,
    status_of,
)
from trading_system.storage.news import StoredNews

UTC = timezone.utc
NOW = datetime(2026, 12, 22, 15, 0, tzinfo=UTC)


def _article(headline: str, symbol: str) -> StoredNews:
    published = NOW - timedelta(hours=5)
    return StoredNews(
        id=7,
        source="benzinga",
        headline=headline,
        summary="",
        content="",
        url=None,
        created_at=published,
        first_seen_at=published,
        symbols=(symbol,),
    )


def _kinds(headline: str, symbol: str) -> set[str]:
    return {e.type.value for e in read_article(_article(headline, symbol), symbol)}


@pytest.mark.parametrize(
    ("symbol", "headline", "kind"),
    [
        ("NKE", "Nike Cuts Full-Year Revenue Outlook", "guidance_cut"),
        ("ADP", "ADP Raises Full-Year Guidance", "guidance_raise"),
        ("MSTR", "MicroStrategy Announces Convertible Senior Notes Offering", "share_offering"),
        ("IBM", "EU Sues IBM Over Cloud Licences", "state_action"),
        ("META", "Meta Fined 200 Million by European Commission", "state_action"),
        ("SMR", "NuScale Power (NYSE: SMR) Trading Halted, News Pending", "trading_halt"),
        ("TRGP", "Targa Resources Corp. to Acquire Kinetik Holdings Inc.", "acquisition"),
        ("LOW", "KGI Securities Downgrades Lowe's to Neutral", "downgrade"),
        ("NVDA", "Stifel Maintains Buy on NVIDIA, Lowers Price Target to $205", "target_cut"),
        ("KEYS", "Keysight Technologies Reports Fourth Quarter 2026 Financial Results", "results"),
    ],
)
def test_each_kind_of_event_is_read_and_names_the_company(
    symbol: str, headline: str, kind: str
) -> None:
    (event,) = read_article(_article(headline, symbol), symbol)

    assert event.type.value == kind and event.named and not event.hedged
    assert event.quote and event.quote in headline  # word for word


@pytest.mark.parametrize(
    ("symbol", "headline"),
    [
        ("GS", "Goldman Sachs Downgrades Waste Connections to Neutral"),  # the analyst speaks
        ("GS", "Goldman Sachs Lowers Gold Price Forecast"),
        ("CSCO", "HSBC Upgrades Cisco to Buy"),  # "to Buy" is a rating
        ("NKE", "Nike Expected at Lower End of Guidance"),
        ("NKE", "Analysts Slash Their Forecasts On Nike"),
        ("NVDA", "DOJ Charges Three Defendants in Conspiracy to Divert NVIDIA Technology"),
        ("NVDA", "NVIDIA Settles SEC Charges"),
        ("MSTR", "MicroStrategy Completes Convertible Senior Notes Offering"),  # old news
        ("MCD", "McDonald's Opens a Restaurant"),
    ],
)
def test_what_is_not_an_event_of_the_company(symbol: str, headline: str) -> None:
    assert _kinds(headline, symbol) == set()


def test_a_bank_that_is_downgraded_itself_is_the_object_not_the_speaker() -> None:
    assert _kinds("Goldman Sachs Downgraded to Sell by KGI Securities", "GS") == {"downgrade"}


def test_the_wrong_company_of_the_source_is_not_named() -> None:
    (event,) = read_article(_article("Cresco Labs Cuts 2026 Revenue Outlook", "CL"), "CL")

    assert event.type is EventType.GUIDANCE_CUT and not event.named


def test_another_company_with_the_same_first_word_is_not_named() -> None:
    (german,) = read_article(_article("Merck KGaA Cuts 2026 Sales Forecast", "MRK"), "MRK")
    (american,) = read_article(_article("Merck Cuts 2026 Sales Forecast", "MRK"), "MRK")

    assert not german.named and american.named


def test_the_price_target_of_a_headline_is_not_the_retailer() -> None:
    (event,) = read_article(_article("Baird Lowers Price Target to $90", "TGT"), "TGT")

    assert not event.named


@pytest.mark.parametrize(
    ("symbol", "headline"),
    [
        ("PFE", "Pfizer in Talks to be Acquired"),
        ("TSLA", "Tesla Reportedly to Acquire Emag"),
    ],
)
def test_something_only_said_is_marked_and_makes_a_rumour(symbol: str, headline: str) -> None:
    (event,) = read_article(_article(headline, symbol), symbol)

    assert event.type is EventType.ACQUISITION and event.hedged
    assert status_of([event]) is Status.RUMOUR


def test_a_stock_without_an_official_name_is_never_named_by_accident() -> None:
    assert names_of("NOSUCH") == ()


def test_there_is_one_rule_for_each_kind() -> None:
    assert [kind for kind, _ in RULES] == list(EventType)


# ------------------------------------------------------------------------------- the status


def _event(kind: EventType, *, named: bool = True, hedged: bool = False) -> Event:
    return Event(kind, 1, NOW - timedelta(hours=1), "quote", named, hedged)


CUT, RAISE = EventType.GUIDANCE_CUT, EventType.GUIDANCE_RAISE


@pytest.mark.parametrize(
    ("events", "status"),
    [
        (None, Status.UNKNOWN),
        ([], Status.CLEAN),
        ([_event(EventType.RESULTS)], Status.CLEAN),
        ([_event(CUT)], Status.BAD_EVENT),
        ([_event(EventType.DOWNGRADE), _event(EventType.SHARE_OFFERING)], Status.BAD_EVENT),
        ([_event(CUT, named=False)], Status.UNCLEAR),
        ([_event(CUT), _event(RAISE)], Status.UNCLEAR),  # two articles contradict each other
        ([_event(EventType.TRADING_HALT), _event(RAISE)], Status.BAD_EVENT),
        ([_event(EventType.DOWNGRADE), _event(EventType.ACQUISITION)], Status.ACQUISITION),
        ([_event(EventType.TARGET_CUT)], Status.DOWNGRADE),
        ([_event(EventType.DOWNGRADE, named=False)], Status.CLEAN),
        ([_event(CUT, hedged=True)], Status.RUMOUR),
        ([_event(EventType.ACQUISITION, hedged=True)], Status.RUMOUR),
    ],
)
def test_one_status_in_the_registered_order(events: list[Event] | None, status: Status) -> None:
    assert status_of(events) is status


def test_the_journal_keeps_the_age_and_the_quote() -> None:
    details = _event(CUT).as_details(NOW)

    assert details == {
        "type": "guidance_cut",
        "article_id": 1,
        "age_hours": 1,
        "quote": "quote",
        "named": True,
        "hedged": False,
    }
