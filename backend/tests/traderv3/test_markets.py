"""Tests for MarketState (traderv3/state/markets.py).

Covers discovery, WS callbacks, edge computation, summary output,
and subscription tracking.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kalshiflow_rl.traderv3.config.config import Config
from kalshiflow_rl.traderv3.state.markets import (
    EventInfo,
    MarketInfo,
    MarketState,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> Config:
    defaults = dict(
        api_key_id="test-key",
        private_key_content="test-secret",
        max_events=5,
        discovery_interval=300,
    )
    defaults.update(overrides)
    return Config(**defaults)


def _make_gateway() -> MagicMock:
    gw = MagicMock()
    gw.get_events = AsyncMock(return_value={"events": [], "cursor": None})
    return gw


def _raw_event(
    event_ticker: str,
    markets: list[dict],
    mutually_exclusive: bool = True,
    title: str = "",
    category: str = "",
) -> dict:
    """Build a raw event dict as returned by GET /events."""
    return {
        "event_ticker": event_ticker,
        "title": title or f"Event {event_ticker}",
        "category": category,
        "series_ticker": "",
        "mutually_exclusive": mutually_exclusive,
        "markets": markets,
    }


def _raw_market(
    ticker: str,
    event_ticker: str = "",
    yes_bid: int = 0,
    yes_ask: int = 0,
    volume: int = 0,
    status: str = "open",
    **kw,
) -> dict:
    return {
        "ticker": ticker,
        "event_ticker": event_ticker,
        "title": f"Market {ticker}",
        "subtitle": "",
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": kw.get("no_bid", 0),
        "no_ask": kw.get("no_ask", 0),
        "last_price": kw.get("last_price", 0),
        "volume": volume,
        "volume_24h": kw.get("volume_24h", 0),
        "open_interest": kw.get("open_interest", 0),
        "status": status,
    }


# ---------------------------------------------------------------------------
# Discovery tests
# ---------------------------------------------------------------------------


class TestDiscover:
    """Test MarketState.discover() with mocked gateway."""

    @pytest.mark.asyncio
    async def test_discover_populates_events(self):
        gw = _make_gateway()
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [
                    _raw_market("MKT-A", "EVT-1", volume=1000),
                    _raw_market("MKT-B", "EVT-1", volume=500),
                ]),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config())
        new = await ms.discover()

        assert "EVT-1" in ms.events
        assert len(ms.events["EVT-1"].markets) == 2
        assert set(new) == {"MKT-A", "MKT-B"}

    @pytest.mark.asyncio
    async def test_discover_limits_to_max_events(self):
        """Only top max_events events by volume are kept."""
        gw = _make_gateway()
        events = []
        for i in range(10):
            events.append(
                _raw_event(f"EVT-{i}", [
                    _raw_market(f"MKT-{i}", f"EVT-{i}", volume=(i + 1) * 100),
                ])
            )
        gw.get_events.return_value = {"events": events, "cursor": None}

        ms = MarketState(data_gateway=gw, config=_make_config(max_events=3))
        await ms.discover()

        assert len(ms.events) == 3
        # Top 3 by volume: EVT-9 (1000), EVT-8 (900), EVT-7 (800)
        assert "EVT-9" in ms.events
        assert "EVT-8" in ms.events
        assert "EVT-7" in ms.events

    @pytest.mark.asyncio
    async def test_discover_prunes_stale_events(self):
        """Events that drop out of top N are removed on re-discover."""
        gw = _make_gateway()
        # First discovery: EVT-OLD
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-OLD", [_raw_market("MKT-OLD", volume=100)]),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config(max_events=1))
        await ms.discover()
        assert "EVT-OLD" in ms.events

        # Second discovery: EVT-NEW replaces EVT-OLD
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-NEW", [_raw_market("MKT-NEW", volume=200)]),
                _raw_event("EVT-OLD", [_raw_market("MKT-OLD", volume=100)]),
            ],
            "cursor": None,
        }
        await ms.discover()
        assert "EVT-NEW" in ms.events
        assert "EVT-OLD" not in ms.events
        assert "MKT-OLD" not in ms.get_all_market_tickers()

    @pytest.mark.asyncio
    async def test_discover_pagination(self):
        """Multiple pages of events are fetched."""
        gw = _make_gateway()
        call_count = 0

        async def paginated_get_events(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {
                    "events": [_raw_event("EVT-1", [_raw_market("MKT-1", volume=100)])],
                    "cursor": "page2",
                }
            return {
                "events": [_raw_event("EVT-2", [_raw_market("MKT-2", volume=200)])],
                "cursor": None,
            }

        gw.get_events = AsyncMock(side_effect=paginated_get_events)
        ms = MarketState(data_gateway=gw, config=_make_config())
        await ms.discover()

        assert len(ms.events) == 2
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_discover_returns_only_new_tickers(self):
        """Second discover() only returns tickers not previously seen."""
        gw = _make_gateway()
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [
                    _raw_market("MKT-A", "EVT-1", volume=500),
                    _raw_market("MKT-B", "EVT-1", volume=500),
                ]),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config())
        new1 = await ms.discover()
        assert len(new1) == 2

        # Add a new market
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [
                    _raw_market("MKT-A", "EVT-1", volume=500),
                    _raw_market("MKT-B", "EVT-1", volume=500),
                    _raw_market("MKT-C", "EVT-1", volume=100),
                ]),
            ],
            "cursor": None,
        }
        new2 = await ms.discover()
        assert new2 == ["MKT-C"]

    @pytest.mark.asyncio
    async def test_discover_skips_events_without_markets(self):
        gw = _make_gateway()
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-EMPTY", []),
                _raw_event("EVT-OK", [_raw_market("MKT-1", volume=100)]),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config())
        await ms.discover()
        assert "EVT-EMPTY" not in ms.events
        assert "EVT-OK" in ms.events

    @pytest.mark.asyncio
    async def test_discover_updates_metadata(self):
        """Re-discovery updates event title/category."""
        gw = _make_gateway()
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [_raw_market("MKT-A", volume=100)],
                           title="Old Title", category="sports"),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config())
        await ms.discover()
        assert ms.events["EVT-1"].title == "Old Title"

        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [_raw_market("MKT-A", volume=100)],
                           title="New Title", category="crypto"),
            ],
            "cursor": None,
        }
        await ms.discover()
        assert ms.events["EVT-1"].title == "New Title"
        assert ms.events["EVT-1"].category == "crypto"


# ---------------------------------------------------------------------------
# WS callback tests: orderbook snapshot
# ---------------------------------------------------------------------------


class TestOnOrderbookSnapshot:
    """Test on_orderbook_snapshot() updating BBO."""

    def _seeded_state(self) -> MarketState:
        """Return a MarketState with one event pre-populated."""
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["MKT-A"] = MarketInfo(ticker="MKT-A", event_ticker="EVT-1")
        event.markets["MKT-B"] = MarketInfo(ticker="MKT-B", event_ticker="EVT-1")
        ms._events["EVT-1"] = event
        ms._ticker_to_event["MKT-A"] = "EVT-1"
        ms._ticker_to_event["MKT-B"] = "EVT-1"
        return ms

    @pytest.mark.asyncio
    async def test_updates_bbo_from_snapshot(self):
        ms = self._seeded_state()
        await ms.on_orderbook_snapshot({
            "market_ticker": "MKT-A",
            "yes": [[45, 10], [44, 20]],
            "no": [[52, 15]],
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.yes_bid == 45
        assert mkt.yes_ask == 48  # 100 - 52
        assert mkt.no_bid == 52
        assert mkt.no_ask == 55  # 100 - 45

    @pytest.mark.asyncio
    async def test_empty_levels_zero_bbo(self):
        ms = self._seeded_state()
        await ms.on_orderbook_snapshot({
            "market_ticker": "MKT-A",
            "yes": [],
            "no": [],
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.yes_bid == 0
        assert mkt.yes_ask == 0

    @pytest.mark.asyncio
    async def test_unknown_ticker_ignored(self):
        ms = self._seeded_state()
        # Should not raise
        await ms.on_orderbook_snapshot({
            "market_ticker": "UNKNOWN",
            "yes": [[50, 10]],
            "no": [[55, 10]],
        })

    @pytest.mark.asyncio
    async def test_snapshot_triggers_edge_recompute(self):
        ms = self._seeded_state()
        # Set MKT-A: ask=48, MKT-B: ask=48 -> sum=96, long_edge=4
        await ms.on_orderbook_snapshot({
            "market_ticker": "MKT-A",
            "yes": [[45, 10]],
            "no": [[52, 10]],
        })
        await ms.on_orderbook_snapshot({
            "market_ticker": "MKT-B",
            "yes": [[44, 10]],
            "no": [[52, 10]],
        })
        event = ms.events["EVT-1"]
        assert event.long_edge_cents == 100.0 - (48 + 48)  # 4.0
        assert event.long_edge_cents == 4.0

    @pytest.mark.asyncio
    async def test_updated_at_set(self):
        ms = self._seeded_state()
        before = time.time()
        await ms.on_orderbook_snapshot({
            "market_ticker": "MKT-A",
            "yes": [[50, 10]],
            "no": [[55, 10]],
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.updated_at >= before


# ---------------------------------------------------------------------------
# WS callback tests: ticker
# ---------------------------------------------------------------------------


class TestOnTicker:
    """Test on_ticker() updating prices and volume."""

    def _seeded_state(self) -> MarketState:
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["MKT-A"] = MarketInfo(
            ticker="MKT-A", event_ticker="EVT-1", yes_bid=40, yes_ask=45
        )
        ms._events["EVT-1"] = event
        ms._ticker_to_event["MKT-A"] = "EVT-1"
        return ms

    @pytest.mark.asyncio
    async def test_updates_bid_ask(self):
        ms = self._seeded_state()
        await ms.on_ticker({
            "market_ticker": "MKT-A",
            "yes_bid": 42,
            "yes_ask": 47,
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.yes_bid == 42
        assert mkt.yes_ask == 47

    @pytest.mark.asyncio
    async def test_updates_volume_and_oi(self):
        ms = self._seeded_state()
        await ms.on_ticker({
            "market_ticker": "MKT-A",
            "volume": 5000,
            "open_interest": 200,
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.volume == 5000
        assert mkt.open_interest == 200

    @pytest.mark.asyncio
    async def test_updates_price(self):
        ms = self._seeded_state()
        await ms.on_ticker({
            "market_ticker": "MKT-A",
            "price": 43,
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.last_price == 43

    @pytest.mark.asyncio
    async def test_partial_update_preserves_existing(self):
        """Fields not in the message stay unchanged."""
        ms = self._seeded_state()
        await ms.on_ticker({
            "market_ticker": "MKT-A",
            "volume": 999,
        })
        mkt = ms.events["EVT-1"].markets["MKT-A"]
        assert mkt.yes_bid == 40  # unchanged
        assert mkt.volume == 999

    @pytest.mark.asyncio
    async def test_unknown_ticker_ignored(self):
        ms = self._seeded_state()
        await ms.on_ticker({"market_ticker": "UNKNOWN", "price": 50})


# ---------------------------------------------------------------------------
# WS callback tests: trade
# ---------------------------------------------------------------------------


class TestOnTrade:
    """Test on_trade() updating last_price."""

    @pytest.mark.asyncio
    async def test_updates_last_price(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1")
        event.markets["MKT-A"] = MarketInfo(
            ticker="MKT-A", event_ticker="EVT-1", last_price=40
        )
        ms._events["EVT-1"] = event
        ms._ticker_to_event["MKT-A"] = "EVT-1"

        await ms.on_trade({"market_ticker": "MKT-A", "yes_price": 55})
        assert event.markets["MKT-A"].last_price == 55

    @pytest.mark.asyncio
    async def test_trade_no_yes_price_preserves(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1")
        event.markets["MKT-A"] = MarketInfo(
            ticker="MKT-A", event_ticker="EVT-1", last_price=40
        )
        ms._events["EVT-1"] = event
        ms._ticker_to_event["MKT-A"] = "EVT-1"

        await ms.on_trade({"market_ticker": "MKT-A"})
        assert event.markets["MKT-A"].last_price == 40

    @pytest.mark.asyncio
    async def test_unknown_ticker_ignored(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        await ms.on_trade({"market_ticker": "UNKNOWN", "yes_price": 50})


# ---------------------------------------------------------------------------
# Edge computation tests
# ---------------------------------------------------------------------------


class TestRecomputeEdges:
    """Test _recompute_edges() for ME and non-ME events."""

    def test_me_event_long_edge(self):
        """Long edge = 100 - sum(asks). Positive = profitable."""
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["A"] = MarketInfo(ticker="A", event_ticker="EVT-1",
                                        yes_ask=30, yes_bid=28, status="open")
        event.markets["B"] = MarketInfo(ticker="B", event_ticker="EVT-1",
                                        yes_ask=30, yes_bid=28, status="open")
        event.markets["C"] = MarketInfo(ticker="C", event_ticker="EVT-1",
                                        yes_ask=35, yes_bid=33, status="open")
        ms._recompute_edges(event)
        # sum_asks = 30+30+35 = 95, long_edge = 100-95 = 5
        assert event.long_edge_cents == 5.0
        # sum_bids = 28+28+33 = 89, short_edge = 89-100 = -11
        assert event.short_edge_cents == -11.0

    def test_me_event_short_edge(self):
        """Short edge positive when sum(bids) > 100."""
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["A"] = MarketInfo(ticker="A", event_ticker="EVT-1",
                                        yes_ask=55, yes_bid=53, status="open")
        event.markets["B"] = MarketInfo(ticker="B", event_ticker="EVT-1",
                                        yes_ask=55, yes_bid=53, status="open")
        ms._recompute_edges(event)
        # sum_bids = 53+53 = 106, short_edge = 106-100 = 6
        assert event.short_edge_cents == 6.0

    def test_non_me_event_zero_edges(self):
        """Non-mutually-exclusive events always have 0 edge."""
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=False)
        event.markets["A"] = MarketInfo(ticker="A", event_ticker="EVT-1",
                                        yes_ask=30, yes_bid=28, status="open")
        ms._recompute_edges(event)
        assert event.long_edge_cents == 0.0
        assert event.short_edge_cents == 0.0

    def test_no_open_markets_zero_edges(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["A"] = MarketInfo(ticker="A", event_ticker="EVT-1",
                                        yes_ask=30, yes_bid=28, status="closed")
        ms._recompute_edges(event)
        assert event.long_edge_cents == 0.0
        assert event.short_edge_cents == 0.0

    def test_markets_with_zero_ask_skipped(self):
        """Markets with yes_ask=0 are excluded from edge calc."""
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        event.markets["A"] = MarketInfo(ticker="A", event_ticker="EVT-1",
                                        yes_ask=50, yes_bid=48, status="open")
        event.markets["B"] = MarketInfo(ticker="B", event_ticker="EVT-1",
                                        yes_ask=0, yes_bid=0, status="open")
        ms._recompute_edges(event)
        # Only A counted: long_edge = 100-50 = 50
        assert event.long_edge_cents == 50.0

    def test_empty_markets_zero_edges(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1", mutually_exclusive=True)
        ms._recompute_edges(event)
        assert event.long_edge_cents == 0.0
        assert event.short_edge_cents == 0.0


# ---------------------------------------------------------------------------
# get_summary tests
# ---------------------------------------------------------------------------


class TestGetSummary:
    """Test get_summary() output format."""

    def _populated_state(self) -> MarketState:
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        e1 = EventInfo(event_ticker="EVT-1", title="Election", category="politics",
                       mutually_exclusive=True, long_edge_cents=5.0, short_edge_cents=-3.0)
        e1.markets["MKT-A"] = MarketInfo(
            ticker="MKT-A", event_ticker="EVT-1", title="Candidate A",
            yes_bid=45, yes_ask=48, volume=1000, last_price=47, status="open",
        )
        e1.markets["MKT-B"] = MarketInfo(
            ticker="MKT-B", event_ticker="EVT-1", title="Candidate B",
            yes_bid=50, yes_ask=53, volume=800, last_price=51, status="open",
        )
        e2 = EventInfo(event_ticker="EVT-2", title="Weather", category="climate",
                       mutually_exclusive=True, long_edge_cents=0.0, short_edge_cents=0.0)
        e2.markets["MKT-C"] = MarketInfo(
            ticker="MKT-C", event_ticker="EVT-2", title="Rain",
            yes_bid=30, yes_ask=35, volume=200, last_price=32, status="open",
        )
        ms._events["EVT-1"] = e1
        ms._events["EVT-2"] = e2
        ms._ticker_to_event.update({"MKT-A": "EVT-1", "MKT-B": "EVT-1", "MKT-C": "EVT-2"})
        return ms

    def test_summary_structure(self):
        ms = self._populated_state()
        s = ms.get_summary()
        assert "events" in s
        assert "total_markets" in s
        assert s["total_markets"] == 3

    def test_events_sorted_by_edge_magnitude(self):
        ms = self._populated_state()
        s = ms.get_summary()
        # EVT-1 has |5|+|3|=8, EVT-2 has 0 -> EVT-1 first
        assert s["events"][0]["event_ticker"] == "EVT-1"
        assert s["events"][1]["event_ticker"] == "EVT-2"

    def test_market_fields(self):
        ms = self._populated_state()
        s = ms.get_summary()
        mkt = s["events"][0]["markets"][0]
        assert "ticker" in mkt
        assert "title" in mkt
        assert "yes_bid" in mkt
        assert "yes_ask" in mkt
        assert "spread" in mkt
        assert "volume" in mkt
        assert "last_price" in mkt

    def test_spread_calculation(self):
        ms = self._populated_state()
        s = ms.get_summary()
        mkts = {m["ticker"]: m for m in s["events"][0]["markets"]}
        assert mkts["MKT-A"]["spread"] == 3  # 48-45
        assert mkts["MKT-B"]["spread"] == 3  # 53-50

    def test_closed_markets_excluded(self):
        ms = self._populated_state()
        ms.events["EVT-1"].markets["MKT-A"].status = "closed"
        s = ms.get_summary()
        tickers = [m["ticker"] for ev in s["events"] for m in ev["markets"]]
        assert "MKT-A" not in tickers
        assert s["total_markets"] == 2

    def test_empty_state_summary(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        s = ms.get_summary()
        assert s == {"events": [], "total_markets": 0}

    def test_edge_rounding(self):
        ms = self._populated_state()
        s = ms.get_summary()
        # Edges should be rounded to 1 decimal
        assert s["events"][0]["long_edge_cents"] == 5.0
        assert s["events"][0]["short_edge_cents"] == -3.0


# ---------------------------------------------------------------------------
# Accessor tests
# ---------------------------------------------------------------------------


class TestAccessors:
    """Test get_event, get_all_market_tickers, subscription tracking."""

    def _seeded_state(self) -> MarketState:
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        event = EventInfo(event_ticker="EVT-1")
        event.markets["MKT-A"] = MarketInfo(ticker="MKT-A", event_ticker="EVT-1")
        event.markets["MKT-B"] = MarketInfo(ticker="MKT-B", event_ticker="EVT-1")
        ms._events["EVT-1"] = event
        ms._ticker_to_event["MKT-A"] = "EVT-1"
        ms._ticker_to_event["MKT-B"] = "EVT-1"
        return ms

    def test_get_event(self):
        ms = self._seeded_state()
        assert ms.get_event("EVT-1") is not None
        assert ms.get_event("MISSING") is None

    def test_get_event_for_market(self):
        ms = self._seeded_state()
        evt = ms.get_event_for_market("MKT-A")
        assert evt is not None
        assert evt.event_ticker == "EVT-1"
        assert ms.get_event_for_market("UNKNOWN") is None

    def test_get_all_market_tickers(self):
        ms = self._seeded_state()
        tickers = ms.get_all_market_tickers()
        assert set(tickers) == {"MKT-A", "MKT-B"}

    def test_subscription_tracking(self):
        ms = self._seeded_state()
        new = ms.get_new_tickers_for_subscription()
        assert set(new) == {"MKT-A", "MKT-B"}

        ms.mark_subscribed(["MKT-A"])
        new = ms.get_new_tickers_for_subscription()
        assert new == ["MKT-B"]

        ms.mark_subscribed(["MKT-B"])
        assert ms.get_new_tickers_for_subscription() == []


# ---------------------------------------------------------------------------
# Lifecycle tests
# ---------------------------------------------------------------------------


class TestLifecycle:
    """Test start() and stop()."""

    @pytest.mark.asyncio
    async def test_start_runs_discovery(self):
        gw = _make_gateway()
        gw.get_events.return_value = {
            "events": [
                _raw_event("EVT-1", [_raw_market("MKT-A", volume=100)]),
            ],
            "cursor": None,
        }
        ms = MarketState(data_gateway=gw, config=_make_config())
        await ms.start()
        assert "EVT-1" in ms.events
        assert ms._discovery_task is not None
        await ms.stop()
        assert ms._discovery_task is None

    @pytest.mark.asyncio
    async def test_stop_cancels_task(self):
        gw = _make_gateway()
        gw.get_events.return_value = {"events": [], "cursor": None}
        ms = MarketState(data_gateway=gw, config=_make_config())
        await ms.start()
        task = ms._discovery_task
        assert task is not None
        await ms.stop()
        assert task.cancelled() or task.done()

    @pytest.mark.asyncio
    async def test_stop_idempotent(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        # stop without start should not raise
        await ms.stop()


# ---------------------------------------------------------------------------
# Orderbook delta (no-op for MVP)
# ---------------------------------------------------------------------------


class TestOnOrderbookDelta:
    """on_orderbook_delta is a no-op for MVP."""

    @pytest.mark.asyncio
    async def test_delta_noop(self):
        ms = MarketState(data_gateway=_make_gateway(), config=_make_config())
        # Should not raise
        await ms.on_orderbook_delta({"market_ticker": "MKT-A", "price": 50, "delta": 5})
