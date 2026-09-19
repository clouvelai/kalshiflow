"""Central market state store with event discovery and real-time WS updates.

Purpose: Single source of truth for all tracked events and their markets.
Replaces EventArbIndex, EventArbMonitor, TopVolumeDiscovery, and
MarketPriceSyncer with a unified, simpler design.

Key Responsibilities:
- Discover top events by volume via REST API (paginated)
- Maintain BBO (best bid/offer) from WS orderbook snapshots
- Track ticker and trade updates in real time
- Compute mutually-exclusive arb edges (long and short)
- Provide structured summaries for agent context injection

Architecture Position:
- Receives raw WS messages from WSMultiplexer callbacks
- Reads REST data through KalshiGateway
- Consumed by PortfolioState, Captain agent, and the HTTP status endpoint

Design Principles:
- No locks needed for single-threaded asyncio (but asyncio.Lock kept for
  safety if discover() is called concurrently from multiple tasks)
- Dataclasses for MarketInfo/EventInfo — mutable, updated in place
- Edge recomputation is O(N_markets) per event, triggered on every BBO change
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

if TYPE_CHECKING:
    from ..config.config import Config
    from ..gateway.client import KalshiGateway

logger = logging.getLogger("kalshiflow_rl.traderv3.state.markets")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class MarketInfo:
    """Single market within an event."""

    ticker: str
    event_ticker: str
    title: str = ""
    subtitle: str = ""
    yes_bid: int = 0
    yes_ask: int = 0
    no_bid: int = 0
    no_ask: int = 0
    last_price: int = 0
    volume: int = 0
    volume_24h: int = 0
    open_interest: int = 0
    status: str = "open"
    updated_at: float = 0.0


@dataclass
class EventInfo:
    """Event with its markets and computed arb edges.

    Edge conventions (in cents):
    - long_edge_cents > 0 → buying YES on every market totals < 100c → profit
    - short_edge_cents > 0 → selling YES on every market totals > 100c → profit
    """

    event_ticker: str
    title: str = ""
    category: str = ""
    series_ticker: str = ""
    mutually_exclusive: bool = True
    markets: Dict[str, MarketInfo] = field(default_factory=dict)
    long_edge_cents: float = 0.0
    short_edge_cents: float = 0.0
    updated_at: float = 0.0


# ---------------------------------------------------------------------------
# MarketState
# ---------------------------------------------------------------------------


class MarketState:
    """Central market state store with discovery and WS update handling.

    Usage::

        ms = MarketState(data_gateway=gw, config=cfg)
        await ms.start()          # initial discovery + background loop
        # ... register WS callbacks ...
        await ms.stop()
    """

    def __init__(self, data_gateway: "KalshiGateway", config: "Config") -> None:
        self._gw = data_gateway
        self._config = config

        self._events: Dict[str, EventInfo] = {}
        self._ticker_to_event: Dict[str, str] = {}  # market_ticker -> event_ticker
        self._subscribed_tickers: Set[str] = set()

        self._discovery_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Run initial discovery and start the background refresh loop."""
        await self.discover()
        self._discovery_task = asyncio.create_task(self._discovery_loop())

    async def stop(self) -> None:
        """Cancel the background discovery loop."""
        if self._discovery_task:
            self._discovery_task.cancel()
            try:
                await self._discovery_task
            except asyncio.CancelledError:
                pass
            self._discovery_task = None

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    async def discover(self) -> List[str]:
        """Discover top events by volume from the REST API.

        Steps:
        1. Paginate GET /events?status=open&with_nested_markets=true
        2. Score each event by total volume across its markets
        3. Keep top config.max_events
        4. Return list of NEW market tickers needing WS subscription

        Returns:
            List of market tickers that were added (not previously tracked).
        """
        async with self._lock:
            all_events: List[Dict[str, Any]] = []
            cursor: Optional[str] = None

            # Paginate through events
            for _ in range(20):  # safety cap on pages
                data = await self._gw.get_events(
                    status="open",
                    with_nested_markets=True,
                    limit=200,
                    cursor=cursor,
                )
                batch = data.get("events", [])
                all_events.extend(batch)
                cursor = data.get("cursor")
                if not cursor or not batch:
                    break

            # Score by total volume
            scored: List[tuple] = []
            for raw_event in all_events:
                raw_markets = raw_event.get("markets", [])
                if not raw_markets:
                    continue
                total_volume = sum(m.get("volume", 0) for m in raw_markets)
                scored.append((total_volume, raw_event))

            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[: self._config.max_events]

            new_tickers: List[str] = []

            # Build / update EventInfo objects
            seen_event_tickers: Set[str] = set()
            for _vol, raw_event in top:
                et = raw_event.get("event_ticker", "")
                if not et:
                    continue
                seen_event_tickers.add(et)

                event = self._events.get(et)
                if event is None:
                    event = EventInfo(
                        event_ticker=et,
                        title=raw_event.get("title", ""),
                        category=raw_event.get("category", ""),
                        series_ticker=raw_event.get("series_ticker", ""),
                        mutually_exclusive=raw_event.get(
                            "mutually_exclusive", True
                        ),
                    )
                    self._events[et] = event
                else:
                    # Update metadata that may have changed
                    event.title = raw_event.get("title", event.title)
                    event.category = raw_event.get("category", event.category)

                for raw_mkt in raw_event.get("markets", []):
                    ticker = raw_mkt.get("ticker", "")
                    if not ticker:
                        continue

                    mkt = event.markets.get(ticker)
                    if mkt is None:
                        mkt = MarketInfo(
                            ticker=ticker,
                            event_ticker=et,
                            title=raw_mkt.get("title", ""),
                            subtitle=raw_mkt.get("subtitle", ""),
                            yes_bid=raw_mkt.get("yes_bid", 0),
                            yes_ask=raw_mkt.get("yes_ask", 0),
                            no_bid=raw_mkt.get("no_bid", 0),
                            no_ask=raw_mkt.get("no_ask", 0),
                            last_price=raw_mkt.get("last_price", 0),
                            volume=raw_mkt.get("volume", 0),
                            volume_24h=raw_mkt.get("volume_24h", 0),
                            open_interest=raw_mkt.get("open_interest", 0),
                            status=raw_mkt.get("status", "open"),
                            updated_at=time.time(),
                        )
                        event.markets[ticker] = mkt
                        if ticker not in self._ticker_to_event:
                            new_tickers.append(ticker)
                    else:
                        # Refresh REST-sourced fields
                        mkt.volume = raw_mkt.get("volume", mkt.volume)
                        mkt.volume_24h = raw_mkt.get("volume_24h", mkt.volume_24h)
                        mkt.open_interest = raw_mkt.get(
                            "open_interest", mkt.open_interest
                        )
                        mkt.status = raw_mkt.get("status", mkt.status)
                        # Only update BBO from REST if WS hasn't touched it
                        if mkt.updated_at == 0.0:
                            mkt.yes_bid = raw_mkt.get("yes_bid", mkt.yes_bid)
                            mkt.yes_ask = raw_mkt.get("yes_ask", mkt.yes_ask)

                    self._ticker_to_event[ticker] = et

                self._recompute_edges(event)

            # Prune events that fell out of the top set
            stale = [
                et
                for et in list(self._events.keys())
                if et not in seen_event_tickers
            ]
            for et in stale:
                event = self._events.pop(et, None)
                if event:
                    for ticker in event.markets:
                        self._ticker_to_event.pop(ticker, None)
                        self._subscribed_tickers.discard(ticker)

            logger.info(
                "Discovery: %d events, %d markets (%d new tickers)",
                len(self._events),
                len(self._ticker_to_event),
                len(new_tickers),
            )
            return new_tickers

    async def _discovery_loop(self) -> None:
        """Background loop: re-discover every config.discovery_interval seconds."""
        while True:
            await asyncio.sleep(self._config.discovery_interval)
            try:
                new_tickers = await self.discover()
                if new_tickers:
                    logger.info(
                        "Discovery found %d new tickers to subscribe",
                        len(new_tickers),
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Discovery loop failed")

    # ------------------------------------------------------------------
    # WS callbacks
    # ------------------------------------------------------------------

    async def on_orderbook_raw(self, msg: dict) -> None:
        """Dispatch orderbook_delta channel messages.

        The ``orderbook_delta`` WS channel delivers two message shapes:
        - **snapshot**: has ``yes`` / ``no`` lists → ``on_orderbook_snapshot``
        - **delta**: has ``price`` + ``delta`` fields → ``on_orderbook_delta``
        """
        if "yes" in msg or "no" in msg:
            await self.on_orderbook_snapshot(msg)
        else:
            await self.on_orderbook_delta(msg)

    async def on_orderbook_snapshot(self, msg: dict) -> None:
        """Handle orderbook_delta snapshot — update BBO.

        Snapshot format::

            {
                "market_ticker": "...",
                "yes": [[price, qty], ...],   # bid levels
                "no":  [[price, qty], ...],   # NO bid levels
            }

        YES ask = 100 - NO best bid.
        """
        ticker = msg.get("market_ticker", "")
        if ticker not in self._ticker_to_event:
            return

        yes_levels = msg.get("yes", [])
        no_levels = msg.get("no", [])

        yes_bid = yes_levels[0][0] if yes_levels else 0
        no_bid = no_levels[0][0] if no_levels else 0
        yes_ask = (100 - no_bid) if no_bid else 0

        event_ticker = self._ticker_to_event[ticker]
        event = self._events.get(event_ticker)
        if not event:
            return

        mkt = event.markets.get(ticker)
        if not mkt:
            return

        mkt.yes_bid = yes_bid
        mkt.yes_ask = yes_ask
        mkt.no_bid = no_bid
        mkt.no_ask = (100 - yes_bid) if yes_bid else 0
        mkt.updated_at = time.time()

        self._recompute_edges(event)

    async def on_orderbook_delta(self, msg: dict) -> None:
        """Handle orderbook_delta delta message.

        For MVP we rely on snapshots for BBO. Full incremental book
        maintenance is deferred to a future iteration.
        """
        pass

    async def on_ticker(self, msg: dict) -> None:
        """Handle ticker update — price, volume, OI changes."""
        ticker = msg.get("market_ticker", "")
        if ticker not in self._ticker_to_event:
            return

        event_ticker = self._ticker_to_event[ticker]
        event = self._events.get(event_ticker)
        if not event:
            return

        mkt = event.markets.get(ticker)
        if not mkt:
            return

        if msg.get("yes_bid"):
            mkt.yes_bid = msg["yes_bid"]
        if msg.get("yes_ask"):
            mkt.yes_ask = msg["yes_ask"]
        if msg.get("volume"):
            mkt.volume = msg["volume"]
        if msg.get("open_interest"):
            mkt.open_interest = msg["open_interest"]
        if msg.get("price"):
            mkt.last_price = msg["price"]
        mkt.updated_at = time.time()

        self._recompute_edges(event)

    async def on_trade(self, msg: dict) -> None:
        """Handle trade message — update last price."""
        ticker = msg.get("market_ticker", "")
        if ticker not in self._ticker_to_event:
            return

        event_ticker = self._ticker_to_event[ticker]
        event = self._events.get(event_ticker)
        if not event:
            return

        mkt = event.markets.get(ticker)
        if not mkt:
            return

        mkt.last_price = msg.get("yes_price", mkt.last_price)
        mkt.updated_at = time.time()

    # ------------------------------------------------------------------
    # Edge computation
    # ------------------------------------------------------------------

    def _recompute_edges(self, event: EventInfo) -> None:
        """Recompute arb edges for a mutually-exclusive event.

        Long edge:  100 - sum(yes_ask)  → positive means buying all YES is profitable
        Short edge: sum(yes_bid) - 100  → positive means selling all YES is profitable

        Non-ME events always have 0 edge.
        """
        if not event.mutually_exclusive:
            event.long_edge_cents = 0.0
            event.short_edge_cents = 0.0
            return

        markets = [
            m
            for m in event.markets.values()
            if m.status in ("open", "active") and m.yes_ask > 0
        ]
        if not markets:
            event.long_edge_cents = 0.0
            event.short_edge_cents = 0.0
            return

        sum_asks = sum(m.yes_ask for m in markets)
        sum_bids = sum(m.yes_bid for m in markets)

        event.long_edge_cents = 100.0 - sum_asks
        event.short_edge_cents = sum_bids - 100.0
        event.updated_at = time.time()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_all_market_tickers(self) -> List[str]:
        """Return all tracked market tickers."""
        return list(self._ticker_to_event.keys())

    def get_event(self, event_ticker: str) -> Optional[EventInfo]:
        """Get an EventInfo by event ticker, or None."""
        return self._events.get(event_ticker)

    def get_event_for_market(self, market_ticker: str) -> Optional[EventInfo]:
        """Look up the event that contains a given market ticker."""
        et = self._ticker_to_event.get(market_ticker)
        if et:
            return self._events.get(et)
        return None

    @property
    def events(self) -> Dict[str, EventInfo]:
        """Direct read access to the events dict."""
        return self._events

    def get_new_tickers_for_subscription(self) -> List[str]:
        """Return tickers that haven't been marked as subscribed yet."""
        new = [
            t for t in self._ticker_to_event if t not in self._subscribed_tickers
        ]
        return new

    def mark_subscribed(self, tickers: List[str]) -> None:
        """Mark tickers as subscribed to WS channels."""
        self._subscribed_tickers.update(tickers)

    # ------------------------------------------------------------------
    # Summary for agent context
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        """Full summary for agent context injection.

        Returns a dict with:
        - events: list sorted by edge magnitude (highest first)
        - total_markets: count of open markets
        """
        result: Dict[str, Any] = {"events": [], "total_markets": 0}

        sorted_events = sorted(
            self._events.values(),
            key=lambda e: abs(e.long_edge_cents) + abs(e.short_edge_cents),
            reverse=True,
        )

        for event in sorted_events:
            markets_list = []
            for m in event.markets.values():
                if m.status not in ("open", "active"):
                    continue
                spread = (
                    m.yes_ask - m.yes_bid
                    if m.yes_ask > 0 and m.yes_bid > 0
                    else 0
                )
                markets_list.append(
                    {
                        "ticker": m.ticker,
                        "title": m.title or m.subtitle or m.ticker,
                        "yes_bid": m.yes_bid,
                        "yes_ask": m.yes_ask,
                        "spread": spread,
                        "volume": m.volume,
                        "last_price": m.last_price,
                    }
                )
            if not markets_list:
                continue

            result["events"].append(
                {
                    "event_ticker": event.event_ticker,
                    "title": event.title,
                    "category": event.category,
                    "mutually_exclusive": event.mutually_exclusive,
                    "long_edge_cents": round(event.long_edge_cents, 1),
                    "short_edge_cents": round(event.short_edge_cents, 1),
                    "markets": markets_list,
                }
            )
            result["total_markets"] += len(markets_list)

        return result
