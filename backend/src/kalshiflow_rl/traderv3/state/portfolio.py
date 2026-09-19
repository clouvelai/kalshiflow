"""Portfolio state manager wrapping gateway REST calls.

Purpose: Maintain an in-memory cache of balance, positions, and orders,
refreshed each Captain cycle via sync(). Provides order placement and
cancellation as thin wrappers around the gateway.

Key Responsibilities:
- Sync portfolio state (balance, positions, resting orders) from REST
- Delegate order placement / cancellation to the gateway
- Provide a structured summary for agent context injection

Architecture Position:
- Reads from KalshiGateway (REST)
- Consumed by Captain agent tools and context builder
- Depends on MarketState only for market-level enrichment (future)

Design Principles:
- All gateway calls are async
- sync() is idempotent and safe to call frequently
- get_summary() is a pure read with no I/O
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ..gateway.client import KalshiGateway
    from ..gateway.models import (
        Balance,
        Fill,
        Order,
        OrderResponse,
        Position,
        Settlement,
    )
    from .markets import MarketState

logger = logging.getLogger("kalshiflow_rl.traderv3.state.portfolio")


@dataclass
class PortfolioSummary:
    """Snapshot of portfolio for agent context."""

    balance_cents: int = 0
    positions: List[Dict[str, Any]] = field(default_factory=list)
    orders: List[Dict[str, Any]] = field(default_factory=list)
    unrealized_pnl_cents: int = 0
    total_exposure_cents: int = 0


class PortfolioState:
    """Portfolio state manager wrapping gateway REST calls.

    Usage::

        ps = PortfolioState(trading_gateway=gw, market_state=ms)
        await ps.sync()
        summary = ps.get_summary()
    """

    def __init__(
        self,
        trading_gateway: "KalshiGateway",
        market_state: "MarketState",
    ) -> None:
        self._gw = trading_gateway
        self._markets = market_state
        self._balance_cents: int = 0
        self._positions: List["Position"] = []
        self._orders: List["Order"] = []
        self._last_sync: float = 0.0

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------

    async def sync(self) -> None:
        """Refresh balance, positions, and resting orders from REST API.

        Called at the start of each Captain cycle. Fetches all three
        resources in parallel for speed.
        """
        balance, positions, orders = await asyncio.gather(
            self._gw.get_balance(),
            self._gw.get_positions(),
            self._gw.get_orders(status="resting"),
        )
        self._balance_cents = balance.balance
        self._positions = positions
        self._orders = orders
        self._last_sync = time.time()
        logger.debug(
            "Portfolio synced: balance=%dc, %d positions, %d orders",
            self._balance_cents,
            len(self._positions),
            len(self._orders),
        )

    # ------------------------------------------------------------------
    # Order operations
    # ------------------------------------------------------------------

    async def place_order(
        self,
        ticker: str,
        side: str,
        action: str,
        count: int,
        price: int,
    ) -> "OrderResponse":
        """Place an order via gateway and re-sync.

        Args:
            ticker: Market ticker.
            side: "yes" or "no".
            action: "buy" or "sell".
            count: Number of contracts.
            price: Limit price in cents (1-99).

        Returns:
            OrderResponse from the gateway.
        """
        response = await self._gw.create_order(
            ticker=ticker,
            action=action,
            side=side,
            count=count,
            price=price,
        )
        await self.sync()
        return response

    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel a resting order and re-sync.

        Args:
            order_id: The order to cancel.

        Returns:
            Raw response dict from the gateway.
        """
        result = await self._gw.cancel_order(order_id)
        await self.sync()
        return result

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    async def get_fills(
        self, ticker: Optional[str] = None, limit: int = 50
    ) -> List["Fill"]:
        """Get recent fills from the gateway."""
        return await self._gw.get_fills(ticker=ticker, limit=limit)

    async def get_settlements(self, limit: int = 100) -> List["Settlement"]:
        """Get settlements for outcome tracking."""
        return await self._gw.get_settlements(limit=limit)

    # ------------------------------------------------------------------
    # Summary for agent context
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        """Portfolio summary for agent context injection.

        Returns a dict with balance, positions, orders, and aggregate stats.
        Pure read — no I/O.
        """
        positions_list: List[Dict[str, Any]] = []
        total_exposure = 0

        for p in self._positions:
            if p.position == 0:
                continue
            positions_list.append(
                {
                    "ticker": p.ticker,
                    "event_ticker": p.event_ticker,
                    "position": p.position,
                    "total_traded": p.total_traded,
                    "realized_pnl": p.realized_pnl,
                    "market_exposure": p.market_exposure,
                }
            )
            total_exposure += abs(p.market_exposure)

        orders_list: List[Dict[str, Any]] = []
        for o in self._orders:
            orders_list.append(
                {
                    "order_id": o.order_id,
                    "ticker": o.ticker,
                    "side": o.side,
                    "action": o.action,
                    "price": o.yes_price if o.side == "yes" else o.no_price,
                    "count": o.remaining_count or o.count,
                    "created_time": o.created_time,
                }
            )

        return {
            "balance_cents": self._balance_cents,
            "balance_dollars": round(self._balance_cents / 100, 2),
            "positions": positions_list,
            "orders": orders_list,
            "position_count": len(positions_list),
            "order_count": len(orders_list),
            "total_exposure_cents": total_exposure,
            "last_sync": self._last_sync,
        }

    # ------------------------------------------------------------------
    # WS callbacks (optional — primary sync is REST-based)
    # ------------------------------------------------------------------

    async def on_fill(self, msg: dict) -> None:
        """Handle fill notification from WS ``fill`` channel.

        Triggers a lightweight balance refresh. Positions are re-synced
        on the next Captain cycle via :meth:`sync`.
        """
        ticker = msg.get("market_ticker", "")
        count = msg.get("count", 0)
        logger.info("WS fill: %s x%d", ticker, count)
        try:
            balance = await self._gw.get_balance()
            self._balance_cents = balance.balance
        except Exception as e:
            logger.warning("Balance refresh after fill failed: %s", e)

    async def on_position_update(self, msg: dict) -> None:
        """Handle position update from WS ``market_positions`` channel.

        Updates the cached position for a single ticker in-place.
        """
        ticker = msg.get("market_ticker", "")
        if not ticker:
            return
        new_pos = msg.get("position", 0)
        for p in self._positions:
            if p.ticker == ticker:
                p.position = new_pos
                p.market_exposure = msg.get("market_exposure", p.market_exposure)
                p.realized_pnl = msg.get("realized_pnl", p.realized_pnl)
                return

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def balance_cents(self) -> int:
        """Current balance in cents."""
        return self._balance_cents

    @property
    def positions(self) -> List["Position"]:
        """Cached positions list."""
        return self._positions

    @property
    def orders(self) -> List["Order"]:
        """Cached resting orders list."""
        return self._orders

    @property
    def last_sync(self) -> float:
        """Timestamp of last successful sync."""
        return self._last_sync
