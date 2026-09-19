"""Tests for PortfolioState (traderv3/state/portfolio.py).

Covers sync(), place_order(), cancel_order(), get_summary(),
position filtering, and order formatting.
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshiflow_rl.traderv3.gateway.models import (
    Balance,
    Fill,
    Order,
    OrderResponse,
    Position,
    Settlement,
)
from kalshiflow_rl.traderv3.state.portfolio import PortfolioState


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_gateway(
    balance_cents: int = 50000,
    positions: list | None = None,
    orders: list | None = None,
) -> MagicMock:
    """Build a mock KalshiGateway with preset async returns."""
    gw = MagicMock()

    gw.get_balance = AsyncMock(
        return_value=Balance(balance=balance_cents, portfolio_value=0)
    )
    gw.get_positions = AsyncMock(return_value=positions or [])
    gw.get_orders = AsyncMock(return_value=orders or [])
    gw.get_fills = AsyncMock(return_value=[])
    gw.get_settlements = AsyncMock(return_value=[])

    gw.create_order = AsyncMock(
        return_value=OrderResponse(
            order=Order(order_id="ord-001", status="resting")
        )
    )
    gw.cancel_order = AsyncMock(
        return_value={"order": {"order_id": "ord-001", "status": "canceled"}}
    )

    return gw


def _make_market_state() -> MagicMock:
    return MagicMock()


def _position(
    ticker: str = "MKT-A",
    event_ticker: str = "EVT-1",
    position: int = 10,
    total_traded: int = 500,
    realized_pnl: int = 0,
    market_exposure: int = 500,
) -> Position:
    return Position(
        ticker=ticker,
        event_ticker=event_ticker,
        position=position,
        total_traded=total_traded,
        realized_pnl=realized_pnl,
        market_exposure=market_exposure,
    )


def _order(
    order_id: str = "ord-001",
    ticker: str = "MKT-A",
    side: str = "yes",
    action: str = "buy",
    yes_price: int = 45,
    no_price: int = 55,
    count: int = 10,
    remaining_count: int = 10,
    created_time: str = "2026-03-17T12:00:00Z",
) -> Order:
    return Order(
        order_id=order_id,
        ticker=ticker,
        side=side,
        action=action,
        yes_price=yes_price,
        no_price=no_price,
        count=count,
        remaining_count=remaining_count,
        created_time=created_time,
    )


# ---------------------------------------------------------------------------
# sync() tests
# ---------------------------------------------------------------------------


class TestSync:
    """Test PortfolioState.sync() with mocked gateway."""

    @pytest.mark.asyncio
    async def test_sync_populates_state(self):
        gw = _make_gateway(
            balance_cents=75000,
            positions=[_position()],
            orders=[_order()],
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()

        assert ps.balance_cents == 75000
        assert len(ps.positions) == 1
        assert len(ps.orders) == 1
        assert ps.last_sync > 0

    @pytest.mark.asyncio
    async def test_sync_calls_gateway_in_parallel(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()

        gw.get_balance.assert_awaited_once()
        gw.get_positions.assert_awaited_once()
        gw.get_orders.assert_awaited_once_with(status="resting")

    @pytest.mark.asyncio
    async def test_sync_updates_last_sync(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        before = time.time()
        await ps.sync()
        assert ps.last_sync >= before

    @pytest.mark.asyncio
    async def test_sync_overwrites_previous_state(self):
        gw = _make_gateway(balance_cents=1000, positions=[_position()])
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        assert ps.balance_cents == 1000
        assert len(ps.positions) == 1

        # Re-sync with different data
        gw.get_balance.return_value = Balance(balance=2000, portfolio_value=0)
        gw.get_positions.return_value = []
        await ps.sync()
        assert ps.balance_cents == 2000
        assert len(ps.positions) == 0


# ---------------------------------------------------------------------------
# place_order() tests
# ---------------------------------------------------------------------------


class TestPlaceOrder:
    """Test place_order() delegating to gateway."""

    @pytest.mark.asyncio
    async def test_delegates_to_gateway(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())

        resp = await ps.place_order(
            ticker="MKT-A", side="yes", action="buy", count=5, price=45
        )

        gw.create_order.assert_awaited_once_with(
            ticker="MKT-A", action="buy", side="yes", count=5, price=45
        )
        assert resp.order.order_id == "ord-001"

    @pytest.mark.asyncio
    async def test_resyncs_after_placement(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.place_order(
            ticker="MKT-A", side="yes", action="buy", count=5, price=45
        )
        # sync called once by place_order
        assert gw.get_balance.await_count == 1

    @pytest.mark.asyncio
    async def test_returns_order_response(self):
        gw = _make_gateway()
        gw.create_order.return_value = OrderResponse(
            order=Order(order_id="ord-999", status="resting")
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        resp = await ps.place_order("MKT-A", "no", "sell", 3, 60)
        assert resp.order.order_id == "ord-999"


# ---------------------------------------------------------------------------
# cancel_order() tests
# ---------------------------------------------------------------------------


class TestCancelOrder:
    """Test cancel_order() delegating to gateway."""

    @pytest.mark.asyncio
    async def test_delegates_to_gateway(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        result = await ps.cancel_order("ord-001")

        gw.cancel_order.assert_awaited_once_with("ord-001")
        assert result["order"]["status"] == "canceled"

    @pytest.mark.asyncio
    async def test_resyncs_after_cancel(self):
        gw = _make_gateway()
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.cancel_order("ord-001")
        assert gw.get_balance.await_count == 1


# ---------------------------------------------------------------------------
# get_fills / get_settlements
# ---------------------------------------------------------------------------


class TestReadOnlyQueries:
    """Test get_fills and get_settlements."""

    @pytest.mark.asyncio
    async def test_get_fills_delegates(self):
        gw = _make_gateway()
        fills = [Fill(trade_id="t1", ticker="MKT-A")]
        gw.get_fills.return_value = fills
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())

        result = await ps.get_fills(ticker="MKT-A", limit=10)
        gw.get_fills.assert_awaited_once_with(ticker="MKT-A", limit=10)
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_get_settlements_delegates(self):
        gw = _make_gateway()
        settlements = [Settlement(ticker="MKT-A", market_result="yes")]
        gw.get_settlements.return_value = settlements
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())

        result = await ps.get_settlements(limit=50)
        gw.get_settlements.assert_awaited_once_with(limit=50)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# get_summary() tests
# ---------------------------------------------------------------------------


class TestGetSummary:
    """Test get_summary() output format."""

    @pytest.mark.asyncio
    async def test_summary_structure(self):
        gw = _make_gateway(
            balance_cents=50000,
            positions=[_position()],
            orders=[_order()],
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        s = ps.get_summary()

        assert s["balance_cents"] == 50000
        assert s["balance_dollars"] == 500.0
        assert s["position_count"] == 1
        assert s["order_count"] == 1
        assert s["total_exposure_cents"] == 500
        assert s["last_sync"] > 0

    @pytest.mark.asyncio
    async def test_zero_positions_filtered(self):
        """Positions with position=0 are excluded."""
        gw = _make_gateway(
            positions=[
                _position(ticker="MKT-A", position=10, market_exposure=500),
                _position(ticker="MKT-B", position=0, market_exposure=0),
            ]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        s = ps.get_summary()

        assert s["position_count"] == 1
        assert s["positions"][0]["ticker"] == "MKT-A"

    @pytest.mark.asyncio
    async def test_position_fields(self):
        gw = _make_gateway(
            positions=[
                _position(
                    ticker="MKT-X",
                    event_ticker="EVT-X",
                    position=15,
                    total_traded=750,
                    realized_pnl=100,
                    market_exposure=650,
                )
            ]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        pos = ps.get_summary()["positions"][0]

        assert pos["ticker"] == "MKT-X"
        assert pos["event_ticker"] == "EVT-X"
        assert pos["position"] == 15
        assert pos["total_traded"] == 750
        assert pos["realized_pnl"] == 100
        assert pos["market_exposure"] == 650

    @pytest.mark.asyncio
    async def test_order_yes_price(self):
        """YES-side orders use yes_price."""
        gw = _make_gateway(
            orders=[_order(side="yes", yes_price=45, no_price=55)]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        o = ps.get_summary()["orders"][0]
        assert o["price"] == 45

    @pytest.mark.asyncio
    async def test_order_no_price(self):
        """NO-side orders use no_price."""
        gw = _make_gateway(
            orders=[_order(side="no", yes_price=45, no_price=55)]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        o = ps.get_summary()["orders"][0]
        assert o["price"] == 55

    @pytest.mark.asyncio
    async def test_order_remaining_count_preferred(self):
        """remaining_count is used if nonzero, else count."""
        gw = _make_gateway(
            orders=[_order(count=10, remaining_count=7)]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        o = ps.get_summary()["orders"][0]
        assert o["count"] == 7

    @pytest.mark.asyncio
    async def test_order_count_fallback(self):
        """When remaining_count is 0, count is used."""
        gw = _make_gateway(
            orders=[_order(count=10, remaining_count=0)]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        o = ps.get_summary()["orders"][0]
        assert o["count"] == 10

    @pytest.mark.asyncio
    async def test_exposure_sums_abs(self):
        """total_exposure_cents sums absolute market_exposure."""
        gw = _make_gateway(
            positions=[
                _position(ticker="A", position=10, market_exposure=300),
                _position(ticker="B", position=-5, market_exposure=-200),
            ]
        )
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        s = ps.get_summary()
        assert s["total_exposure_cents"] == 500  # 300 + 200

    @pytest.mark.asyncio
    async def test_empty_portfolio(self):
        gw = _make_gateway(balance_cents=0)
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        s = ps.get_summary()
        assert s["balance_cents"] == 0
        assert s["positions"] == []
        assert s["orders"] == []
        assert s["position_count"] == 0
        assert s["order_count"] == 0
        assert s["total_exposure_cents"] == 0


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    """Test read-only properties."""

    @pytest.mark.asyncio
    async def test_balance_cents(self):
        gw = _make_gateway(balance_cents=12345)
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        assert ps.balance_cents == 12345

    @pytest.mark.asyncio
    async def test_positions_property(self):
        pos = [_position()]
        gw = _make_gateway(positions=pos)
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        assert ps.positions == pos

    @pytest.mark.asyncio
    async def test_orders_property(self):
        ords = [_order()]
        gw = _make_gateway(orders=ords)
        ps = PortfolioState(trading_gateway=gw, market_state=_make_market_state())
        await ps.sync()
        assert ps.orders == ords
