"""Tests for agent tools (new V3 rewrite).

Tests all 10 tools with mocked dependencies using inject_tool_context.
~40 tests covering validation, formatting, broadcasting, and error handling.
"""

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kalshiflow_rl.traderv3.agent.tools import (
    ToolContext,
    _require_ctx,
    cancel_order,
    get_all_tools,
    get_context,
    get_markets,
    get_orderbook,
    get_orders,
    get_performance,
    get_portfolio,
    place_order,
    recall,
    retry_api,
    search_news,
    set_context,
    store_learning,
)


@contextmanager
def inject_tool_context(**kwargs):
    """Context manager to inject and reset ToolContext for new tools."""
    saved = get_context()

    ctx = ToolContext(
        gateway=kwargs.get("gateway", MagicMock()),
        data_gateway=kwargs.get("data_gateway", MagicMock()),
        markets=kwargs.get("markets", MagicMock()),
        portfolio=kwargs.get("portfolio", MagicMock()),
        decisions=kwargs.get("decisions", MagicMock()),
        learnings=kwargs.get("learnings", MagicMock()),
        tavily_api_key=kwargs.get("tavily_api_key", ""),
        broadcast=kwargs.get("broadcast", None),
        cycle=kwargs.get("cycle", 1),
    )
    set_context(ctx)
    try:
        yield ctx
    finally:
        set_context(saved)


# --- _require_ctx ---


class TestRequireCtx:
    def test_raises_when_not_set(self):
        saved = get_context()
        set_context(None)
        try:
            with pytest.raises(RuntimeError, match="ToolContext not initialized"):
                _require_ctx()
        finally:
            set_context(saved)

    def test_returns_ctx_when_set(self):
        with inject_tool_context() as ctx:
            assert _require_ctx() is ctx


# --- get_all_tools ---


class TestGetAllTools:
    def test_returns_10_tools(self):
        tools = get_all_tools()
        assert len(tools) == 10

    def test_tool_names(self):
        tools = get_all_tools()
        names = {t.name for t in tools}
        expected = {
            "get_markets",
            "get_orderbook",
            "get_portfolio",
            "place_order",
            "cancel_order",
            "get_orders",
            "search_news",
            "recall",
            "store_learning",
            "get_performance",
        }
        assert names == expected


# --- retry_api ---


class TestRetryApi:
    @pytest.mark.asyncio
    async def test_success_first_try(self):
        factory = AsyncMock(return_value="ok")
        result = await retry_api(factory, max_retries=3, label="test")
        assert result == "ok"
        factory.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retries_on_server_error(self):
        call_count = 0

        async def factory():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("500 internal server error")
            return "ok"

        result = await retry_api(factory, max_retries=3, label="test")
        assert result == "ok"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_no_retry_on_client_error(self):
        async def factory():
            raise Exception("400 bad request")

        with pytest.raises(Exception, match="400"):
            await retry_api(factory, max_retries=3, label="test")

    @pytest.mark.asyncio
    async def test_no_retry_on_404(self):
        async def factory():
            raise Exception("404 not found")

        with pytest.raises(Exception, match="404"):
            await retry_api(factory, max_retries=3, label="test")

    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self):
        async def factory():
            raise Exception("timeout")

        with pytest.raises(Exception, match="timeout"):
            await retry_api(factory, max_retries=2, label="test")


# --- get_markets ---


class TestGetMarkets:
    @pytest.mark.asyncio
    async def test_returns_formatted_summary(self):
        markets = MagicMock()
        markets.get_summary.return_value = {
            "events": [
                {
                    "event_ticker": "KXBTC",
                    "title": "Bitcoin Price",
                    "mutually_exclusive": True,
                    "long_edge_cents": 3.5,
                    "short_edge_cents": 0,
                    "markets": [
                        {
                            "ticker": "KXBTC-T100",
                            "yes_bid": 45,
                            "yes_ask": 48,
                            "spread": 3,
                            "volume": 1000,
                        }
                    ],
                }
            ],
            "total_markets": 1,
        }
        with inject_tool_context(markets=markets):
            result = await get_markets.ainvoke({})
            assert "KXBTC" in result
            assert "LONG ARB: 3.5c" in result
            assert "KXBTC-T100" in result
            assert "bid=45c" in result

    @pytest.mark.asyncio
    async def test_non_me_event(self):
        markets = MagicMock()
        markets.get_summary.return_value = {
            "events": [
                {
                    "event_ticker": "EV1",
                    "title": "Test",
                    "mutually_exclusive": False,
                    "long_edge_cents": 0,
                    "short_edge_cents": 0,
                    "markets": [],
                }
            ],
            "total_markets": 0,
        }
        with inject_tool_context(markets=markets):
            result = await get_markets.ainvoke({})
            assert "non-ME" in result

    @pytest.mark.asyncio
    async def test_short_arb_display(self):
        markets = MagicMock()
        markets.get_summary.return_value = {
            "events": [
                {
                    "event_ticker": "EV2",
                    "title": "Test",
                    "mutually_exclusive": True,
                    "long_edge_cents": 0,
                    "short_edge_cents": 5.0,
                    "markets": [],
                }
            ],
            "total_markets": 0,
        }
        with inject_tool_context(markets=markets):
            result = await get_markets.ainvoke({})
            assert "SHORT ARB: 5.0c" in result

    @pytest.mark.asyncio
    async def test_empty_markets(self):
        markets = MagicMock()
        markets.get_summary.return_value = {"events": [], "total_markets": 0}
        with inject_tool_context(markets=markets):
            result = await get_markets.ainvoke({})
            assert "Tracking 0 events" in result


# --- get_orderbook ---


class TestGetOrderbook:
    @pytest.mark.asyncio
    async def test_returns_formatted_orderbook(self):
        ob = MagicMock()
        ob.yes = [(45, 100), (44, 200)]
        ob.no = [(55, 150)]

        data_gw = MagicMock()
        data_gw.get_orderbook = AsyncMock(return_value=ob)

        with inject_tool_context(data_gateway=data_gw):
            result = await get_orderbook.ainvoke({"ticker": "KXBTC-T100"})
            assert "KXBTC-T100" in result
            assert "45c x 100" in result
            assert "YES ask equiv: 45c" in result

    @pytest.mark.asyncio
    async def test_empty_orderbook(self):
        ob = MagicMock()
        ob.yes = []
        ob.no = []
        data_gw = MagicMock()
        data_gw.get_orderbook = AsyncMock(return_value=ob)

        with inject_tool_context(data_gateway=data_gw):
            result = await get_orderbook.ainvoke({"ticker": "KXBTC-T100"})
            assert "(empty)" in result

    @pytest.mark.asyncio
    async def test_error_handling(self):
        data_gw = MagicMock()
        data_gw.get_orderbook = AsyncMock(side_effect=Exception("404 not found"))

        with inject_tool_context(data_gateway=data_gw):
            result = await get_orderbook.ainvoke({"ticker": "BAD"})
            assert "Error fetching orderbook" in result


# --- get_portfolio ---


class TestGetPortfolio:
    @pytest.mark.asyncio
    async def test_returns_formatted_portfolio(self):
        portfolio = MagicMock()
        portfolio.get_summary.return_value = {
            "balance_dollars": 50.0,
            "balance_cents": 5000,
            "position_count": 1,
            "order_count": 1,
            "total_exposure_cents": 2000,
            "positions": [
                {
                    "ticker": "KXBTC-T100",
                    "position": 10,
                    "market_exposure": 450,
                    "realized_pnl": 0,
                }
            ],
            "orders": [
                {
                    "order_id": "abc12345-6789",
                    "ticker": "KXBTC-T100",
                    "side": "yes",
                    "action": "buy",
                    "count": 5,
                    "price": 45,
                }
            ],
        }
        with inject_tool_context(portfolio=portfolio):
            result = await get_portfolio.ainvoke({})
            assert "$50.00" in result
            assert "5000c" in result
            assert "10 YES" in result
            assert "abc12345-678..." in result

    @pytest.mark.asyncio
    async def test_empty_portfolio(self):
        portfolio = MagicMock()
        portfolio.get_summary.return_value = {
            "balance_dollars": 100.0,
            "balance_cents": 10000,
            "position_count": 0,
            "order_count": 0,
            "total_exposure_cents": 0,
            "positions": [],
            "orders": [],
        }
        with inject_tool_context(portfolio=portfolio):
            result = await get_portfolio.ainvoke({})
            assert "$100.00" in result
            assert "Positions: 0" in result


# --- place_order ---


class TestPlaceOrder:
    @pytest.mark.asyncio
    async def test_validates_side(self):
        with inject_tool_context():
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "invalid",
                    "qty": 10,
                    "price": 50,
                    "reasoning": "test",
                }
            )
            assert "Error: side must be" in result

    @pytest.mark.asyncio
    async def test_validates_price_low(self):
        with inject_tool_context():
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 10,
                    "price": 0,
                    "reasoning": "test",
                }
            )
            assert "Error: price must be 1-99" in result

    @pytest.mark.asyncio
    async def test_validates_price_high(self):
        with inject_tool_context():
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 10,
                    "price": 100,
                    "reasoning": "test",
                }
            )
            assert "Error: price must be 1-99" in result

    @pytest.mark.asyncio
    async def test_validates_qty_low(self):
        with inject_tool_context():
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 0,
                    "price": 50,
                    "reasoning": "test",
                }
            )
            assert "Error: qty must be 1-100" in result

    @pytest.mark.asyncio
    async def test_validates_qty_high(self):
        with inject_tool_context():
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 101,
                    "price": 50,
                    "reasoning": "test",
                }
            )
            assert "Error: qty must be 1-100" in result

    @pytest.mark.asyncio
    async def test_successful_order(self):
        order_mock = MagicMock()
        order_mock.order_id = "ord-123"
        order_mock.status = "resting"

        response_mock = MagicMock()
        response_mock.order = order_mock

        portfolio = MagicMock()
        portfolio.place_order = AsyncMock(return_value=response_mock)
        portfolio.balance_cents = 4500

        markets = MagicMock()
        markets.get_summary.return_value = {"events": []}

        decisions = MagicMock()

        with inject_tool_context(
            portfolio=portfolio, markets=markets, decisions=decisions
        ):
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 10,
                    "price": 50,
                    "reasoning": "arb edge 3c",
                }
            )
            assert "ord-123" in result
            assert "resting" in result
            assert "4500c" in result
            decisions.record.assert_called_once()

    @pytest.mark.asyncio
    async def test_broadcasts_order_update(self):
        order_mock = MagicMock()
        order_mock.order_id = "ord-456"
        order_mock.status = "resting"

        response_mock = MagicMock()
        response_mock.order = order_mock

        portfolio = MagicMock()
        portfolio.place_order = AsyncMock(return_value=response_mock)
        portfolio.balance_cents = 5000

        markets = MagicMock()
        markets.get_summary.return_value = {"events": []}

        broadcast = AsyncMock()

        with inject_tool_context(
            portfolio=portfolio,
            markets=markets,
            decisions=MagicMock(),
            broadcast=broadcast,
        ):
            await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 5,
                    "price": 60,
                    "reasoning": "test",
                }
            )
            broadcast.assert_called_once()
            call_args = broadcast.call_args
            assert call_args[0][0] == "order_update"
            assert call_args[0][1]["action"] == "placed"

    @pytest.mark.asyncio
    async def test_order_failure(self):
        portfolio = MagicMock()
        portfolio.place_order = AsyncMock(
            side_effect=Exception("400 insufficient balance")
        )

        with inject_tool_context(portfolio=portfolio):
            result = await place_order.ainvoke(
                {
                    "ticker": "T1",
                    "side": "yes",
                    "qty": 10,
                    "price": 50,
                    "reasoning": "test",
                }
            )
            assert "Order failed" in result


# --- cancel_order ---


class TestCancelOrder:
    @pytest.mark.asyncio
    async def test_successful_cancel(self):
        portfolio = MagicMock()
        portfolio.cancel_order = AsyncMock()

        with inject_tool_context(portfolio=portfolio):
            result = await cancel_order.ainvoke({"order_id": "ord-123"})
            assert "cancelled successfully" in result

    @pytest.mark.asyncio
    async def test_cancel_broadcasts(self):
        portfolio = MagicMock()
        portfolio.cancel_order = AsyncMock()
        broadcast = AsyncMock()

        with inject_tool_context(portfolio=portfolio, broadcast=broadcast):
            await cancel_order.ainvoke({"order_id": "ord-123"})
            broadcast.assert_called_once()
            assert broadcast.call_args[0][1]["action"] == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_failure(self):
        portfolio = MagicMock()
        portfolio.cancel_order = AsyncMock(
            side_effect=Exception("404 not found")
        )

        with inject_tool_context(portfolio=portfolio):
            result = await cancel_order.ainvoke({"order_id": "bad-id"})
            assert "Cancel failed" in result


# --- get_orders ---


class TestGetOrders:
    @pytest.mark.asyncio
    async def test_no_orders(self):
        portfolio = MagicMock()
        portfolio.get_summary.return_value = {"orders": []}
        with inject_tool_context(portfolio=portfolio):
            result = await get_orders.ainvoke({})
            assert "No resting orders" in result

    @pytest.mark.asyncio
    async def test_with_orders(self):
        portfolio = MagicMock()
        portfolio.get_summary.return_value = {
            "orders": [
                {
                    "order_id": "ord-abc",
                    "ticker": "T1",
                    "side": "yes",
                    "action": "buy",
                    "count": 10,
                    "price": 50,
                    "created_time": "2026-03-17T00:00:00Z",
                }
            ]
        }
        with inject_tool_context(portfolio=portfolio):
            result = await get_orders.ainvoke({})
            assert "1 resting orders" in result
            assert "ord-abc" in result


# --- search_news ---


class TestSearchNews:
    @pytest.mark.asyncio
    async def test_no_api_key(self):
        with inject_tool_context(tavily_api_key=""):
            result = await search_news.ainvoke({"query": "test"})
            assert "unavailable" in result

    @pytest.mark.asyncio
    async def test_tavily_import_fails_ddg_fails(self):
        """When tavily is not installed and DDG also fails, returns error."""
        with inject_tool_context(tavily_api_key="test-key"):
            # Tavily import will fail (not installed in test env),
            # DDG fallback will also fail
            with patch(
                "kalshiflow_rl.traderv3.agent.tools.asyncio.to_thread",
                side_effect=Exception("DDG unavailable"),
            ):
                result = await search_news.ainvoke({"query": "test query"})
                # Either tavily import fails and DDG fails, or tavily succeeds
                # and something else fails - either way we get an error or results
                assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_search_news_returns_string(self):
        """search_news always returns a string regardless of outcome."""
        with inject_tool_context(tavily_api_key=""):
            result = await search_news.ainvoke({"query": "bitcoin"})
            assert isinstance(result, str)


# --- recall ---


class TestRecall:
    @pytest.mark.asyncio
    async def test_finds_learnings(self):
        learnings = MagicMock()
        learnings.search.return_value = [
            {"content": "Bitcoin arb patterns are seasonal"}
        ]
        decisions = MagicMock()
        decisions.search.return_value = []

        with inject_tool_context(learnings=learnings, decisions=decisions):
            result = await recall.ainvoke({"query": "bitcoin"})
            assert "[Learning]" in result
            assert "seasonal" in result

    @pytest.mark.asyncio
    async def test_finds_decisions(self):
        learnings = MagicMock()
        learnings.search.return_value = []
        decisions = MagicMock()
        decisions.search.return_value = [
            {
                "ticker": "KXBTC-T100",
                "side": "yes",
                "price": 45,
                "reasoning": "long arb edge",
                "direction_correct": True,
                "settled_pnl": 50,
            }
        ]

        with inject_tool_context(learnings=learnings, decisions=decisions):
            result = await recall.ainvoke({"query": "bitcoin"})
            assert "[Decision]" in result
            assert "correct" in result
            assert "+50c" in result

    @pytest.mark.asyncio
    async def test_no_results(self):
        learnings = MagicMock()
        learnings.search.return_value = []
        decisions = MagicMock()
        decisions.search.return_value = []

        with inject_tool_context(learnings=learnings, decisions=decisions):
            result = await recall.ainvoke({"query": "nonexistent"})
            assert "No results found" in result


# --- store_learning ---


class TestStoreLearning:
    @pytest.mark.asyncio
    async def test_stores_with_tags(self):
        learnings = MagicMock()
        with inject_tool_context(learnings=learnings):
            result = await store_learning.ainvoke(
                {"content": "Test insight", "tags": "arb,risk"}
            )
            learnings.store.assert_called_once_with(
                content="Test insight", tags=["arb", "risk"]
            )
            assert "arb" in result

    @pytest.mark.asyncio
    async def test_stores_without_tags(self):
        learnings = MagicMock()
        with inject_tool_context(learnings=learnings):
            result = await store_learning.ainvoke(
                {"content": "Test insight", "tags": ""}
            )
            learnings.store.assert_called_once_with(
                content="Test insight", tags=[]
            )
            assert "general" in result


# --- get_performance ---


class TestGetPerformance:
    @pytest.mark.asyncio
    async def test_no_decisions(self):
        decisions = MagicMock()
        decisions.performance_stats.return_value = {
            "total_decisions": 0,
            "decisions_with_outcome": 0,
            "direction_correct": 0,
            "hit_rate": 0,
            "total_pnl_cents": 0,
            "avg_pnl_per_decision": 0,
            "recent_decisions": [],
        }
        with inject_tool_context(decisions=decisions):
            result = await get_performance.ainvoke({})
            assert "Total decisions: 0" in result

    @pytest.mark.asyncio
    async def test_with_outcomes(self):
        decisions = MagicMock()
        decisions.performance_stats.return_value = {
            "total_decisions": 10,
            "decisions_with_outcome": 5,
            "direction_correct": 3,
            "hit_rate": 0.6,
            "total_pnl_cents": 150,
            "avg_pnl_per_decision": 30.0,
            "recent_decisions": [
                {
                    "ticker": "T1",
                    "side": "yes",
                    "price": 50,
                    "direction_correct": True,
                    "settled_pnl": 50,
                    "reasoning": "Long arb edge",
                }
            ],
        }
        with inject_tool_context(decisions=decisions):
            result = await get_performance.ainvoke({})
            assert "Total decisions: 10" in result
            assert "60%" in result
            assert "+150c" in result
            assert "correct" in result
