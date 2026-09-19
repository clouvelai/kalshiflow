"""Integration tests for the new V3 app.py lifespan and routes.

Tests the Routes class handlers with mocked dependencies.
Does NOT start the full Starlette app or require network/LLM.
"""

import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch

from starlette.testclient import TestClient

from kalshiflow_rl.traderv3.server.routes import Routes
from kalshiflow_rl.traderv3.server.websocket import WebSocketBroadcaster


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_captain(running=True, paused=False, cycle=5):
    captain = MagicMock()
    captain.is_running = running
    captain.is_paused = paused
    captain.get_status.return_value = {
        "running": running,
        "paused": paused,
        "cycle": cycle,
        "last_cycle_time": time.time(),
        "last_cycle_duration": 3.5,
        "recent_errors": [],
    }
    captain.pause = MagicMock()
    captain.resume = MagicMock()
    return captain


def make_mock_gateway(connected=True):
    gw = MagicMock()
    gw.is_connected = connected
    gw.get_health.return_value = {"connected": connected}
    return gw


def make_mock_markets():
    markets = MagicMock()
    markets.get_summary.return_value = {
        "events": [
            {
                "event_ticker": "EV-1",
                "title": "Test Event",
                "category": "crypto",
                "mutually_exclusive": True,
                "long_edge_cents": 3.5,
                "short_edge_cents": 0,
                "markets": [
                    {"ticker": "MKT-A", "title": "Market A", "yes_bid": 45, "yes_ask": 48, "spread": 3, "volume": 100},
                ],
            }
        ],
        "total_markets": 1,
    }
    return markets


def make_mock_portfolio():
    portfolio = MagicMock()
    portfolio.get_summary.return_value = {
        "balance_cents": 50000,
        "balance_dollars": 500.0,
        "positions": [],
        "orders": [],
        "position_count": 0,
        "order_count": 0,
        "total_exposure_cents": 0,
        "last_sync": time.time(),
    }
    return portfolio


def make_wired_routes(**overrides):
    routes = Routes()
    routes.wire(
        captain=overrides.get("captain", make_mock_captain()),
        markets=overrides.get("markets", make_mock_markets()),
        portfolio=overrides.get("portfolio", make_mock_portfolio()),
        trading_gw=overrides.get("trading_gw", make_mock_gateway()),
        data_gw=overrides.get("data_gw", make_mock_gateway()),
    )
    return routes


# ---------------------------------------------------------------------------
# Routes: health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_healthy_returns_200(self):
        routes = make_wired_routes()
        request = MagicMock()
        response = await routes.health(request)
        assert response.status_code == 200
        body = response.body.decode()
        assert "healthy" in body

    @pytest.mark.asyncio
    async def test_unhealthy_when_not_initialized(self):
        routes = Routes()
        request = MagicMock()
        response = await routes.health(request)
        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_degraded_when_gateway_disconnected(self):
        gw = make_mock_gateway(connected=False)
        routes = make_wired_routes(trading_gw=gw)
        request = MagicMock()
        response = await routes.health(request)
        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_includes_captain_status(self):
        routes = make_wired_routes()
        request = MagicMock()
        response = await routes.health(request)
        import json
        body = json.loads(response.body)
        assert body["captain"]["running"] is True
        assert body["captain"]["cycle"] == 5


# ---------------------------------------------------------------------------
# Routes: status
# ---------------------------------------------------------------------------

class TestStatusEndpoint:
    @pytest.mark.asyncio
    async def test_returns_status(self):
        routes = make_wired_routes()
        request = MagicMock()
        response = await routes.status(request)
        assert response.status_code == 200
        import json
        body = json.loads(response.body)
        assert "captain" in body
        assert "markets" in body
        assert "portfolio" in body

    @pytest.mark.asyncio
    async def test_not_initialized_returns_503(self):
        routes = Routes()
        request = MagicMock()
        response = await routes.status(request)
        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_caches_for_1_second(self):
        routes = make_wired_routes()
        request = MagicMock()
        r1 = await routes.status(request)
        r2 = await routes.status(request)
        # Markets.get_summary should only be called once due to cache
        assert routes._markets.get_summary.call_count == 1


# ---------------------------------------------------------------------------
# Routes: captain_control
# ---------------------------------------------------------------------------

class TestCaptainControlEndpoint:
    @pytest.mark.asyncio
    async def test_pause(self):
        captain = make_mock_captain()
        routes = make_wired_routes(captain=captain)
        request = AsyncMock()
        request.json.return_value = {"type": "captain_pause"}
        response = await routes.captain_control(request)
        assert response.status_code == 200
        captain.pause.assert_called_once()

    @pytest.mark.asyncio
    async def test_resume(self):
        captain = make_mock_captain()
        routes = make_wired_routes(captain=captain)
        request = AsyncMock()
        request.json.return_value = {"type": "captain_resume"}
        response = await routes.captain_control(request)
        assert response.status_code == 200
        captain.resume.assert_called_once()

    @pytest.mark.asyncio
    async def test_unknown_command(self):
        routes = make_wired_routes()
        request = AsyncMock()
        request.json.return_value = {"type": "unknown"}
        response = await routes.captain_control(request)
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_invalid_json(self):
        routes = make_wired_routes()
        request = AsyncMock()
        request.json.side_effect = ValueError("bad json")
        response = await routes.captain_control(request)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# WebSocketBroadcaster
# ---------------------------------------------------------------------------

class TestWebSocketBroadcaster:
    def test_initial_state(self):
        broadcaster = WebSocketBroadcaster()
        assert broadcaster.client_count == 0

    @pytest.mark.asyncio
    async def test_broadcast_no_clients(self):
        broadcaster = WebSocketBroadcaster()
        # Should not raise
        await broadcaster.broadcast("test", {"key": "value"})

    @pytest.mark.asyncio
    async def test_build_snapshot_without_wire(self):
        broadcaster = WebSocketBroadcaster()
        snapshot = broadcaster._build_snapshot()
        assert snapshot is None

    @pytest.mark.asyncio
    async def test_build_snapshot_with_wire(self):
        broadcaster = WebSocketBroadcaster()
        broadcaster.wire(
            markets=make_mock_markets(),
            portfolio=make_mock_portfolio(),
            captain=make_mock_captain(),
        )
        snapshot = broadcaster._build_snapshot()
        assert snapshot is not None
        assert "markets" in snapshot
        assert "portfolio" in snapshot
        assert "captain" in snapshot
