"""REST routes for V3 Trader.

Endpoints:
    GET  /v3/health          — Health check (up/down, connections)
    GET  /v3/status          — Detailed status (markets, portfolio, captain)
    POST /v3/captain/control — Pause/resume Captain agent
"""

import logging
import time
from typing import Any, Dict, Optional, TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from ..agent.captain import Captain
    from ..state.markets import MarketState
    from ..state.portfolio import PortfolioState
    from ..gateway.client import KalshiGateway

logger = logging.getLogger("kalshiflow_rl.traderv3.server.routes")


class Routes:
    """REST route handlers with injected dependencies.

    Instantiated in app.py and bound to Starlette routes.
    """

    def __init__(self):
        self._captain: Optional["Captain"] = None
        self._markets: Optional["MarketState"] = None
        self._portfolio: Optional["PortfolioState"] = None
        self._trading_gw: Optional["KalshiGateway"] = None
        self._data_gw: Optional["KalshiGateway"] = None
        self._started_at: Optional[float] = None
        self._status_cache: Dict[str, Any] = {"data": None, "expires_at": 0.0}

    def wire(
        self,
        captain: "Captain",
        markets: "MarketState",
        portfolio: "PortfolioState",
        trading_gw: "KalshiGateway",
        data_gw: "KalshiGateway",
    ) -> None:
        """Wire dependencies after creation."""
        self._captain = captain
        self._markets = markets
        self._portfolio = portfolio
        self._trading_gw = trading_gw
        self._data_gw = data_gw
        self._started_at = time.time()

    async def health(self, request: Request) -> JSONResponse:
        """GET /v3/health — quick health check."""
        if not self._captain:
            return JSONResponse(
                {"status": "unhealthy", "error": "System not initialized"},
                status_code=503,
            )

        trading_health = (
            self._trading_gw.get_health() if self._trading_gw else {}
        )
        data_health = self._data_gw.get_health() if self._data_gw else {}

        healthy = (
            self._captain.is_running
            and (self._trading_gw is None or self._trading_gw.is_connected)
        )

        return JSONResponse(
            {
                "status": "healthy" if healthy else "degraded",
                "healthy": healthy,
                "captain": {
                    "running": self._captain.is_running,
                    "paused": self._captain.is_paused,
                    "cycle": self._captain.get_status().get("cycle", 0),
                },
                "trading_gateway": trading_health,
                "data_gateway": data_health,
                "uptime_seconds": round(time.time() - self._started_at, 0)
                if self._started_at
                else 0,
            },
            status_code=200 if healthy else 503,
        )

    async def status(self, request: Request) -> JSONResponse:
        """GET /v3/status — detailed status with 1s TTL cache."""
        if not self._captain:
            return JSONResponse(
                {"error": "System not initialized"}, status_code=503
            )

        now = time.time()
        if (
            self._status_cache["data"] is not None
            and now < self._status_cache["expires_at"]
        ):
            return JSONResponse(self._status_cache["data"])

        markets_summary = (
            self._markets.get_summary() if self._markets else {}
        )
        portfolio_summary = (
            self._portfolio.get_summary() if self._portfolio else {}
        )

        data = {
            "captain": self._captain.get_status(),
            "markets": {
                "event_count": len(markets_summary.get("events", [])),
                "total_markets": markets_summary.get("total_markets", 0),
                "events": markets_summary.get("events", []),
            },
            "portfolio": portfolio_summary,
            "timestamp": now,
        }

        self._status_cache["data"] = data
        self._status_cache["expires_at"] = now + 1.0
        return JSONResponse(data)

    async def captain_control(self, request: Request) -> JSONResponse:
        """POST /v3/captain/control — pause/resume Captain.

        Body: {"type": "captain_pause"} or {"type": "captain_resume"}
        """
        if not self._captain:
            return JSONResponse(
                {"error": "Captain not initialized"}, status_code=503
            )

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"error": "Invalid JSON body"}, status_code=400
            )

        cmd_type = body.get("type", "")

        if cmd_type == "captain_pause":
            self._captain.pause()
            return JSONResponse({"status": "paused", "paused": True})
        elif cmd_type == "captain_resume":
            self._captain.resume()
            return JSONResponse({"status": "resumed", "paused": False})
        else:
            return JSONResponse(
                {
                    "error": f"Unknown command: {cmd_type}. "
                    "Use 'captain_pause' or 'captain_resume'."
                },
                status_code=400,
            )
