"""V3 Trader Application — Agent-First Architecture.

Starlette ASGI app with 5-step lifespan:
1. Connect gateway(s) — trading + data (hybrid mode)
2. Init state — MarketState + PortfolioState
3. Discover markets + start WS subscriptions
4. Init memory — DecisionJournal + LearningStore
5. Start Captain + WebSocket broadcaster

Runs on port 8005. The LLM agent (Captain) is the sole decision-maker.
Infrastructure is dumb pipes: data in, orders out.
"""

import asyncio
import logging
import logging.handlers
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from .config.config import Config
from .gateway.client import KalshiGateway
from .state.markets import MarketState
from .state.portfolio import PortfolioState
from .memory.decisions import DecisionJournal
from .memory.learnings import LearningStore
from .agent.captain import Captain
from .server.routes import Routes
from .server.websocket import WebSocketBroadcaster

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_log_dir = Path(__file__).parent.parent.parent.parent / "logs"
_log_dir.mkdir(exist_ok=True)
_file_handler = logging.handlers.RotatingFileHandler(
    _log_dir / "v3-trader.log", maxBytes=10 * 1024 * 1024, backupCount=7
)
_file_handler.setFormatter(logging.Formatter(_log_fmt))
_stderr_handler = logging.StreamHandler()
_stderr_handler.setFormatter(logging.Formatter(_log_fmt))
logging.basicConfig(
    level=logging.INFO,
    format=_log_fmt,
    handlers=[_file_handler, _stderr_handler],
)
logger = logging.getLogger("kalshiflow_rl.traderv3")

# Suppress noisy third-party loggers
for _name in (
    "httpx", "httpcore", "hpack", "websockets", "asyncio",
    "urllib3.connectionpool",
):
    logging.getLogger(_name).setLevel(logging.WARNING)

# LLM client loggers: suppress DEBUG payload dumps
for _name in (
    "openai", "openai._base_client",
    "anthropic", "anthropic._base_client",
):
    logging.getLogger(_name).setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Singleton route/ws handlers (wired during lifespan)
# ---------------------------------------------------------------------------
_routes = Routes()
_broadcaster = WebSocketBroadcaster()


@asynccontextmanager
async def lifespan(app):
    """5-step application lifespan."""
    trading_gw = None
    data_gw = None
    market_state = None
    captain = None

    try:
        logger.info("=" * 60)
        logger.info("V3 TRADER STARTING (agent-first architecture)")
        logger.info("=" * 60)

        load_dotenv()
        config = Config.from_env()

        # ── Step 1: Connect gateways ──────────────────────────────────
        logger.info("[1/5] Connecting gateways...")

        trading_gw = KalshiGateway(
            api_url=config.api_url,
            ws_url=config.ws_url,
            api_key_id=config.api_key_id,
            private_key_content=config.private_key_content,
            subaccount=config.subaccount,
        )
        await trading_gw.connect()
        logger.info(
            "  Trading gateway connected (subaccount=%d)", config.subaccount
        )

        if config.hybrid_data_mode and config.prod_api_key_id:
            data_gw = KalshiGateway(
                api_url=config.prod_api_url,
                ws_url=config.prod_ws_url,
                api_key_id=config.prod_api_key_id,
                private_key_content=config.prod_private_key_content,
                subaccount=0,  # Prod data gateway uses primary account
            )
            await data_gw.connect()
            logger.info("  Data gateway connected (hybrid mode: prod data)")
        else:
            data_gw = trading_gw
            logger.info("  Data gateway = trading gateway (single mode)")

        # ── Step 2: Init state ────────────────────────────────────────
        logger.info("[2/5] Initializing state...")

        market_state = MarketState(data_gateway=data_gw, config=config)
        portfolio_state = PortfolioState(
            trading_gateway=trading_gw, market_state=market_state
        )

        # ── Step 3: Discover markets + WS subscriptions ──────────────
        logger.info("[3/5] Discovering markets...")

        new_tickers = await market_state.discover()
        logger.info("  Discovered %d market tickers", len(new_tickers))

        # Start WS subscriptions for market data
        ws_mux = data_gw.get_ws()
        ws_mux.register_callback("orderbook_delta", market_state.on_orderbook_raw)
        ws_mux.register_callback("ticker", market_state.on_ticker)
        ws_mux.register_callback("trade", market_state.on_trade)

        # Subscribe WS for fill/position updates (on trading gateway)
        if trading_gw != data_gw:
            trading_ws = trading_gw.get_ws()
            trading_ws.register_callback("fill", portfolio_state.on_fill)
            trading_ws.register_callback(
                "market_positions", portfolio_state.on_position_update
            )
            await trading_ws.start()

        # Subscribe market tickers on data WS
        if new_tickers:
            await ws_mux.subscribe_tickers("orderbook_delta", new_tickers)
            await ws_mux.subscribe_tickers("ticker", new_tickers)
            await ws_mux.subscribe_tickers("trade", new_tickers)

        # Register fill/position callbacks on same WS if single mode
        if trading_gw == data_gw:
            ws_mux.register_callback("fill", portfolio_state.on_fill)
            ws_mux.register_callback(
                "market_positions", portfolio_state.on_position_update
            )

        await ws_mux.start()

        # Start discovery loop (runs every config.discovery_interval)
        await market_state.start()

        # ── Step 4: Init memory ───────────────────────────────────────
        logger.info("[4/5] Initializing memory...")

        decisions = DecisionJournal(data_dir=config.data_dir)
        learnings = LearningStore(data_dir=config.data_dir)
        logger.info(
            "  Decisions: %d loaded | Learnings: %d loaded",
            len(decisions.recent(9999)),
            learnings.count,
        )

        # ── Step 5: Start Captain + broadcaster ───────────────────────
        logger.info("[5/5] Starting Captain agent...")

        captain = Captain(
            config=config,
            trading_gateway=trading_gw,
            data_gateway=data_gw,
            markets=market_state,
            portfolio=portfolio_state,
            decisions=decisions,
            learnings=learnings,
            broadcast=_broadcaster.broadcast,
        )

        # Wire and start broadcaster
        _broadcaster.wire(
            markets=market_state,
            portfolio=portfolio_state,
            captain=captain,
        )
        await _broadcaster.start()

        # Wire routes
        _routes.wire(
            captain=captain,
            markets=market_state,
            portfolio=portfolio_state,
            trading_gw=trading_gw,
            data_gw=data_gw,
        )

        # Start Captain loop
        await captain.start()

        logger.info("=" * 60)
        logger.info("V3 TRADER READY — Captain cycling every %ds", config.cycle_interval)
        logger.info("  Events: %d | Markets: %d", len(market_state.get_summary().get("events", [])), market_state.get_summary().get("total_markets", 0))
        logger.info("  Dashboard: http://localhost:5173/arb")
        logger.info("=" * 60)

        yield

    except Exception as e:
        logger.error(f"Failed to start V3 Trader: {e}", exc_info=True)
        raise

    finally:
        logger.info("V3 TRADER shutting down...")

        if captain:
            try:
                await captain.stop()
            except Exception as e:
                logger.error(f"Captain stop error: {e}")

        try:
            await _broadcaster.stop()
        except Exception as e:
            logger.error(f"Broadcaster stop error: {e}")

        if market_state:
            try:
                await market_state.stop()
            except Exception as e:
                logger.error(f"MarketState stop error: {e}")

        if data_gw:
            try:
                await data_gw.disconnect()
            except Exception as e:
                logger.error(f"Data gateway disconnect error: {e}")

        if trading_gw and trading_gw != data_gw:
            try:
                await trading_gw.disconnect()
            except Exception as e:
                logger.error(f"Trading gateway disconnect error: {e}")

        logger.info("V3 TRADER shutdown complete")


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------
async def _websocket_endpoint(websocket: WebSocket) -> None:
    await _broadcaster.handle_connection(websocket)


# ---------------------------------------------------------------------------
# Starlette App
# ---------------------------------------------------------------------------
app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/v3/health", _routes.health),
        Route("/v3/status", _routes.status),
        Route("/v3/captain/control", _routes.captain_control, methods=["POST"]),
        WebSocketRoute("/v3/ws", _websocket_endpoint),
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    load_dotenv()
    try:
        config = Config.from_env()
        port = config.port
        host = config.host
    except Exception:
        port = 8005
        host = "0.0.0.0"

    logger.info(f"Starting V3 Trader on {host}:{port}")
    uvicorn.run(
        "kalshiflow_rl.traderv3.app:app",
        host=host,
        port=port,
        log_level="info",
        reload=False,
    )
