"""WebSocket broadcaster for frontend real-time updates.

Manages connected frontend clients and broadcasts structured messages.
8 message types (down from ~30 in V1):
  state, agent_cycle, agent_action, order_update,
  decision, discovery, connection, ping/pong

Usage:
    broadcaster = WebSocketBroadcaster()
    # In route handler:
    await broadcaster.handle_connection(websocket)
    # From anywhere:
    await broadcaster.broadcast("agent_cycle", {"cycle": 1, "phase": "start"})
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

if TYPE_CHECKING:
    from ..state.markets import MarketState
    from ..state.portfolio import PortfolioState
    from ..agent.captain import Captain

logger = logging.getLogger("kalshiflow_rl.traderv3.server.websocket")


class WebSocketBroadcaster:
    """Manages frontend WebSocket connections and broadcasts.

    Maintains a set of connected clients and provides a broadcast()
    method that tools and the captain loop call to push updates.
    Also runs a periodic state snapshot loop (every 5s).
    """

    def __init__(self):
        self._clients: Set[WebSocket] = set()
        self._snapshot_task: Optional[asyncio.Task] = None
        self._markets: Optional["MarketState"] = None
        self._portfolio: Optional["PortfolioState"] = None
        self._captain: Optional["Captain"] = None
        self._ping_task: Optional[asyncio.Task] = None

    def wire(
        self,
        markets: "MarketState",
        portfolio: "PortfolioState",
        captain: "Captain",
    ) -> None:
        """Wire state sources for periodic snapshots."""
        self._markets = markets
        self._portfolio = portfolio
        self._captain = captain

    async def start(self) -> None:
        """Start background snapshot + ping loops."""
        self._snapshot_task = asyncio.create_task(self._snapshot_loop())
        self._ping_task = asyncio.create_task(self._ping_loop())

    async def stop(self) -> None:
        """Stop background tasks and close all clients."""
        for task in (self._snapshot_task, self._ping_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Close all connected clients
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()

    async def handle_connection(self, websocket: WebSocket) -> None:
        """Handle a single frontend WebSocket connection lifecycle."""
        await websocket.accept()
        self._clients.add(websocket)
        logger.info(f"WS client connected ({len(self._clients)} total)")

        # Send initial connection message
        await self._send(websocket, {
            "type": "connection",
            "data": {
                "status": "connected",
                "timestamp": time.time(),
            },
        })

        # Send initial state snapshot
        await self._send_snapshot(websocket)

        try:
            async for raw in websocket.iter_text():
                try:
                    msg = json.loads(raw)
                    await self._handle_client_message(websocket, msg)
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.debug(f"WS client error: {e}")
        finally:
            self._clients.discard(websocket)
            logger.info(f"WS client disconnected ({len(self._clients)} total)")

    async def broadcast(self, msg_type: str, data: Dict[str, Any]) -> None:
        """Broadcast a message to all connected clients.

        Args:
            msg_type: One of: state, agent_cycle, agent_action, order_update,
                      decision, discovery, connection
            data: Message payload dict
        """
        if not self._clients:
            return

        message = json.dumps({"type": msg_type, "data": data})
        disconnected: List[WebSocket] = []

        for ws in self._clients:
            try:
                if ws.client_state == WebSocketState.CONNECTED:
                    await ws.send_text(message)
            except Exception:
                disconnected.append(ws)

        for ws in disconnected:
            self._clients.discard(ws)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _handle_client_message(
        self, websocket: WebSocket, msg: Dict[str, Any]
    ) -> None:
        """Handle incoming messages from frontend."""
        msg_type = msg.get("type", "")

        if msg_type == "pong":
            return

        if msg_type in ("captain_pause", "captain_resume"):
            if self._captain:
                if msg_type == "captain_pause":
                    self._captain.pause()
                else:
                    self._captain.resume()
                await self.broadcast("captain_paused", {
                    "paused": self._captain.is_paused,
                })

    async def _send(self, websocket: WebSocket, data: Dict[str, Any]) -> None:
        """Send a message to a single client."""
        try:
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text(json.dumps(data))
        except Exception:
            self._clients.discard(websocket)

    async def _send_snapshot(self, websocket: WebSocket) -> None:
        """Send full state snapshot to a single client."""
        snapshot = self._build_snapshot()
        if snapshot:
            await self._send(websocket, {"type": "state", "data": snapshot})

    def _build_snapshot(self) -> Optional[Dict[str, Any]]:
        """Build a full state snapshot from current state."""
        if not self._markets or not self._portfolio:
            return None

        snapshot: Dict[str, Any] = {
            "timestamp": time.time(),
        }

        try:
            snapshot["markets"] = self._markets.get_summary()
        except Exception as e:
            logger.debug(f"Snapshot markets error: {e}")
            snapshot["markets"] = {"events": [], "total_markets": 0}

        try:
            snapshot["portfolio"] = self._portfolio.get_summary()
        except Exception as e:
            logger.debug(f"Snapshot portfolio error: {e}")
            snapshot["portfolio"] = {}

        if self._captain:
            snapshot["captain"] = self._captain.get_status()

        return snapshot

    async def _snapshot_loop(self) -> None:
        """Broadcast full state snapshot every 5 seconds."""
        while True:
            try:
                await asyncio.sleep(5)
                if self._clients:
                    snapshot = self._build_snapshot()
                    if snapshot:
                        await self.broadcast("state", snapshot)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Snapshot loop error: {e}")

    async def _ping_loop(self) -> None:
        """Send ping to all clients every 30 seconds."""
        while True:
            try:
                await asyncio.sleep(30)
                if self._clients:
                    await self.broadcast("ping", {"timestamp": time.time()})
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    @property
    def client_count(self) -> int:
        return len(self._clients)
