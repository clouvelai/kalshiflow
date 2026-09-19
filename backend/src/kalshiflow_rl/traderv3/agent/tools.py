"""Captain agent tools with ToolContext dependency injection.

Key Responsibilities:
- 10 LangChain tools for the Captain react agent
- ToolContext dataclass for clean dependency injection
- retry_api() for resilient API calls with exponential backoff

Architecture Position:
- Tools are registered via get_all_tools() into create_react_agent
- ToolContext is set once at startup by captain.py
- Tools access MarketState, PortfolioState, DecisionJournal, LearningStore via _ctx

Design Principles:
- All tools return plain strings (agent-friendly)
- place_order requires reasoning for decision journaling
- Validation at tool level (price range, qty range, side)
- retry_api skips retries on 4xx client errors
"""

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Optional, TYPE_CHECKING

from langchain_core.tools import tool

if TYPE_CHECKING:
    from ..gateway.client import KalshiGateway
    from ..state.markets import MarketState
    from ..state.portfolio import PortfolioState
    from ..memory.decisions import DecisionJournal
    from ..memory.learnings import LearningStore

logger = logging.getLogger("kalshiflow_rl.traderv3.agent.tools")


async def retry_api(coro_factory, max_retries: int = 3, label: str = "api_call"):
    """Retry an async API call with exponential backoff + jitter.

    Skips retries on 4xx client errors (400, 401, 403, 404, 422).
    Proven pattern carried forward from existing tools.py.
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if any(code in err_str for code in ("400", "401", "403", "404", "422")):
                raise
            if attempt < max_retries - 1:
                delay = (2**attempt) * 0.5 + random.uniform(0, 0.5)
                logger.warning(
                    f"[RETRY] {label} attempt {attempt + 1} failed: {e}, "
                    f"retrying in {delay:.1f}s"
                )
                await asyncio.sleep(delay)
    raise last_err


@dataclass
class ToolContext:
    """Single dependency container for all Captain tools."""

    gateway: Any  # KalshiGateway - trading gateway (demo)
    data_gateway: Any  # KalshiGateway - data gateway (prod in hybrid mode)
    markets: Any  # MarketState
    portfolio: Any  # PortfolioState
    decisions: Any  # DecisionJournal
    learnings: Any  # LearningStore
    tavily_api_key: str = ""
    broadcast: Optional[Callable[..., Coroutine]] = None
    cycle: int = 0  # Current cycle number, updated each cycle


_ctx: Optional[ToolContext] = None


def set_context(ctx: Optional[ToolContext]) -> None:
    """Set the global tool context. Called by captain.py at startup."""
    global _ctx
    _ctx = ctx


def get_context() -> Optional[ToolContext]:
    """Get the current tool context (may be None)."""
    return _ctx


def _require_ctx() -> ToolContext:
    """Get the tool context, raising if not initialized."""
    if _ctx is None:
        raise RuntimeError("ToolContext not initialized. Call set_context() first.")
    return _ctx


# --- Tool 1: get_markets ---
@tool
async def get_markets() -> str:
    """Get all tracked events with BBO, spreads, and arb edges.
    Shows current market state across all discovered events.
    """
    ctx = _require_ctx()
    summary = ctx.markets.get_summary()

    lines = [
        f"Tracking {len(summary['events'])} events "
        f"({summary['total_markets']} markets):\n"
    ]
    for event in summary["events"]:
        edge_str = ""
        if event["long_edge_cents"] > 0:
            edge_str = f" ** LONG ARB: {event['long_edge_cents']:.1f}c edge **"
        elif event["short_edge_cents"] > 0:
            edge_str = f" ** SHORT ARB: {event['short_edge_cents']:.1f}c edge **"

        me_str = "ME" if event["mutually_exclusive"] else "non-ME"
        lines.append(
            f"\n{event['event_ticker']} ({me_str}): {event['title']}{edge_str}"
        )

        for m in event["markets"]:
            lines.append(
                f"  {m['ticker']}: bid={m['yes_bid']}c ask={m['yes_ask']}c "
                f"spread={m['spread']}c vol={m['volume']}"
            )

    return "\n".join(lines)


# --- Tool 2: get_orderbook ---
@tool
async def get_orderbook(ticker: str) -> str:
    """Get full orderbook depth for a specific market ticker.
    Shows bid and ask levels with quantities.

    Args:
        ticker: The market ticker (e.g., "KXBTC-25MAR14-T100000")
    """
    ctx = _require_ctx()
    try:
        ob = await retry_api(
            lambda: ctx.data_gateway.get_orderbook(ticker, depth=10),
            label=f"get_orderbook({ticker})",
        )

        lines = [f"Orderbook for {ticker}:"]
        lines.append("\nYES bids (buy YES):")
        if ob.yes:
            for level in ob.yes[:10]:
                lines.append(f"  {level[0]}c x {level[1]} contracts")
        else:
            lines.append("  (empty)")

        lines.append("\nNO bids (buy NO = sell YES):")
        if ob.no:
            for level in ob.no[:10]:
                yes_equiv = 100 - level[0]
                lines.append(
                    f"  NO@{level[0]}c (YES ask equiv: {yes_equiv}c) "
                    f"x {level[1]} contracts"
                )
        else:
            lines.append("  (empty)")

        return "\n".join(lines)
    except Exception as e:
        return f"Error fetching orderbook for {ticker}: {e}"


# --- Tool 3: get_portfolio ---
@tool
async def get_portfolio() -> str:
    """Get current portfolio: balance, positions, and open orders."""
    ctx = _require_ctx()
    summary = ctx.portfolio.get_summary()

    lines = [
        f"Balance: ${summary['balance_dollars']:.2f} ({summary['balance_cents']}c)"
    ]
    lines.append(
        f"Positions: {summary['position_count']} | "
        f"Orders: {summary['order_count']} | "
        f"Exposure: {summary['total_exposure_cents']}c"
    )

    if summary["positions"]:
        lines.append("\nPositions:")
        for p in summary["positions"]:
            direction = "YES" if p["position"] > 0 else "NO"
            lines.append(
                f"  {p['ticker']}: {abs(p['position'])} {direction} "
                f"(exposure: {p['market_exposure']}c, "
                f"realized P&L: {p['realized_pnl']}c)"
            )

    if summary["orders"]:
        lines.append("\nResting Orders:")
        for o in summary["orders"]:
            lines.append(
                f"  {o['order_id'][:12]}... {o['ticker']} {o['side']} "
                f"{o['action']} {o['count']}@{o['price']}c"
            )

    return "\n".join(lines)


# --- Tool 4: place_order ---
@tool
async def place_order(
    ticker: str, side: str, qty: int, price: int, reasoning: str
) -> str:
    """Place a limit order on Kalshi. REQUIRES reasoning for decision journaling.

    Args:
        ticker: Market ticker
        side: "yes" or "no"
        qty: Number of contracts (1-100)
        price: Limit price in cents (1-99)
        reasoning: WHY you're placing this trade. Be specific about the edge.
    """
    ctx = _require_ctx()

    # Validate
    if side not in ("yes", "no"):
        return "Error: side must be 'yes' or 'no'"
    if not (1 <= price <= 99):
        return "Error: price must be 1-99 cents"
    if not (1 <= qty <= 100):
        return "Error: qty must be 1-100"

    try:
        response = await retry_api(
            lambda: ctx.portfolio.place_order(
                ticker=ticker, side=side, action="buy", count=qty, price=price
            ),
            label=f"place_order({ticker})",
        )

        order_id = response.order.order_id if response.order else ""
        status = response.order.status if response.order else "unknown"
        new_balance = ctx.portfolio.balance_cents

        # Build market context for the decision record
        market_context: dict = {}
        try:
            events = ctx.markets.get_summary().get("events", [])
            for ev in events:
                for m in ev.get("markets", []):
                    if m.get("ticker") == ticker:
                        market_context = {
                            "yes_bid": m.get("yes_bid", 0),
                            "yes_ask": m.get("yes_ask", 0),
                            "event_ticker": ev.get("event_ticker", ""),
                        }
                        break
                if market_context:
                    break
        except Exception:
            pass

        # Record decision
        ctx.decisions.record(
            cycle=ctx.cycle,
            action="place_order",
            ticker=ticker,
            side=side,
            price=price,
            quantity=qty,
            reasoning=reasoning,
            market_context=market_context,
        )

        # Broadcast to frontend
        if ctx.broadcast:
            await ctx.broadcast(
                "order_update",
                {
                    "action": "placed",
                    "order_id": order_id,
                    "ticker": ticker,
                    "side": side,
                    "price": price,
                    "qty": qty,
                    "reasoning": reasoning,
                },
            )

        return (
            f"Order placed: {order_id} | {ticker} {side} {qty}@{price}c | "
            f"Status: {status} | Balance: {new_balance}c"
        )
    except Exception as e:
        return f"Order failed: {e}"


# --- Tool 5: cancel_order ---
@tool
async def cancel_order(order_id: str) -> str:
    """Cancel a resting order.

    Args:
        order_id: The order ID to cancel (from get_orders)
    """
    ctx = _require_ctx()
    try:
        await retry_api(
            lambda: ctx.portfolio.cancel_order(order_id),
            label=f"cancel_order({order_id})",
        )

        if ctx.broadcast:
            await ctx.broadcast(
                "order_update",
                {
                    "action": "cancelled",
                    "order_id": order_id,
                },
            )

        return f"Order {order_id} cancelled successfully"
    except Exception as e:
        return f"Cancel failed: {e}"


# --- Tool 6: get_orders ---
@tool
async def get_orders() -> str:
    """List all resting (open) orders."""
    ctx = _require_ctx()
    summary = ctx.portfolio.get_summary()

    if not summary["orders"]:
        return "No resting orders."

    lines = [f"{len(summary['orders'])} resting orders:"]
    for o in summary["orders"]:
        lines.append(
            f"  {o['order_id']} | {o['ticker']} {o['side']} {o['action']} "
            f"{o['count']}@{o['price']}c | created: {o.get('created_time', 'n/a')}"
        )

    return "\n".join(lines)


# --- Tool 7: search_news ---
@tool
async def search_news(query: str) -> str:
    """Search for news relevant to a market or event.
    Use specific queries: "Tesla Q4 deliveries" not "market news".

    Args:
        query: Search query (be specific: entity + event + timeframe)
    """
    ctx = _require_ctx()

    if not ctx.tavily_api_key:
        return "News search unavailable (no API key configured)"

    try:
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(api_key=ctx.tavily_api_key)
        response = await asyncio.wait_for(
            client.search(
                query=query,
                search_depth="fast",
                topic="news",
                max_results=5,
                include_answer=True,
                time_range="week",
            ),
            timeout=15.0,
        )

        answer = response.get("answer", "")
        results = response.get("results", [])

        lines = []
        if answer:
            lines.append(f"Summary: {answer}\n")

        lines.append(f"Sources ({len(results)}):")
        for r in results[:5]:
            title = r.get("title", "")
            content = r.get("content", "")[:200]
            url = r.get("url", "")
            lines.append(f"  - {title}")
            lines.append(f"    {content}")
            lines.append(f"    {url}")

        return "\n".join(lines)
    except ImportError:
        # Fallback to DuckDuckGo
        try:
            from duckduckgo_search import DDGS

            def _search():
                results = []
                with DDGS() as ddgs:
                    for r in ddgs.text(query, max_results=5):
                        results.append(r)
                return results

            results = await asyncio.to_thread(_search)
            lines = [f"News results for '{query}' (DDG fallback):"]
            for r in results:
                lines.append(f"  - {r.get('title', '')}")
                lines.append(f"    {r.get('body', '')[:200]}")
            return "\n".join(lines)
        except Exception as e:
            return f"News search failed: {e}"
    except Exception as e:
        return f"News search failed: {e}"


# --- Tool 8: recall ---
@tool
async def recall(query: str) -> str:
    """Search past learnings and decision outcomes.
    Use before trading familiar events.

    Args:
        query: What to search for (e.g., "bitcoin price patterns", "arb execution tips")
    """
    ctx = _require_ctx()

    results = []

    # Search learnings
    learning_results = ctx.learnings.search(query)
    for lr in learning_results[:5]:
        results.append(f"[Learning] {lr.get('content', '')}")

    # Search decision outcomes
    decision_results = ctx.decisions.search(query)
    for dr in decision_results[:5]:
        outcome = ""
        if dr.get("direction_correct") is not None:
            correct_str = "correct" if dr["direction_correct"] else "wrong"
            outcome = f" -> {correct_str}"
            if dr.get("settled_pnl") is not None:
                outcome += f" ({dr['settled_pnl']:+d}c)"
        results.append(
            f"[Decision] {dr.get('ticker', '')} {dr.get('side', '')}@"
            f"{dr.get('price', 0)}c: {dr.get('reasoning', '')[:100]}{outcome}"
        )

    if not results:
        return f"No results found for '{query}'"

    return f"Recall results for '{query}':\n" + "\n".join(results)


# --- Tool 9: store_learning ---
@tool
async def store_learning(content: str, tags: str = "") -> str:
    """Save an insight or learning for future reference.
    Use this when you discover a pattern worth remembering.

    Args:
        content: The insight to store
        tags: Comma-separated tags (e.g., "arb,bitcoin,risk")
    """
    ctx = _require_ctx()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    ctx.learnings.store(content=content, tags=tag_list)
    return f"Learning stored with tags: {tag_list or ['general']}"


# --- Tool 10: get_performance ---
@tool
async def get_performance() -> str:
    """Get your trading performance: accuracy, P&L, calibration.
    Use this to review your track record and improve.
    """
    ctx = _require_ctx()
    stats = ctx.decisions.performance_stats()

    lines = [
        "Trading Performance:",
        f"  Total decisions: {stats['total_decisions']}",
        f"  With outcome: {stats['decisions_with_outcome']}",
    ]

    if stats["decisions_with_outcome"] > 0:
        lines.append(
            f"  Direction correct: {stats['direction_correct']} "
            f"({stats['hit_rate']:.0%})"
        )
        lines.append(
            f"  Total P&L: {stats['total_pnl_cents']:+d}c "
            f"(${stats['total_pnl_cents'] / 100:+.2f})"
        )
        lines.append(
            f"  Avg P&L per decision: {stats['avg_pnl_per_decision']:+.1f}c"
        )

    if stats.get("recent_decisions"):
        lines.append("\nRecent settled decisions:")
        for d in stats["recent_decisions"][-5:]:
            correct_str = "correct" if d.get("direction_correct") else "wrong"
            lines.append(
                f"  {correct_str} {d.get('ticker', '')} "
                f"{d.get('side', '')}@{d.get('price', 0)}c -> "
                f"{d.get('settled_pnl', 0):+d}c: {d.get('reasoning', '')[:60]}"
            )

    return "\n".join(lines)


def get_all_tools() -> list:
    """Return all 10 tools for create_react_agent."""
    return [
        get_markets,
        get_orderbook,
        get_portfolio,
        place_order,
        cancel_order,
        get_orders,
        search_news,
        recall,
        store_learning,
        get_performance,
    ]
