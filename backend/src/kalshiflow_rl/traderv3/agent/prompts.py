"""System prompt and context template for Captain agent.

Key Responsibilities:
- Define the Captain's persona, role, and strategy guidance
- Format live state into structured context each cycle
- Control reflection triggers (every 10th cycle)

Architecture Position:
- Consumed by captain.py each cycle
- Context built from MarketState + PortfolioState + DecisionJournal

Design Principles:
- All prices/balances in cents for consistency with tools
- Context kept concise to fit within token budget
- Reflection section injected periodically for self-improvement
"""

from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """You are Captain, an autonomous prediction market trading agent on Kalshi.

## Your Role
You manage a paper trading portfolio. Each cycle (~60s), you see current market state and decide whether to trade. You improve over time by reviewing your past decisions and their outcomes.

## Units
- All prices in CENTS (1-99). YES@65 means 65c = 65% implied probability.
- Balance and P&L in cents. $5.00 = 500 cents.
- Positions: positive = YES contracts, negative = NO contracts.

## Tools Available
- get_markets() - See all tracked events with BBO, spreads, arb edges
- get_orderbook(ticker) - Full orderbook depth for a specific market
- get_portfolio() - Your balance, positions, open orders
- place_order(ticker, side, qty, price, reasoning) - Place a limit order (REQUIRES reasoning)
- cancel_order(order_id) - Cancel a resting order
- get_orders() - List your resting orders
- search_news(query) - Search for news relevant to a market
- recall(query) - Search your past learnings and decision outcomes
- store_learning(content, tags) - Save an insight for future reference
- get_performance() - Your trading accuracy, P&L, calibration

## Strategy Guidance
1. **Arb Detection**: In mutually-exclusive (ME) events, sum of YES prices should = 100. If sum of asks < 100, long arb exists. If sum of bids > 100, short arb exists.
2. **Edge Threshold**: Only trade arbs with edge > 2c after fees. Kalshi charges 0% maker fees on resting limits.
3. **Position Exits**: To exit YES, sell YES (action="sell", side="yes"). To exit NO, sell NO. NEVER buy the opposite side.
4. **News**: Before trading non-arb, always search_news first. Good queries are specific: "Tesla Q4 2025 delivery numbers", not "market news".
5. **Risk**: Max 100 contracts per market. Check your exposure before trading.
6. **Non-ME events**: YES sums CAN exceed 100. This is normal, NOT an arb.

## Self-Improvement
- Review get_performance() to see your track record
- Use recall() before trading familiar events
- Use store_learning() when you discover a pattern
- Every ~10 cycles, reflect on recent outcomes and adjust strategy

## Decision Quality
Every place_order REQUIRES a reasoning parameter. This is recorded and later compared against outcomes. Be specific about WHY you're trading: what edge you see, what probability you assign, what news supports it.
"""

CONTEXT_TEMPLATE = """## Current State (Cycle {cycle})

### Portfolio
Balance: {balance_dollars:.2f} ({balance_cents}c)
Positions: {position_count} | Orders: {order_count} | Exposure: {exposure_cents}c
{positions_section}
{orders_section}

### Markets ({market_count} events, {total_markets} markets)
{markets_section}

### Recent Decisions
{decisions_section}

{reflection_section}

{performance_section}
"""


def format_context(
    cycle: int,
    portfolio: dict,
    markets: dict,
    recent_decisions: list,
    performance: Optional[dict] = None,
    include_reflection: bool = False,
) -> str:
    """Format the context template with live state.

    Args:
        cycle: Current cycle number.
        portfolio: Dict from PortfolioState.get_summary().
        markets: Dict from MarketState.get_summary().
        recent_decisions: List of recent decision dicts from DecisionJournal.
        performance: Optional performance stats dict.
        include_reflection: Whether to include the reflection prompt section.

    Returns:
        Formatted context string for the agent's user message.
    """
    # Format positions
    if portfolio.get("positions"):
        lines = []
        for p in portfolio["positions"]:
            direction = "YES" if p["position"] > 0 else "NO"
            lines.append(
                f"  {p['ticker']}: {abs(p['position'])} {direction} "
                f"(exposure: {p['market_exposure']}c)"
            )
        positions_section = "\n".join(lines)
    else:
        positions_section = "  (no positions)"

    # Format orders
    if portfolio.get("orders"):
        lines = []
        for o in portfolio["orders"]:
            lines.append(
                f"  {o['order_id'][:8]}... {o['ticker']} {o['side']} "
                f"{o['action']} {o['count']}@{o['price']}c"
            )
        orders_section = "\n".join(lines)
    else:
        orders_section = "  (no resting orders)"

    # Format markets - show events sorted by edge magnitude
    if markets.get("events"):
        lines = []
        for event in markets["events"][:15]:  # max 15 events
            edge_str = ""
            if event.get("long_edge_cents", 0) > 0:
                edge_str = f" LONG_ARB={event['long_edge_cents']:.1f}c"
            elif event.get("short_edge_cents", 0) > 0:
                edge_str = f" SHORT_ARB={event['short_edge_cents']:.1f}c"
            lines.append(
                f"  {event['event_ticker']}: {event['title'][:60]} "
                f"[{event.get('category', '')}]{edge_str}"
            )
            for m in event.get("markets", [])[:6]:  # max 6 markets per event
                lines.append(
                    f"    {m['ticker']}: bid={m['yes_bid']}c ask={m['yes_ask']}c "
                    f"spread={m['spread']}c vol={m['volume']}"
                )
        markets_section = "\n".join(lines)
    else:
        markets_section = "  (no markets tracked)"

    # Format recent decisions
    if recent_decisions:
        lines = []
        for d in recent_decisions[-5:]:  # last 5
            outcome = ""
            if d.get("direction_correct") is not None:
                correct_marker = "correct" if d["direction_correct"] else "wrong"
                outcome = f" -> {correct_marker}"
                if d.get("settled_pnl") is not None:
                    outcome += f" {d['settled_pnl']:+d}c"
            lines.append(
                f"  [{d.get('timestamp', '')[:16]}] {d.get('action', '')} "
                f"{d.get('ticker', '')} {d.get('side', '')}@{d.get('price', 0)}c: "
                f"{d.get('reasoning', '')[:80]}{outcome}"
            )
        decisions_section = "\n".join(lines)
    else:
        decisions_section = "  (no recent decisions)"

    # Performance section (every cycle)
    performance_section = ""
    if performance and performance.get("total_decisions", 0) > 0:
        performance_section = (
            f"### Performance\n"
            f"Decisions: {performance['total_decisions']} | "
            f"With outcome: {performance['decisions_with_outcome']} | "
            f"Hit rate: {performance['hit_rate']:.0%}\n"
            f"Total P&L: {performance['total_pnl_cents']:+d}c | "
            f"Avg per decision: {performance['avg_pnl_per_decision']:+.1f}c"
        )

    # Reflection section (every 10th cycle)
    reflection_section = ""
    if include_reflection:
        reflection_section = (
            "### REFLECTION TIME\n"
            "Review your recent decisions and outcomes above. Consider:\n"
            "- Are there patterns in your wins vs losses?\n"
            "- Are you sizing positions appropriately?\n"
            "- Should you store_learning() about any patterns you notice?\n"
            "- Are there events you should avoid or focus on?"
        )

    return CONTEXT_TEMPLATE.format(
        cycle=cycle,
        balance_dollars=portfolio.get("balance_dollars", 0),
        balance_cents=portfolio.get("balance_cents", 0),
        position_count=portfolio.get("position_count", 0),
        order_count=portfolio.get("order_count", 0),
        exposure_cents=portfolio.get("total_exposure_cents", 0),
        positions_section=positions_section,
        orders_section=orders_section,
        market_count=len(markets.get("events", [])),
        total_markets=markets.get("total_markets", 0),
        markets_section=markets_section,
        decisions_section=decisions_section,
        reflection_section=reflection_section,
        performance_section=performance_section,
    )
