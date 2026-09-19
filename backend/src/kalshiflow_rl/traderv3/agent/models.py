"""Pydantic models for agent tool I/O.

Key Responsibilities:
- Define typed schemas for all tool inputs and outputs
- Decision records for journaling and outcome tracking
- Performance statistics for self-improvement loop

Architecture Position:
- Used by tools.py for structured returns
- Used by decisions.py for serialization
- Reuses gateway models where possible

Design Principles:
- All prices in cents (1-99)
- All balances/P&L in cents
- Positions: positive = YES, negative = NO
"""

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class MarketSummary(BaseModel):
    """Single market in get_markets response."""

    ticker: str
    title: str = ""
    yes_bid: int = 0
    yes_ask: int = 0
    spread: int = 0
    volume: int = 0
    last_price: int = 0


class EventSummary(BaseModel):
    """Event with markets and arb edges."""

    event_ticker: str
    title: str = ""
    category: str = ""
    mutually_exclusive: bool = True
    long_edge_cents: float = 0.0
    short_edge_cents: float = 0.0
    markets: List[MarketSummary] = Field(default_factory=list)


class OrderResult(BaseModel):
    """Result from place_order tool."""

    success: bool
    order_id: str = ""
    status: str = ""
    ticker: str = ""
    side: str = ""
    action: str = ""
    price: int = 0
    count: int = 0
    new_balance_cents: int = 0
    error: str = ""


class CancelResult(BaseModel):
    """Result from cancel_order tool."""

    success: bool
    order_id: str = ""
    error: str = ""


class PerformanceStats(BaseModel):
    """Agent performance statistics."""

    total_decisions: int = 0
    decisions_with_outcome: int = 0
    direction_correct: int = 0
    hit_rate: float = 0.0
    total_pnl_cents: int = 0
    avg_pnl_per_decision: float = 0.0
    recent_decisions: List[Dict[str, Any]] = Field(default_factory=list)


class DecisionRecord(BaseModel):
    """A single decision record."""

    id: str
    timestamp: str
    cycle: int
    action: str  # "place_order", "cancel_order", "no_action"
    ticker: str = ""
    side: str = ""
    price: int = 0
    quantity: int = 0
    reasoning: str = ""
    market_context: Dict[str, Any] = Field(default_factory=dict)
    # Outcome fields (filled later)
    fill_price: Optional[int] = None
    settled_pnl: Optional[int] = None
    direction_correct: Optional[bool] = None
