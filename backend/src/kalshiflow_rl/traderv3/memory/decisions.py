"""Decision journaling with JSONL persistence and outcome tracking.

Key Responsibilities:
- Record every trading decision with reasoning and market context
- Persist decisions to JSONL for durability
- Backfill outcomes (fill price, P&L) from portfolio state
- Keyword search for agent recall
- Compute performance statistics for self-improvement

Architecture Position:
- Written by tools.py place_order (via ToolContext)
- Read by captain.py for context building
- Read by tools.py recall and get_performance
- Backfilled each cycle from PortfolioState fills/settlements

Design Principles:
- JSONL for append-friendly persistence
- Atomic rewrite via tempfile + os.rename
- In-memory list for fast access, JSONL for durability
- Outcome backfill is best-effort (API may fail)
"""

import json
import logging
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..state.portfolio import PortfolioState

logger = logging.getLogger("kalshiflow_rl.traderv3.memory.decisions")


@dataclass
class Decision:
    """A single trading decision record."""

    id: str = ""
    timestamp: str = ""
    cycle: int = 0
    action: str = ""  # "place_order", "cancel_order"
    ticker: str = ""
    side: str = ""
    price: int = 0
    quantity: int = 0
    reasoning: str = ""
    market_context: Dict[str, Any] = field(default_factory=dict)
    # Outcome fields (backfilled later)
    fill_price: Optional[int] = None
    settled_pnl: Optional[int] = None
    direction_correct: Optional[bool] = None
    outcome_updated_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Decision":
        known_fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known_fields})


class DecisionJournal:
    """JSONL-based decision journal with outcome tracking.

    Records every place_order decision with market context and reasoning.
    Backfills outcomes (fill price, P&L) by checking fills and settlements.
    """

    def __init__(self, data_dir: str):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._file = self._data_dir / "decisions.jsonl"
        self._decisions: List[Decision] = []
        self._load()

    def _load(self) -> None:
        """Load existing decisions from JSONL file."""
        if not self._file.exists():
            return
        try:
            with open(self._file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            d = json.loads(line)
                            self._decisions.append(Decision.from_dict(d))
                        except (json.JSONDecodeError, TypeError) as e:
                            logger.warning(
                                f"Skipping malformed decision line: {e}"
                            )
        except Exception as e:
            logger.error(f"Failed to load decisions: {e}")

    def record(
        self,
        cycle: int,
        action: str,
        ticker: str = "",
        side: str = "",
        price: int = 0,
        quantity: int = 0,
        reasoning: str = "",
        market_context: Optional[Dict[str, Any]] = None,
    ) -> Decision:
        """Record a new decision."""
        decision = Decision(
            id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            cycle=cycle,
            action=action,
            ticker=ticker,
            side=side,
            price=price,
            quantity=quantity,
            reasoning=reasoning,
            market_context=market_context or {},
        )

        self._decisions.append(decision)
        self._append_to_file(decision)

        logger.info(
            f"[DECISION] {action} {ticker} {side}@{price}c: "
            f"{reasoning[:80]}"
        )
        return decision

    def _append_to_file(self, decision: Decision) -> None:
        """Append a decision to the JSONL file."""
        try:
            with open(self._file, "a") as f:
                f.write(json.dumps(decision.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Failed to write decision: {e}")

    def _rewrite_file(self) -> None:
        """Rewrite the entire JSONL file (used after backfill updates).

        Uses tempfile + os.rename for atomic writes.
        """
        try:
            tmp = self._file.with_suffix(".tmp")
            with open(tmp, "w") as f:
                for d in self._decisions:
                    f.write(json.dumps(d.to_dict()) + "\n")
            os.rename(tmp, self._file)
        except Exception as e:
            logger.error(f"Failed to rewrite decisions file: {e}")

    def recent(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get the N most recent decisions as dicts."""
        return [d.to_dict() for d in self._decisions[-n:]]

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Keyword search over decision reasoning and tickers."""
        query_lower = query.lower()
        results = []
        for d in reversed(self._decisions):
            if (
                query_lower in d.reasoning.lower()
                or query_lower in d.ticker.lower()
                or any(
                    query_lower in str(v).lower()
                    for v in d.market_context.values()
                )
            ):
                results.append(d.to_dict())
                if len(results) >= 10:
                    break
        return results

    def performance_stats(self) -> Dict[str, Any]:
        """Compute performance statistics from decisions with outcomes."""
        total = len(self._decisions)
        with_outcome = [
            d for d in self._decisions if d.direction_correct is not None
        ]
        correct = sum(1 for d in with_outcome if d.direction_correct)
        total_pnl = sum(d.settled_pnl or 0 for d in with_outcome)

        hit_rate = correct / len(with_outcome) if with_outcome else 0
        avg_pnl = total_pnl / len(with_outcome) if with_outcome else 0

        return {
            "total_decisions": total,
            "decisions_with_outcome": len(with_outcome),
            "direction_correct": correct,
            "hit_rate": hit_rate,
            "total_pnl_cents": total_pnl,
            "avg_pnl_per_decision": avg_pnl,
            "recent_decisions": [d.to_dict() for d in with_outcome[-10:]],
        }

    @property
    def count(self) -> int:
        """Total number of decisions recorded."""
        return len(self._decisions)

    async def backfill_outcomes(self, portfolio: Any) -> None:
        """Check fills and settlements to backfill decision outcomes.

        Called each cycle. For each decision without an outcome:
        1. Check if the market settled (via settlements API)
        2. Check if the order was filled (via fills API)
        3. Compute direction_correct and settled_pnl
        """
        pending = [
            d
            for d in self._decisions
            if d.direction_correct is None and d.action == "place_order"
        ]
        if not pending:
            return

        # Get recent fills and settlements from portfolio
        try:
            fills = await portfolio.get_fills(limit=100)
            settlements = await portfolio.get_settlements(limit=100)
        except Exception as e:
            logger.warning(f"Outcome backfill API failed: {e}")
            return

        # Build lookup dicts
        settlement_by_ticker: Dict[str, Any] = {}
        for s in settlements:
            settlement_by_ticker[s.ticker] = s

        fill_by_ticker: Dict[str, Any] = {}
        for f in fills:
            if f.ticker not in fill_by_ticker:
                fill_by_ticker[f.ticker] = f

        updated = False
        for d in pending:
            # Check for settlement
            settlement = settlement_by_ticker.get(d.ticker)
            if settlement:
                result = settlement.market_result  # "yes" or "no"
                if d.side == "yes":
                    d.direction_correct = result == "yes"
                    d.settled_pnl = (
                        (100 - d.price) * d.quantity
                        if result == "yes"
                        else -d.price * d.quantity
                    )
                else:
                    d.direction_correct = result == "no"
                    d.settled_pnl = (
                        (100 - d.price) * d.quantity
                        if result == "no"
                        else -d.price * d.quantity
                    )
                d.outcome_updated_at = datetime.now(timezone.utc).isoformat()
                updated = True
                logger.info(
                    f"[OUTCOME] {d.ticker} {d.side}@{d.price}c -> "
                    f"{'correct' if d.direction_correct else 'wrong'} "
                    f"({d.settled_pnl:+d}c)"
                )

            # Check for fill (even if not settled, record fill price)
            fill = fill_by_ticker.get(d.ticker)
            if fill and d.fill_price is None:
                d.fill_price = (
                    fill.yes_price if d.side == "yes" else fill.no_price
                )
                updated = True

        if updated:
            self._rewrite_file()
