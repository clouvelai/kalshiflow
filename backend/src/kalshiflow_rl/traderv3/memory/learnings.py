"""Persistent learning store with JSONL persistence.

Key Responsibilities:
- Store agent insights and discovered patterns
- Keyword search for agent recall
- Seed default learnings on first run

Architecture Position:
- Written by tools.py store_learning (via ToolContext)
- Read by tools.py recall
- Persisted to JSONL in data directory

Design Principles:
- JSONL for append-friendly persistence
- Keyword search over content and tags
- Default learnings seeded from trading guidance
"""

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("kalshiflow_rl.traderv3.memory.learnings")


@dataclass
class Learning:
    """A persistent learning/insight."""

    id: str = ""
    timestamp: str = ""
    content: str = ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Learning":
        known_fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known_fields})


class LearningStore:
    """JSONL-based persistent learning store.

    Stores insights the agent discovers during trading.
    Supports keyword search for recall.
    Seeds default learnings on first initialization.
    """

    def __init__(self, data_dir: str):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._file = self._data_dir / "learnings.jsonl"
        self._learnings: List[Learning] = []
        self._load()

    def _load(self) -> None:
        """Load existing learnings from JSONL file."""
        if not self._file.exists():
            self._seed_defaults()
            return
        try:
            with open(self._file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            d = json.loads(line)
                            self._learnings.append(Learning.from_dict(d))
                        except (json.JSONDecodeError, TypeError):
                            pass
        except Exception as e:
            logger.error(f"Failed to load learnings: {e}")

    def _seed_defaults(self) -> None:
        """Seed with default learnings from trading guidance."""
        defaults = [
            (
                "In ME events, if sum of YES asks < 100, a long arb exists. "
                "Buy all YES contracts.",
                ["arb", "strategy"],
            ),
            (
                "0% maker fees on resting limit orders. Always use limit orders, "
                "never market orders.",
                ["fees", "execution"],
            ),
            (
                "To exit a YES position, sell YES (action=sell, side=yes). "
                "NEVER buy NO to exit.",
                ["exits", "risk"],
            ),
            (
                "Non-ME events: YES sums CAN exceed 100. This is normal, "
                "not an arb opportunity.",
                ["arb", "caution"],
            ),
            (
                "YES@95c = 95% implied probability. The 5% upside costs 95c "
                "per contract. Poor risk/reward.",
                ["pricing", "risk"],
            ),
            (
                "Good news queries are specific: 'Tesla Q4 2025 deliveries', "
                "not 'market news today'.",
                ["news", "search"],
            ),
            (
                "Wide spreads at market open (10-20c) narrow as market makers "
                "enter. Early entry captures spread.",
                ["timing", "strategy"],
            ),
            (
                "If spread < 5c, the opportunity has likely passed. Skip and "
                "look for fresh setups.",
                ["timing", "execution"],
            ),
            (
                "Stop loss at -8c against for directional trades. Cut the full "
                "position, don't average down.",
                ["risk", "exits"],
            ),
            (
                "When spread narrows to < 3c, market has matured. Tighten "
                "stops to -3c.",
                ["risk", "exits"],
            ),
        ]
        for content, tags in defaults:
            self.store(content=content, tags=tags)

    def store(
        self, content: str, tags: Optional[List[str]] = None
    ) -> Learning:
        """Store a new learning."""
        learning = Learning(
            id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            content=content,
            tags=tags or [],
        )

        self._learnings.append(learning)
        self._append_to_file(learning)
        return learning

    def _append_to_file(self, learning: Learning) -> None:
        """Append a learning to the JSONL file."""
        try:
            with open(self._file, "a") as f:
                f.write(json.dumps(learning.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Failed to write learning: {e}")

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Keyword search over learnings content and tags."""
        query_lower = query.lower()
        results = []
        for learning in reversed(self._learnings):
            if query_lower in learning.content.lower() or any(
                query_lower in tag.lower() for tag in learning.tags
            ):
                results.append(learning.to_dict())
                if len(results) >= 10:
                    break
        return results

    def recent(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get the N most recent learnings as dicts."""
        return [l.to_dict() for l in self._learnings[-n:]]

    @property
    def count(self) -> int:
        """Total number of learnings stored."""
        return len(self._learnings)
