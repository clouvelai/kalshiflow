"""Tests for DecisionJournal (memory/decisions.py).

~25 tests covering recording, persistence, search, performance stats,
and outcome backfilling.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from kalshiflow_rl.traderv3.memory.decisions import Decision, DecisionJournal


class TestDecision:
    def test_to_dict(self):
        d = Decision(
            id="abc",
            timestamp="2026-03-17T00:00:00Z",
            cycle=1,
            action="place_order",
            ticker="T1",
            side="yes",
            price=50,
            quantity=10,
            reasoning="test",
        )
        result = d.to_dict()
        assert result["id"] == "abc"
        assert result["ticker"] == "T1"
        assert result["price"] == 50

    def test_from_dict(self):
        data = {
            "id": "abc",
            "timestamp": "2026-03-17T00:00:00Z",
            "cycle": 1,
            "action": "place_order",
            "ticker": "T1",
            "side": "yes",
            "price": 50,
            "quantity": 10,
            "reasoning": "test",
        }
        d = Decision.from_dict(data)
        assert d.id == "abc"
        assert d.ticker == "T1"

    def test_from_dict_ignores_unknown_fields(self):
        data = {
            "id": "abc",
            "unknown_field": "ignored",
            "timestamp": "",
            "cycle": 0,
            "action": "",
        }
        d = Decision.from_dict(data)
        assert d.id == "abc"
        assert not hasattr(d, "unknown_field")

    def test_default_values(self):
        d = Decision()
        assert d.id == ""
        assert d.direction_correct is None
        assert d.settled_pnl is None
        assert d.market_context == {}


class TestDecisionJournal:
    def test_creation(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        assert journal.count == 0

    def test_record_creates_decision(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        d = journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            side="yes",
            price=50,
            quantity=10,
            reasoning="arb edge",
        )
        assert d.id != ""
        assert d.ticker == "T1"
        assert d.reasoning == "arb edge"
        assert journal.count == 1

    def test_record_has_uuid_and_timestamp(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        d = journal.record(cycle=1, action="place_order")
        assert len(d.id) == 8  # uuid[:8]
        assert "T" in d.timestamp  # ISO format

    def test_record_appends_to_file(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(cycle=1, action="place_order", ticker="T1")
        journal.record(cycle=2, action="place_order", ticker="T2")

        file_path = tmp_path / "decisions.jsonl"
        assert file_path.exists()
        lines = file_path.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["ticker"] == "T1"
        assert json.loads(lines[1])["ticker"] == "T2"

    def test_recent_returns_last_n(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        for i in range(5):
            journal.record(cycle=i, action="place_order", ticker=f"T{i}")

        recent = journal.recent(3)
        assert len(recent) == 3
        assert recent[0]["ticker"] == "T2"
        assert recent[2]["ticker"] == "T4"

    def test_recent_returns_all_if_fewer(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(cycle=1, action="place_order", ticker="T1")
        recent = journal.recent(10)
        assert len(recent) == 1

    def test_search_by_reasoning(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            reasoning="bitcoin arb opportunity",
        )
        journal.record(
            cycle=2,
            action="place_order",
            ticker="T2",
            reasoning="election prediction",
        )

        results = journal.search("bitcoin")
        assert len(results) == 1
        assert results[0]["ticker"] == "T1"

    def test_search_by_ticker(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(cycle=1, action="place_order", ticker="KXBTC-T100")
        journal.record(cycle=2, action="place_order", ticker="KXETH-T200")

        results = journal.search("kxbtc")
        assert len(results) == 1
        assert results[0]["ticker"] == "KXBTC-T100"

    def test_search_by_market_context(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            market_context={"event_ticker": "KXBTC"},
        )

        results = journal.search("kxbtc")
        assert len(results) == 1

    def test_search_returns_max_10(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        for i in range(15):
            journal.record(
                cycle=i, action="place_order", reasoning="same keyword"
            )

        results = journal.search("keyword")
        assert len(results) == 10

    def test_search_no_results(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(cycle=1, action="place_order", reasoning="something")
        results = journal.search("nonexistent")
        assert len(results) == 0

    def test_performance_stats_no_outcomes(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(cycle=1, action="place_order")
        journal.record(cycle=2, action="place_order")

        stats = journal.performance_stats()
        assert stats["total_decisions"] == 2
        assert stats["decisions_with_outcome"] == 0
        assert stats["hit_rate"] == 0
        assert stats["total_pnl_cents"] == 0

    def test_performance_stats_with_outcomes(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))

        # Manually create decisions with outcomes
        d1 = journal.record(cycle=1, action="place_order", ticker="T1")
        d1.direction_correct = True
        d1.settled_pnl = 50

        d2 = journal.record(cycle=2, action="place_order", ticker="T2")
        d2.direction_correct = False
        d2.settled_pnl = -30

        d3 = journal.record(cycle=3, action="place_order", ticker="T3")
        # No outcome yet

        stats = journal.performance_stats()
        assert stats["total_decisions"] == 3
        assert stats["decisions_with_outcome"] == 2
        assert stats["direction_correct"] == 1
        assert stats["hit_rate"] == 0.5
        assert stats["total_pnl_cents"] == 20
        assert stats["avg_pnl_per_decision"] == 10.0

    def test_performance_stats_empty_journal(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        stats = journal.performance_stats()
        assert stats["total_decisions"] == 0
        assert stats["hit_rate"] == 0

    def test_load_from_existing_file(self, tmp_path):
        # Write a JSONL file
        file_path = tmp_path / "decisions.jsonl"
        data = {
            "id": "abc",
            "timestamp": "2026-03-17T00:00:00Z",
            "cycle": 1,
            "action": "place_order",
            "ticker": "T1",
            "side": "yes",
            "price": 50,
            "quantity": 10,
            "reasoning": "test",
            "market_context": {},
            "fill_price": None,
            "settled_pnl": None,
            "direction_correct": None,
            "outcome_updated_at": None,
        }
        file_path.write_text(json.dumps(data) + "\n")

        journal = DecisionJournal(str(tmp_path))
        assert journal.count == 1
        recent = journal.recent(1)
        assert recent[0]["ticker"] == "T1"

    def test_load_skips_malformed_lines(self, tmp_path):
        file_path = tmp_path / "decisions.jsonl"
        file_path.write_text(
            '{"id": "ok", "timestamp": "", "cycle": 0, "action": ""}\n'
            "not json\n"
            '{"id": "ok2", "timestamp": "", "cycle": 1, "action": ""}\n'
        )

        journal = DecisionJournal(str(tmp_path))
        assert journal.count == 2

    def test_rewrite_file_after_update(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        d = journal.record(cycle=1, action="place_order", ticker="T1")
        d.direction_correct = True
        d.settled_pnl = 100

        journal._rewrite_file()

        # Reload and verify
        journal2 = DecisionJournal(str(tmp_path))
        assert journal2.count == 1
        recent = journal2.recent(1)
        assert recent[0]["direction_correct"] is True
        assert recent[0]["settled_pnl"] == 100

    @pytest.mark.asyncio
    async def test_backfill_outcomes_with_settlement(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="KXBTC-T100",
            side="yes",
            price=45,
            quantity=10,
        )

        # Mock portfolio
        settlement = MagicMock()
        settlement.ticker = "KXBTC-T100"
        settlement.market_result = "yes"

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(return_value=[])
        portfolio.get_settlements = AsyncMock(return_value=[settlement])

        await journal.backfill_outcomes(portfolio)

        recent = journal.recent(1)
        assert recent[0]["direction_correct"] is True
        assert recent[0]["settled_pnl"] == 550  # (100 - 45) * 10

    @pytest.mark.asyncio
    async def test_backfill_outcomes_wrong_direction(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            side="yes",
            price=60,
            quantity=5,
        )

        settlement = MagicMock()
        settlement.ticker = "T1"
        settlement.market_result = "no"

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(return_value=[])
        portfolio.get_settlements = AsyncMock(return_value=[settlement])

        await journal.backfill_outcomes(portfolio)

        recent = journal.recent(1)
        assert recent[0]["direction_correct"] is False
        assert recent[0]["settled_pnl"] == -300  # -60 * 5

    @pytest.mark.asyncio
    async def test_backfill_no_side(self, tmp_path):
        """Test backfill for NO side trades."""
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            side="no",
            price=40,
            quantity=10,
        )

        settlement = MagicMock()
        settlement.ticker = "T1"
        settlement.market_result = "no"

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(return_value=[])
        portfolio.get_settlements = AsyncMock(return_value=[settlement])

        await journal.backfill_outcomes(portfolio)

        recent = journal.recent(1)
        assert recent[0]["direction_correct"] is True
        assert recent[0]["settled_pnl"] == 600  # (100 - 40) * 10

    @pytest.mark.asyncio
    async def test_backfill_with_fill(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1,
            action="place_order",
            ticker="T1",
            side="yes",
            price=50,
            quantity=10,
        )

        fill = MagicMock()
        fill.ticker = "T1"
        fill.yes_price = 48
        fill.no_price = 52

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(return_value=[fill])
        portfolio.get_settlements = AsyncMock(return_value=[])

        await journal.backfill_outcomes(portfolio)

        recent = journal.recent(1)
        assert recent[0]["fill_price"] == 48
        # No settlement, so direction_correct still None
        assert recent[0]["direction_correct"] is None

    @pytest.mark.asyncio
    async def test_backfill_skips_already_resolved(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        d = journal.record(
            cycle=1, action="place_order", ticker="T1", side="yes", price=50
        )
        d.direction_correct = True
        d.settled_pnl = 100

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(return_value=[])
        portfolio.get_settlements = AsyncMock(return_value=[])

        # Should not call APIs since no pending decisions
        await journal.backfill_outcomes(portfolio)
        portfolio.get_fills.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_backfill_handles_api_failure(self, tmp_path):
        journal = DecisionJournal(str(tmp_path))
        journal.record(
            cycle=1, action="place_order", ticker="T1", side="yes", price=50
        )

        portfolio = MagicMock()
        portfolio.get_fills = AsyncMock(side_effect=Exception("API down"))
        portfolio.get_settlements = AsyncMock(side_effect=Exception("API down"))

        # Should not raise
        await journal.backfill_outcomes(portfolio)
        assert journal.recent(1)[0]["direction_correct"] is None
