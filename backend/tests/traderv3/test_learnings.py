"""Tests for LearningStore (memory/learnings.py).

~15 tests covering storage, persistence, search, seeding, and loading.
"""

import json
from pathlib import Path

import pytest

from kalshiflow_rl.traderv3.memory.learnings import Learning, LearningStore


class TestLearning:
    def test_to_dict(self):
        l = Learning(
            id="abc",
            timestamp="2026-03-17T00:00:00Z",
            content="Test insight",
            tags=["arb", "risk"],
        )
        result = l.to_dict()
        assert result["id"] == "abc"
        assert result["content"] == "Test insight"
        assert result["tags"] == ["arb", "risk"]

    def test_from_dict(self):
        data = {
            "id": "abc",
            "timestamp": "2026-03-17T00:00:00Z",
            "content": "Test",
            "tags": ["arb"],
        }
        l = Learning.from_dict(data)
        assert l.id == "abc"
        assert l.tags == ["arb"]

    def test_from_dict_ignores_unknown(self):
        data = {"id": "abc", "unknown": "ignored", "timestamp": "", "content": ""}
        l = Learning.from_dict(data)
        assert l.id == "abc"

    def test_default_values(self):
        l = Learning()
        assert l.id == ""
        assert l.tags == []


class TestLearningStore:
    def test_creation_seeds_defaults(self, tmp_path):
        store = LearningStore(str(tmp_path))
        assert store.count == 10  # 10 default learnings

    def test_defaults_persisted_to_file(self, tmp_path):
        store = LearningStore(str(tmp_path))
        file_path = tmp_path / "learnings.jsonl"
        assert file_path.exists()
        lines = file_path.read_text().strip().split("\n")
        assert len(lines) == 10

    def test_store_adds_learning(self, tmp_path):
        store = LearningStore(str(tmp_path))
        initial_count = store.count
        store.store(content="New insight", tags=["test"])
        assert store.count == initial_count + 1

    def test_store_returns_learning(self, tmp_path):
        store = LearningStore(str(tmp_path))
        l = store.store(content="My insight", tags=["tag1", "tag2"])
        assert l.content == "My insight"
        assert l.tags == ["tag1", "tag2"]
        assert len(l.id) == 8
        assert "T" in l.timestamp  # ISO format

    def test_store_appends_to_file(self, tmp_path):
        store = LearningStore(str(tmp_path))
        store.store(content="Extra insight", tags=["extra"])

        file_path = tmp_path / "learnings.jsonl"
        lines = file_path.read_text().strip().split("\n")
        assert len(lines) == 11  # 10 defaults + 1
        last = json.loads(lines[-1])
        assert last["content"] == "Extra insight"

    def test_search_by_content(self, tmp_path):
        store = LearningStore(str(tmp_path))
        store.store(content="Bitcoin arb patterns repeat monthly", tags=["arb"])

        results = store.search("bitcoin")
        assert len(results) >= 1
        assert any("Bitcoin" in r["content"] for r in results)

    def test_search_by_tag(self, tmp_path):
        store = LearningStore(str(tmp_path))
        # Default learnings include "arb" tags
        results = store.search("arb")
        assert len(results) >= 2  # At least 2 defaults have "arb" tag

    def test_search_case_insensitive(self, tmp_path):
        store = LearningStore(str(tmp_path))
        store.store(content="UPPERCASE INSIGHT", tags=["TEST"])

        results = store.search("uppercase")
        assert len(results) == 1

    def test_search_returns_max_10(self, tmp_path):
        store = LearningStore(str(tmp_path))
        for i in range(15):
            store.store(content=f"Repeated keyword insight {i}", tags=[])

        results = store.search("keyword")
        assert len(results) == 10

    def test_search_no_results(self, tmp_path):
        store = LearningStore(str(tmp_path))
        results = store.search("zzz_nonexistent_zzz")
        assert len(results) == 0

    def test_recent_returns_last_n(self, tmp_path):
        store = LearningStore(str(tmp_path))
        # Add beyond defaults
        store.store(content="Recent 1", tags=[])
        store.store(content="Recent 2", tags=[])

        recent = store.recent(2)
        assert len(recent) == 2
        assert recent[0]["content"] == "Recent 1"
        assert recent[1]["content"] == "Recent 2"

    def test_load_from_existing_file(self, tmp_path):
        # Write a JSONL file manually
        file_path = tmp_path / "learnings.jsonl"
        data = {
            "id": "abc",
            "timestamp": "2026-03-17T00:00:00Z",
            "content": "Existing learning",
            "tags": ["test"],
        }
        file_path.write_text(json.dumps(data) + "\n")

        store = LearningStore(str(tmp_path))
        assert store.count == 1  # Only the existing one, no defaults
        recent = store.recent(1)
        assert recent[0]["content"] == "Existing learning"

    def test_load_skips_malformed_lines(self, tmp_path):
        file_path = tmp_path / "learnings.jsonl"
        file_path.write_text(
            '{"id": "ok", "timestamp": "", "content": "Good", "tags": []}\n'
            "bad json\n"
            '{"id": "ok2", "timestamp": "", "content": "Also good", "tags": []}\n'
        )

        store = LearningStore(str(tmp_path))
        assert store.count == 2

    def test_count_property(self, tmp_path):
        store = LearningStore(str(tmp_path))
        assert store.count == 10  # defaults
        store.store(content="One more")
        assert store.count == 11

    def test_store_with_no_tags(self, tmp_path):
        store = LearningStore(str(tmp_path))
        l = store.store(content="No tags insight")
        assert l.tags == []
