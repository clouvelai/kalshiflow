"""Tests for the new flat Config dataclass (traderv3/config.py).

Covers from_env() loading, default values, type coercion, and
data_dir resolution.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from kalshiflow_rl.traderv3.config.config import Config, _DEFAULT_DATA_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _full_env(**overrides) -> dict:
    """Return a complete env dict with all recognised vars set."""
    base = {
        "KALSHI_API_URL": "https://demo-api.kalshi.co/trade-api/v2",
        "KALSHI_WS_URL": "wss://demo-api.kalshi.co/trade-api/ws/v2",
        "KALSHI_API_KEY_ID": "my-key",
        "KALSHI_PRIVATE_KEY_CONTENT": "my-secret",
        "V3_SUBACCOUNT": "2",
        "V3_HYBRID_DATA_MODE": "true",
        "V3_PROD_API_URL": "https://api.kalshi.com/trade-api/v2",
        "V3_PROD_WS_URL": "wss://api.kalshi.com/trade-api/ws/v2",
        "V3_PROD_API_KEY_ID": "prod-key",
        "V3_PROD_PRIVATE_KEY_CONTENT": "prod-secret",
        "V3_MODEL_CAPTAIN": "claude-sonnet-4-20250514",
        "V3_CYCLE_INTERVAL": "30",
        "V3_MAX_EVENTS": "20",
        "V3_DISCOVERY_INTERVAL": "600",
        "V3_MAX_POSITION": "200",
        "V3_MAX_EXPOSURE_CENTS": "100000",
        "V3_PORT": "9000",
        "V3_HOST": "127.0.0.1",
        "TAVILY_API_KEY": "tvly-xxx",
        "ANTHROPIC_API_KEY": "sk-ant-xxx",
        "V3_DATA_DIR": "/tmp/captain-test",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Tests: from_env with all vars set
# ---------------------------------------------------------------------------


class TestFromEnvAllVars:
    """Test Config.from_env() when all environment variables are provided."""

    def test_all_fields_populated(self):
        env = _full_env()
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env()

        assert cfg.api_url == "https://demo-api.kalshi.co/trade-api/v2"
        assert cfg.ws_url == "wss://demo-api.kalshi.co/trade-api/ws/v2"
        assert cfg.api_key_id == "my-key"
        assert cfg.private_key_content == "my-secret"
        assert cfg.subaccount == 2
        assert cfg.hybrid_data_mode is True
        assert cfg.prod_api_url == "https://api.kalshi.com/trade-api/v2"
        assert cfg.prod_ws_url == "wss://api.kalshi.com/trade-api/ws/v2"
        assert cfg.prod_api_key_id == "prod-key"
        assert cfg.prod_private_key_content == "prod-secret"
        assert cfg.model == "claude-sonnet-4-20250514"
        assert cfg.cycle_interval == 30
        assert cfg.max_events == 20
        assert cfg.discovery_interval == 600
        assert cfg.max_position == 200
        assert cfg.max_exposure_cents == 100000
        assert cfg.port == 9000
        assert cfg.host == "127.0.0.1"
        assert cfg.tavily_api_key == "tvly-xxx"
        assert cfg.anthropic_api_key == "sk-ant-xxx"
        assert cfg.data_dir == "/tmp/captain-test"


# ---------------------------------------------------------------------------
# Tests: defaults when env vars missing
# ---------------------------------------------------------------------------


class TestDefaults:
    """Test that sensible defaults apply when env vars are absent."""

    def test_default_api_urls(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.api_url == "https://demo-api.kalshi.co/trade-api/v2"
        assert cfg.ws_url == "wss://demo-api.kalshi.co/trade-api/ws/v2"

    def test_default_credentials_empty(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.api_key_id == ""
        assert cfg.private_key_content == ""

    def test_default_subaccount(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.subaccount == 0

    def test_default_hybrid_mode_true(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        # default is True when env var absent (not set -> falls back to "true")
        assert cfg.hybrid_data_mode is True

    def test_default_model(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.model == "claude-sonnet-4-20250514"

    def test_default_cycle_interval(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.cycle_interval == 60

    def test_default_max_events(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.max_events == 15

    def test_default_discovery_interval(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.discovery_interval == 300

    def test_default_port_and_host(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.port == 8005
        assert cfg.host == "0.0.0.0"

    def test_default_max_position_and_exposure(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.max_position == 100
        assert cfg.max_exposure_cents == 50000


# ---------------------------------------------------------------------------
# Tests: data_dir default resolution
# ---------------------------------------------------------------------------


class TestDataDir:
    """Test data_dir default path resolution."""

    def test_data_dir_default_path(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = Config.from_env()
        assert cfg.data_dir == _DEFAULT_DATA_DIR
        # Should end with data/captain
        assert cfg.data_dir.endswith(os.path.join("data", "captain"))

    def test_data_dir_custom_from_env(self):
        with patch.dict(os.environ, {"V3_DATA_DIR": "/custom/path"}, clear=True):
            cfg = Config.from_env()
        assert cfg.data_dir == "/custom/path"

    def test_data_dir_post_init_fills_default(self):
        """Direct construction with empty data_dir gets the default."""
        cfg = Config(data_dir="")
        assert cfg.data_dir == _DEFAULT_DATA_DIR


# ---------------------------------------------------------------------------
# Tests: type coercion
# ---------------------------------------------------------------------------


class TestTypeCoercion:
    """Test int and bool coercion from env var strings."""

    def test_int_coercion(self):
        env = {"V3_PORT": "9999", "V3_CYCLE_INTERVAL": "120"}
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env()
        assert cfg.port == 9999
        assert cfg.cycle_interval == 120

    def test_bool_true_variants(self):
        for val in ("true", "True", "TRUE", "1", "yes", "YES"):
            with patch.dict(os.environ, {"V3_HYBRID_DATA_MODE": val}, clear=True):
                cfg = Config.from_env()
            assert cfg.hybrid_data_mode is True, f"Failed for {val!r}"

    def test_bool_false_variants(self):
        for val in ("false", "False", "0", "no", ""):
            with patch.dict(os.environ, {"V3_HYBRID_DATA_MODE": val}, clear=True):
                cfg = Config.from_env()
            assert cfg.hybrid_data_mode is False, f"Failed for {val!r}"


# ---------------------------------------------------------------------------
# Tests: hybrid mode fields
# ---------------------------------------------------------------------------


class TestHybridMode:
    """Test hybrid data mode configuration."""

    def test_prod_urls_populated(self):
        env = {
            "V3_HYBRID_DATA_MODE": "true",
            "V3_PROD_API_URL": "https://prod.example.com",
            "V3_PROD_WS_URL": "wss://prod.example.com",
            "V3_PROD_API_KEY_ID": "prod-key",
            "V3_PROD_PRIVATE_KEY_CONTENT": "prod-secret",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = Config.from_env()
        assert cfg.hybrid_data_mode is True
        assert cfg.prod_api_url == "https://prod.example.com"
        assert cfg.prod_api_key_id == "prod-key"

    def test_hybrid_disabled(self):
        with patch.dict(os.environ, {"V3_HYBRID_DATA_MODE": "false"}, clear=True):
            cfg = Config.from_env()
        assert cfg.hybrid_data_mode is False


# ---------------------------------------------------------------------------
# Tests: direct construction (for tests)
# ---------------------------------------------------------------------------


class TestDirectConstruction:
    """Verify Config can be constructed directly without env vars."""

    def test_minimal_construction(self):
        cfg = Config(api_key_id="k", private_key_content="s")
        assert cfg.api_key_id == "k"
        assert cfg.port == 8005
        assert cfg.max_events == 15
