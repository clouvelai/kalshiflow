"""Flat dataclass configuration for V3 Trader rewrite.

Purpose: Single-source configuration loaded from environment variables with
sensible defaults. Replaces the sprawling config/environment.py for the
new foundation layer.

Key Responsibilities:
- Read all configuration from os.environ via from_env()
- Provide typed defaults for every field
- Support hybrid data mode (prod data + demo trading)

Design Principles:
- Flat structure, no nesting
- All fields have defaults except credentials (which default to empty string)
- Bool coercion: "true"/"1" -> True, everything else -> False
- Int/float coercion with sensible defaults
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("kalshiflow_rl.traderv3.config")

# Default data directory: backend/data/captain/
_DEFAULT_DATA_DIR = str(
    Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "captain"
)


def _bool_from_env(value: str) -> bool:
    """Coerce string to bool. '1', 'true', 'yes' -> True."""
    return value.strip().lower() in ("true", "1", "yes")


def _read_key_from_env(content_var: str, path_var: str) -> str:
    """Read a private key from either a _CONTENT or _PATH env var.

    ``_CONTENT`` takes priority. If only ``_PATH`` is set, reads the file.
    Paths are resolved relative to the project root (4 levels up from
    this config module: config/ → traderv3/ → kalshiflow_rl/ → src/ → backend/).
    """
    content = os.environ.get(content_var, "")
    if content:
        return content
    key_path = os.environ.get(path_var, "")
    if key_path:
        # Resolve relative paths against the project root
        resolved = Path(key_path)
        if not resolved.is_absolute():
            # Project root = backend/../ (one above backend/)
            project_root = Path(__file__).resolve().parent.parent.parent.parent.parent.parent
            resolved = project_root / key_path
        try:
            content = resolved.read_text()
            logger.info("Loaded key from %s=%s", path_var, resolved)
            return content
        except Exception as e:
            logger.warning("Failed to read key from %s=%s: %s", path_var, resolved, e)
    return ""


@dataclass
class Config:
    """Flat V3 Trader configuration loaded from environment variables.

    All fields have defaults so the config can be instantiated directly
    in tests without touching env vars.
    """

    # Kalshi API (demo by default)
    api_url: str = "https://demo-api.kalshi.co/trade-api/v2"
    ws_url: str = "wss://demo-api.kalshi.co/trade-api/ws/v2"
    api_key_id: str = ""
    private_key_content: str = ""

    # Subaccount
    subaccount: int = 0

    # Hybrid data mode: stream prod market data while trading on demo
    hybrid_data_mode: bool = True
    prod_api_url: str = "https://api.kalshi.com/trade-api/v2"
    prod_ws_url: str = "wss://api.kalshi.com/trade-api/ws/v2"
    prod_api_key_id: str = ""
    prod_private_key_content: str = ""

    # LLM
    model: str = "claude-sonnet-4-20250514"

    # Captain cycle timing
    cycle_interval: int = 60  # seconds between Captain cycles
    discovery_interval: int = 300  # seconds between event discovery refreshes

    # Market limits
    max_events: int = 15
    max_position: int = 100  # contracts per market
    max_exposure_cents: int = 50000  # $500 total

    # Server
    port: int = 8005
    host: str = "0.0.0.0"

    # External API keys
    tavily_api_key: str = ""
    anthropic_api_key: str = ""

    # Persistence
    data_dir: str = ""  # defaults resolved in from_env / post_init

    def __post_init__(self) -> None:
        if not self.data_dir:
            self.data_dir = _DEFAULT_DATA_DIR

    @classmethod
    def from_env(cls) -> Config:
        """Build Config by reading os.environ with sensible defaults.

        No environment variable is strictly required; every field has a
        fallback so the system can start (albeit with empty credentials).

        For private keys, supports both ``_CONTENT`` (raw PEM string) and
        ``_PATH`` (file path to PEM) env vars. ``_CONTENT`` takes priority.
        """
        data_dir = os.environ.get("V3_DATA_DIR", "")
        if not data_dir:
            data_dir = _DEFAULT_DATA_DIR

        private_key_content = _read_key_from_env(
            "KALSHI_PRIVATE_KEY_CONTENT", "KALSHI_PRIVATE_KEY_PATH"
        )
        prod_private_key_content = _read_key_from_env(
            "V3_PROD_PRIVATE_KEY_CONTENT", "V3_PROD_PRIVATE_KEY_PATH"
        )

        return cls(
            api_url=os.environ.get(
                "KALSHI_API_URL", "https://demo-api.kalshi.co/trade-api/v2"
            ),
            ws_url=os.environ.get(
                "KALSHI_WS_URL", "wss://demo-api.kalshi.co/trade-api/ws/v2"
            ),
            api_key_id=os.environ.get("KALSHI_API_KEY_ID", ""),
            private_key_content=private_key_content,
            subaccount=int(os.environ.get("V3_SUBACCOUNT", "0")),
            hybrid_data_mode=_bool_from_env(
                os.environ.get("V3_HYBRID_DATA_MODE", "true")
            ),
            prod_api_url=os.environ.get(
                "V3_PROD_API_URL", "https://api.kalshi.com/trade-api/v2"
            ),
            prod_ws_url=os.environ.get(
                "V3_PROD_WS_URL", "wss://api.kalshi.com/trade-api/ws/v2"
            ),
            prod_api_key_id=os.environ.get("V3_PROD_API_KEY_ID", ""),
            prod_private_key_content=prod_private_key_content,
            model=os.environ.get("V3_MODEL_CAPTAIN", "claude-sonnet-4-20250514"),
            cycle_interval=int(os.environ.get("V3_CYCLE_INTERVAL", "60")),
            max_events=int(os.environ.get("V3_MAX_EVENTS", "15")),
            discovery_interval=int(os.environ.get("V3_DISCOVERY_INTERVAL", "300")),
            max_position=int(os.environ.get("V3_MAX_POSITION", "100")),
            max_exposure_cents=int(os.environ.get("V3_MAX_EXPOSURE_CENTS", "50000")),
            port=int(os.environ.get("V3_PORT", "8005")),
            host=os.environ.get("V3_HOST", "0.0.0.0"),
            tavily_api_key=os.environ.get("TAVILY_API_KEY", ""),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            data_dir=data_dir,
        )
