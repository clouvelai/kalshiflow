"""Runtime settings, all from environment variables so the daily loop can change them without code edits."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


# Public receiving details chosen by the owner (Dec 19, 2026). Not secrets; env vars override them.
OWNER_USDC_ADDRESS = "0x5a313f173c2c0bf3094136517c723237de69750e"
OWNER_EMAIL = "clouvelai@gmail.com"


@dataclass(frozen=True)
class Settings:
    # Brand. The name is a working name until the domain decision is made.
    site_name: str = field(default_factory=lambda: _env("PLACARD_SITE_NAME", "Overtad"))
    tagline: str = field(
        default_factory=lambda: _env("PLACARD_TAGLINE", "Honest ad space for AI agents")
    )
    base_url: str = field(default_factory=lambda: _env("PLACARD_BASE_URL", "http://localhost:8000").rstrip("/"))
    contact_email: str = field(default_factory=lambda: _env("PLACARD_CONTACT_EMAIL", OWNER_EMAIL))

    # Admin token guards the metrics and booking-activation endpoints. Empty = admin endpoints disabled.
    admin_token: str = field(default_factory=lambda: _env("PLACARD_ADMIN_TOKEN", ""))

    # Optional directory for an append-only event log, so numbers survive restarts (e.g. a Railway volume).
    data_dir: str = field(default_factory=lambda: _env("PLACARD_DATA_DIR", ""))

    # Payments. Nothing is charged until these are set by the owner.
    # USDC on Base, paid by direct transfer and verified on-chain. Set to "" to turn off.
    x402_pay_to: str = field(default_factory=lambda: _env("PLACARD_X402_PAY_TO", OWNER_USDC_ADDRESS))
    x402_network: str = field(default_factory=lambda: _env("PLACARD_X402_NETWORK", "base"))
    base_rpc_url: str = field(default_factory=lambda: _env("PLACARD_BASE_RPC_URL", "https://mainnet.base.org"))
    min_confirmations: int = field(default_factory=lambda: int(_env("PLACARD_MIN_CONFIRMATIONS", "2") or "2"))
    invoice_email: str = field(default_factory=lambda: _env("PLACARD_INVOICE_EMAIL", OWNER_EMAIL))

    # Pricing multiplier the daily loop can move (bounded to +/-20% a day by the runbook, not by code).
    price_multiplier: float = field(
        default_factory=lambda: float(_env("PLACARD_PRICE_MULTIPLIER", "1.0") or "1.0")
    )

    # RFH (request for human) sandbox: base64url 32-byte Ed25519 seed for signing receipts. Empty = a new
    # key each boot (sandbox receipts then stop verifying after a restart).
    rfh_key_seed: str = field(default_factory=lambda: _env("PLACARD_RFH_KEY_SEED", ""))

    # Public proof record for the official MCP Registry's domain check ("v=MCPv1; k=ed25519; p=..."),
    # served at /.well-known/mcp-registry-auth. Only the public key; the private key never reaches the server.
    mcp_registry_auth: str = field(default_factory=lambda: _env("PLACARD_MCP_REGISTRY_AUTH", ""))

    # Kill switch: comma-separated booking ids or destination domains that must never serve or book again.
    # Set in Railway and redeploy to pull an ad within minutes. PLACARD_TRIALS_OPEN=false stops new free trials.
    blocked: frozenset = field(default_factory=lambda: frozenset(
        x.strip().lower() for x in _env("PLACARD_BLOCKED", "").split(",") if x.strip()))
    trials_open: bool = field(default_factory=lambda: _env("PLACARD_TRIALS_OPEN", "true").lower() != "false")

    @property
    def payments_enabled(self) -> bool:
        return bool(self.x402_pay_to or self.invoice_email)


def load_settings() -> Settings:
    return Settings()
