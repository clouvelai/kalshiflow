from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from starlette.testclient import TestClient

from rfh import POLICY_VERSION
from rfh.client import RFHClient
from rfh.keys import SigningKey
from rfh.payments import BASE_MAINNET, USDC_BASE, MockFacilitator, OnchainTransferVerifier, SandboxVerifier
from rfh.provider import KindOffer, Provider, ProviderConfig
from rfh.server import create_app

PAY_TO = "0x1111111111111111111111111111111111111111"
WORKER_TOKEN = "worker-token-alice"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, **kw):
        self.now += timedelta(**kw)


class FakeChain:
    """A JSON-RPC stand-in holding transaction receipts."""

    def __init__(self):
        self.receipts: dict[str, dict] = {}
        self.head = 100

    def add_transfer(self, tx: str, to: str, amount: int, block: int = 90, asset: str = USDC_BASE,
                     sender: str = "0x" + "3" * 40):
        self.receipts[tx] = {"status": "0x1", "blockNumber": hex(block), "logs": [{
            "address": asset,
            "topics": ["0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",
                       "0x" + sender[2:].rjust(64, "0"), "0x" + to.lower()[2:].rjust(64, "0")],
            "data": hex(amount)}]}

    def __call__(self, method, params):
        if method == "eth_getTransactionReceipt":
            return self.receipts.get(params[0])
        if method == "eth_blockNumber":
            return hex(self.head)
        raise ValueError(method)


def make_provider(clock, chain=None, environment="live", events=None):
    methods = [{"scheme": "x402-exact", "network": BASE_MAINNET, "asset": USDC_BASE, "asset_symbol": "USDC",
                "decimals": 6, "pay_to": PAY_TO},
               {"scheme": "onchain-transfer", "network": BASE_MAINNET, "asset": USDC_BASE, "asset_symbol": "USDC",
                "decimals": 6, "pay_to": PAY_TO, "min_confirmations": 2}]
    verifiers = {"exact": MockFacilitator(), "onchain-transfer": OnchainTransferVerifier(chain or FakeChain())}
    if environment == "sandbox":
        methods = [{"scheme": "sandbox", "network": "sandbox"}]
        verifiers = {"sandbox": SandboxVerifier()}
    config = ProviderConfig(
        name="Test Errands", url="https://errands.test", endpoint="https://errands.test/rfh/v1",
        signing_key=SigningKey.from_seed("k1", bytes(range(32))),
        kinds=[KindOffer("observe", "Look at a public place", Decimal("8.00"), 30),
               KindOffer("judge", "Give an opinion", Decimal("0.50"), 3),
               KindOffer("call", "Call a business", Decimal("6.00"), 15)],
        payment_methods=methods, verifiers=verifiers, environment=environment,
        workers={WORKER_TOKEN: "alice"}, clock=clock,
        event_sink=(lambda url, body, headers: events.append((url, body, headers))) if events is not None else None,
    )
    return Provider(config)


def base_request(**overrides):
    req = {
        "rfh_version": "0.1",
        "kind": "observe",
        "title": "Is the bakery at 41 Grand St open?",
        "instructions": "Walk past the shop front. Photograph the door and hours sign. Say if it is open.",
        "location": {"address": "41 Grand St, New York, NY", "lat": "40.7210", "lng": "-74.0012", "radius_m": 100},
        "deliverables": [
            {"id": "door_photo", "type": "image", "description": "Front door with hours sign", "required": True},
            {"id": "is_open", "type": "choice", "description": "Is it open?", "options": ["open", "closed", "unclear"], "required": True},
        ],
        "acceptance": {"method": "requester_review", "review_window_s": 3600},
        "deadline": "2026-12-20T18:00:00Z",
        "budget": {"max": {"amount": "20.00", "currency": "USD"}},
        "payment": {"gate": "accept"},
        "requester": {"agent": {"name": "TripPlanner", "url": "https://tripplanner.test"},
                      "principal": {"type": "organization", "name": "TripPlanner Inc."}},
        "policy_ack": POLICY_VERSION,
        "private": {"note": "Ring bell 2 if closed"},
        "callback_url": "https://tripplanner.test/rfh/events",
    }
    req.update(overrides)
    return req


GOOD_PROOF = {
    "items": [
        {"deliverable": "door_photo", "type": "image", "url": "https://errands.test/m/1.jpg",
         "sha256": "a" * 64, "captured_at": "2026-12-20T12:30:00Z"},
        {"deliverable": "is_open", "type": "choice", "value": "open"},
    ],
    "attestation": "I did this task myself, as described, at the time stated.",
}


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def chain():
    return FakeChain()


@pytest.fixture
def events():
    return []


@pytest.fixture
def provider(clock, chain, events):
    return make_provider(clock, chain, events=events)


@pytest.fixture
def http(provider):
    return TestClient(create_app(provider), base_url="https://errands.test")


@pytest.fixture
def client(http):
    return RFHClient(http)
