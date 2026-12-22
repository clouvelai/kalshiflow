"""Payment binding for RFH (SPEC.md section 7): x402 requirements, payloads and verifiers.

RFH never holds funds. At a payment gate the provider answers 402 with x402 v2 PaymentRequirements
bound to one task. The requester pays and retries. A verifier checks the payment:

- X402Facilitator: x402 `exact` scheme, verified and settled through a facilitator's /verify and /settle.
- OnchainTransferVerifier: a plain ERC-20 transfer, checked over a JSON-RPC node (tx hash).
- SandboxVerifier: test payments that move no money (sandbox providers only).
- MockFacilitator: an in-memory facilitator for tests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
from dataclasses import dataclass, field
from decimal import ROUND_UP, Decimal
from typing import Any, Callable, Protocol

from .canonical import canonicalize

USDC_BASE = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
USDC_BASE_SEPOLIA = "0x036CbD53842c5426634e7929541eC2318f3dCF7e"
BASE_MAINNET = "eip155:8453"
BASE_SEPOLIA = "eip155:84532"
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
TX_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")

SCHEME_FOR_METHOD = {"x402-exact": "exact", "onchain-transfer": "onchain-transfer", "sandbox": "sandbox"}


def to_atomic(amount: str, decimals: int) -> int:
    return int((Decimal(amount) * (10 ** decimals)).to_integral_value(rounding=ROUND_UP))


def requirements_for(methods: list[dict], price: dict, task_id: str, gate: str,
                     max_timeout_s: int = 300) -> list[dict]:
    """x402 PaymentRequirements for one task and gate, one per payment method the provider offers."""
    out = []
    for m in methods:
        scheme = SCHEME_FOR_METHOD[m["scheme"]]
        decimals = int(m.get("decimals", 6))
        extra: dict[str, Any] = {"rfh": {"task": task_id, "gate": gate}}
        if scheme == "exact":
            extra.update({"name": m.get("eip712_name", "USD Coin"), "version": m.get("eip712_version", "2")})
        out.append({
            "scheme": scheme,
            "network": m["network"],
            "amount": str(to_atomic(price["amount"], decimals)),
            "asset": m.get("asset", "sandbox"),
            "payTo": m.get("pay_to", "sandbox"),
            "maxTimeoutSeconds": max_timeout_s,
            "extra": extra,
        })
    return out


def encode_header(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()


def decode_header(value: str) -> dict:
    return json.loads(base64.b64decode(value + "=" * (-len(value) % 4)))


def payment_required(resource_url: str, accepts: list[dict], error: str = "payment_required") -> dict:
    return {"x402Version": 2, "resource": {"url": resource_url}, "accepts": accepts, "error": error}


@dataclass
class Settlement:
    ok: bool
    scheme: str = ""
    network: str = ""
    transaction: str = ""
    payer: str | None = None
    reason: str = ""
    replay_key: str = ""

    def transfer(self) -> dict:
        t = {"scheme": self.scheme, "network": self.network, "transaction": self.transaction}
        if self.payer:
            t["payer"] = self.payer
        return t

    def response(self) -> dict:
        """x402 SettlementResponse, sent back in the PAYMENT-RESPONSE header."""
        out = {"success": self.ok, "transaction": self.transaction, "network": self.network}
        if self.payer:
            out["payer"] = self.payer
        if not self.ok:
            out["errorReason"] = self.reason
        return out


class Verifier(Protocol):
    scheme: str

    def settle(self, payment: dict, requirement: dict) -> Settlement: ...


def same_requirement(a: dict, b: dict) -> bool:
    return canonicalize(a) == canonicalize(b)


# --- x402 exact, through a facilitator -------------------------------------------------------

PostJSON = Callable[[str, dict], dict]


class X402Facilitator:
    """Verify then settle an x402 `exact` PaymentPayload through a facilitator (POST /verify, /settle)."""

    scheme = "exact"

    def __init__(self, base_url: str, post: PostJSON | None = None):
        self.base_url = base_url.rstrip("/")
        self.post = post or _http_post

    def settle(self, payment: dict, requirement: dict) -> Settlement:
        body = {"x402Version": 2, "paymentPayload": payment, "paymentRequirements": requirement}
        nonce = (((payment.get("payload") or {}).get("authorization") or {}).get("nonce")) or ""
        try:
            verified = self.post(f"{self.base_url}/verify", body)
            if not verified.get("isValid"):
                return Settlement(False, "exact", requirement["network"],
                                  reason=verified.get("invalidReason") or "invalid payment")
            settled = self.post(f"{self.base_url}/settle", body)
        except Exception as exc:  # network errors: refuse, the requester can retry
            return Settlement(False, "exact", requirement["network"], reason=f"facilitator error: {type(exc).__name__}")
        if not settled.get("success"):
            return Settlement(False, "exact", requirement["network"], reason=settled.get("errorReason") or "settle failed")
        return Settlement(True, "exact", settled.get("network", requirement["network"]),
                          settled.get("transaction", ""), settled.get("payer") or verified.get("payer"),
                          replay_key=f"exact:{requirement['network']}:{nonce}")


def _http_post(url: str, body: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "rfh-reference/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


class MockFacilitator:
    """In-memory stand-in for an x402 facilitator, for tests and local demos. Moves no money.

    It accepts an `exact` payload whose authorization pays at least `amount` to `payTo` and whose
    nonce it has not seen. It does not check signatures.
    """

    scheme = "exact"

    def __init__(self):
        self.seen: set[str] = set()

    def settle(self, payment: dict, requirement: dict) -> Settlement:
        auth = ((payment.get("payload") or {}).get("authorization") or {})
        net = requirement["network"]
        if str(auth.get("to", "")).lower() != str(requirement["payTo"]).lower():
            return Settlement(False, "exact", net, reason="authorization pays the wrong address")
        if int(auth.get("value", 0)) < int(requirement["amount"]):
            return Settlement(False, "exact", net, reason="authorization is for less than the amount")
        nonce = str(auth.get("nonce", ""))
        if not nonce or nonce in self.seen:
            return Settlement(False, "exact", net, reason="nonce missing or already used")
        self.seen.add(nonce)
        tx = "0x" + hashlib.sha256(nonce.encode()).hexdigest()
        return Settlement(True, "exact", net, tx, auth.get("from"), replay_key=f"exact:{net}:{nonce}")


def mock_exact_payload(requirement: dict, payer: str = "0x" + "2" * 40) -> dict:
    """Build an x402 PaymentPayload that MockFacilitator accepts (unsigned; for tests only)."""
    return {
        "x402Version": 2,
        "accepted": requirement,
        "payload": {
            "signature": "0x" + "0" * 130,
            "authorization": {"from": payer, "to": requirement["payTo"], "value": requirement["amount"],
                              "validAfter": "0", "validBefore": "9999999999", "nonce": "0x" + secrets.token_hex(32)},
        },
    }


# --- plain on-chain transfer, checked over JSON-RPC ------------------------------------------

RpcCall = Callable[[str, list], Any]


@dataclass
class OnchainTransferVerifier:
    """Check that a transaction moved at least `amount` of `asset` to `payTo`, with enough confirmations."""

    rpc: RpcCall
    min_confirmations: int = 2
    scheme: str = "onchain-transfer"

    def settle(self, payment: dict, requirement: dict) -> Settlement:
        net = requirement["network"]
        tx = str(payment.get("tx_hash", ""))
        if not TX_RE.match(tx):
            return Settlement(False, self.scheme, net, reason="tx_hash must be 0x followed by 64 hex characters")
        try:
            receipt = self.rpc("eth_getTransactionReceipt", [tx])
            if not receipt:
                return Settlement(False, self.scheme, net, reason="transaction not found yet; retry shortly")
            if receipt.get("status") != "0x1":
                return Settlement(False, self.scheme, net, reason="transaction failed on-chain")
            head = int(self.rpc("eth_blockNumber", []), 16)
            confirmations = head - int(receipt["blockNumber"], 16) + 1
        except Exception as exc:
            return Settlement(False, self.scheme, net, reason=f"could not read the chain: {type(exc).__name__}")
        want_to = "0x" + requirement["payTo"].lower()[2:].rjust(64, "0")
        paid, payer = 0, None
        for log in receipt.get("logs", []):
            topics = [t.lower() for t in log.get("topics", [])]
            if (log.get("address", "").lower() == requirement["asset"].lower() and len(topics) == 3
                    and topics[0] == TRANSFER_TOPIC and topics[2] == want_to):
                paid += int(log.get("data", "0x0"), 16)
                payer = "0x" + topics[1][-40:]
        if paid < int(requirement["amount"]):
            return Settlement(False, self.scheme, net, reason=f"paid {paid} atomic units, need {requirement['amount']}")
        if confirmations < self.min_confirmations:
            return Settlement(False, self.scheme, net,
                              reason=f"{confirmations} confirmations, need {self.min_confirmations}; retry shortly")
        return Settlement(True, self.scheme, net, tx, payer, replay_key=f"tx:{net}:{tx.lower()}")


def http_rpc(url: str) -> RpcCall:
    def call(method: str, params: list) -> Any:
        data = _http_post(url, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        if "error" in data:
            raise RuntimeError(str(data["error"]))
        return data.get("result")
    return call


# --- sandbox -----------------------------------------------------------------------------------

@dataclass
class SandboxVerifier:
    """Accepts test payments ({"scheme": "sandbox"}). Only for providers whose environment is sandbox."""

    scheme: str = "sandbox"
    counter: list[int] = field(default_factory=lambda: [0])

    def settle(self, payment: dict, requirement: dict) -> Settlement:
        self.counter[0] += 1
        ref = "sandbox:" + secrets.token_hex(8)
        return Settlement(True, "sandbox", requirement["network"], ref, None, replay_key=ref)
