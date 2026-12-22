"""Payment options and on-chain verification of USDC transfers on Base.

An agent pays by sending USDC on Base to the owner's address and then submitting the transaction
hash. The server checks the transaction receipt over a public Base RPC: it must have succeeded,
have enough confirmations, and contain a USDC Transfer log to the owner's address for at least
the booking total. Each transaction can pay for one booking only. No keys are held by this server.
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.request
from decimal import ROUND_UP, Decimal
from typing import Callable

USDC_BASE = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
USDC_DECIMALS = 6
BASE_CHAIN_ID = 8453
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

TX_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")

RpcCall = Callable[[str, list], object]


def atomic(usd: float) -> int:
    return int((Decimal(str(usd)) * (10 ** USDC_DECIMALS)).to_integral_value(rounding=ROUND_UP))


def payment_options(settings, total_usd: float, resource: str | None) -> list[dict]:
    """The payment methods offered for a total. resource is the booking URL, or None for a quote."""
    out: list[dict] = []
    if settings.x402_pay_to and ADDRESS_RE.match(settings.x402_pay_to):
        submit = (f"POST {resource}/payment with JSON {{\"tx_hash\": \"0x...\", \"token\": \"<booking_token>\"}}"
                  if resource else "Book first; the booking response gives the URL to submit the transaction hash.")
        out.append({
            "scheme": "onchain-transfer",
            "network": settings.x402_network,
            "chain_id": BASE_CHAIN_ID,
            "asset": "USDC",
            "asset_address": USDC_BASE,
            "decimals": USDC_DECIMALS,
            "amount_usd": round(total_usd, 2),
            "amount_atomic": str(atomic(total_usd)),
            "pay_to": settings.x402_pay_to,
            "resource": resource,
            "submit": submit,
            "activation": f"Automatic after {settings.min_confirmations} confirmations.",
            "note": "Send at least amount_atomic of USDC (6 decimals) in one transaction. "
                    "Each transaction pays for one booking. Signed x402 authorizations are not accepted yet.",
        })
    if settings.invoice_email:
        out.append({
            "scheme": "invoice",
            "contact": settings.invoice_email,
            "amount_usd": round(total_usd, 2),
            "note": "Email the booking id to receive an invoice; the booking starts when it is paid.",
        })
    return out


def http_rpc(url: str) -> RpcCall:
    def call(method: str, params: list) -> object:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                              "User-Agent": "overtad/0.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        if "error" in data:
            raise RuntimeError(str(data["error"]))
        return data.get("result")
    return call


def verify_transfer(rpc: RpcCall, tx_hash: str, pay_to: str, min_atomic: int, min_confirmations: int) -> dict:
    """Return {"ok": bool, "reason": str, "amount_atomic": int}. Never raises for bad input."""
    if not TX_RE.match(tx_hash or ""):
        return {"ok": False, "reason": "tx_hash must be 0x followed by 64 hex characters", "amount_atomic": 0}
    try:
        receipt = rpc("eth_getTransactionReceipt", [tx_hash])
        if not receipt:
            return {"ok": False, "reason": "transaction not found yet; try again shortly", "amount_atomic": 0}
        if receipt.get("status") != "0x1":
            return {"ok": False, "reason": "transaction failed on-chain", "amount_atomic": 0}
        head = int(rpc("eth_blockNumber", []), 16)
        confirmations = head - int(receipt["blockNumber"], 16) + 1
    except Exception as exc:  # network or malformed RPC data
        return {"ok": False, "reason": f"could not read the chain: {type(exc).__name__}", "amount_atomic": 0}
    want_to = "0x" + pay_to.lower()[2:].rjust(64, "0")
    paid = 0
    for log in receipt.get("logs", []):
        topics = [t.lower() for t in log.get("topics", [])]
        if (log.get("address", "").lower() == USDC_BASE.lower() and len(topics) == 3
                and topics[0] == TRANSFER_TOPIC and topics[2] == want_to):
            paid += int(log.get("data", "0x0"), 16)
    if paid == 0:
        return {"ok": False, "reason": "no USDC transfer to the payment address in this transaction",
                "amount_atomic": 0}
    if paid < min_atomic:
        return {"ok": False, "reason": f"paid {paid} atomic units, need {min_atomic}", "amount_atomic": paid}
    if confirmations < min_confirmations:
        return {"ok": False, "reason": f"{confirmations} confirmations so far, need {min_confirmations}; "
                                       "try again shortly", "amount_atomic": paid}
    return {"ok": True, "reason": "verified", "amount_atomic": paid}


async def verify_transfer_async(rpc: RpcCall, *args) -> dict:
    return await asyncio.to_thread(verify_transfer, rpc, *args)
