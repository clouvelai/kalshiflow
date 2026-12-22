"""End-to-end RFH demo, all in one process: an agent hires a person to check whether a shop is open.

    cd rfh/python && python examples/demo.py

Uses the mock x402 facilitator, so no money moves.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starlette.testclient import TestClient  # noqa: E402

from rfh import POLICY_VERSION  # noqa: E402
from rfh.client import RFHClient  # noqa: E402
from rfh.keys import SigningKey  # noqa: E402
from rfh.payments import BASE_MAINNET, USDC_BASE, MockFacilitator, mock_exact_payload  # noqa: E402
from rfh.provider import KindOffer, Provider, ProviderConfig  # noqa: E402
from rfh.server import create_app  # noqa: E402


def main() -> None:
    provider = Provider(ProviderConfig(
        name="Demo Errands", url="https://errands.example", endpoint="https://errands.example/rfh/v1",
        signing_key=SigningKey.generate("demo"),
        kinds=[KindOffer("observe", "Visit a public place and report", Decimal("8.00"), 30)],
        payment_methods=[{"scheme": "x402-exact", "network": BASE_MAINNET, "asset": USDC_BASE,
                          "asset_symbol": "USDC", "decimals": 6, "pay_to": "0x" + "1" * 40}],
        verifiers={"exact": MockFacilitator()}, workers={"tok-alice": "alice"},
    ))
    http = TestClient(create_app(provider), base_url="https://errands.example")
    agent = RFHClient(http)

    manifest = agent.discover("https://errands.example")
    print("1. discovered:", manifest["provider"]["name"], "kinds:", [k["kind"] for k in manifest["kinds"]])

    deadline = (datetime.now(timezone.utc) + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    task = agent.request(manifest, {
        "rfh_version": "0.1", "kind": "observe",
        "title": "Is the bakery at 41 Grand St open right now?",
        "instructions": "Walk past the shop. Photograph the door and any hours sign. Say whether it is open.",
        "deliverables": [
            {"id": "door_photo", "type": "image", "description": "Door and hours sign", "required": True},
            {"id": "is_open", "type": "choice", "description": "Open?", "options": ["open", "closed", "unclear"],
             "required": True}],
        "acceptance": {"method": "requester_review", "review_window_s": 3600},
        "deadline": deadline, "budget": {"max": {"amount": "20.00", "currency": "USD"}},
        "payment": {"gate": "accept"},
        "requester": {"agent": {"name": "DemoAgent"}, "principal": {"type": "individual", "name": "Demo User"}},
        "policy_ack": POLICY_VERSION,
    })
    q = task["quote"]
    print(f"2. quoted: ${q['price']['amount']} (worker gets ${q['worker_pay']['amount']} for ~{q['estimated_minutes']} min)")

    task = agent.accept(task, pay=lambda accepts: ("header", mock_exact_payload(accepts[0])))
    print("3. accepted and paid over x402:", task["state"])

    h = {"Authorization": "Bearer tok-alice"}
    http.post(f"/rfh/v1/worker/tasks/{task['id']}/claim", headers=h)
    http.post(f"/rfh/v1/worker/tasks/{task['id']}/submit", headers=h, json={
        "items": [{"deliverable": "door_photo", "type": "image", "url": "https://errands.example/m/1.jpg",
                   "sha256": "a" * 64},
                  {"deliverable": "is_open", "type": "choice", "value": "open"}],
        "attestation": "I walked past the shop myself and took this photo."})
    task = agent.get(task)
    print("4. worker delivered:", task["state"], "answer:", task["proof"]["items"][1]["value"])

    task = agent.review(task, "approve")
    receipt = task["receipt"]
    print("5. approved:", task["state"], "receipt", receipt["receipt_id"])
    print("6. receipt signature valid:", RFHClient.verify_receipt(manifest, receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
