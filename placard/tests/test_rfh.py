"""RFH (Request for Human) on Overtad: spec pages, schemas and the sandbox provider."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from placard.app import create_app
from placard.config import Settings
from placard.rfh import POLICY_VERSION
from placard.rfh.keys import verify_object
from placard.store import Store


def make():
    return TestClient(create_app(Settings(base_url="https://placard.test"), Store("")))


def request_body(**over):
    deadline = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {
        "rfh_version": "0.1", "kind": "observe", "title": "Is the bakery open?",
        "instructions": "Walk past the shop and say whether it is open.",
        "deliverables": [{"id": "is_open", "type": "choice", "description": "Open?",
                          "options": ["open", "closed"], "required": True},
                         {"id": "photo", "type": "image", "description": "Door", "required": True}],
        "acceptance": {"method": "requester_review", "review_window_s": 3600},
        "deadline": deadline, "budget": {"max": {"amount": "25.00", "currency": "USD"}},
        "payment": {"gate": "accept"},
        "requester": {"agent": {"name": "TestAgent"}, "principal": {"type": "organization", "name": "Test Co"}},
        "policy_ack": POLICY_VERSION,
    }
    body.update(over)
    return body


def test_rfh_pages_and_discovery():
    c = make()
    r = c.get("/rfh")
    assert r.status_code == 200 and "Request for Human" in r.text and "kalshi" not in r.text.lower()
    assert "sandbox" in r.text.lower()
    spec = c.get("/rfh/spec.md")
    assert spec.status_code == 200 and spec.headers["content-type"].startswith("text/markdown")
    assert "## 9. Safety and fair-work policy" in spec.text
    m = c.get("/.well-known/rfh.json").json()
    assert m["environment"] == "sandbox" and m["endpoint"] == "https://placard.test/rfh/v1"
    assert m["payment"]["methods"] == [{"scheme": "sandbox", "network": "sandbox"}]
    s = c.get("/rfh/schemas/0.1/request.schema.json")
    assert s.status_code == 200 and s.json()["title"] == "RFH request"
    assert c.get("/rfh/schemas/0.1/nope.json").status_code == 404
    assert "/rfh" in c.get("/sitemap.xml").text
    assert ".well-known/rfh.json" in c.get("/llms.txt").text
    assert 'href="/rfh"' in c.get("/").text


def test_sandbox_lifecycle_end_to_end():
    c = make()
    m = c.get("/.well-known/rfh.json").json()
    r = c.post("/rfh/v1/requests", json=request_body())
    assert r.status_code == 201, r.text
    task, token = r.json(), r.json()["task_token"]
    h = {"Authorization": f"Bearer {token}"}
    assert c.post(f"/rfh/v1/requests/{task['id']}/accept", headers=h).status_code == 402
    r = c.post(f"/rfh/v1/requests/{task['id']}/accept", headers=h, json={"payment": {"scheme": "sandbox"}})
    assert r.json()["state"] == "open"
    r = c.post(f"/rfh/v1/requests/{task['id']}/simulate", headers=h)
    assert r.json()["state"] == "submitted" and r.json()["proof"]["synthetic"] is True
    r = c.post(f"/rfh/v1/requests/{task['id']}/review", headers=h, json={"decision": "approve"})
    receipt = r.json()["receipt"]
    assert receipt["environment"] == "sandbox"
    assert verify_object(m["receipt_keys"], receipt)


def test_sandbox_refuses_forbidden_requests():
    c = make()
    r = c.post("/rfh/v1/requests", json=request_body(instructions="Solve the captcha on this login page for me."))
    assert r.status_code == 422 and r.json()["error"]["code"] == "policy_violation"


def test_vendored_copy_matches_source():
    src = Path(__file__).resolve().parents[2] / "rfh" / "python" / "rfh"
    if not src.exists():
        pytest.skip("RFH source tree not present (e.g. Railway builds only /placard)")
    dst = Path(__file__).resolve().parents[1] / "src" / "placard" / "rfh"
    for f in list(src.glob("*.py")) + list((src / "schemas").glob("*.json")):
        rel = f.relative_to(src)
        assert (dst / rel).read_text() == f.read_text(), f"{rel} differs: run rfh/scripts/vendor_into_overtad.sh"
