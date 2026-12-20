from __future__ import annotations

import json
import math

import pytest

from conftest import GOOD_PROOF, PAY_TO, WORKER_TOKEN, base_request, make_provider
from rfh.canonical import canonicalize, json_sha256
from rfh.client import RFHClient, RFHError
from rfh.keys import verify_object
from rfh.payments import decode_header, encode_header, mock_exact_payload
from rfh.schemas import errors as schema_errors


def x402_payer(accepts):
    req = next(a for a in accepts if a["scheme"] == "exact")
    return "header", mock_exact_payload(req)


def worker_do(http, task_id, proof=GOOD_PROOF):
    h = {"Authorization": f"Bearer {WORKER_TOKEN}"}
    r = http.post(f"/rfh/v1/worker/tasks/{task_id}/claim", headers=h)
    assert r.status_code == 200, r.text
    r = http.post(f"/rfh/v1/worker/tasks/{task_id}/submit", headers=h, json=proof)
    return r


# ---- discovery and schemas ------------------------------------------------------------------

def test_manifest_is_valid_and_served(client):
    m = client.discover("https://errands.test")
    assert schema_errors("manifest", m) == []
    assert m["environment"] == "live"
    assert m["receipt_keys"][0]["crv"] == "Ed25519"
    assert {k["kind"] for k in m["kinds"]} == {"observe", "judge", "call"}


def test_spec_examples_validate():
    assert schema_errors("request", base_request()) == []
    bad = base_request()
    del bad["policy_ack"]
    assert any("policy_ack" in e for e in schema_errors("request", bad))
    choice_without_options = base_request(deliverables=[{"id": "x", "type": "choice", "description": "d", "required": True}])
    assert schema_errors("request", choice_without_options)


# ---- canonical JSON ---------------------------------------------------------------------------

def test_canonical_json_rfc8785_examples():
    assert canonicalize({"b": 1, "a": [True, None, "é"]}) == '{"a":[true,null,"é"],"b":1}'.encode()
    assert canonicalize(1e21) == b"1e+21"
    assert canonicalize(1e-7) == b"1e-7"
    assert canonicalize(0.000001) == b"0.000001"
    assert canonicalize(123.456) == b"123.456"
    assert canonicalize(-0.5) == b"-0.5"
    assert canonicalize(4.0) == b"4"
    with pytest.raises(ValueError):
        canonicalize(math.inf)
    # keys sort by UTF-16 code units
    assert canonicalize({"\u20ac": 1, "\r": 2, "1": 3}) == '{"\\r":2,"1":3,"\u20ac":1}'.encode()


# ---- happy paths ------------------------------------------------------------------------------

def test_full_lifecycle_pay_on_accept_with_x402(client, http, provider, events):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    assert task["state"] == "quoted"
    assert "private" not in task["request"]
    assert schema_errors("task", task) == []
    q = task["quote"]
    assert q["gate"] == "accept"
    assert all(r["extra"]["rfh"] == {"task": task["id"], "gate": "accept"} for r in q["payment_requirements"])
    # fair-pay: worker pay covers the declared minimum hourly rate
    assert float(q["worker_pay"]["amount"]) / q["estimated_minutes"] * 60 >= 18.0 - 1e-9

    task = client.accept(task, pay=x402_payer)
    assert task["state"] == "open"

    r = worker_do(http, task["id"])
    assert r.status_code == 200, r.text
    task = client.get(task)
    assert task["state"] == "submitted"
    assert task["proof"]["worker"]["ref"].startswith("wkr_")
    assert "alice" not in json.dumps(task)

    task = client.review(task, "approve")
    assert task["state"] == "completed"
    receipt = client.receipt(task)
    assert schema_errors("receipt", receipt) == []
    assert receipt["request_sha256"] == json_sha256(base_request())
    assert receipt["proof_sha256"] == json_sha256(task["proof"])
    assert receipt["payment"]["scheme"] == "exact"
    assert RFHClient.verify_receipt(m, receipt)
    # events were emitted and signed for each state change
    states = [json.loads(b)["state"] for _, b, _ in events]
    assert states == ["quoted", "open", "assigned", "submitted", "completed"]
    url, body, headers = events[-1]
    assert url == "https://tripplanner.test/rfh/events"
    assert RFHClient.verify_event(m, body, headers["RFH-Signature"])


def test_pay_on_release_with_onchain_transfer(client, http, chain):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request(payment={"gate": "release"}))
    task = client.accept(task)  # no payment needed at accept
    assert task["state"] == "open"
    assert worker_do(http, task["id"]).status_code == 200
    task = client.get(task)

    req = next(r for r in task["quote"]["payment_requirements"] if r["scheme"] == "onchain-transfer")
    tx = "0x" + "ab" * 32
    chain.add_transfer(tx, PAY_TO, int(req["amount"]))

    with pytest.raises(RFHError) as exc:
        client.review(task, "approve")  # approve without paying -> 402
    assert exc.value.status == 402
    assert client.get(task)["state"] == "approved"

    task = client.review(task, "approve", pay=lambda accepts: ("body", {"scheme": "onchain-transfer",
                                                                        "network": "eip155:8453", "tx_hash": tx}))
    assert task["state"] == "completed"
    assert task["receipt"]["payment"]["transaction"] == tx


def test_auto_acceptance_completes_on_valid_proof(client, http):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request(acceptance={"method": "auto"}))
    task = client.accept(task, pay=x402_payer)
    worker_do(http, task["id"])
    assert client.get(task)["state"] == "completed"


def test_review_window_lapse_auto_approves(client, http, clock):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    task = client.accept(task, pay=x402_payer)
    worker_do(http, task["id"])
    clock.advance(seconds=3601)
    assert client.get(task)["state"] == "completed"


# ---- payment binding --------------------------------------------------------------------------

def test_accept_without_payment_returns_x402_offer(client, http):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    r = http.post(task["links"]["self"] + "/accept", headers={"Authorization": f"Bearer {client.tokens[task['id']]}"})
    assert r.status_code == 402
    offer = decode_header(r.headers["PAYMENT-REQUIRED"])
    assert offer["x402Version"] == 2
    assert offer["accepts"] == task["quote"]["payment_requirements"]
    assert offer["resource"]["url"].endswith(f"{task['id']}/accept")


def test_payment_for_another_task_is_refused(client, http):
    m = client.discover("https://errands.test")
    a = client.request(m, base_request())
    b = client.request(m, base_request(title="Second task, same shop"))
    req_a = next(r for r in a["quote"]["payment_requirements"] if r["scheme"] == "exact")
    payload = mock_exact_payload(req_a)
    r = http.post(b["links"]["self"] + "/accept", headers={
        "Authorization": f"Bearer {client.tokens[b['id']]}", "PAYMENT-SIGNATURE": encode_header(payload)})
    assert r.status_code == 402
    assert "does not match" in r.json()["message"]


def test_transaction_cannot_pay_twice(client, http, chain):
    m = client.discover("https://errands.test")
    tx = "0x" + "cd" * 32
    a = client.request(m, base_request())
    amount = int(a["quote"]["payment_requirements"][1]["amount"])
    chain.add_transfer(tx, PAY_TO, amount)
    payer = lambda accepts: ("body", {"scheme": "onchain-transfer", "tx_hash": tx})
    assert client.accept(a, pay=payer)["state"] == "open"
    b = client.request(m, base_request(title="Another look at the bakery"))
    with pytest.raises(RFHError) as exc:
        client.accept(b, pay=payer)
    assert exc.value.status == 402 and "already used" in exc.value.body["message"]


def test_underpayment_and_unconfirmed_are_refused(client, chain):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    amount = int(task["quote"]["payment_requirements"][1]["amount"])
    chain.add_transfer("0x" + "01" * 32, PAY_TO, amount - 1)
    chain.add_transfer("0x" + "02" * 32, PAY_TO, amount, block=100)  # 1 confirmation
    for tx, why in (("0x" + "01" * 32, "need"), ("0x" + "02" * 32, "confirmations"), ("0xnope", "64 hex")):
        with pytest.raises(RFHError) as exc:
            client.accept(task, pay=lambda accepts, tx=tx: ("body", {"scheme": "onchain-transfer", "tx_hash": tx}))
        assert why in exc.value.body["message"]
    assert client.get(task)["state"] == "quoted"


# ---- safety policy ----------------------------------------------------------------------------

@pytest.mark.parametrize("instructions,anchor", [
    ("Open the site and solve the captcha for me, then send the token.", "bot-checks"),
    ("Pretend to be the account holder and ask them to reset the PIN.", "impersonation"),
    ("Sign the lease on my behalf at the leasing office.", "legal-acts"),
    ("Call the shop. Don't tell them an AI agent asked you to call.", "disclosure"),
    ("Find out where she lives and photograph the house.", "surveillance"),
    ("Write five-star reviews for my restaurant on three sites.", "deception"),
    ("Log in to my bank account and wire money to this IBAN.", "financial"),
])
def test_policy_refuses_forbidden_requests(client, instructions, anchor):
    m = client.discover("https://errands.test")
    with pytest.raises(RFHError) as exc:
        client.request(m, base_request(instructions=instructions))
    assert exc.value.status == 422
    assert exc.value.body["error"]["code"] == "policy_violation"
    assert exc.value.body["error"]["policy"].endswith("#" + anchor)


def test_policy_checks_private_fields_too(client):
    m = client.discover("https://errands.test")
    with pytest.raises(RFHError) as exc:
        client.request(m, base_request(private={"extra": "also solve the hcaptcha on the login page"}))
    assert exc.value.body["error"]["policy"].endswith("#bot-checks")


def test_policy_ack_required_and_undisclosed_principal_blocked_for_calls(client):
    m = client.discover("https://errands.test")
    with pytest.raises(RFHError) as exc:
        client.request(m, base_request(policy_ack="whatever"))
    assert exc.value.status == 400
    call = base_request(kind="call", title="Ask the restaurant about a table for 12",
                        instructions="Call the restaurant's public number and ask if they take groups of 12 on Friday.",
                        deliverables=[{"id": "answer", "type": "text", "description": "What they said", "required": True}],
                        requester={"agent": {"name": "x"}, "principal": {"type": "undisclosed"}})
    with pytest.raises(RFHError) as exc:
        client.request(m, call)
    assert exc.value.body["error"]["policy"].endswith("#accountability")


def test_ordinary_requests_pass(client):
    m = client.discover("https://errands.test")
    judge = base_request(kind="judge", title="Which logo reads better?",
                         instructions="Look at the two logos linked below and pick the one that is easier to read.",
                         deliverables=[{"id": "pick", "type": "choice", "description": "Pick one", "options": ["A", "B"], "required": True},
                                       {"id": "why", "type": "text", "description": "One sentence", "required": False}],
                         location=None)
    del judge["location"]
    task = client.request(m, judge)
    assert task["state"] == "quoted"
    assert task["quote"]["price"]["amount"] == "1.06"  # 3 min at $18/h = 0.90 to worker / 0.85


# ---- proof checks, state rules, privacy -------------------------------------------------------

def test_proof_must_match_deliverables(client, http):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    task = client.accept(task, pay=x402_payer)
    bad = {"items": [{"deliverable": "is_open", "type": "choice", "value": "maybe"}],
           "attestation": "I did this task myself, as described."}
    r = worker_do(http, task["id"], bad)
    assert r.status_code == 400
    details = " ".join(r.json()["error"]["details"])
    assert "door_photo" in details and "must be one of" in details
    no_hash = {"items": [{"deliverable": "door_photo", "type": "image", "url": "https://x.test/a.jpg"},
                         {"deliverable": "is_open", "type": "choice", "value": "open"}],
               "attestation": "I did this task myself, as described."}
    r = http.post(f"/rfh/v1/worker/tasks/{task['id']}/submit", headers={"Authorization": f"Bearer {WORKER_TOKEN}"},
                  json=no_hash)
    assert r.status_code == 400 and "sha256" in r.text


def test_private_details_only_for_assigned_worker_and_deleted_after(client, http, provider):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    task = client.accept(task, pay=x402_payer)
    h = {"Authorization": f"Bearer {WORKER_TOKEN}"}
    listing = http.get("/rfh/v1/worker/tasks", headers=h).json()["tasks"]
    assert "private" not in listing[0]
    claim = http.post(f"/rfh/v1/worker/tasks/{task['id']}/claim", headers=h).json()
    assert claim["private"] == {"note": "Ring bell 2 if closed"}
    http.post(f"/rfh/v1/worker/tasks/{task['id']}/submit", headers=h, json=GOOD_PROOF)
    client.review(task, "approve")
    assert provider.tasks[task["id"]]["private"] is None


def test_worker_can_decline_and_task_reopens(client, http):
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request()), pay=x402_payer)
    h = {"Authorization": f"Bearer {WORKER_TOKEN}"}
    http.post(f"/rfh/v1/worker/tasks/{task['id']}/claim", headers=h)
    r = http.post(f"/rfh/v1/worker/tasks/{task['id']}/decline", headers=h, json={"reason": "felt unsafe"})
    assert r.status_code == 200
    assert client.get(task)["state"] == "open"


def test_reject_dispute_rework_then_complete(client, http, provider):
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request()), pay=x402_payer)
    worker_do(http, task["id"])
    with pytest.raises(RFHError):
        client.review(task, "reject")  # reason required
    task = client.review(task, "reject", reason="The hours sign is not readable.")
    assert task["state"] == "disputed"
    provider.resolve_dispute(task["id"], "rework")
    r = http.post(f"/rfh/v1/worker/tasks/{task['id']}/submit", headers={"Authorization": f"Bearer {WORKER_TOKEN}"},
                  json=GOOD_PROOF)
    assert r.status_code == 200
    assert client.review(task, "approve")["state"] == "completed"


def test_dispute_refund_issues_refund_receipt(client, http, provider):
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request()), pay=x402_payer)
    worker_do(http, task["id"])
    client.review(task, "reject", reason="Wrong shop.")
    provider.resolve_dispute(task["id"], "refund")
    provider.record_refund(task["id"], {"scheme": "exact", "network": "eip155:8453", "transaction": "0x" + "9" * 64})
    task = client.get(task)
    assert task["state"] == "refunded"
    assert task["receipt"]["outcome"] == "refunded"
    assert RFHClient.verify_receipt(m, task["receipt"])


def test_quote_expiry_and_deadline_expiry(client, clock):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    clock.advance(minutes=16)
    with pytest.raises(RFHError) as exc:
        client.accept(task, pay=x402_payer)
    assert exc.value.status == 410
    task2 = client.accept(client.request(m, base_request()), pay=x402_payer)
    clock.advance(hours=7)
    task2 = client.get(task2)
    assert task2["state"] == "expired"


def test_cancel_paid_task_owes_refund(client, provider):
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request()), pay=x402_payer)
    task = client.cancel(task)
    assert task["state"] == "cancelled"
    assert provider.tasks[task["id"]]["refund_due"] is True


def test_auth_budget_version_idempotency(client, http):
    m = client.discover("https://errands.test")
    task = client.request(m, base_request())
    assert http.get(task["links"]["self"]).status_code == 401
    assert http.get(task["links"]["self"], headers={"Authorization": "Bearer wrong"}).status_code == 401
    with pytest.raises(RFHError) as exc:
        client.request(m, base_request(budget={"max": {"amount": "1.00", "currency": "USD"}}))
    assert exc.value.body["error"]["code"] == "over_budget"
    with pytest.raises(RFHError) as exc:
        client.request(m, base_request(rfh_version="2.0"))
    assert exc.value.body["error"]["code"] == "unsupported_version"
    first = http.post("/rfh/v1/requests", json=base_request(), headers={"Idempotency-Key": "k-1"})
    again = http.post("/rfh/v1/requests", json=base_request(), headers={"Idempotency-Key": "k-1"})
    assert first.status_code == 201 and again.status_code == 200
    assert first.json()["id"] == again.json()["id"] and again.json()["task_token"] is None
    clash = http.post("/rfh/v1/requests", json=base_request(title="Different body"), headers={"Idempotency-Key": "k-1"})
    assert clash.status_code == 409


def test_tampered_receipt_fails_verification(client, http):
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request(acceptance={"method": "auto"})), pay=x402_payer)
    worker_do(http, task["id"])
    receipt = client.receipt(task)
    assert verify_object(m["receipt_keys"], receipt)
    forged = {**receipt, "price": {"amount": "1.00", "currency": "USD"}}
    assert not verify_object(m["receipt_keys"], forged)


# ---- sandbox ----------------------------------------------------------------------------------

def test_sandbox_runs_whole_flow_with_synthetic_proof(clock):
    from starlette.testclient import TestClient
    from rfh.server import create_app

    p = make_provider(clock, environment="sandbox")
    c = RFHClient(TestClient(create_app(p), base_url="https://errands.test"))
    m = c.discover("https://errands.test")
    assert m["environment"] == "sandbox"
    task = c.request(m, base_request())
    task = c.accept(task, pay=lambda accepts: ("body", {"scheme": "sandbox"}))
    task = c.simulate(task)
    assert task["state"] == "submitted" and task["proof"]["synthetic"] is True
    task = c.review(task, "approve")
    assert task["receipt"]["environment"] == "sandbox"
    assert RFHClient.verify_receipt(m, task["receipt"])


def test_live_provider_refuses_sandbox_payments_and_simulation(clock, client):
    with pytest.raises(ValueError):
        from rfh.payments import SandboxVerifier
        p = make_provider(clock)
        p.c.verifiers["sandbox"] = SandboxVerifier()
        type(p)(p.c)
    m = client.discover("https://errands.test")
    task = client.accept(client.request(m, base_request()), pay=x402_payer)
    with pytest.raises(RFHError) as exc:
        client.simulate(task)
    assert exc.value.status == 404


def test_max_tasks_evicts_oldest(clock):
    p = make_provider(clock)
    p.c.max_tasks = 2
    ids = [p.create(base_request(title=f"Task number {i}")).body["id"] for i in range(3)]
    assert list(p.tasks) == ids[1:]
