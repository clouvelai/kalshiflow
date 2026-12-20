"""The RFH provider engine: state machine, pricing, payment gates, proof checks and receipts.

Framework-independent. Every public method returns a Result (HTTP status, JSON body, headers), so
any web framework can expose it; `rfh.server` does so with Starlette.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import ROUND_UP, Decimal
from typing import Any, Callable

from . import POLICY_VERSION, RFH_VERSION
from .canonical import canonicalize, json_sha256
from .keys import SigningKey, sign_object
from .payments import (Settlement, Verifier, decode_header, encode_header, payment_required,
                       requirements_for, same_requirement)
from .policy import screen
from .schemas import errors as schema_errors

TERMINAL = {"rejected", "completed", "refunded", "cancelled", "expired"}
MEDIA = {"image", "audio", "video", "file"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def money(amount: Decimal, currency: str = "USD") -> dict:
    q = amount.quantize(Decimal("0.01"), rounding=ROUND_UP)
    return {"amount": format(q, "f"), "currency": currency}


@dataclass
class Result:
    status: int
    body: Any
    headers: dict[str, str] = field(default_factory=dict)


def error(status: int, code: str, message: str, **extra) -> Result:
    err = {"code": code, "message": message}
    err.update({k: v for k, v in extra.items() if v is not None})
    return Result(status, {"error": err})


@dataclass
class KindOffer:
    kind: str
    description: str
    min_price: Decimal
    typical_minutes: int
    regions: list[str] = field(default_factory=lambda: ["*"])

    def manifest(self, currency: str) -> dict:
        return {"kind": self.kind, "description": self.description, "regions": self.regions,
                "min_price": money(self.min_price, currency), "typical_minutes": self.typical_minutes}


@dataclass
class ProviderConfig:
    name: str
    url: str                      # provider home page, e.g. https://errands.example
    endpoint: str                 # base URL of the HTTP binding, e.g. https://errands.example/rfh/v1
    signing_key: SigningKey
    kinds: list[KindOffer]
    payment_methods: list[dict]   # manifest payment methods
    verifiers: dict[str, Verifier]  # x402 scheme -> verifier
    environment: str = "live"     # "live" or "sandbox"
    gates: tuple[str, ...] = ("accept", "release")
    acceptance_methods: tuple[str, ...] = ("requester_review", "auto", "second_human")
    min_hourly: Decimal = Decimal("18.00")
    worker_share: Decimal = Decimal("0.85")
    currency: str = "USD"
    quote_ttl_s: int = 900
    contact: str | None = None
    policy_url: str | None = None
    workers: dict[str, str] = field(default_factory=dict)   # worker bearer token -> internal worker id
    secret: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    clock: Callable[[], datetime] = utcnow
    max_tasks: int = 0            # keep at most this many tasks in memory (0 = no limit); oldest go first
    event_sink: Callable[[str, bytes, dict], None] | None = None  # (url, body, headers)


class Provider:
    def __init__(self, config: ProviderConfig):
        if config.environment not in ("live", "sandbox"):
            raise ValueError("environment must be live or sandbox")
        if config.environment == "live" and "sandbox" in config.verifiers:
            raise ValueError("a live provider must not accept sandbox payments")
        self.c = config
        self.tasks: dict[str, dict] = {}
        self.idempotency: dict[str, tuple[str, str]] = {}  # key -> (request hash, task id)
        self.used_payments: set[str] = set()
        self.outbox: list[dict] = []  # every event emitted, for inspection
        self.lock = threading.RLock()

    # ---- discovery -----------------------------------------------------------------------------

    def manifest(self) -> dict:
        c = self.c
        m = {
            "rfh_version": RFH_VERSION,
            "environment": c.environment,
            "provider": {"name": c.name, "url": c.url},
            "endpoint": c.endpoint,
            "kinds": [k.manifest(c.currency) for k in c.kinds],
            "payment": {"gates": list(c.gates), "methods": c.payment_methods},
            "acceptance_methods": list(c.acceptance_methods),
            "worker_terms": {"min_hourly": money(c.min_hourly, c.currency), "worker_share": str(c.worker_share)},
            "receipt_keys": [c.signing_key.public_jwk()],
            "policy": {"version": POLICY_VERSION},
            "events": {"webhooks": True, "poll": True},
        }
        if c.contact:
            m["provider"]["contact"] = c.contact
        if c.policy_url:
            m["policy"]["url"] = c.policy_url
        return m

    # ---- helpers -------------------------------------------------------------------------------

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}_{secrets.token_urlsafe(9).replace('-', 'x').replace('_', 'y')}"

    def _now(self) -> datetime:
        return self.c.clock()

    def _set_state(self, rec: dict, state: str, note: str | None = None) -> None:
        task = rec["task"]
        task["state"] = state
        entry = {"state": state, "at": iso(self._now())}
        if note:
            entry["note"] = note
        task["history"].append(entry)
        self._emit(rec, state)

    def _emit(self, rec: dict, state: str) -> None:
        url = rec.get("callback_url")
        event = {"type": "task.state_changed", "task": rec["task"]["id"], "state": state,
                 "at": iso(self._now()), "event_id": self._new_id("evt")}
        body = canonicalize(event)
        headers = {"Content-Type": "application/json",
                   "RFH-Signature": f'kid="{self.c.signing_key.kid}", sig="{self.c.signing_key.sign(body)}"'}
        self.outbox.append({"url": url, "event": event, "headers": headers})
        if url and self.c.event_sink:
            try:
                self.c.event_sink(url, body, headers)
            except Exception:
                pass  # delivery is best effort; polling is the baseline

    def _auth(self, task_id: str, token: str | None) -> dict | Result:
        rec = self.tasks.get(task_id)
        if rec is None:
            return error(404, "not_found", "No such task.")
        presented = hashlib.sha256((token or "").encode()).hexdigest()
        if not hmac.compare_digest(presented, rec["token_hash"]):
            return error(401, "unauthorized", "Send the task_token as 'Authorization: Bearer <task_token>'.")
        self._tick(rec)
        return rec

    def _tick(self, rec: dict) -> None:
        """Apply time-based transitions: quote expiry, deadline expiry, review-window auto-approval."""
        task, now = rec["task"], self._now()
        state = task["state"]
        if state == "quoted" and now > parse_ts(task["quote"]["expires_at"]):
            self._set_state(rec, "expired", "quote expired")
        elif state in ("open", "assigned") and now > parse_ts(task["request"]["deadline"]):
            self._set_state(rec, "expired", "deadline passed before delivery")
            self._refund_if_paid(rec)
        elif state == "submitted" and task["request"]["acceptance"]["method"] == "requester_review":
            window = task["request"]["acceptance"].get("review_window_s", 86400)
            if now > parse_ts(task["proof"]["submitted_at"]) + timedelta(seconds=window):
                self._approve(rec, note="review window passed without a decision")

    def _view(self, rec: dict) -> dict:
        return rec["task"]

    def _worker_ref(self, worker_id: str) -> str:
        digest = hmac.new(self.c.secret, worker_id.encode(), hashlib.sha256).hexdigest()
        return "wkr_" + digest[:16]

    # ---- pricing -------------------------------------------------------------------------------

    def _quote(self, request: dict, task_id: str) -> dict | Result:
        offer = next((k for k in self.c.kinds if k.kind == request["kind"]), None)
        if offer is None:
            return error(400, "unsupported_kind", f"This provider does not offer '{request['kind']}'.")
        minutes = offer.typical_minutes
        if request["acceptance"]["method"] == "second_human":
            minutes = int((Decimal(minutes) * Decimal("1.25")).to_integral_value(rounding=ROUND_UP))
        worker_pay = (self.c.min_hourly * minutes / 60).quantize(Decimal("0.01"), rounding=ROUND_UP)
        price = max(offer.min_price, (worker_pay / self.c.worker_share).quantize(Decimal("0.01"), rounding=ROUND_UP))
        worker_pay = max(worker_pay, (price * self.c.worker_share).quantize(Decimal("0.01")))
        budget = request["budget"]["max"]
        if budget["currency"] != self.c.currency:
            return error(422, "over_budget", f"This provider prices in {self.c.currency}.")
        if price > Decimal(budget["amount"]):
            return error(422, "over_budget", f"The lowest price for this task is {price} {self.c.currency}.",
                         details={"price": money(price, self.c.currency)})
        gate = request["payment"]["gate"]
        expires = min(self._now() + timedelta(seconds=self.c.quote_ttl_s), parse_ts(request["deadline"]))
        return {
            "price": money(price, self.c.currency),
            "worker_pay": money(worker_pay, self.c.currency),
            "estimated_minutes": minutes,
            "expires_at": iso(expires),
            "gate": gate,
            "payment_requirements": requirements_for(self.c.payment_methods, money(price, self.c.currency),
                                                     task_id, gate),
        }

    # ---- requester API -------------------------------------------------------------------------

    def create(self, body: Any, idempotency_key: str | None = None) -> Result:
        if not isinstance(body, dict):
            return error(400, "invalid_request", "The body must be a JSON object.")
        if str(body.get("rfh_version", "")).split(".")[:2] != RFH_VERSION.split("."):
            return error(400, "unsupported_version", f"This provider speaks RFH {RFH_VERSION}.")
        problems = schema_errors("request", body)
        if problems:
            return error(400, "invalid_request", "The request does not match the RFH request schema.",
                         details=problems[:20])
        request_hash = json_sha256(body)
        with self.lock:
            if idempotency_key:
                seen = self.idempotency.get(idempotency_key)
                if seen:
                    if seen[0] != request_hash:
                        return error(409, "invalid_request", "This Idempotency-Key was used with a different body.")
                    rec = self.tasks[seen[1]]
                    return Result(200, {**self._view(rec), "task_token": None,
                                        "note": "Existing task for this Idempotency-Key; use the token you received first."})
            verdict = screen(body)
            if not verdict.allowed:
                if verdict.anchor == "ack":
                    return error(400, "invalid_request", verdict.message)
                return error(422, "policy_violation", verdict.message, policy=verdict.policy)
            if body["payment"]["gate"] not in self.c.gates:
                return error(400, "invalid_request", f"Payment gate must be one of {list(self.c.gates)}.")
            if body["acceptance"]["method"] not in self.c.acceptance_methods:
                return error(400, "invalid_request",
                             f"Acceptance method must be one of {list(self.c.acceptance_methods)}.")
            if parse_ts(body["deadline"]) <= self._now():
                return error(400, "invalid_request", "The deadline is in the past.")
            task_id = self._new_id("tsk")
            quote = self._quote(body, task_id)
            if not isinstance(quote, Result):
                self._make_room()
            if isinstance(quote, Result):
                return quote
            token = secrets.token_urlsafe(32)
            public_request = {k: v for k, v in body.items() if k != "private"}
            task = {
                "id": task_id,
                "rfh_version": RFH_VERSION,
                "environment": self.c.environment,
                "state": "quoted",
                "request": public_request,
                "request_sha256": request_hash,
                "quote": quote,
                "proof": None,
                "review": None,
                "receipt": None,
                "rejection": None,
                "history": [],
                "links": {"self": f"{self.c.endpoint}/requests/{task_id}"},
            }
            if verdict.needs_human_review:
                task["review_note"] = "This kind is checked by a person at the provider before a worker sees it."
            rec = {"task": task, "token_hash": hashlib.sha256(token.encode()).hexdigest(),
                   "private": body.get("private"), "callback_url": body.get("callback_url"),
                   "payments": [], "worker": None, "refund_due": False}
            self.tasks[task_id] = rec
            self._set_state(rec, "quoted")
            if idempotency_key:
                self.idempotency[idempotency_key] = (request_hash, task_id)
            return Result(201, {**task, "task_token": token},
                          {"Location": task["links"]["self"]})

    def _make_room(self) -> None:
        if not self.c.max_tasks:
            return
        while len(self.tasks) >= self.c.max_tasks:
            oldest = next(iter(self.tasks))
            del self.tasks[oldest]
            for key in [k for k, v in self.idempotency.items() if v[1] == oldest]:
                del self.idempotency[key]

    def get(self, task_id: str, token: str | None) -> Result:
        with self.lock:
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            return Result(200, self._view(rec))

    def _take_payment(self, rec: dict, gate: str, resource: str, header: str | None,
                      body: Any) -> Settlement | Result:
        accepts = requirements_for(self.c.payment_methods, rec["task"]["quote"]["price"], rec["task"]["id"], gate)
        offer = payment_required(resource, accepts)
        if not header and not (isinstance(body, dict) and isinstance(body.get("payment"), dict)):
            return Result(402, {**offer, "message": "Pay to continue, then retry this call with the payment."},
                          {"PAYMENT-REQUIRED": encode_header(offer)})

        def refuse(reason: str) -> Result:
            bad = payment_required(resource, accepts, "payment_invalid")
            return Result(402, {**bad, "message": reason}, {"PAYMENT-REQUIRED": encode_header(bad)})

        if header:
            try:
                payload = decode_header(header)
            except Exception:
                return refuse("PAYMENT-SIGNATURE is not base64-encoded JSON.")
            requirement = next((a for a in accepts if same_requirement(a, payload.get("accepted") or {})), None)
            if requirement is None:
                return refuse("The payment's `accepted` requirement does not match one offered for this task and gate.")
            payment = payload
        else:
            payment = body["payment"]
            requirement = next((a for a in accepts if a["scheme"] == payment.get("scheme")
                                and a["network"] == payment.get("network", a["network"])), None)
            if requirement is None:
                return refuse("That payment scheme is not offered for this task.")
        verifier = self.c.verifiers.get(requirement["scheme"])
        if verifier is None:
            return refuse("No verifier is configured for that scheme.")
        settlement = verifier.settle(payment, requirement)
        if not settlement.ok:
            return refuse(settlement.reason)
        if settlement.replay_key in self.used_payments:
            return refuse("This payment was already used for another task or gate.")
        self.used_payments.add(settlement.replay_key)
        rec["payments"].append({"gate": gate, **settlement.transfer()})
        return settlement

    def accept(self, task_id: str, token: str | None, payment_header: str | None = None, body: Any = None) -> Result:
        with self.lock:
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            task = rec["task"]
            if task["state"] == "expired" and task["history"][-1].get("note") == "quote expired":
                return error(410, "quote_expired", "The quote expired. Create a new request.")
            if task["state"] != "quoted":
                return error(409, "invalid_state", f"Cannot accept a task in state '{task['state']}'.")
            headers = {}
            if task["quote"]["gate"] == "accept":
                settled = self._take_payment(rec, "accept", f"{task['links']['self']}/accept", payment_header, body)
                if isinstance(settled, Result):
                    return settled
                headers["PAYMENT-RESPONSE"] = encode_header(settled.response())
            self._set_state(rec, "open")
            return Result(200, self._view(rec), headers)

    def cancel(self, task_id: str, token: str | None) -> Result:
        with self.lock:
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            if rec["task"]["state"] not in ("quoted", "open"):
                return error(409, "invalid_state", f"Cannot cancel a task in state '{rec['task']['state']}'.")
            self._set_state(rec, "cancelled", "cancelled by requester")
            self._refund_if_paid(rec)
            return Result(200, self._view(rec))

    def review(self, task_id: str, token: str | None, body: Any, payment_header: str | None = None) -> Result:
        with self.lock:
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            task = rec["task"]
            if not isinstance(body, dict) or body.get("decision") not in ("approve", "reject"):
                return error(400, "invalid_request", "Send {\"decision\": \"approve\"} or {\"decision\": \"reject\", \"reason\": \"...\"}.")
            if body["decision"] == "reject":
                if task["state"] != "submitted":
                    return error(409, "invalid_state", f"Cannot reject a task in state '{task['state']}'.")
                reason = str(body.get("reason") or "").strip()
                if not reason:
                    return error(400, "invalid_request", "A rejection needs a reason.")
                task["review"] = {"decision": "reject", "reason": reason[:2000], "at": iso(self._now())}
                self._set_state(rec, "disputed", "requester rejected the proof")
                return Result(200, self._view(rec))
            if task["state"] == "submitted":
                task["review"] = {"decision": "approve", "at": iso(self._now())}
                self._approve(rec)
            if task["state"] == "approved":
                settled = self._take_payment(rec, "release", f"{task['links']['self']}/review", payment_header, body)
                if isinstance(settled, Result):
                    return settled
                self._complete(rec)
                return Result(200, self._view(rec), {"PAYMENT-RESPONSE": encode_header(settled.response())})
            if task["state"] == "completed":
                return Result(200, self._view(rec))
            return error(409, "invalid_state", f"Cannot approve a task in state '{task['state']}'.")

    def receipt(self, task_id: str, token: str | None) -> Result:
        with self.lock:
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            if not rec["task"]["receipt"]:
                return error(409, "invalid_state", "No receipt yet: receipts exist once a task is completed or refunded.")
            return Result(200, rec["task"]["receipt"])

    # ---- transitions ---------------------------------------------------------------------------

    def _approve(self, rec: dict, note: str | None = None) -> None:
        if rec["task"]["quote"]["gate"] == "release":
            self._set_state(rec, "approved", note or "approved; payment due")
        else:
            self._complete(rec, note)

    def _complete(self, rec: dict, note: str | None = None) -> None:
        self._set_state(rec, "completed", note)
        rec["task"]["receipt"] = self._receipt(rec, "completed")
        rec["private"] = None  # SPEC 5.3: private details are deleted at the end

    def _refund_if_paid(self, rec: dict) -> None:
        rec["private"] = None
        if rec["payments"]:
            rec["refund_due"] = True
            if self.c.environment == "sandbox":
                self.record_refund(rec["task"]["id"], {"scheme": "sandbox", "network": rec["payments"][0]["network"],
                                                       "transaction": "sandbox:refund-" + secrets.token_hex(6)})

    def record_refund(self, task_id: str, transfer: dict) -> Result:
        """Operator call: record the refund transaction for a paid task that did not complete."""
        with self.lock:
            rec = self.tasks.get(task_id)
            if rec is None:
                return error(404, "not_found", "No such task.")
            if not rec["refund_due"]:
                return error(409, "invalid_state", "No refund is due on this task.")
            rec["refund_due"] = False
            rec["refund"] = transfer
            if rec["task"]["state"] == "disputed":
                self._set_state(rec, "refunded", "refunded after dispute")
            rec["task"]["receipt"] = self._receipt(rec, "refunded")
            return Result(200, self._view(rec))

    def resolve_dispute(self, task_id: str, action: str) -> Result:
        """Operator call: after a rejection, ask the worker for rework or refund the requester."""
        with self.lock:
            rec = self.tasks.get(task_id)
            if rec is None or rec["task"]["state"] != "disputed":
                return error(409, "invalid_state", "Task is not disputed.")
            if action == "rework":
                self._set_state(rec, "assigned", "rework requested")
                return Result(200, self._view(rec))
            if action == "refund":
                if rec["payments"]:
                    rec["refund_due"] = True
                    if self.c.environment == "sandbox":
                        return self.record_refund(task_id, {"scheme": "sandbox", "network": rec["payments"][0]["network"],
                                                            "transaction": "sandbox:refund-" + secrets.token_hex(6)})
                    return Result(200, self._view(rec))
                self._set_state(rec, "cancelled", "dispute closed without payment")
                return Result(200, self._view(rec))
            return error(400, "invalid_request", "action must be rework or refund")

    def _receipt(self, rec: dict, outcome: str) -> dict:
        task = rec["task"]
        payment = next((p for p in rec["payments"]), None)
        body = {
            "rfh_version": RFH_VERSION,
            "receipt_id": self._new_id("rct"),
            "provider": self.c.url,
            "task": task["id"],
            "outcome": outcome,
            "request_sha256": task["request_sha256"],
            "proof_sha256": json_sha256(task["proof"]) if task["proof"] else None,
            "price": task["quote"]["price"],
            "worker_ref": task["proof"]["worker"]["ref"] if task["proof"] else None,
            "payment": {k: v for k, v in payment.items() if k != "gate"} if payment else None,
            "refund": rec.get("refund"),
            "environment": self.c.environment,
            "issued_at": iso(self._now()),
        }
        return sign_object(self.c.signing_key, body)

    # ---- worker API (provider-internal; any worker app may replace it) -------------------------

    def _worker(self, token: str | None) -> str | Result:
        for known, worker_id in self.c.workers.items():
            if token and hmac.compare_digest(known, token):
                return worker_id
        return error(401, "unauthorized", "Unknown worker token.")

    def worker_tasks(self, token: str | None) -> Result:
        with self.lock:
            worker = self._worker(token)
            if isinstance(worker, Result):
                return worker
            out = []
            for rec in self.tasks.values():
                self._tick(rec)
                t = rec["task"]
                mine = rec["worker"] == worker
                if t["state"] == "open" or (mine and t["state"] in ("assigned", "disputed")):
                    item = {"id": t["id"], "state": t["state"], "kind": t["request"]["kind"],
                            "title": t["request"]["title"], "instructions": t["request"]["instructions"],
                            "location": t["request"].get("location"), "deliverables": t["request"]["deliverables"],
                            "deadline": t["request"]["deadline"], "pay": t["quote"]["worker_pay"],
                            "estimated_minutes": t["quote"]["estimated_minutes"]}
                    if mine:
                        item["private"] = rec["private"]
                        item["review"] = t["review"]
                    out.append(item)
            return Result(200, {"tasks": out})

    def worker_claim(self, token: str | None, task_id: str) -> Result:
        with self.lock:
            worker = self._worker(token)
            if isinstance(worker, Result):
                return worker
            rec = self.tasks.get(task_id)
            if rec is None:
                return error(404, "not_found", "No such task.")
            self._tick(rec)
            if rec["task"]["state"] != "open":
                return error(409, "invalid_state", "Task is not open.")
            rec["worker"] = worker
            self._set_state(rec, "assigned")
            return Result(200, {"id": task_id, "state": "assigned", "private": rec["private"]})

    def worker_decline(self, token: str | None, task_id: str, reason: str = "") -> Result:
        """A worker can give a task back at any time, for any reason, without penalty."""
        with self.lock:
            worker = self._worker(token)
            if isinstance(worker, Result):
                return worker
            rec = self.tasks.get(task_id)
            if rec is None or rec["worker"] != worker or rec["task"]["state"] != "assigned":
                return error(409, "invalid_state", "You do not hold this task.")
            rec["worker"] = None
            self._set_state(rec, "open", "worker gave the task back")
            return Result(200, {"id": task_id, "state": "open"})

    def worker_submit(self, token: str | None, task_id: str, proof: Any) -> Result:
        with self.lock:
            worker = self._worker(token)
            if isinstance(worker, Result):
                return worker
            rec = self.tasks.get(task_id)
            if rec is None or rec["worker"] != worker:
                return error(404, "not_found", "No such task for this worker.")
            self._tick(rec)
            if rec["task"]["state"] != "assigned":
                return error(409, "invalid_state", f"Cannot submit in state '{rec['task']['state']}'.")
            return self._accept_proof(rec, worker, proof)

    def _accept_proof(self, rec: dict, worker: str, proof: Any, synthetic: bool = False) -> Result:
        if not isinstance(proof, dict):
            return error(400, "invalid_request", "Proof must be a JSON object.")
        proof = {**proof, "submitted_at": iso(self._now()),
                 "worker": {"ref": self._worker_ref(worker), "checks": (proof.get("worker") or {}).get("checks", [])}}
        if synthetic:
            proof["synthetic"] = True
        problems = schema_errors("proof", proof) + self._check_deliverables(rec["task"]["request"], proof)
        if problems:
            return error(400, "invalid_request", "The proof does not satisfy the request.", details=problems)
        rec["task"]["proof"] = proof
        rec["task"]["review"] = None
        self._set_state(rec, "submitted")
        if rec["task"]["request"]["acceptance"]["method"] == "auto":
            self._approve(rec, "proof passed automatic checks")
        return Result(200, self._view(rec))

    @staticmethod
    def _check_deliverables(request: dict, proof: dict) -> list[str]:
        problems = []
        items = {i.get("deliverable"): i for i in proof.get("items", []) if isinstance(i, dict)}
        declared = {d["id"]: d for d in request["deliverables"]}
        for item_id in items:
            if item_id not in declared:
                problems.append(f"items: '{item_id}' is not a deliverable of this request")
        for d in request["deliverables"]:
            item = items.get(d["id"])
            if item is None:
                if d["required"]:
                    problems.append(f"items: required deliverable '{d['id']}' is missing")
                continue
            if item.get("type") != d["type"]:
                problems.append(f"items: '{d['id']}' must have type '{d['type']}'")
                continue
            value = item.get("value")
            if d["type"] == "choice" and value not in d.get("options", []):
                problems.append(f"items: '{d['id']}' must be one of {d.get('options')}")
            if d["type"] == "boolean" and not isinstance(value, bool):
                problems.append(f"items: '{d['id']}' must be true or false")
            if d["type"] == "number" and (isinstance(value, bool) or not isinstance(value, (int, str))):
                problems.append(f"items: '{d['id']}' must be an integer or a decimal string")
            if d["type"] == "text" and not isinstance(value, str):
                problems.append(f"items: '{d['id']}' must be text")
        return problems

    # ---- sandbox ---------------------------------------------------------------------------------

    def simulate(self, task_id: str, token: str | None) -> Result:
        """Sandbox only: a simulated worker takes the task and delivers clearly synthetic proof."""
        with self.lock:
            if self.c.environment != "sandbox":
                return error(404, "not_found", "Simulation exists only on sandbox providers.")
            rec = self._auth(task_id, token)
            if isinstance(rec, Result):
                return rec
            if rec["task"]["state"] != "open":
                return error(409, "invalid_state", "Accept the quote first; simulation needs an open task.")
            rec["worker"] = "sandbox-simulator"
            self._set_state(rec, "assigned", "sandbox simulator took the task")
            items = []
            for d in rec["task"]["request"]["deliverables"]:
                t = d["type"]
                if t in MEDIA:
                    items.append({"deliverable": d["id"], "type": t,
                                  "sha256": hashlib.sha256(f"sandbox:{task_id}:{d['id']}".encode()).hexdigest(),
                                  "captured_at": iso(self._now())})
                elif t == "choice":
                    items.append({"deliverable": d["id"], "type": t, "value": d["options"][0]})
                elif t == "boolean":
                    items.append({"deliverable": d["id"], "type": t, "value": True})
                elif t == "number":
                    items.append({"deliverable": d["id"], "type": t, "value": 0})
                elif t == "location":
                    items.append({"deliverable": d["id"], "type": t, "value": {"lat": "0", "lng": "0"}})
                else:
                    items.append({"deliverable": d["id"], "type": t, "value": "Sandbox answer. No person did this task."})
            proof = {"items": items, "attestation": "Sandbox: no person did this task. This proof is synthetic."}
            return self._accept_proof(rec, "sandbox-simulator", proof, synthetic=True)
