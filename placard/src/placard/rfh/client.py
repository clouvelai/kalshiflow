"""RFH requester client (the agent side).

    client = RFHClient(http)                       # any httpx.Client (or TestClient)
    manifest = client.discover("https://errands.example")
    task = client.request(manifest, request)       # -> quoted task (keeps the task token)
    task = client.accept(task, pay=my_payer)       # handles the 402 round trip
    ...
    task = client.wait(task, until={"submitted"})
    task = client.review(task, "approve", pay=my_payer)
    assert client.verify_receipt(manifest, task["receipt"])

A payer is a callable that receives the list of x402 PaymentRequirements offered and returns
either ("header", PaymentPayload) for x402 or ("body", {"scheme": ..., ...}) for other schemes.
Spend only with your principal's approval (SPEC.md 9.4).
"""

from __future__ import annotations

import time
import uuid
from typing import Callable, Iterable

import httpx

from . import RFH_VERSION
from .canonical import canonicalize
from .keys import verify_bytes, verify_object
from .payments import decode_header, encode_header

Payer = Callable[[list[dict]], tuple[str, dict]]


class RFHError(Exception):
    def __init__(self, status: int, body: dict):
        self.status = status
        self.body = body if isinstance(body, dict) else {}
        err = self.body.get("error")
        if isinstance(err, dict):
            code, message = err.get("code"), err.get("message", "")
        else:  # x402 402 bodies carry error as a string and a message beside it
            code, message = err, self.body.get("message", "")
        super().__init__(f"{status} {code}: {message}")

    @property
    def code(self) -> str | None:
        err = (self.body or {}).get("error")
        return err.get("code") if isinstance(err, dict) else err


class RFHClient:
    def __init__(self, http: httpx.Client):
        self.http = http
        self.tokens: dict[str, str] = {}

    def _headers(self, task_id: str | None = None, extra: dict | None = None) -> dict:
        h = {"RFH-Version": RFH_VERSION}
        if task_id:
            h["Authorization"] = f"Bearer {self.tokens[task_id]}"
        h.update(extra or {})
        return h

    @staticmethod
    def _check(resp: httpx.Response) -> dict:
        body = resp.json()
        if resp.status_code >= 400:
            raise RFHError(resp.status_code, body)
        return body

    def discover(self, provider_url: str) -> dict:
        return self._check(self.http.get(provider_url.rstrip("/") + "/.well-known/rfh.json"))

    def request(self, manifest: dict, request: dict, idempotency_key: str | None = None) -> dict:
        resp = self.http.post(manifest["endpoint"] + "/requests", json=request,
                              headers=self._headers(extra={"Idempotency-Key": idempotency_key or str(uuid.uuid4())}))
        task = self._check(resp)
        if task.get("task_token"):
            self.tokens[task["id"]] = task.pop("task_token")
        return task

    def get(self, task: dict) -> dict:
        return self._check(self.http.get(task["links"]["self"], headers=self._headers(task["id"])))

    def _paid_call(self, url: str, task_id: str, body: dict | None, pay: Payer | None) -> dict:
        resp = self.http.post(url, json=body, headers=self._headers(task_id))
        if resp.status_code != 402:
            return self._check(resp)
        if pay is None:
            raise RFHError(402, resp.json())
        offer = decode_header(resp.headers["PAYMENT-REQUIRED"])
        where, payment = pay(offer["accepts"])
        if where == "header":
            resp = self.http.post(url, json=body, headers=self._headers(task_id, {"PAYMENT-SIGNATURE": encode_header(payment)}))
        else:
            resp = self.http.post(url, json={**(body or {}), "payment": payment}, headers=self._headers(task_id))
        return self._check(resp)

    def accept(self, task: dict, pay: Payer | None = None) -> dict:
        return self._paid_call(task["links"]["self"] + "/accept", task["id"], None, pay)

    def review(self, task: dict, decision: str, reason: str | None = None, pay: Payer | None = None) -> dict:
        body = {"decision": decision}
        if reason:
            body["reason"] = reason
        return self._paid_call(task["links"]["self"] + "/review", task["id"], body, pay)

    def cancel(self, task: dict) -> dict:
        return self._check(self.http.post(task["links"]["self"] + "/cancel", headers=self._headers(task["id"])))

    def receipt(self, task: dict) -> dict:
        return self._check(self.http.get(task["links"]["self"] + "/receipt", headers=self._headers(task["id"])))

    def simulate(self, task: dict) -> dict:
        """Sandbox providers only."""
        return self._check(self.http.post(task["links"]["self"] + "/simulate", headers=self._headers(task["id"])))

    def wait(self, task: dict, until: Iterable[str], timeout_s: float = 3600, interval_s: float = 15) -> dict:
        until = set(until) | {"rejected", "cancelled", "expired", "refunded", "completed"}
        deadline = time.monotonic() + timeout_s
        while True:
            task = self.get(task)
            if task["state"] in until or time.monotonic() > deadline:
                return task
            time.sleep(interval_s)

    @staticmethod
    def verify_receipt(manifest: dict, receipt: dict) -> bool:
        return verify_object(manifest["receipt_keys"], receipt)

    @staticmethod
    def verify_event(manifest: dict, body: bytes, signature_header: str) -> bool:
        """Check an event's RFH-Signature header: kid="...", sig="..."."""
        parts = dict(p.strip().split("=", 1) for p in signature_header.split(",") if "=" in p)
        kid, sig = parts.get("kid", "").strip('"'), parts.get("sig", "").strip('"')
        return verify_bytes(manifest["receipt_keys"], kid, canonicalize(__import__("json").loads(body)), sig)
