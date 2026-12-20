"""Starlette binding for an RFH provider (SPEC.md section 6).

    from rfh.server import create_app
    app = create_app(provider)            # serves /.well-known/rfh.json and {base}/...

Routes are mounted under the path of the provider's `endpoint` URL (e.g. /rfh/v1).
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import RFH_VERSION
from .provider import Provider, Result


def _respond(result: Result) -> JSONResponse:
    headers = {"RFH-Version": RFH_VERSION, "Cache-Control": "no-store", **result.headers}
    return JSONResponse(result.body, status_code=result.status, headers=headers)


def _token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else None


async def _json(request: Request):
    raw = await request.body()
    if not raw:
        return None
    if len(raw) > 256_000:
        return {"__too_large__": True}
    try:
        return json.loads(raw)
    except ValueError:
        return {"__invalid__": True}


def routes(provider: Provider, include_well_known: bool = True) -> list[Route]:
    base = urlparse(provider.c.endpoint).path.rstrip("/")

    async def well_known(request: Request):
        return JSONResponse(provider.manifest(), headers={"Access-Control-Allow-Origin": "*",
                                                          "Cache-Control": "public, max-age=300"})

    async def create(request: Request):
        body = await _json(request)
        if isinstance(body, dict) and (body.get("__invalid__") or body.get("__too_large__")):
            return _respond(Result(400, {"error": {"code": "invalid_request", "message": "Body must be JSON under 256 KB."}}))
        return _respond(provider.create(body, request.headers.get("idempotency-key")))

    async def get(request: Request):
        return _respond(provider.get(request.path_params["task_id"], _token(request)))

    async def accept(request: Request):
        return _respond(provider.accept(request.path_params["task_id"], _token(request),
                                        request.headers.get("payment-signature"), await _json(request)))

    async def cancel(request: Request):
        return _respond(provider.cancel(request.path_params["task_id"], _token(request)))

    async def review(request: Request):
        return _respond(provider.review(request.path_params["task_id"], _token(request), await _json(request),
                                        request.headers.get("payment-signature")))

    async def receipt(request: Request):
        return _respond(provider.receipt(request.path_params["task_id"], _token(request)))

    async def simulate(request: Request):
        return _respond(provider.simulate(request.path_params["task_id"], _token(request)))

    async def worker_tasks(request: Request):
        return _respond(provider.worker_tasks(_token(request)))

    async def worker_claim(request: Request):
        return _respond(provider.worker_claim(_token(request), request.path_params["task_id"]))

    async def worker_decline(request: Request):
        body = await _json(request) or {}
        return _respond(provider.worker_decline(_token(request), request.path_params["task_id"],
                                                str(body.get("reason", "")) if isinstance(body, dict) else ""))

    async def worker_submit(request: Request):
        return _respond(provider.worker_submit(_token(request), request.path_params["task_id"], await _json(request)))

    out = [
        Route(f"{base}/requests", create, methods=["POST"]),
        Route(f"{base}/requests/{{task_id}}", get, methods=["GET"]),
        Route(f"{base}/requests/{{task_id}}/accept", accept, methods=["POST"]),
        Route(f"{base}/requests/{{task_id}}/cancel", cancel, methods=["POST"]),
        Route(f"{base}/requests/{{task_id}}/review", review, methods=["POST"]),
        Route(f"{base}/requests/{{task_id}}/receipt", receipt, methods=["GET"]),
        Route(f"{base}/requests/{{task_id}}/simulate", simulate, methods=["POST"]),
        Route(f"{base}/worker/tasks", worker_tasks, methods=["GET"]),
        Route(f"{base}/worker/tasks/{{task_id}}/claim", worker_claim, methods=["POST"]),
        Route(f"{base}/worker/tasks/{{task_id}}/decline", worker_decline, methods=["POST"]),
        Route(f"{base}/worker/tasks/{{task_id}}/submit", worker_submit, methods=["POST"]),
    ]
    if include_well_known:
        out.insert(0, Route("/.well-known/rfh.json", well_known, methods=["GET"]))
    return out


def create_app(provider: Provider) -> Starlette:
    return Starlette(routes=routes(provider))
