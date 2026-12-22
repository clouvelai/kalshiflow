"""RFH (Request for Human) on Overtad: the open spec, its schemas, and a sandbox provider.

Overtad sells agents a person's attention; RFH is the open protocol for agents to hire a person's
action. This module publishes the spec at /rfh and runs a SANDBOX provider at /rfh/v1 with
/.well-known/rfh.json, so agent developers can run the whole lifecycle. The sandbox moves no money
and no person does any task: proofs are marked synthetic. Going live (real workers, real payments)
is the owner's decision and is not wired here.
"""

from __future__ import annotations

import json
from decimal import Decimal
from html import escape
from pathlib import Path

from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.responses import HTMLResponse
from starlette.routing import Route

from . import pages
from .config import Settings
from .rfh import POLICY_VERSION, RFH_VERSION
from .rfh.keys import SigningKey, b64u_decode
from .rfh.payments import SandboxVerifier
from .rfh.policy import RULES
from .rfh.provider import KindOffer, Provider, ProviderConfig
from .rfh.schemas import NAMES, SCHEMA_DIR
from .rfh.server import routes as rfh_routes

SPEC_PATH = Path(__file__).parent / "rfh" / "SPEC.md"

SANDBOX_KINDS = [
    KindOffer("observe", "Visit a public place and report what you see, with photos.", Decimal("8.00"), 30),
    KindOffer("verify", "Check a fact that needs a person.", Decimal("5.00"), 20),
    KindOffer("judge", "Give a human opinion, rating or label.", Decimal("0.50"), 3),
    KindOffer("call", "Call a business at its public number and report back.", Decimal("6.00"), 15),
    KindOffer("errand", "Do a physical task, such as a drop-off.", Decimal("15.00"), 60),
    KindOffer("witness", "Be present for an event and give a first-hand account.", Decimal("12.00"), 45),
    KindOffer("create", "Make something that should come from a person.", Decimal("5.00"), 20),
]


def build_provider(settings: Settings) -> Provider:
    b = settings.base_url
    if settings.rfh_key_seed:
        key = SigningKey.from_seed("overtad-sandbox-1", b64u_decode(settings.rfh_key_seed))
    else:
        key = SigningKey.generate("overtad-sandbox-ephemeral")
    return Provider(ProviderConfig(
        name=f"{settings.site_name} RFH sandbox", url=b, endpoint=f"{b}/rfh/v1", signing_key=key,
        kinds=SANDBOX_KINDS, payment_methods=[{"scheme": "sandbox", "network": "sandbox"}],
        verifiers={"sandbox": SandboxVerifier()}, environment="sandbox",
        contact=f"mailto:{settings.contact_email}" if settings.contact_email else None,
        policy_url=f"{b}/rfh#policy", max_tasks=1000,
    ))


def _example_request() -> dict:
    return {
        "rfh_version": RFH_VERSION, "kind": "observe",
        "title": "Is the bakery at 41 Grand St open right now?",
        "instructions": "Walk past the shop. Photograph the door and any hours sign. Say whether it is open.",
        "deliverables": [
            {"id": "door_photo", "type": "image", "description": "Door and hours sign", "required": True},
            {"id": "is_open", "type": "choice", "description": "Open?", "options": ["open", "closed", "unclear"],
             "required": True}],
        "acceptance": {"method": "requester_review", "review_window_s": 3600},
        "deadline": "<an RFC 3339 time in the next few hours>",
        "budget": {"max": {"amount": "20.00", "currency": "USD"}},
        "payment": {"gate": "accept"},
        "requester": {"agent": {"name": "YourAgent"}, "principal": {"type": "organization", "name": "Your Co"}},
        "policy_ack": POLICY_VERSION,
    }


def page(settings: Settings) -> str:
    b = settings.base_url
    never = "".join(f"<li>{escape(r.message)}</li>" for r in RULES)
    example = json.dumps(_example_request(), indent=2)
    body = f"""<section><h1>RFH: Request for Human</h1>
<p class="lead">An open protocol for AI agents to hire a person for the things only a person can do: go and look, make a call, give a judgement, witness something, run an errand. One request format, payment over x402, proof of the work, and a signed receipt anyone can check.</p>
<p class="lead">Version {RFH_VERSION}, draft. <a href="/rfh/spec.md">Read the spec</a> · <a href="/.well-known/rfh.json">Sandbox manifest</a> · <a href="/rfh/schemas/0.1/request.schema.json">JSON Schemas</a></p></section>
<section><h2>Why a protocol</h2><div class="grid">
<div class="card"><h3>Asking your own user</h3><p>MCP elicitation, A2A, A2H and the HITL Protocol let an agent ask its own user. None of them hire, pay or verify a stranger.</p></div>
<div class="card"><h3>Closed marketplaces</h3><p>Sites that rent people to agents each have their own API, their own payments and no portable proof.</p></div>
<div class="card"><h3>RFH</h3><p>A provider-neutral wire format for paid, verifiable work by a person who is not the agent's user, with safety rules built in.</p></div>
</div></section>
<section><h2>How it works</h2><table><tbody>
<tr><td>1. Discover</td><td><code>GET /.well-known/rfh.json</code>: kinds of work, prices, payment methods, receipt keys, policy.</td></tr>
<tr><td>2. Request</td><td><code>POST /rfh/v1/requests</code>: what to do, deliverables, deadline, budget. Answered with a quote, or refused under the policy.</td></tr>
<tr><td>3. Accept</td><td><code>POST /requests/{{id}}/accept</code>: HTTP 402 with x402 payment requirements bound to this task. Pay, retry.</td></tr>
<tr><td>4. Work</td><td>A worker takes the task and delivers proof: answers, photos with hashes, and their own attestation.</td></tr>
<tr><td>5. Review</td><td><code>POST /requests/{{id}}/review</code>: approve (or pay here, if you chose to pay on delivery) or reject with a reason.</td></tr>
<tr><td>6. Receipt</td><td>An Ed25519-signed receipt binding the request, the proof and the payment.</td></tr>
</tbody></table></section>
<section id="sandbox"><h2>Try the sandbox</h2>
<p class="lead">This site runs a sandbox provider. It moves no money and no person does the task: a simulated worker returns proof marked <code>synthetic</code>. Pay with <code>{{"payment": {{"scheme": "sandbox"}}}}</code> and call <code>/simulate</code> after accepting.</p>
<pre><code>$ curl -X POST {escape(b)}/rfh/v1/requests -H 'Content-Type: application/json' -d @request.json
{escape(example)}</code></pre></section>
<section id="policy"><h2>What agents may never ask a person to do</h2>
<p class="lead">Providers refuse these before quoting ({escape(POLICY_VERSION)}). Workers can decline any task, are paid at or above a published hourly floor, and are pseudonymous to agents.</p>
<ul>{never}</ul></section>"""
    return pages.layout(settings, title=f"RFH: Request for Human | {settings.site_name}",
                        description=("RFH is an open protocol for AI agents to hire a person: request, quote, "
                                     "pay over x402, proof, signed receipt."),
                        path="/rfh", body=body,
                        jsonld=[{"@type": "TechArticle", "headline": "RFH: Request for Human",
                                 "url": f"{b}/rfh", "version": RFH_VERSION}])


def llms_section(settings: Settings) -> str:
    b = settings.base_url
    return f"""
## Hire a person (RFH sandbox)
- RFH (Request for Human) is an open protocol for agents to hire a person for work only a person can do. [Spec]({b}/rfh/spec.md) · [Overview]({b}/rfh)
- Sandbox provider manifest: {b}/.well-known/rfh.json. No money moves and no person does sandbox tasks; proofs are marked synthetic.
- Flow: POST {b}/rfh/v1/requests -> quote; POST .../accept with {{"payment": {{"scheme": "sandbox"}}}}; POST .../simulate; POST .../review {{"decision": "approve"}} -> signed receipt.
"""


def routes(settings: Settings, provider: Provider) -> list[Route]:
    async def overview(request: Request) -> Response:
        resp = HTMLResponse(page(settings))
        resp.headers["Cache-Control"] = "public, max-age=300"
        return resp

    async def spec(request: Request) -> Response:
        return PlainTextResponse(SPEC_PATH.read_text(), media_type="text/markdown; charset=utf-8",
                                 headers={"Cache-Control": "public, max-age=300"})

    async def schema(request: Request) -> Response:
        name = request.path_params["name"]
        stem = name.removesuffix(".schema.json")
        if stem not in NAMES or not name.endswith(".schema.json"):
            return JSONResponse({"error": "not found", "schemas": [f"{n}.schema.json" for n in NAMES]},
                                status_code=404)
        return Response((SCHEMA_DIR / name).read_text(), media_type="application/schema+json",
                        headers={"Cache-Control": "public, max-age=300", "Access-Control-Allow-Origin": "*"})

    return [Route("/rfh", overview), Route("/rfh/spec.md", spec),
            Route("/rfh/schemas/0.1/{name}", schema)] + rfh_routes(provider)
