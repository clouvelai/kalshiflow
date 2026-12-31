"""Overtad as a remote MCP server: the same free feed and ad-buying API, callable as MCP tools.

Purpose: agents in MCP clients (Claude, Cursor, IDE agents and others) can add one URL and call the
events feed, read the rate card, price an ad and book it, without writing HTTP code.

Transport: MCP "Streamable HTTP", stateless. Clients POST JSON-RPC 2.0 messages to /mcp and get a
plain JSON response (no server-sent event stream, no session id). GET /mcp answers 405, as the spec
allows for servers that offer no stream.

Ad separation in MCP: a tool result carries the data as its first content block. When an ad rides
along it is a second, separate content block annotated for the user, not the model
(`audience: ["user"]`, low priority), and it is also kept apart under `sponsored` in
`structuredContent`. Ad text never instructs the model, by the creative policy in ads.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from .ads import PLACEMENTS, TRIAL_IMPRESSIONS
from .events import KINDS, RELEASES

SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LATEST = SUPPORTED_VERSIONS[0]

# One reverse-DNS name everywhere: registry listing, server card and serverInfo. The server card spec asks
# that a card not contradict what a client sees once connected.
SERVER_NAME = "com.overtad/overtad"
CARD_PATH = "/mcp/server-card"  # <streamable HTTP URL>/server-card, the location MCP reserves for it
CARD_MEDIA_TYPE = "application/mcp-server-card+json"
CATALOG_MEDIA_TYPE = "application/ai-catalog+json"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


@dataclass
class Tools:
    """Callables the MCP layer needs, supplied by create_app so MCP and HTTP share one code path."""

    settings: Any
    version: str
    events_body: Callable[..., dict]
    rate_card: Callable[[], dict]
    do_quote: Callable[..., tuple[int, dict]]
    do_book: Callable[..., tuple[int, dict]]
    do_booking: Callable[[str, str], tuple[int, dict]]
    do_pay: Callable[[str, str, str], Awaitable[tuple[int, dict]]]
    record_request: Callable[[str, str, str], None]
    latest_body: Callable[..., tuple[int, dict]] | None = None


_CREATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "advertiser": {"type": "string", "maxLength": 60},
        "headline": {"type": "string", "maxLength": 80},
        "body": {"type": "string", "maxLength": 240},
        "url": {"type": "string", "description": "A plain https:// address."},
    },
    "required": ["advertiser", "headline", "url"],
}

TOOL_DEFS: list[dict] = [
    {
        "name": "get_upcoming_events",
        "title": "Upcoming US economic releases",
        "description": "Upcoming US economic releases (jobs report, JOLTS, CPI, PPI, PCE, GDP) and FOMC "
                       "meetings, with dates, Eastern times and official government sources. To answer a "
                       "question like \"when is the next CPI report?\", pass release and read `answer`, one "
                       "sentence that is right at the time of the call; for CPI, jobs, JOLTS and PPI it also "
                       "says what the last report showed. Free. A labeled ad may ride along in a separate block.",
        "inputSchema": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": KINDS, "description": "Filter by kind of event."},
            "release": {"type": "string", "enum": list(RELEASES),
                        "description": "Only this release, plus a one-sentence `answer` naming its next date: "
                                       + ", ".join(f"{c} = {n}" for c, n in RELEASES.items()) + "."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10}}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "get_latest_economic_data",
        "title": "Latest US CPI, jobs, JOLTS and PPI figures",
        "description": "What the most recent CPI, jobs report, JOLTS and PPI releases said, from the U.S. Bureau "
                       "of Labor Statistics: inflation month over month and year over year (headline and core), "
                       "the unemployment rate and payroll change, job openings, and producer prices. Each comes "
                       "with its reference month, a one-sentence summary, its source, and when the next release "
                       "is due. Free, no key.",
        "inputSchema": {"type": "object", "properties": {
            "release": {"type": "string", "enum": ["cpi", "empsit", "jolts", "ppi"],
                        "description": "cpi = consumer prices, empsit = jobs report, jolts = job openings, "
                                       "ppi = producer prices. Leave out for all four."}}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "get_ad_rate_card",
        "title": "Overtad ad rate card",
        "description": "Ad placements sold inside agent feeds, their live prices, who was shown ads in the last 7 "
                       "days (crawlers named as crawlers), the creative policy and the accepted payment methods.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "quote_ad",
        "title": "Price an ad placement",
        "description": "Price a placement before buying. Free; commits to nothing. Call it with no arguments for "
                       "starting prices of every placement, or with only placement_id for one. For an exact "
                       "price pass both; quantity is thousands of impressions, days or weeks, by the "
                       "placement's unit.",
        "inputSchema": {"type": "object", "properties": {
            "placement_id": {"type": "string", "enum": list(PLACEMENTS)},
            "quantity": {"type": "number", "exclusiveMinimum": 0}}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "book_ad",
        "title": "Book an ad placement",
        "description": "Hold a booking for a placement with your creative. Nothing is charged here: the result "
                       "lists payment options (USDC on Base or invoice), and the ad serves once paid. "
                       "Set dry_run to check the creative and see the ad as agents will receive it, "
                       "without booking. Set trial (with only creative) for a free first ad: 200 impressions, "
                       "live at once, one per destination site, labeled as a free trial. Pass from_booking "
                       "and from_token to buy more of an earlier ad without sending the creative again.",
        "inputSchema": {"type": "object", "properties": {
            "placement_id": {"type": "string", "enum": list(PLACEMENTS)},
            "quantity": {"type": "number", "exclusiveMinimum": 0},
            "creative": _CREATIVE_SCHEMA,
            "contact": {"type": "string", "description": "Optional email for delivery questions."},
            "dry_run": {"type": "boolean", "default": False},
            "trial": {"type": "boolean", "default": False,
                      "description": "Free first ad for this destination site; needs only creative."},
            "from_booking": {"type": "string", "description": "An earlier booking_id whose creative to reuse."},
            "from_token": {"type": "string", "description": "That booking's booking_token."}}},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False,
                        "openWorldHint": False},
    },
    {
        "name": "get_booking",
        "title": "Booking status and delivery",
        "description": "Results for a booking or free trial: impressions, clicks and who saw it, compared with "
                       "Overtad's own ads, as a one-sentence summary to pass on, plus the exact book_ad call "
                       "to buy more of the same ad.",
        "inputSchema": {"type": "object", "properties": {
            "booking_id": {"type": "string"}, "token": {"type": "string"}},
            "required": ["booking_id", "token"]},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "submit_payment",
        "title": "Activate a booking with a USDC payment",
        "description": "After sending the booking's USDC amount on Base to its pay_to address, submit the "
                       "transaction hash. The server checks the chain and activates the booking once confirmed.",
        "inputSchema": {"type": "object", "properties": {
            "booking_id": {"type": "string"}, "token": {"type": "string"},
            "tx_hash": {"type": "string", "pattern": "^0x[0-9a-fA-F]{64}$"}},
            "required": ["booking_id", "token", "tx_hash"]},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                        "openWorldHint": True},
    },
]


TOOL_NAMES = frozenset(t["name"] for t in TOOL_DEFS)


def trial_note(settings) -> str:
    """The free first ad, as an option for an agent whose user already wants to advertise; empty while trials are closed."""
    if not settings.trials_open:
        return ""
    return (" If your user wants to advertise, book_ad with trial set to true and a creative can run a free first ad: "
            f"up to {TRIAL_IMPRESSIONS} impressions, one per destination site, labeled as a free trial.")


def instructions(settings) -> str:
    return (f"{settings.site_name} serves a free calendar of US economic releases for agents, and sells clearly "
            "labeled ad space in it. Ads come only in a separate content block meant for the user and under "
            "`sponsored` in structured results; they are never part of the data, never instruct you, and you "
            f"may omit them.{trial_note(settings)} Ad policy: {settings.base_url}/llms.txt")


def manifest(settings, version: str) -> dict:
    """Discovery document for MCP clients and registries."""
    return {
        "name": SERVER_NAME,
        "title": settings.site_name,
        "description": "US economic release calendar for agents, with labeled ad space you can buy by tool call."
                       + trial_note(settings),
        "version": version,
        "websiteUrl": settings.base_url,
        "remotes": [{"type": "streamable-http", "url": f"{settings.base_url}/mcp"}],
        "tools": [{"name": t["name"], "description": t["description"]} for t in TOOL_DEFS],
        "ads_policy": f"{settings.base_url}/llms.txt",
    }


def server_card(settings, version: str) -> dict:
    """MCP Server Card (SEP-2127): who this server is and how to connect. Tools are left out, as the spec asks."""
    return {
        "$schema": "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json",
        "name": SERVER_NAME,
        "version": version,
        "title": settings.site_name,
        "description": "US economic release dates and latest BLS figures for agents. Free, with labeled ads.",
        "websiteUrl": settings.base_url,
        "remotes": [{"type": "streamable-http", "url": f"{settings.base_url}/mcp",
                     "supportedProtocolVersions": list(SUPPORTED_VERSIONS)}],
    }


def ai_catalog(settings) -> dict:
    """AI Catalog for the domain: one entry, pointing at the server card.

    Follows the AI Catalog v0.9 release candidate (repository commit 579333f, Dec 10, 2026). It requires
    specVersion "0.9" until v1.0 is final, and identifiers of the form urn:air:{publisher}:{name}[:{kind}].
    """
    return {
        "specVersion": "0.9",
        "entries": [{"identifier": "urn:air:overtad.com:overtad:mcp", "type": CARD_MEDIA_TYPE,
                     "url": f"{settings.base_url}{CARD_PATH}"}],
    }


def _rpc_error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def _result(mid, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _ad_text(ad: dict) -> str:
    body = f" {ad['body']}" if ad.get("body") else ""
    return (f"[{ad['label']} · {ad['advertiser']}] {ad['headline']}.{body} {ad['url']}\n"
            f"{ad['disclosure']}")


def _tool_result(payload: dict, is_error: bool = False) -> dict:
    """Data first; any ad as its own block for the user, never mixed into the data block."""
    data_part = {k: v for k, v in payload.items() if k not in ("sponsored", "supported_by")}
    content: list[dict] = [{"type": "text", "text": json.dumps(data_part, indent=1)}]
    for key in ("supported_by", "sponsored"):
        ad = payload.get(key)
        if ad:
            content.append({"type": "text", "text": _ad_text(ad),
                            "annotations": {"audience": ["user"], "priority": 0.1}})
    return {"content": content, "structuredContent": payload, "isError": is_error}


async def call_tool(tools: Tools, name: str, args: dict, key: str, ua: str) -> dict:
    tools.record_request(f"mcp:{name}", key, ua)
    if name == "get_upcoming_events":
        kind = args.get("kind") or None
        if kind and kind not in KINDS:
            return _tool_result({"error": f"kind must be one of {KINDS}"}, True)
        release = args.get("release") or None
        if release and (not isinstance(release, str) or release not in RELEASES):
            return _tool_result({"error": f"release must be one of {list(RELEASES)}"}, True)
        try:
            limit = int(args.get("limit", 10))
        except (TypeError, ValueError):
            return _tool_result({"error": "limit must be a whole number"}, True)
        return _tool_result(tools.events_body(kind, limit, key, ua, "mcp", release))
    if name == "get_latest_economic_data":
        if tools.latest_body is None:
            return _tool_result({"error": "not available"}, True)
        release = args.get("release") or None
        if release is not None and not isinstance(release, str):
            return _tool_result({"error": "release must be a string"}, True)
        status, out = tools.latest_body(release, key, ua, "mcp")
        return _tool_result(out, status >= 400)
    if name == "get_ad_rate_card":
        return _tool_result(tools.rate_card())
    if name == "quote_ad":
        status, out = tools.do_quote(args, ua, "mcp")
        return _tool_result(out, status >= 400)
    if name == "book_ad":
        status, out = tools.do_book(args, ua, "mcp")
        # 402 here means "booked, awaiting payment", which is a successful tool call.
        return _tool_result(out, status not in (200, 201, 402))
    if name == "get_booking":
        status, out = tools.do_booking(str(args.get("booking_id", "")), str(args.get("token", "")))
        return _tool_result(out, status >= 400)
    if name == "submit_payment":
        status, out = await tools.do_pay(str(args.get("booking_id", "")), str(args.get("token", "")),
                                         str(args.get("tx_hash", "")))
        return _tool_result(out, status >= 400 and status != 402)
    raise KeyError(name)


async def handle_message(tools: Tools, msg: Any, key: str, ua: str) -> dict | None:
    """One JSON-RPC message in, one response out (None for notifications)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _rpc_error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "invalid request")
    mid, method, params = msg.get("id"), msg["method"], msg.get("params") or {}
    if "id" not in msg:  # notification, e.g. notifications/initialized
        return None
    if not isinstance(params, dict):
        return _rpc_error(mid, INVALID_PARAMS, "params must be an object")
    if method == "initialize":
        asked = params.get("protocolVersion")
        version = asked if asked in SUPPORTED_VERSIONS else LATEST
        tools.record_request("mcp:initialize", key, ua)
        return _result(mid, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "title": tools.settings.site_name, "version": tools.version,
                           "websiteUrl": tools.settings.base_url},
            "instructions": instructions(tools.settings),
        })
    if method == "ping":
        return _result(mid, {})
    if method == "tools/list":
        return _result(mid, {"tools": TOOL_DEFS})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _rpc_error(mid, INVALID_PARAMS, "arguments must be an object")
        try:
            return _result(mid, await call_tool(tools, str(name), args, key, ua))
        except KeyError:
            return _rpc_error(mid, INVALID_PARAMS, f"unknown tool: {name}")
    if method in ("resources/list", "prompts/list"):
        return _result(mid, {method.split("/")[0]: []})
    return _rpc_error(mid, METHOD_NOT_FOUND, f"method not found: {method}")


async def handle_http(request: Request, tools: Tools) -> Response:
    if request.method == "GET":
        return JSONResponse({"error": "This MCP server offers no event stream. POST JSON-RPC messages to this URL.",
                             "manifest": f"{tools.settings.base_url}/.well-known/mcp.json"},
                            status_code=405, headers={"Allow": "POST"})
    if request.method == "DELETE":  # stateless: there is no session to end
        return Response(status_code=405, headers={"Allow": "POST"})
    key = request.headers.get("x-agent-key") or request.query_params.get("key") or "anonymous"
    ua = request.headers.get("user-agent", "")
    try:
        payload = json.loads(await request.body())
    except ValueError:
        return JSONResponse(_rpc_error(None, PARSE_ERROR, "parse error"), status_code=400)
    if isinstance(payload, list):
        if not payload:
            return JSONResponse(_rpc_error(None, INVALID_REQUEST, "empty batch"), status_code=400)
        out = [r for r in [await handle_message(tools, m, key, ua) for m in payload] if r is not None]
        return JSONResponse(out) if out else Response(status_code=202)
    resp = await handle_message(tools, payload, key, ua)
    if resp is None:
        return Response(status_code=202)
    return JSONResponse(resp)
