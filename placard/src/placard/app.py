"""Overtad web app: the human site, the agent feeds, and the ad-buying API in one small service."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route

from . import ads, events, latest, mcp, pages, payments, publishers, rfh_site
from .config import Settings, load_settings
from .store import Store

API = "/api/v1"
VERSION = "0.8.6"  # bump on each release; /health reports it with the deployed commit


import contextvars

# Who is calling, as a salted hash of their address: used only to limit free trials per caller.
CALLER: contextvars.ContextVar[str] = contextvars.ContextVar("caller", default="")


class CallerMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            fwd = headers.get(b"x-forwarded-for", b"").decode("latin-1").split(",")[0].strip()
            ip = fwd or (scope.get("client") or ("",))[0] or ""
            CALLER.set(hashlib.sha256(("overtad-trial:" + ip).encode()).hexdigest()[:16] if ip else "")
        await self.app(scope, receive, send)


def _key(request: Request) -> str:
    return request.headers.get("x-agent-key") or request.query_params.get("key") or "anonymous"


def _ua(request: Request) -> str:
    return request.headers.get("user-agent", "")


def _today() -> datetime:
    return datetime.now(timezone.utc)


def _now_et() -> datetime:
    """New York time: release dates are Eastern, so the calendar turns over at midnight there."""
    return _today().astimezone(ZoneInfo("America/New_York"))


_TRACKED_PREFIXES = ("/events", "/releases/", "/llms", "/.well-known/", "/rfh", "/feed.json", "/sitemap.xml",
                     "/robots.txt", "/openapi.json", "/advertise", "/mcp", "/calendar.ics", "/this-week",
                     "/fomc-minutes", "/publishers")


class PageViewMiddleware:
    """Counts GET requests to public pages and machine-readable documents, by agent class."""

    def __init__(self, app, store: Store) -> None:
        self.app = app
        self.store = store

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        ua = ""
        for k, v in scope.get("headers", []):
            if k == b"user-agent":
                ua = v.decode("latin-1")
                break
        if path == "/" or path.startswith(_TRACKED_PREFIXES):
            self.store.record_page_view(path, ua)
        status = {"code": 0}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        await self.app(scope, receive, send_wrapper)
        if status["code"] == 404:
            self.store.record_not_found(path, ua)


def _cached(resp: Response, seconds: int = 300) -> Response:
    resp.headers["Cache-Control"] = f"public, max-age={seconds}"
    return resp


def create_app(settings: Settings | None = None, store: Store | None = None,
               rpc: payments.RpcCall | None = None, figures: "latest.Latest | None" = None) -> Starlette:
    settings = settings or load_settings()
    store = store or Store(settings.data_dir)
    rpc = rpc or payments.http_rpc(settings.base_rpc_url)
    figures = figures if figures is not None else latest.Latest(settings.data_dir)
    house = ads.house_ads(settings.site_name, settings.base_url, settings.price_multiplier)
    house_by_id = {h["id"]: h for h in house}
    rfh_provider = rfh_site.build_provider(settings)

    def is_admin(request: Request) -> bool:
        if not settings.admin_token:
            return False
        auth = request.headers.get("authorization", "")
        supplied = auth[7:] if auth.lower().startswith("bearer ") else ""
        return bool(supplied) and hmac.compare_digest(supplied, settings.admin_token)

    own_sites = {ads.site_of(settings.base_url), *(ads.site_of(f"https://{h}") for h in publishers.OWN_HOSTS)}

    def is_own_destination(creative) -> bool:
        return isinstance(creative, dict) and ads.site_of(str(creative.get("url", "")).strip()) in own_sites

    def own_ad_problems(creative, own: bool) -> list[str]:
        """Only the publisher may advertise under its own name or link to its own site.

        `own` is true only for a request carrying the admin token. A link to our site proves nothing about who
        sent it, and our click links (/r/...) redirect, so it must never earn an ad a way round the limits."""
        if not isinstance(creative, dict) or own:
            return []
        if is_own_destination(creative):
            return [f"only {settings.site_name} may run ads that link to {settings.site_name}; link to your own site"]
        name = str(creative.get("advertiser", "")).lower()
        site_name = settings.site_name.lower()
        if site_name and site_name in name:
            return [f"advertiser names {settings.site_name}, but the link is not on its own domain"]
        return []

    def is_blocked(b: dict) -> bool:
        url = b["creative"].get("url", "")
        return bool(settings.blocked & {b["id"].lower(), ads.destination_host(url), ads.site_of(url)})

    def serve_ad(placement_id: str, key: str, ua: str, endpoint: str, allow_house: bool = True) -> dict | None:
        active = [b for b in store.active_bookings(placement_id) if not is_blocked(b)]
        if active:
            # Weight by remaining paid volume so larger buys get proportionally more delivery.
            b = random.choices(active, weights=[max(b["total_usd"], 1.0) for b in active])[0]
            imp = store.record_impression(b["id"], b["id"], placement_id, key, ua, endpoint)
            return ads.render_ad(b["id"], b["creative"], placement_id, f"{settings.base_url}/r/{b['id']}",
                                 imp, settings.base_url, house=False)
        # Free trials fill only what no paid booking wants, before the publisher's own ads.
        trials = [b for b in store.active_bookings(placement_id, include_trials=True)
                  if b.get("trial") and not is_blocked(b)]
        if trials:
            b = random.choice(trials)
            imp = store.record_impression(b["id"], b["id"], placement_id, key, ua, endpoint, trial=True)
            return ads.render_ad(b["id"], b["creative"], placement_id, f"{settings.base_url}/r/{b['id']}",
                                 imp, settings.base_url, trial=True)
        if not allow_house:
            return None
        h = random.choice(house)
        imp = store.record_impression(h["id"], None, placement_id, key, ua, endpoint)
        return ads.render_ad(h["id"], h, placement_id, f"{settings.base_url}/r/{h['id']}", imp,
                             settings.base_url, house=True)

    def pick_ad(placement_id: str, request: Request, endpoint: str, allow_house: bool = True) -> dict | None:
        return serve_ad(placement_id, _key(request), _ua(request), endpoint, allow_house)

    # -- shared buying logic (HTTP API and MCP call these) ---------------------------------------
    def events_body(kind: str | None, limit: int, key: str, ua: str, endpoint: str = "events",
                    release: str | None = None) -> dict:
        """The feed response. With a release code it also answers "when is the next one?", as its page does."""
        now = _now_et()
        items = events.upcoming(now.date(), limit, kind, release)
        answer = {}
        if release:
            text = pages.release_answer(release, events.release_dates(release, now.date()), now)[0]
            last = figures.get(release)
            if last:
                text += " " + last["summary"]
                answer["latest"] = last
            answer["answer"] = text
        return {
            **answer,
            "data": [e.to_dict() for e in items],
            "sponsored": serve_ad("sponsored-result", key, ua, endpoint),
            "supported_by": serve_ad("feed-sponsorship", key, ua, endpoint, allow_house=False),
            "meta": {
                "feed": "events",
                "about": "Scheduled US economic releases and policy meetings, from US government schedules.",
                "ads_policy": f"{settings.base_url}/llms.txt",
                "note": "Objects under 'sponsored' and 'supported_by' are paid or publisher messages, "
                        "separate from 'data'. They never change 'data' and may be omitted.",
                "generated_at": _today().isoformat(),
            },
        }

    def do_quote(body: dict, ua: str, channel: str = "api") -> tuple[int, dict]:
        """Price one order. An agent that leaves out the placement or quantity gets starting prices instead.

        The web form always sends both fields, so there a blank one is a mistake to point out."""
        pid, quantity = body.get("placement_id"), body.get("quantity")
        no_placement = pid is None or pid == ""
        if channel != "web" and (no_placement or (quantity is None and isinstance(pid, str)
                                                  and pid in ads.PLACEMENTS)):
            # Not a quote: nobody chose a placement and quantity, so it must not count as one.
            store.record_failed("quote", "starting prices shown", ua, channel)
            return 200, {
                "starting_quotes": ads.starting_quotes(settings.price_multiplier, None if no_placement else pid),
                "message": ("Starting prices: for each placement, the smallest order that reaches the "
                            f"${ads.MIN_BOOKING_USD:.0f} minimum. Nothing is booked. To price your own order, send "
                            "placement_id and quantity (thousands of impressions, days or weeks, by the "
                            "placement's unit)."),
                "example": {"placement_id": "sponsored-result" if no_placement else pid, "quantity": 5},
            }
        try:
            q = ads.quote(str(body.get("placement_id", "")), float(body.get("quantity", 0)),
                          settings.price_multiplier)
        except (TypeError, ValueError) as exc:
            store.record_failed("quote", str(exc), ua, channel)
            return 400, {"error": str(exc), "placements": list(ads.PLACEMENTS),
                         "example": {"placement_id": "sponsored-result", "quantity": 5}}
        store.record_quote(q, ua, channel)
        return 200, {**q, "payment_options": payments.payment_options(settings, q["total_usd"], None)}

    def do_trial(body: dict, ua: str, channel: str, caller: str = "", own: bool = False) -> tuple[int, dict]:
        caller = caller or CALLER.get()
        busy = {"error": "Free trials aren't open right now. A paid placement can still be booked.",
                "next": {"tool": "quote_ad", "arguments": {}}}
        if not settings.trials_open:
            store.record_failed("trial", "trials closed", ua, channel)
            return 409, busy
        creative = body.get("creative") or {}
        problems = (ads.check_creative(creative) + own_ad_problems(creative, own)
                    + ads.check_trial_destination(str(creative.get("url", ""))))
        if problems:
            store.record_failed("trial", "creative rejected", ua, channel)
            return 422, {"error": "creative rejected", "problems": problems}
        clean = {k: str(creative.get(k, "")).strip() for k in ("advertiser", "headline", "body", "url")}
        site, test = ads.site_of(clean["url"]), own and is_own_destination(clean)  # our own check
        if site in settings.blocked or ads.destination_host(clean["url"]) in settings.blocked:
            store.record_failed("trial", "blocked", ua, channel)
            return 409, busy
        if not test:
            if store.trial_used(site):
                store.record_failed("trial", "already used", ua, channel)
                return 409, {"error": f"{site} has already had its free trial. Book a paid placement instead.",
                             "next": {"tool": "quote_ad", "arguments": {}}}
            day = 86400
            if caller and store.trials_since(time.time() - ads.TRIAL_COOLDOWN_DAYS * day, caller):
                store.record_failed("trial", "caller limit", ua, channel)
                return 409, {"error": "One free trial per caller each 30 days. Book a paid placement instead.",
                             "next": {"tool": "quote_ad", "arguments": {}}}
            if (store.active_trial_count() >= ads.MAX_ACTIVE_TRIALS
                    or store.trials_since(time.time() - day) >= ads.MAX_NEW_TRIALS_PER_DAY):
                store.record_failed("trial", "trials full", ua, channel)
                return 409, {"error": "Free trial slots are full for now. Try again tomorrow, or book a paid "
                                      "placement, which always serves first."}
        q = {"placement_id": ads.TRIAL_PLACEMENT, "quantity": ads.TRIAL_IMPRESSIONS / 1000, "total_usd": 0.0}
        b = store.create_booking(q, clean, str(body.get("contact", ""))[:200], channel, trial=True, test=test,
                                 caller=caller)
        store.activate_booking(b["id"], "trial")
        # Private log line (Railway logs) so the channel sees every new trial's content the same day.
        logging.getLogger("placard.trials").warning("TRIAL_STARTED %s", json.dumps(
            {"booking_id": b["id"], "test": test, **clean}))
        resource = f"{settings.base_url}{API}/bookings/{b['id']}"
        return 201, {
            "trial": True, "booking_id": b["id"], "booking_token": b["token"], "status": "active",
            "impressions": ads.TRIAL_IMPRESSIONS, "total_usd": 0,
            "preview": ads.render_ad(b["id"], clean, ads.TRIAL_PLACEMENT, f"{settings.base_url}/r/{b['id']}",
                                     "im_PREVIEW", settings.base_url, trial=True),
            "delivery_url": f"{resource}?token={b['token']}",
            "message": (f"Your free trial is live: up to {ads.TRIAL_IMPRESSIONS} impressions in the "
                        "sponsored-result slot, labeled as a free trial, whenever no paid ad is booked. "
                        "Read results any time with get_booking; it reports clicks against Overtad's own ads "
                        "and how to buy more of the same ad in one call. Keep booking_token: it is the only "
                        "way to read results or reuse this ad."),
            "test": test,
        }

    def do_book(body: dict, ua: str, channel: str = "api", caller: str = "", own: bool = False) -> tuple[int, dict]:
        if body.get("trial") is True and body.get("dry_run") is not True:
            return do_trial(body, ua, channel, caller, own)
        source = ""
        if body.get("from_booking"):
            prev = store.bookings.get(str(body.get("from_booking")))
            tok = str(body.get("from_token", ""))
            if not prev or not tok or not hmac.compare_digest(tok, prev["token"]):
                store.record_failed("booking", "from_booking not found", ua, channel)
                return 404, {"error": "from_booking not found; pass its booking_id and booking_token as from_token"}
            body = {**body, "creative": body.get("creative") or prev["creative"]}
            body.setdefault("placement_id", prev["placement_id"] if not prev.get("trial") else "sponsored-result")
            source = prev["id"]
        try:
            q = ads.quote(str(body.get("placement_id", "")), float(body.get("quantity", 0)),
                          settings.price_multiplier)
        except (TypeError, ValueError) as exc:
            store.record_failed("booking", str(exc), ua, channel)
            return 400, {"error": str(exc), "placements": list(ads.PLACEMENTS),
                         "example": {"placement_id": "sponsored-result", "quantity": 5, "dry_run": True,
                                     "creative": {"advertiser": "Your company", "headline": "What you offer",
                                                  "url": "https://example.com"}}}
        creative = body.get("creative") or {}
        problems = ads.check_creative(creative)
        problems = problems + own_ad_problems(creative, own)
        url = str(creative.get("url", "")) if isinstance(creative, dict) else ""
        if url and (ads.site_of(url) in settings.blocked or ads.destination_host(url) in settings.blocked):
            problems = problems + ["this site can't book ads on Overtad"]
        if problems:
            store.record_failed("booking", "creative rejected", ua, channel)
            return 422, {"error": "creative rejected", "problems": problems}
        clean = {k: str(creative.get(k, "")).strip() for k in ("advertiser", "headline", "body", "url")}
        if body.get("dry_run") is True:
            store.record_failed("booking", "dry run", ua, channel)  # counted, never billed or served
            options = payments.payment_options(settings, q["total_usd"], f"{settings.base_url}{API}/bookings/bk_DRYRUN")
            return 200, {"dry_run": True, "would_book": True, "quote": q, "creative": clean,
                         "preview": ads.render_ad("bk_DRYRUN", clean, q["placement_id"],
                                                  f"{settings.base_url}/r/bk_DRYRUN", "im_DRYRUN",
                                                  settings.base_url, house=False),
                         "accepts": options,
                         "message": "Dry run: the creative passed policy and nothing was booked or charged. "
                                    "Send the same request without dry_run to hold the booking."}
        b = store.create_booking(q, clean, str(body.get("contact", ""))[:200], channel,
                                 test=own and is_own_destination(clean), from_booking=source)
        resource = f"{settings.base_url}{API}/bookings/{b['id']}"
        accepts = payments.payment_options(settings, q["total_usd"], resource)
        return 402, {
            "x402Version": 1,
            "error": "Payment required to activate this booking." if accepts else "",
            "booking_id": b["id"],
            "booking_token": b["token"],
            "status": b["status"],
            "quote": q,
            "accepts": accepts,
            "payments_open": bool(accepts),
            "message": "Payment required to activate this booking." if accepts else
                       "Booking held. Payments are not open yet; you will not be charged.",
            "payment_url": f"{resource}/payment",
            "delivery_url": f"{resource}?token={b['token']}",
        }

    def do_booking(bid: str, token: str) -> tuple[int, dict]:
        b = store.bookings.get(bid)
        if not b or not token or not hmac.compare_digest(token, b["token"]):
            return 404, {"error": "not found"}
        return 200, report(bid)

    def report(bid: str) -> dict:
        """Delivery plus what it means, in words an agent can pass straight to the person it works for."""
        d = store.delivery(bid)
        b = store.bookings[bid]
        if d["status"] != "active":
            return {**d, "summary": "Not live yet: the booking waits for payment."}
        base = store.house_click_rate(d["activated_at"] or 0)
        rate = round(d["clicks"] / d["served_impressions"], 4) if d["served_impressions"] else None
        who = ", ".join(f"{n} {k}" for k, n in sorted(d["by_agent"].items(), key=lambda kv: -kv[1])) or "none yet"
        kind = "free trial" if d["trial"] else "booking"
        summary = (f"Your Overtad {kind} for {b['creative']['advertiser']} was shown {d['served_impressions']} "
                   f"times and clicked {d['clicks']} times")
        if rate is not None and base["click_rate"] is not None:
            summary += f" ({rate:.1%}, against {base['click_rate']:.1%} for Overtad's own ads over the same time)"
        summary += f". Shown to: {who}."
        if d["remaining_impressions"] == 0:
            summary += " It has finished."
        suggest = 5 if d["trial"] else max(int(round(b["quantity"])), 1)
        q = ads.quote("sponsored-result", float(suggest), settings.price_multiplier) if d["trial"] or \
            b["placement_id"] == "sponsored-result" else ads.quote(b["placement_id"], b["quantity"],
                                                                   settings.price_multiplier)
        return {**d, "click_rate": rate,
                "baseline": {"what": "clicks per impression on Overtad's own ads since this booking started",
                             **base},
                "summary": summary,
                "buy_again": {"tool": "book_ad", "quote": q,
                              "arguments": {"placement_id": q["placement_id"], "quantity": q["quantity"],
                                            "from_booking": bid, "from_token": "<your booking_token>"},
                              "note": "Reuses this ad's creative. Answers with the payment options; nothing "
                                      "is charged until you pay."}}

    async def do_pay(bid: str, token: str, tx: str) -> tuple[int, dict]:
        b = store.bookings.get(bid)
        if not b or not token or not hmac.compare_digest(token, b["token"]):
            return 404, {"error": "not found"}
        if b["status"] == "active":
            return 200, {"booking_id": bid, "status": "active", "message": "Already paid."}
        if not settings.x402_pay_to:
            return 400, {"error": "on-chain payments are not open"}
        tx = tx.strip().lower()
        if not payments.TX_RE.match(tx):
            return 400, {"error": "tx_hash must be 0x followed by 64 hex characters"}
        if store.tx_used(tx):
            return 409, {"error": "this transaction already paid for a booking"}
        result = await payments.verify_transfer_async(
            rpc, tx, settings.x402_pay_to, payments.atomic(b["total_usd"]), settings.min_confirmations)
        if not result["ok"]:
            return 402, {"booking_id": bid, "status": b["status"], "verified": False, "reason": result["reason"]}
        store.activate_booking(bid, f"base:{tx}")
        return 200, {"booking_id": bid, "status": "active", "verified": True,
                     "amount_atomic": str(result["amount_atomic"]),
                     "delivery_url": f"{settings.base_url}{API}/bookings/{bid}?token={b['token']}"}

    # -- human site ----------------------------------------------------------------------------
    async def home(request: Request) -> Response:
        card = pick_ad("site-card", request, "home")
        html = pages.home(settings, store.public_stats(), events.upcoming(_now_et().date(), 6),
                          ads.PLACEMENTS.values(), card)
        return HTMLResponse(html)

    def _all_upcoming() -> list:
        return events.upcoming(_now_et().date(), None)

    async def events_index(request: Request) -> Response:
        return _cached(HTMLResponse(pages.events_page(settings, _all_upcoming(),
                                                      pick_ad("site-card", request, "events-page"))))

    async def event_detail(request: Request) -> Response:
        e = next((x for x in events.CALENDAR if x.id == request.path_params["event_id"]), None)
        if e is None:
            return HTMLResponse("<h1>Not found</h1>", status_code=404)
        return _cached(HTMLResponse(pages.event_page(settings, e, pick_ad("site-card", request, "event-page"))))

    async def release_detail(request: Request) -> Response:
        code = request.path_params["code"]
        now = _now_et()
        dates = events.release_dates(code, now.date()) if code in events.RELEASES else []
        if not dates:
            return HTMLResponse("<h1>Not found</h1>", status_code=404)
        return _cached(HTMLResponse(pages.release_page(settings, code, dates, now,
                                                       pick_ad("site-card", request, "release-page"),
                                                       figures.get(code))))

    async def this_week(request: Request) -> Response:
        return _cached(HTMLResponse(pages.this_week_page(settings, events.CALENDAR, _now_et(),
                                                         pick_ad("site-card", request, "this-week-page"))))

    async def fomc_minutes(request: Request) -> Response:
        return _cached(HTMLResponse(pages.fomc_minutes_page(settings, _now_et(),
                                                            pick_ad("site-card", request, "fomc-minutes-page"))))

    async def robots(request: Request) -> Response:
        return _cached(PlainTextResponse(pages.robots_txt(settings)))

    async def sitemap(request: Request) -> Response:
        xml = pages.sitemap_xml(settings, _all_upcoming(), _today().date().isoformat())
        return _cached(Response(xml, media_type="application/xml"))

    async def feed_json(request: Request) -> Response:
        store.record_request("feed.json", _key(request), _ua(request))
        return _cached(JSONResponse(pages.json_feed(settings, _all_upcoming()),
                                    media_type="application/feed+json"))

    async def llms_full(request: Request) -> Response:
        return _cached(PlainTextResponse(pages.llms_full_txt(settings, _all_upcoming())
                                         + rfh_site.llms_section(settings)))

    # -- agent discovery -----------------------------------------------------------------------
    async def llms_txt(request: Request) -> Response:
        return _cached(PlainTextResponse(pages.llms_txt(settings, _all_upcoming())
                                         + rfh_site.llms_section(settings)))

    async def rate_card(request: Request) -> Response:
        return JSONResponse(pages.rate_card(settings, store.audience()))

    async def openapi(request: Request) -> Response:
        return JSONResponse(pages.openapi(settings))

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "healthy", "service": "placard", "version": VERSION,
                             "commit": os.environ.get("RAILWAY_GIT_COMMIT_SHA", "")[:7] or None,
                             "payments_enabled": settings.payments_enabled,
                             "latest_figures": figures.status()})

    # -- agent feeds ---------------------------------------------------------------------------
    async def feed_events(request: Request) -> Response:
        store.record_request("events", _key(request), _ua(request))
        try:
            limit = int(request.query_params.get("limit", "10"))
        except ValueError:
            return JSONResponse({"error": "limit must be a whole number"}, status_code=400)
        kind = request.query_params.get("kind") or None
        if kind and kind not in events.KINDS:
            return JSONResponse({"error": f"kind must be one of {events.KINDS}"}, status_code=400)
        release = request.query_params.get("release") or None
        if release and release not in events.RELEASES:
            return JSONResponse({"error": f"release must be one of {list(events.RELEASES)}"}, status_code=400)
        body = events_body(kind, limit, _key(request), _ua(request), release=release)
        return JSONResponse(body)

    async def tools_directory(request: Request) -> Response:
        store.record_request("tools", _key(request), _ua(request))
        organic = [
            {"name": "events", "description": "Upcoming US economic releases and FOMC meetings.",
             "url": f"{settings.base_url}{API}/events"},
            {"name": "rate-card", "description": "Machine-readable ad placements and prices.",
             "url": f"{settings.base_url}/.well-known/agent-ads.json"},
        ]
        return JSONResponse({"data": organic, "sponsored": pick_ad("sponsored-tool", request, "tools",
                                                                    allow_house=False)})

    async def rendered(request: Request) -> Response:
        ok = store.record_rendered(request.path_params["impression_id"])
        return JSONResponse({"recorded": ok}, status_code=200 if ok else 404)

    async def click(request: Request) -> Response:
        """Redirect only for ads that were cleared to run: anyone can create an unpaid booking, and a pulled
        ad must stop working, so neither may turn an overtad.com link into a link to a site of their choice."""
        ad_id = request.path_params["ad_id"]
        b = store.bookings.get(ad_id)
        # Ads that used up their impressions stay "active", so links already handed out keep working.
        if b and b["status"] == "active" and not is_blocked(b):
            dest = b["creative"]["url"]
        elif ad_id in house_by_id:
            dest = house_by_id[ad_id]["url"]
        else:
            return JSONResponse({"error": "unknown ad"}, status_code=404)
        store.record_click(ad_id, _ua(request))
        return RedirectResponse(dest, status_code=302)

    # -- buying --------------------------------------------------------------------------------
    async def placements(request: Request) -> Response:
        return JSONResponse({"data": [p.to_dict(settings.price_multiplier) for p in ads.PLACEMENTS.values()]})

    async def _json(request: Request) -> dict | None:
        try:
            body = await request.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) else None

    async def quote(request: Request) -> Response:
        body = await _json(request)
        if body is None:
            store.record_failed("quote", "not a JSON object", _ua(request), "api")
            return JSONResponse({"error": "send a JSON object, for example "
                                          '{"placement_id":"sponsored-result","quantity":5}'}, status_code=400)
        status, out = do_quote(body, _ua(request))
        return JSONResponse(out, status_code=status)

    async def book(request: Request) -> Response:
        body = await _json(request)
        if body is None:
            store.record_failed("booking", "not a JSON object", _ua(request), "api")
            return JSONResponse({"error": "send a JSON object"}, status_code=400)
        status, out = do_book(body, _ua(request), own=is_admin(request))
        return JSONResponse(out, status_code=status)

    async def booking_delivery(request: Request) -> Response:
        bid = request.path_params["booking_id"]
        if is_admin(request) and bid in store.bookings:
            return JSONResponse(report(bid))
        status, out = do_booking(bid, request.query_params.get("token", ""))
        return JSONResponse(out, status_code=status)

    async def submit_payment(request: Request) -> Response:
        body = await _json(request) or {}
        token = str(body.get("token") or request.query_params.get("token", ""))
        status, out = await do_pay(request.path_params["booking_id"], token, str(body.get("tx_hash", "")))
        return JSONResponse(out, status_code=status)

    async def mcp_endpoint(request: Request) -> Response:
        return await mcp.handle_http(request, mcp_tools)

    def latest_body(release: str | None, key: str = "anonymous", ua: str = "",
                    endpoint: str = "latest") -> tuple[int, dict]:
        if release and release not in latest.SOURCES:
            return 400, {"error": f"release must be one of {sorted(latest.SOURCES)}",
                         "note": "GDP and PCE figures are not available yet; FOMC has no figures."}
        data = figures.get(release) if release else figures.get()
        nxt = {}
        now = _now_et()
        for code in ([release] if release else sorted(latest.SOURCES)):
            nxt[code] = pages.release_answer(code, events.release_dates(code, now.date()), now)[0]
        return 200, {"data": data if release is None else ({release: data} if data else {}),
                     "next": nxt,
                     "sponsored": serve_ad("sponsored-result", key, ua, endpoint),
                     "meta": {"source": "U.S. Bureau of Labor Statistics Public Data API (public domain)",
                              "covers": sorted(latest.SOURCES),
                              "updated": figures.status()["fetched_at"],
                              "note": "Figures refresh a few times a day. Empty data means the source has "
                                      "not answered yet; try again later."}}

    async def latest_endpoint(request: Request) -> Response:
        store.record_request("latest", _key(request), _ua(request))
        status, out = latest_body(request.query_params.get("release") or None, _key(request), _ua(request))
        return JSONResponse(out, status_code=status)

    async def mcp_registry_auth(request: Request) -> Response:
        if not settings.mcp_registry_auth:
            return PlainTextResponse("not found", status_code=404)
        return PlainTextResponse(settings.mcp_registry_auth + "\n")

    async def mcp_manifest(request: Request) -> Response:
        return JSONResponse(mcp.manifest(settings, VERSION))

    def discovery_doc(request: Request, doc: dict, media_type: str) -> Response:
        """A public discovery file with the CORS, caching and ETag headers the MCP discovery spec asks for."""
        body = json.dumps(doc, indent=1).encode()
        etag = f'"{hashlib.sha256(body).hexdigest()[:16]}"'
        headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET",
                   "Access-Control-Allow-Headers": "Content-Type, If-None-Match",
                   "Access-Control-Expose-Headers": "ETag", "Cache-Control": "public, max-age=3600", "ETag": etag}
        seen = [t.strip().removeprefix("W/") for t in request.headers.get("if-none-match", "").split(",")]
        if etag in seen or "*" in seen:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type=media_type, headers=headers)

    async def mcp_server_card(request: Request) -> Response:
        return discovery_doc(request, mcp.server_card(settings, VERSION), mcp.CARD_MEDIA_TYPE)

    async def ai_catalog(request: Request) -> Response:
        return discovery_doc(request, mcp.ai_catalog(settings), mcp.CATALOG_MEDIA_TYPE)

    async def advertise_page(request: Request) -> Response:
        return HTMLResponse(pages.advertise_page(settings, ads.PLACEMENTS.values()))

    async def _form(request: Request) -> dict:
        raw = (await request.body())[:20_000].decode("utf-8", "replace")
        return {k: v[0].strip() for k, v in parse_qs(raw, keep_blank_values=True).items()}

    async def advertise_submit(request: Request) -> Response:
        f = await _form(request)
        action = f.get("action", "quote")
        if action not in ("quote", "preview", "book", "trial"):
            action = "quote"
        body = {"placement_id": f.get("placement_id", ""), "quantity": f.get("quantity", "0")}
        ua = _ua(request)
        if action == "quote":
            status, out = do_quote(body, ua, "web")
        else:
            body.update({"creative": {k: f.get(k, "") for k in ("advertiser", "headline", "body", "url")},
                         "contact": f.get("contact", ""), "dry_run": action == "preview",
                         "trial": action == "trial"})
            status, out = do_book(body, ua, "web")
        result = pages.advertise_result(settings, action, status, out, f)
        keep = {k: f.get(k, "") for k in ("placement_id", "quantity", "advertiser", "headline", "body", "url",
                                          "contact")}
        return HTMLResponse(pages.advertise_page(settings, ads.PLACEMENTS.values(), result, keep),
                            status_code=200 if status in (200, 201, 402) else 400)

    async def advertise_pay(request: Request) -> Response:
        f = await _form(request)
        status, out = await do_pay(f.get("booking_id", ""), f.get("token", ""), f.get("tx_hash", ""))
        return HTMLResponse(pages.advertise_paid(settings, status, out), status_code=200 if status == 200 else 400)

    async def publishers_page(request: Request) -> Response:
        return HTMLResponse(pages.publishers_page(settings))

    async def publishers_submit(request: Request) -> Response:
        f = await _form(request)
        entry, problems = publishers.check_interest(f)
        if not problems:
            store.record_publisher_interest(entry, _ua(request))
            # Railway's logs are private to the project; this line is how the channel learns of a sign-up.
            logging.getLogger("placard.publishers").warning(
                "PUBLISHER_INTEREST %s", json.dumps({**{k: entry[k] for k in ("server_url", "email", "volume", "note")},
                                                    "test": publishers.is_own_test(entry)}))
        keep = {k: entry[k] for k in ("server_url", "email", "volume", "note")} if problems else {}
        return HTMLResponse(pages.publishers_page(settings, pages.publishers_result(problems), keep),
                            status_code=400 if problems else 200)

    async def live_ads(request: Request) -> Response:
        """Every ad that can serve right now, public so anyone can check them. `ours` marks the publisher's own."""
        out = []
        for pid in ads.PLACEMENTS:
            for b in store.active_bookings(pid, include_trials=True):
                if is_blocked(b):
                    continue
                out.append({"booking_id": b["id"], "ours": bool(b.get("test")), "placement": pid,
                            "trial": bool(b.get("trial")),
                            "since": b.get("activated_at"), **{k: b["creative"].get(k, "") for k in
                                                               ("advertiser", "headline", "body", "url")}})
        fields = ("advertiser", "headline", "body", "url")
        return JSONResponse({"ads": out, "house_ads": [{"id": h["id"], "ours": True, **{k: h[k] for k in fields}}
                                                       for h in house],
                             "report_a_problem": settings.contact_email,
                             "note": "Every ad that can serve now. ours: true marks Overtad's own; house_ads run only "
                                     "where nothing is booked. Ads are checked against the policy in /llms.txt "
                                     "when booked, and pulled if they break it."})

    async def test_ad(request: Request) -> Response:
        placement = request.query_params.get("placement", "sponsored-result")
        if placement not in ads.PLACEMENTS:
            return JSONResponse({"error": f"placement must be one of {list(ads.PLACEMENTS)}"}, status_code=400)
        store.record_request("publisher-test-ad", _key(request), _ua(request))
        h = next(x for x in house if x["id"] == "house-spec")
        ad = ads.render_ad(h["id"], h, placement, f"{settings.base_url}/r/{h['id']}", "im_TEST",
                           settings.base_url, house=True)
        return JSONResponse({"test": True, "sponsored": ad,
                             "mcp_content_block": {"type": "text", "text": f"[{ad['label']} · {ad['advertiser']}] "
                                                   f"{ad['headline']}. {ad['url']}\n{ad['disclosure']}",
                                                   "annotations": {"audience": ["user"], "priority": 0.1}},
                             "note": "A test ad from Overtad itself: never billed and never counted as paid. "
                                     "Overtad does not pay publishers yet.",
                             "guide": f"{settings.base_url}/publishers"})

    def _icon(data: bytes | str, media: str) -> Response:
        return _cached(Response(data, media_type=media), 86400)

    async def favicon_ico(request: Request) -> Response:
        return _icon(publishers.ICON_32, "image/png")

    async def favicon_svg(request: Request) -> Response:
        return _icon(publishers.ICON_SVG, "image/svg+xml")

    async def touch_icon(request: Request) -> Response:
        return _icon(publishers.ICON_180, "image/png")

    async def calendar(request: Request) -> Response:
        kind = request.query_params.get("kind") or None
        if kind and kind not in events.KINDS:
            return PlainTextResponse(f"kind must be one of {events.KINDS}", status_code=400)
        store.record_request("calendar.ics", _key(request), _ua(request))
        items = events.upcoming(_now_et().date(), None, kind)
        return _cached(Response(pages.calendar_ics(settings, items, _today()), media_type="text/calendar"), 3600)

    mcp_tools = mcp.Tools(settings=settings, version=VERSION, events_body=events_body,
                          rate_card=lambda: pages.rate_card(settings, store.audience()), do_quote=do_quote, do_book=do_book,
                          do_booking=do_booking, do_pay=do_pay, record_request=store.record_request,
                          latest_body=latest_body)

    async def stats(request: Request) -> Response:
        return JSONResponse(store.public_stats())

    async def stats_daily(request: Request) -> Response:
        try:
            days = int(request.query_params.get("days", "30"))
        except ValueError:
            days = 30
        return JSONResponse({"days": store.public_daily(max(1, min(days, 90))),
                             "note": "Aggregate counts only. Agent classes come from User-Agent strings."})

    # -- admin ---------------------------------------------------------------------------------
    async def admin_metrics(request: Request) -> Response:
        if not is_admin(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            days = int(request.query_params.get("days", "14"))
        except ValueError:
            days = 14
        return JSONResponse({
            "totals": store.public_stats(),
            "days": store.daily_metrics(max(1, min(days, 90))),
            "price_multiplier": settings.price_multiplier,
            "bookings": [
                {k: v for k, v in b.items() if k not in ("token", "contact")} for b in store.bookings.values()
            ],
            "publisher_interest": store.publisher_interest(),
        })

    async def admin_activate(request: Request) -> Response:
        if not is_admin(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await _json(request) or {}
        b = store.activate_booking(request.path_params["booking_id"], str(body.get("payment_ref", ""))[:200])
        if not b:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse({"booking_id": b["id"], "status": b["status"]})

    routes = [
        Route("/", home),
        Route("/health", health),
        Route("/events", events_index),
        Route("/events/{event_id}", event_detail),
        Route("/releases/{code}", release_detail),
        Route("/this-week", this_week),
        Route("/fomc-minutes", fomc_minutes),
        Route("/robots.txt", robots),
        Route("/sitemap.xml", sitemap),
        Route("/feed.json", feed_json),
        Route("/llms-full.txt", llms_full),
        Route("/llms.txt", llms_txt),
        Route("/.well-known/agent-ads.json", rate_card),
        Route("/openapi.json", openapi),
        Route(f"{API}/events", feed_events),
        Route(f"{API}/latest", latest_endpoint),
        Route(f"{API}/tools", tools_directory),
        Route(f"{API}/placements", placements),
        Route(f"{API}/quote", quote, methods=["POST"]),
        Route(f"{API}/bookings", book, methods=["POST"]),
        Route(f"{API}/bookings/{{booking_id}}", booking_delivery),
        Route(f"{API}/bookings/{{booking_id}}/payment", submit_payment, methods=["POST"]),
        Route(f"{API}/impressions/{{impression_id}}/rendered", rendered, methods=["POST"]),
        Route(f"{API}/stats", stats),
        Route(f"{API}/stats/daily", stats_daily),
        Route(f"{API}/admin/metrics", admin_metrics),
        Route(f"{API}/admin/bookings/{{booking_id}}/activate", admin_activate, methods=["POST"]),
        Route("/r/{ad_id}", click),
        Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"]),
        Route(mcp.CARD_PATH, mcp_server_card),
        Route("/.well-known/mcp/server-card.json", mcp_server_card),  # older draft path, still requested
        Route("/.well-known/ai-catalog.json", ai_catalog),
        Route("/.well-known/mcp.json", mcp_manifest),
        Route("/.well-known/mcp-registry-auth", mcp_registry_auth),
        Route("/.well-known/mcp/server.json", mcp_manifest),
        Route("/advertise", advertise_page),
        Route("/advertise", advertise_submit, methods=["POST"]),
        Route("/advertise/pay", advertise_pay, methods=["POST"]),
        Route("/calendar.ics", calendar),
        Route("/publishers", publishers_page),
        Route("/publishers", publishers_submit, methods=["POST"]),
        Route(f"{API}/ads/test", test_ad),
        Route(f"{API}/ads/live", live_ads),
        Route("/favicon.ico", favicon_ico),
        Route("/favicon.svg", favicon_svg),
        Route("/apple-touch-icon.png", touch_icon),
        Route("/apple-touch-icon-precomposed.png", touch_icon),
        *rfh_site.routes(settings, rfh_provider),
    ]
    middleware = [Middleware(CallerMiddleware), Middleware(PageViewMiddleware, store=store),
                  Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                             allow_headers=["*"])]
    app = Starlette(routes=routes, middleware=middleware)
    app.state.store = store
    app.state.settings = settings
    app.state.rfh = rfh_provider
    return app


app = create_app()
