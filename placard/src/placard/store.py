"""In-memory state with an optional append-only JSONL log, replayed on start.

Every record that matters for revenue (quotes, bookings, activations, impressions, renders,
clicks) is an event. Metrics are computed from events, so the daily loop reads one source of truth.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from .ads import PLACEMENTS
from .events import RELEASES
from .mcp import TOOL_NAMES


def _now() -> float:
    return time.time()


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


# Order matters: specific crawler and agent names before generic ones.
_AGENT_PATTERNS = [
    ("overtad-daily-loop", "self"),
    ("gptbot", "openai-crawler"),
    ("oai-searchbot", "openai-search"),
    ("chatgpt-user", "openai-agent"),
    ("claudebot", "anthropic-crawler"),
    ("claude-searchbot", "anthropic-search"),
    ("claude-user", "anthropic-agent"),
    ("perplexitybot", "perplexity-crawler"),
    ("perplexity-user", "perplexity-agent"),
    ("google-extended", "google-ai"),
    ("googlebot", "google-search"),
    ("bingbot", "bing-search"),
    ("applebot", "apple"),
    ("ccbot", "common-crawl"),
    ("amazonbot", "amazon"),
    ("meta-externalagent", "meta"),
    ("bytespider", "bytedance"),
    ("duckassistbot", "duckduckgo"),
    ("claude", "anthropic-agent"),
    ("anthropic", "anthropic-agent"),
    ("openai", "openai-agent"),
    ("gpt", "openai-agent"),
    ("gemini", "google-ai"),
    ("perplexity", "perplexity-agent"),
    ("mcp", "mcp-client"),
    ("python", "script"),
    ("curl", "script"),
    ("node", "script"),
    ("httpx", "script"),
    ("go-http-client", "script"),
    ("bot", "other-bot"),
    ("spider", "other-bot"),
    ("crawl", "other-bot"),
    ("mozilla", "browser"),
]

AI_CLASSES = {c for _, c in _AGENT_PATTERNS if c.split("-")[0] in
              {"openai", "anthropic", "perplexity", "google", "meta", "amazon", "apple", "bytedance",
               "duckduckgo", "common", "mcp"} and c != "google-search"}


def agent_class(user_agent: str) -> str:
    ua = (user_agent or "").lower()
    for needle, name in _AGENT_PATTERNS:
        if needle in ua:
            return name
    return "other"


def audience_kind(cls: str) -> str:
    """Plain grouping of an agent class, so a crawler is never mistaken for an agent acting for someone."""
    if cls in ("openai-agent", "anthropic-agent", "perplexity-agent", "mcp-client"):
        return "ai_agents"
    if cls == "browser":
        return "browsers"
    if cls == "script":
        return "scripts"
    return "unknown" if cls == "other" else "crawlers"


def path_group(path: str) -> str:
    if path.startswith("/events/"):
        return "/events/:id"
    if path.startswith("/releases/") and path.removeprefix("/releases/") not in RELEASES:
        return "/releases/:unknown"
    return path


def endpoint_group(endpoint: str) -> str:
    """MCP callers choose the tool name they send, so names we don't offer are counted together, never shown."""
    if endpoint.startswith("mcp:") and endpoint[4:] not in TOOL_NAMES | {"initialize"}:
        return "mcp:unknown_tool"
    return endpoint


class Store:
    def __init__(self, data_dir: str = "") -> None:
        self.bookings: dict[str, dict] = {}
        self.impressions: dict[str, dict] = {}
        self.events: list[dict] = []
        self._dedupe: dict[tuple, float] = {}
        self._path = os.path.join(data_dir, "events.jsonl") if data_dir else ""
        if self._path:
            os.makedirs(data_dir, exist_ok=True)
            self._replay()

    # -- persistence ---------------------------------------------------------------------------
    def _replay(self) -> None:
        if not os.path.exists(self._path):
            return
        with open(self._path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._apply(json.loads(line))
                except (ValueError, KeyError):
                    continue

    def _record(self, event: dict) -> dict:
        self._apply(event)
        if self._path:
            with open(self._path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, separators=(",", ":")) + "\n")
        return event

    def _apply(self, e: dict) -> None:
        self.events.append(e)
        kind = e["type"]
        if kind == "booking_created":
            self.bookings[e["booking"]["id"]] = dict(e["booking"])
        elif kind == "booking_activated":
            b = self.bookings.get(e["booking_id"])
            if b:
                b["status"] = "active"
                b["activated_at"] = e["ts"]
                b["payment_ref"] = e.get("payment_ref", "")
        elif kind == "impression":
            self.impressions[e["impression_id"]] = e
            b = self.bookings.get(e.get("booking_id") or "")
            if b:
                b["served"] = b.get("served", 0) + 1
        elif kind == "rendered":
            imp = self.impressions.get(e["impression_id"])
            if imp:
                imp["rendered"] = True

    # -- writes --------------------------------------------------------------------------------
    def record_request(self, endpoint: str, api_key: str, user_agent: str) -> None:
        if agent_class(user_agent) == "self":
            return
        self._record({
            "type": "request", "ts": _now(), "endpoint": endpoint_group(endpoint),
            "key": _hash_key(api_key), "agent": agent_class(user_agent),
        })

    def record_page_view(self, path: str, user_agent: str) -> None:
        cls = agent_class(user_agent)
        if cls == "self":
            return
        self._record({"type": "page_view", "ts": _now(), "path": path_group(path), "agent": cls})

    def record_quote(self, quote: dict, user_agent: str = "", channel: str = "api") -> None:
        if agent_class(user_agent) == "self":
            return
        self._record({"type": "quote", "ts": _now(), "placement_id": quote["placement_id"],
                      "total_usd": quote["total_usd"], "agent": agent_class(user_agent), "channel": channel})

    def record_failed(self, step: str, reason: str, user_agent: str = "", channel: str = "api") -> None:
        """A buying attempt that did not produce a quote or booking (bad input, rejected creative, dry run).

        These show whether buyers try and get stuck, which plain quote counts can't."""
        if agent_class(user_agent) == "self":
            return
        self._record({"type": "attempt_failed", "ts": _now(), "step": step, "reason": reason[:120],
                      "agent": agent_class(user_agent), "channel": channel})

    def record_not_found(self, path: str, user_agent: str = "") -> None:
        """404s on public paths: what agents and crawlers looked for and didn't find."""
        cls = agent_class(user_agent)
        if cls == "self":
            return
        self._record({"type": "not_found", "ts": _now(), "path": path[:120], "agent": cls})

    def record_publisher_interest(self, entry: dict, user_agent: str = "") -> None:
        """A server owner asked to hear about showing Overtad ads. The contact stays private (admin only)."""
        from .publishers import is_own_test
        self._record({"type": "publisher_interest", "ts": _now(), **entry, "agent": agent_class(user_agent),
                      "test": is_own_test(entry)})

    def publisher_interest(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "publisher_interest"]

    def create_booking(self, quote: dict, creative: dict, contact: str, channel: str = "api",
                       trial: bool = False, test: bool = False, from_booking: str = "", caller: str = "") -> dict:
        booking = {
            "id": "bk_" + secrets.token_hex(6),
            "token": secrets.token_urlsafe(16),
            "placement_id": quote["placement_id"],
            "quantity": quote["quantity"],
            "total_usd": quote["total_usd"],
            "creative": creative,
            "contact": contact,
            "status": "pending_payment",
            "created_at": _now(),
            "served": 0,
            "channel": channel,
            "trial": trial,
            "test": test,
            "from_booking": from_booking,
            "caller": caller,
        }
        self._record({"type": "booking_created", "ts": booking["created_at"], "booking": booking})
        return booking

    def trial_used(self, site: str) -> bool:
        """One free trial per destination site (registrable domain), ever."""
        from .ads import site_of
        return any(b.get("trial") and not b.get("test") and site_of(b["creative"].get("url", "")) == site
                   for b in self.bookings.values())

    def trials_since(self, since: float, caller: str = "") -> int:
        return sum(1 for b in self.bookings.values() if b.get("trial") and not b.get("test")
                   and b["created_at"] >= since and (not caller or b.get("caller") == caller))

    def active_trial_count(self) -> int:
        return sum(1 for b in self.active_bookings("sponsored-result", include_trials=True) if b.get("trial"))

    def tx_used(self, tx_hash: str) -> bool:
        ref = f"base:{tx_hash.lower()}"
        return any(b.get("payment_ref", "").lower() == ref for b in self.bookings.values())

    def activate_booking(self, booking_id: str, payment_ref: str) -> dict | None:
        if booking_id not in self.bookings:
            return None
        self._record({"type": "booking_activated", "ts": _now(), "booking_id": booking_id,
                      "payment_ref": payment_ref})
        return self.bookings[booking_id]

    def record_impression(self, ad_id: str, booking_id: str | None, placement_id: str,
                          api_key: str, user_agent: str, endpoint: str, trial: bool = False) -> str:
        impression_id = "im_" + secrets.token_hex(8)
        if agent_class(user_agent) == "self":
            return impression_id
        key = _hash_key(api_key)
        # One counted impression per key, ad and endpoint per minute; extra calls are served but flagged.
        bucket = (key, ad_id, endpoint, int(_now() // 60))
        duplicate = bucket in self._dedupe
        self._dedupe[bucket] = _now()
        if len(self._dedupe) > 50_000:
            cutoff = _now() - 120
            self._dedupe = {k: v for k, v in self._dedupe.items() if v > cutoff}
        self._record({
            "type": "impression", "ts": _now(), "impression_id": impression_id, "ad_id": ad_id,
            "booking_id": None if duplicate else booking_id, "placement_id": placement_id,
            "key": key, "agent": agent_class(user_agent), "duplicate": duplicate, "trial": trial,
        })
        return impression_id

    def record_rendered(self, impression_id: str) -> bool:
        if impression_id not in self.impressions:
            return False
        if self.impressions[impression_id].get("rendered"):
            return True
        self._record({"type": "rendered", "ts": _now(), "impression_id": impression_id})
        return True

    def record_click(self, ad_id: str, user_agent: str) -> None:
        self._record({"type": "click", "ts": _now(), "ad_id": ad_id, "agent": agent_class(user_agent)})

    # -- reads ---------------------------------------------------------------------------------
    def active_bookings(self, placement_id: str, include_trials: bool = False) -> list[dict]:
        out = []
        for b in self.bookings.values():
            if b["status"] != "active" or b["placement_id"] != placement_id:
                continue
            if b.get("trial") and not include_trials:
                continue
            if b["placement_id"] in ("sponsored-result", "site-card"):
                if b.get("served", 0) >= int(b["quantity"] * 1000):
                    continue
            else:
                days = b["quantity"] * (7 if b["placement_id"] == "sponsored-tool" else 1)
                if _now() > b.get("activated_at", 0) + days * 86400:
                    continue
            out.append(b)
        return out

    def delivery(self, booking_id: str) -> dict:
        b = self.bookings[booking_id]
        imps = [e for e in self.events if e["type"] == "impression" and e.get("booking_id") == booking_id]
        ids = {e["ad_id"] for e in imps} or {booking_id}
        rendered = sum(1 for e in imps if self.impressions.get(e["impression_id"], {}).get("rendered"))
        clicks = sum(1 for e in self.events if e["type"] == "click" and e["ad_id"] in ids)
        by_agent = Counter(e["agent"] for e in imps)
        bought = int(b["quantity"] * 1000) if b["placement_id"] in ("sponsored-result", "site-card") else None
        return {
            "booking_id": booking_id, "status": b["status"], "placement_id": b["placement_id"],
            "quantity": b["quantity"], "total_usd": b["total_usd"], "trial": bool(b.get("trial")),
            "activated_at": b.get("activated_at"),
            "served_impressions": len(imps), "rendered_impressions": rendered, "clicks": clicks,
            "remaining_impressions": max(bought - len(imps), 0) if bought is not None else None,
            "by_agent": dict(by_agent),
        }

    def house_click_rate(self, since: float) -> dict:
        """Clicks per counted impression on the publisher's own ads since a time: the baseline to compare with."""
        # A repeat showing of a booked ad has no booking id either, so ads that belong to a booking are left out.
        house_ids = {e["ad_id"] for e in self.events if e["type"] == "impression" and not e.get("booking_id")
                     and e["ad_id"] not in self.bookings}
        imps = sum(1 for e in self.events if e["type"] == "impression" and e["ts"] >= since
                   and not e.get("booking_id") and not e.get("duplicate"))
        clicks = sum(1 for e in self.events if e["type"] == "click" and e["ts"] >= since and e["ad_id"] in house_ids)
        return {"impressions": imps, "clicks": clicks, "click_rate": round(clicks / imps, 4) if imps else None}

    def audience(self, days: int = 7) -> dict:
        """Who was shown ads lately, by placement: past counts for a buyer to judge by, never a forecast."""
        now = _now()
        since = now - days * 86400
        by_class: dict[str, Counter] = {pid: Counter() for pid in PLACEMENTS}
        for e in self.events:
            if e["type"] == "impression" and e["ts"] >= since and not e.get("duplicate") \
                    and e["placement_id"] in by_class:
                by_class[e["placement_id"]][e.get("agent", "other")] += 1

        def kinds(counts: Counter) -> dict:
            out: Counter = Counter()
            for cls, n in counts.items():
                out[audience_kind(cls)] += n
            return dict(out.most_common())

        return {
            "days": days,
            "from": datetime.fromtimestamp(since, tz=timezone.utc).isoformat(timespec="seconds"),
            "to": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds"),
            "impressions": {pid: {"total": sum(c.values()), "by_kind": kinds(c), "by_agent": dict(c.most_common())}
                            for pid, c in by_class.items()},
            "publisher_ads": {"what": "Overtad's own ads over the same days, all placements", **self.house_click_rate(since)},
            "note": "Counts of ads already shown, most of them Overtad's own; not a promise of future volume or "
                    "results. Classes come from the User-Agent each caller sends, which nobody verifies. Crawlers "
                    "are included, and so are some of Overtad's own checks of the site. A caller that says it is a "
                    "browser may be a program, and crawlers follow ad links too, so clicks are not all from people. "
                    "Repeat calls within a minute are counted once.",
        }

    def public_stats(self) -> dict:
        reqs = [e for e in self.events if e["type"] == "request"]
        imps = [e for e in self.events if e["type"] == "impression" and not e.get("duplicate")]
        paid = [e for e in imps if e.get("booking_id") and not e.get("trial")
                and not self.bookings.get(e["booking_id"], {}).get("test")]
        revenue = sum(b["total_usd"] for b in self.bookings.values() if b["status"] == "active" and not b.get("test"))
        return {
            "agent_requests": len(reqs),
            "distinct_agents": len({e["key"] for e in reqs}),
            "ads_served": len(imps),
            "paid_ads_served": len(paid),
            "fill_rate": round(len(paid) / len(imps), 4) if imps else 0.0,
            "active_bookings": sum(1 for b in self.bookings.values() if b["status"] == "active"
                                   and not b.get("trial") and not b.get("test")),
            "booked_revenue_usd": round(revenue, 2),
        }

    def public_daily(self, days: int = 30) -> list[dict]:
        """Aggregate-only daily numbers, safe to publish: counts and classes, no keys or bookings."""
        private = {"distinct_keys"}
        return [{k: v for k, v in row.items() if k not in private} for row in self.daily_metrics(days)]

    def daily_metrics(self, days: int = 14) -> list[dict]:
        rows: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "requests": 0, "keys": set(), "agents": Counter(), "impressions": 0, "paid_impressions": 0,
            "duplicates": 0, "rendered": 0, "clicks": 0, "quotes": 0, "bookings": 0,
            "activations": 0, "revenue_usd": 0.0, "page_views": 0, "views_by_agent": Counter(),
            "views_by_path": Counter(), "clicks_by_agent": Counter(), "impressions_by_agent": Counter(),
            "failed": Counter(), "not_found": Counter(), "mcp_requests": 0, "quotes_by_channel": Counter(),
            "publisher_interest": 0, "publisher_page_views": 0, "publisher_test_ads": 0,
            "mcp_calls": Counter(), "trial_bookings": 0, "trial_impressions": 0, "repeat_bookings": 0,
        })
        for e in self.events:
            r = rows[_day(e["ts"])]
            t = e["type"]
            if t == "request":
                r["requests"] += 1
                r["keys"].add(e["key"])
                r["agents"][e["agent"]] += 1
                endpoint = endpoint_group(str(e.get("endpoint", "")))
                if endpoint.startswith("mcp"):
                    r["mcp_requests"] += 1
                    r["mcp_calls"][endpoint.removeprefix("mcp:")] += 1
                if endpoint == "publisher-test-ad":
                    r["publisher_test_ads"] += 1
            elif t == "impression":
                if e.get("duplicate"):
                    r["duplicates"] += 1
                else:
                    r["impressions"] += 1
                    r["impressions_by_agent"][e.get("agent", "other")] += 1
                    if e.get("booking_id") and e.get("trial"):
                        if not self.bookings.get(e["booking_id"], {}).get("test"):
                            r["trial_impressions"] += 1
                    elif e.get("booking_id") and not self.bookings.get(e["booking_id"], {}).get("test"):
                        r["paid_impressions"] += 1
            elif t == "page_view":
                r["page_views"] += 1
                r["views_by_agent"][e["agent"]] += 1
                r["views_by_path"][e["path"]] += 1
                if e["path"] == "/publishers":
                    r["publisher_page_views"] += 1
            elif t == "rendered":
                r["rendered"] += 1
            elif t == "click":
                r["clicks"] += 1
                r["clicks_by_agent"][e.get("agent", "other")] += 1
            elif t == "quote":
                r["quotes"] += 1
                r["quotes_by_channel"][e.get("channel", "api")] += 1
            elif t == "attempt_failed":
                r["failed"][f"{e.get('step')}: {e.get('reason')}"] += 1
            elif t == "publisher_interest":
                if not e.get("test"):
                    r["publisher_interest"] += 1
            elif t == "not_found":
                r["not_found"][e["path"]] += 1
            elif t == "booking_created":
                bk = e["booking"]
                if bk.get("test"):
                    pass  # our own checks of the buying path; never counted
                elif bk.get("trial"):
                    r["trial_bookings"] += 1
                else:
                    r["bookings"] += 1
                    if bk.get("from_booking"):
                        r["repeat_bookings"] += 1
            elif t == "booking_activated":
                b = self.bookings.get(e["booking_id"])
                if b and (b.get("trial") or b.get("test")):
                    continue
                r["activations"] += 1
                if b:
                    r["revenue_usd"] += b["total_usd"]
        out = []
        for day in sorted(rows)[-days:]:
            r = rows[day]
            out.append({
                "day": day,
                "requests": r["requests"],
                "distinct_keys": len(r["keys"]),
                "requests_by_agent": dict(r["agents"]),
                "impressions": r["impressions"],
                "paid_impressions": r["paid_impressions"],
                "fill_rate": round(r["paid_impressions"] / r["impressions"], 4) if r["impressions"] else 0.0,
                "duplicate_impressions": r["duplicates"],
                "rendered": r["rendered"],
                "clicks": r["clicks"],
                "clicks_by_agent": dict(r["clicks_by_agent"]),
                # Clicks whose user agent looks like a person's browser; crawlers following links are not buyers.
                "browser_clicks": r["clicks_by_agent"].get("browser", 0),
                "impressions_by_agent": dict(r["impressions_by_agent"]),
                "mcp_requests": r["mcp_requests"],
                # Server owners: views of /publishers, test ads fetched, and interest left (counts only).
                "publisher_page_views": r["publisher_page_views"],
                "publisher_test_ads": r["publisher_test_ads"],
                "publisher_interest": r["publisher_interest"],
                # Advertisers trying a free first ad, its delivery, and bookings that reuse an earlier ad.
                "trial_bookings": r["trial_bookings"],
                "trial_impressions": r["trial_impressions"],
                "repeat_bookings": r["repeat_bookings"],
                # Which tools were called; "initialize" is a client connecting, which directory checks do too.
                "mcp_calls": dict(r["mcp_calls"].most_common(15)),
                "quotes_by_channel": dict(r["quotes_by_channel"]),
                "incomplete_attempts": dict(r["failed"].most_common(10)),
                "not_found": dict(r["not_found"].most_common(15)),
                "ctr": round(r["clicks"] / r["impressions"], 4) if r["impressions"] else 0.0,
                "quotes": r["quotes"],
                "bookings": r["bookings"],
                "quote_to_booking": round(r["bookings"] / r["quotes"], 4) if r["quotes"] else 0.0,
                "activations": r["activations"],
                "revenue_usd": round(r["revenue_usd"], 2),
                "revenue_per_1k_requests": round(1000 * r["revenue_usd"] / r["requests"], 2)
                if r["requests"] else 0.0,
                "page_views": r["page_views"],
                "page_views_by_agent": dict(r["views_by_agent"]),
                "page_views_by_path": dict(r["views_by_path"]),
                "ai_page_views": sum(v for k, v in r["views_by_agent"].items() if k in AI_CLASSES),
            })
        return out


def _hash_key(api_key: str) -> str:
    return hashlib.sha256((api_key or "anonymous").encode()).hexdigest()[:16]
