"""Daily measurement for the Overtad loop. Standard library only; reads public URLs, never the admin API.

Usage:
    python3 ops/check_site.py --base https://overtad.com --out ops/metrics

Writes ops/metrics/YYYY-MM-DD.json and prints a short Markdown summary. Requests identify themselves
as "overtad-daily-loop", which the site excludes from its own counts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from xml.etree import ElementTree

UA = "overtad-daily-loop/1.0 (+https://overtad.com/llms.txt)"
LD_RE = re.compile(r'<script type="application/ld\+json">(.*?)</script>', re.S)


def fetch(url: str) -> tuple[int, str, float]:
    start = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", "replace")
            return resp.status, body, round((time.monotonic() - start) * 1000)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace"), round((time.monotonic() - start) * 1000)
    except (urllib.error.URLError, TimeoutError) as exc:
        return 0, str(exc), round((time.monotonic() - start) * 1000)


def jsonld_types(html: str) -> list[str]:
    types: list[str] = []
    for block in LD_RE.findall(html):
        try:
            data = json.loads(block)
        except ValueError:
            types.append("INVALID")
            continue
        for node in data.get("@graph", [data]):
            types.append(node.get("@type", "?"))
    return types


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://overtad.com")
    ap.add_argument("--out", default="ops/metrics")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    failures: list[str] = []
    checks: dict[str, dict] = {}

    def check(name: str, path: str, expect: int = 200) -> str:
        status, body, ms = fetch(base + path)
        checks[name] = {"path": path, "status": status, "ms": ms}
        if status != expect:
            failures.append(f"{path} returned {status}")
        return body

    home = check("home", "/")
    checks["home"]["jsonld"] = jsonld_types(home)
    checks["home"]["canonical"] = f'rel="canonical" href="{base}/"' in home
    if "Service" not in checks["home"]["jsonld"]:
        failures.append("home page lacks Service JSON-LD")
    if "kalshi" in home.lower():
        failures.append("home page mentions Kalshi")

    events_html = check("events_page", "/events")
    checks["events_page"]["jsonld"] = jsonld_types(events_html)

    robots = check("robots", "/robots.txt")
    if "Sitemap:" not in robots or re.search(r"(?m)^Disallow:\s*/\s*$", robots):
        failures.append("robots.txt missing Sitemap or blocks the whole site")

    sitemap = check("sitemap", "/sitemap.xml")
    urls: list[str] = []
    try:
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        urls = [u.text or "" for u in ElementTree.fromstring(sitemap).findall("s:url/s:loc", ns)]
    except ElementTree.ParseError:
        failures.append("sitemap.xml does not parse")
    checks["sitemap"]["urls"] = len(urls)
    event_urls = [u for u in urls if "/events/" in u]
    if event_urls:
        status, body, ms = fetch(event_urls[0])
        checks["event_page"] = {"url": event_urls[0], "status": status, "ms": ms, "jsonld": jsonld_types(body)}
        if "Event" not in checks["event_page"]["jsonld"]:
            failures.append("event page lacks Event JSON-LD")

    release_html = check("release_page", "/releases/cpi")
    checks["release_page"]["jsonld"] = sorted(set(jsonld_types(release_html)))
    if not {"FAQPage", "Event"} <= set(checks["release_page"]["jsonld"]):
        failures.append("release page lacks FAQPage or Event JSON-LD")

    for name, path in [("llms", "/llms.txt"), ("llms_full", "/llms-full.txt"), ("openapi", "/openapi.json")]:
        check(name, path)

    card_body = check("rate_card", "/.well-known/agent-ads.json")
    try:
        card = json.loads(card_body)
        checks["rate_card"]["payments_open"] = card.get("buying", {}).get("payments_open")
        checks["rate_card"]["prices"] = {p["id"]: p["price_usd"] for p in card.get("placements", [])}
    except (ValueError, KeyError):
        failures.append("rate card is not valid JSON")

    feed_body = check("events_api", "/api/v1/events?limit=50")
    upcoming: list[dict] = []
    try:
        feed = json.loads(feed_body)
        upcoming = feed.get("data", [])
        ad = feed.get("sponsored") or {}
        if not all(k in ad for k in ("paid", "label", "advertiser", "disclosure")):
            failures.append("events feed ad is missing a disclosure field")
    except ValueError:
        failures.append("events feed is not valid JSON")
    checks["events_api"]["upcoming"] = len(upcoming)
    if upcoming:
        last = upcoming[-1]["date"]
        checks["events_api"]["last_event"] = last
        if (date.fromisoformat(last) - date.today()).days < 60:
            failures.append(f"events calendar runs out on {last}; refresh it from the official schedules")
    else:
        failures.append("events feed has no upcoming events")

    try:
        totals = json.loads(check("stats", "/api/v1/stats"))
    except ValueError:
        totals = {}
    try:
        daily = json.loads(check("stats_daily", "/api/v1/stats/daily?days=30")).get("days", [])
    except ValueError:
        daily = []
        failures.append("daily stats are not valid JSON")

    snapshot = {
        "taken_at": datetime.now(timezone.utc).isoformat(),
        "base": base,
        "totals": totals,
        "daily": daily,
        "checks": checks,
        "failures": failures,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{date.today().isoformat()}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(snapshot, fh, indent=2, sort_keys=True)
        fh.write("\n")

    y = daily[-2] if len(daily) >= 2 else (daily[-1] if daily else {})
    print(f"Snapshot: {path}")
    print(f"- Totals: {totals}")
    if y:
        print(f"- Day {y.get('day')}: {y.get('page_views', 0)} page views ({y.get('ai_page_views', 0)} from AI "
              f"crawlers/agents), {y.get('requests', 0)} feed requests, fill {y.get('fill_rate', 0)}, "
              f"quotes {y.get('quotes', 0)}, bookings {y.get('bookings', 0)}, revenue ${y.get('revenue_usd', 0)}")
    print(f"- Failures: {failures or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
