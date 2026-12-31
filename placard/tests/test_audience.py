"""The rate card's audience block: real counts from the last 7 days, crawlers named, nothing promised."""
import time

from placard.ads import PLACEMENTS
from placard.store import Store, audience_kind
from test_app import make

AD = {"advertiser": "Tidewater Data", "headline": "Intraday rates data", "body": "", "url": "https://tidewater.example.org"}


def card(c):
    return c.get("/.well-known/agent-ads.json", headers={"User-Agent": "overtad-daily-loop"}).json()


def mcp_card(c):
    return c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                "params": {"name": "get_ad_rate_card", "arguments": {}}}).json()["result"]["structuredContent"]


def test_empty_site_gives_zeroes():
    c, _ = make()
    a = card(c)["audience"]
    assert a["days"] == 7 and set(a["impressions"]) == set(PLACEMENTS)
    assert all(v == {"total": 0, "by_kind": {}, "by_agent": {}} for v in a["impressions"].values())
    assert a["publisher_ads"]["impressions"] == 0 and a["publisher_ads"]["click_rate"] is None
    assert "not a promise" in a["note"] and "User-Agent" in a["note"] and "Crawlers are included" in a["note"]


def test_counts_leave_out_repeats_and_older_showings():
    s = Store()
    def show(ua, key):
        s.record_impression("house-advertise", None, "sponsored-result", key, ua, "events")
    show("ClaudeBot/1.0", "a")
    show("ClaudeBot/1.0", "a")  # same caller, same minute
    show("Claude-User/1.0", "b")
    show("Mozilla/5.0", "c")
    show("ClaudeBot/1.0", "old")
    s.events[-1]["ts"] = time.time() - 8 * 86400
    got = s.audience()["impressions"]["sponsored-result"]
    assert got["total"] == 3
    assert got["by_agent"] == {"anthropic-crawler": 1, "anthropic-agent": 1, "browser": 1}
    assert got["by_kind"] == {"crawlers": 1, "ai_agents": 1, "browsers": 1}


def test_crawlers_are_never_called_agents():
    for cls in ("openai-crawler", "openai-search", "anthropic-crawler", "meta", "amazon", "apple", "bytedance",
                "common-crawl", "google-search", "google-ai", "bing-search", "duckduckgo", "other-bot"):
        assert audience_kind(cls) == "crawlers"
    assert audience_kind("openai-agent") == "ai_agents" and audience_kind("other") == "unknown"


def test_clicks_on_booked_ads_stay_out_of_publisher_ads():
    s = Store()
    b = s.create_booking({"placement_id": "sponsored-result", "quantity": 5, "total_usd": 30.0}, AD, "")
    s.activate_booking(b["id"], "base:0x1")
    for _ in range(2):  # the second is a repeat and loses its booking id
        s.record_impression(b["id"], b["id"], "sponsored-result", "k", "Mozilla/5.0", "events")
    s.record_impression("house-spec", None, "sponsored-result", "k", "Mozilla/5.0", "events")
    s.record_click(b["id"], "Mozilla/5.0")
    s.record_click("house-spec", "Mozilla/5.0")
    own = s.audience()["publisher_ads"]
    assert (own["impressions"], own["clicks"], own["click_rate"]) == (1, 1, 1.0)


def test_mcp_and_web_cards_match():
    c, _ = make()
    c.get("/api/v1/events", headers={"User-Agent": "GPTBot"})
    web, tool = card(c), mcp_card(c)
    for a in (web["audience"], tool["audience"]):
        a.pop("from"), a.pop("to")
    assert web == tool and web["audience"]["impressions"]["sponsored-result"]["by_kind"] == {"crawlers": 1}
