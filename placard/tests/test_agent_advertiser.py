"""An agent advertising for its owner: free trial, readable results, buy again in one call."""
from test_app import make

AD = {"advertiser": "Tidewater Data", "headline": "Intraday rates data for agents", "url": "https://tidewater.example.org"}


def test_trial_is_free_live_labeled_and_one_per_site():
    c, store = make()
    r = c.post("/api/v1/bookings", json={"trial": True, "creative": AD})
    assert r.status_code == 201
    out = r.json()
    assert out["status"] == "active" and out["total_usd"] == 0 and out["trial"] is True
    ad = c.get("/api/v1/events").json()["sponsored"]
    assert ad["advertiser"] == "Tidewater Data" and ad["paid"] is False and ad["trial"] is True
    assert ad["label"] == "Sponsored (free trial)" and "nobody paid" in ad["disclosure"]
    again = c.post("/api/v1/bookings", json={"trial": True, "creative": {**AD, "headline": "Other"}})
    assert again.status_code == 409
    day = store.public_daily(1)[0]
    assert day["trial_bookings"] == 1 and day["bookings"] == 0 and day["activations"] == 0
    assert day["paid_impressions"] == 0 and day["trial_impressions"] == 1 and day["revenue_usd"] == 0
    assert c.get("/api/v1/stats").json()["paid_ads_served"] == 0


def test_paid_ads_serve_before_trials_and_trials_before_house_ads():
    c, store = make()
    c.post("/api/v1/bookings", json={"trial": True, "creative": AD})
    q = {"placement_id": "sponsored-result", "quantity": 2, "total_usd": 12.0}
    b = store.create_booking(q, {"advertiser": "Paid Co", "headline": "Paid", "body": "", "url": "https://p.example.org"}, "")
    store.activate_booking(b["id"], "base:0xabc")
    assert all(c.get("/api/v1/events").json()["sponsored"]["advertiser"] == "Paid Co" for _ in range(5))


def test_results_read_like_a_report_and_rebuy_is_one_call():
    c, store = make()
    out = c.post("/api/v1/bookings", json={"trial": True, "creative": AD}).json()
    ad = c.get("/api/v1/events").json()["sponsored"]
    c.get(f"/r/{ad['ad_id']}")
    rep = c.get(out["delivery_url"].replace("https://placard.test", "")).json()
    assert rep["served_impressions"] == 1 and rep["clicks"] == 1 and rep["remaining_impressions"] == 199
    assert "Tidewater Data" in rep["summary"] and "clicked 1 times" in rep["summary"]
    nxt = rep["buy_again"]
    assert nxt["tool"] == "book_ad" and nxt["arguments"]["from_booking"] == out["booking_id"]
    again = c.post("/api/v1/bookings", json={**nxt["arguments"], "from_token": out["booking_token"]})
    assert again.status_code == 402
    new = store.bookings[again.json()["booking_id"]]
    assert new["creative"]["headline"] == AD["headline"] and new["from_booking"] == out["booking_id"]
    assert store.public_daily(1)[0]["repeat_bookings"] == 1
    bad = c.post("/api/v1/bookings", json={**nxt["arguments"], "from_token": "wrong"})
    assert bad.status_code == 404


def test_own_site_trial_is_a_test_and_never_counted():
    c, store = make()
    r = c.post("/api/v1/bookings", json={"trial": True, "creative": {**AD, "url": "https://overtad.com/advertise"}})
    assert r.status_code == 201 and r.json()["test"] is True
    assert store.public_daily(1)[0]["trial_bookings"] == 0


def test_trial_over_mcp_and_from_the_web_form():
    c, store = make()
    res = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "book_ad", "arguments": {"trial": True, "creative": AD}}},
                 headers={"Accept": "application/json, text/event-stream"}).json()["result"]
    assert res["isError"] is False and res["structuredContent"]["trial"] is True
    page = c.post("/advertise", data={"action": "trial", "advertiser": "Web Co", "headline": "Hello agents",
                                      "url": "https://web.example.org"})
    assert page.status_code == 200 and "free trial is live" in page.text
    assert "free_trial" in c.get("/.well-known/agent-ads.json").json()


def test_own_site_trial_impressions_are_not_counted():
    c, store = make()
    c.post("/api/v1/bookings", json={"trial": True, "creative": {**AD, "url": "https://overtad.com/advertise"}})
    assert c.get("/api/v1/events").json()["sponsored"]["trial"] is True
    assert store.public_daily(1)[0]["trial_impressions"] == 0
