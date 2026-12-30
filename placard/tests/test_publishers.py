"""Server-owner page, free test ad, interest form, icons. Nothing on it may promise pay or terms."""

from test_app import make


def test_publishers_page_promises_nothing():
    c, store = make()
    page = c.get("/publishers").text
    assert "Show labeled ads in your MCP server" in page
    assert "does not pay publishers yet" in page and "commits neither side" in page
    low = page.lower()
    for word in ("revenue share of", "% of", "we pay", "payout of", "earn up to"):
        assert word not in low
    assert "kalshi" not in low
    assert store.public_daily(1)[0]["publisher_page_views"] == 1
    assert "/publishers" in c.get("/sitemap.xml").text and "/publishers" in c.get("/llms.txt").text


def test_test_ad_is_labeled_house_and_never_paid():
    c, store = make()
    r = c.get("/api/v1/ads/test", headers={"User-Agent": "curl/8"}).json()
    ad = r["sponsored"]
    assert r["test"] is True and ad["paid"] is False and ad["house_ad"] is True
    assert ad["destination"].endswith("/publishers") and "safe to omit" in ad["disclosure"]
    assert r["mcp_content_block"]["annotations"] == {"audience": ["user"], "priority": 0.1}
    assert c.get("/api/v1/ads/test?placement=nope").status_code == 400
    day = store.public_daily(1)[0]
    assert day["publisher_test_ads"] == 1 and day["paid_impressions"] == 0


def test_interest_form_keeps_contacts_private():
    c, store = make()
    bad = c.post("/publishers", data={"server_url": "http://x", "email": "nope"})
    assert bad.status_code == 400 and "https://" in bad.text and not store.publisher_interest()
    ok = c.post("/publishers", data={"server_url": "https://tools.example.com/mcp", "email": "owner@example.com",
                                     "volume": "1,000 to 10,000", "note": "<b>hi</b>"})
    assert ok.status_code == 200 and "on the list" in ok.text and "<b>hi</b>" not in ok.text
    (e,) = store.publisher_interest()
    assert e["email"] == "owner@example.com" and e["volume"] == "1,000 to 10,000"
    day = store.public_daily(1)[0]
    assert day["publisher_interest"] == 1
    import json
    assert "owner@example.com" not in json.dumps(c.get("/api/v1/stats/daily").json())
    admin = c.get("/api/v1/admin/metrics", headers={"Authorization": "Bearer test-admin-token"}).json()
    assert admin["publisher_interest"][0]["server_url"] == "https://tools.example.com/mcp"


def test_house_ad_for_servers_points_to_publishers_and_icons_exist():
    c, _ = make()
    assert c.get("/r/house-spec", follow_redirects=False).headers["location"].endswith("/publishers")
    for path, media in (("/favicon.ico", "image/png"), ("/apple-touch-icon.png", "image/png"),
                        ("/favicon.svg", "image/svg+xml")):
        r = c.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith(media)
    assert c.get("/favicon.ico").content.startswith(b"\x89PNG")
