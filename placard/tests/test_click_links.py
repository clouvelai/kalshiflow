"""Click links (/r/{id}) lead somewhere only for ads that were cleared to run."""
from placard.ads import TRIAL_IMPRESSIONS
from test_app import GOOD, auth, make

AD = {"advertiser": "Tidewater Data", "headline": "Intraday rates data for agents", "url": "https://tidewater.example.org"}


def clicks(store):
    return sum(1 for e in store.events if e["type"] == "click")


def test_unpaid_booking_link_is_404_until_activated():
    c, store = make()
    bid = c.post("/api/v1/bookings", json={"placement_id": "sponsored-result", "quantity": 1,
                                           "creative": GOOD}).json()["booking_id"]
    r = c.get(f"/r/{bid}", follow_redirects=False)
    assert r.status_code == 404 and "location" not in r.headers
    assert r.json() == c.get("/r/bk_nosuchad", follow_redirects=False).json()
    assert clicks(store) == 0
    c.post(f"/api/v1/admin/bookings/{bid}/activate", json={"payment_ref": "inv-1"}, headers=auth())
    r = c.get(f"/r/{bid}", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == GOOD["url"]
    assert clicks(store) == 1


def test_finished_trial_link_still_redirects():
    c, store = make()
    bid = c.post("/api/v1/bookings", json={"trial": True, "creative": AD}).json()["booking_id"]
    for n in range(TRIAL_IMPRESSIONS):
        store.record_impression(bid, bid, "sponsored-result", f"k{n}", "Claude-User", "/api/v1/events", trial=True)
    assert c.get("/api/v1/events").json()["sponsored"]["house_ad"] is True  # the trial is used up
    r = c.get(f"/r/{bid}", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == AD["url"]


def test_pulled_ad_link_is_404(tmp_path):
    c, _ = make(tmp_path)
    bid = c.post("/api/v1/bookings", json={"trial": True, "creative": AD}).json()["booking_id"]
    assert c.get(f"/r/{bid}", follow_redirects=False).status_code == 302
    for entry in ("example.org", bid):
        pulled, store = make(tmp_path, blocked=frozenset({entry}))  # same bookings after a redeploy
        before = clicks(store)
        r = pulled.get(f"/r/{bid}", follow_redirects=False)
        assert r.status_code == 404 and "location" not in r.headers
        assert clicks(store) == before
