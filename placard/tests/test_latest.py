"""Latest BLS figures: parsing, the summaries, caching, failure handling, and where they show."""

import json

from placard import latest
from test_app import make


def series(sid, values):
    """values: {(year, month): value}; BLS lists newest first."""
    data = [{"year": str(y), "period": f"M{m:02d}", "periodName": latest.MONTHS[m - 1], "value": str(v),
             "footnotes": [{}]} for (y, m), v in sorted(values.items(), reverse=True)]
    return {"seriesID": sid, "data": data}


def payload():
    return {"status": "REQUEST_SUCCEEDED", "Results": {"series": [
        series("CUSR0000SA0", {(2026, 10): 320.0, (2026, 11): 321.0}),
        series("CUUR0000SA0", {(2025, 11): 312.0, (2026, 11): 320.4, (2026, 10): 320.1}),
        series("CUUR0000SA0L1E", {(2025, 11): 320.0, (2026, 11): 329.6}),
        series("LNS14000000", {(2026, 10): 4.4, (2026, 11): 4.5}),
        series("CES0000000001", {(2026, 10): 159_900, (2026, 11): 159_964}),
        series("JTS000000000000000JOL", {(2026, 10): 7_150, (2026, 9): 7_300}),
        series("WPSFD4", {(2026, 10): 150.0, (2026, 11): 150.3}),
        series("WPUFD4", {(2025, 11): 146.0, (2026, 11): 150.0, (2026, 10): 149.9}),
        {"seriesID": "XX", "data": [{"year": "2026", "period": "M11", "value": "-"}]},
    ]}}


def test_summaries_from_official_series():
    s = latest.summarize(payload())
    assert s["cpi"]["reference_period"] == "November 2026"
    assert s["cpi"]["change_from_prior_month_pct"] == 0.3
    assert s["cpi"]["change_from_year_earlier_pct"] == 2.7
    assert s["cpi"]["core_change_from_year_earlier_pct"] == 3.0
    assert s["cpi"]["summary"] == ("The latest CPI, for November 2026, showed consumer prices +0.3% from the month "
                                   "before (seasonally adjusted) and +2.7% from a year earlier; prices excluding "
                                   "food and energy were +3.0% from a year earlier.")
    assert s["empsit"]["unemployment_rate_pct"] == 4.5 and s["empsit"]["nonfarm_payrolls_change_thousands"] == 64
    assert "up 64 thousand" in s["empsit"]["summary"]
    assert s["jolts"]["reference_period"] == "October 2026" and "7.15 million" in s["jolts"]["summary"]
    assert s["ppi"]["change_from_prior_month_pct"] == 0.2 and s["ppi"]["change_from_year_earlier_pct"] == 2.7
    assert all(v["source"].startswith("https://www.bls.gov/") for v in s.values())


def test_missing_months_are_left_out_not_guessed():
    p = {"status": "REQUEST_SUCCEEDED", "Results": {"series": [
        series("CUUR0000SA0", {(2026, 11): 320.4}),  # no year-earlier value, no SA series
        series("LNS14000000", {(2026, 11): 4.5}),  # no payroll series
    ]}}
    s = latest.summarize(p)
    assert "cpi" not in s  # nothing to compare, so no CPI sentence at all
    assert s["empsit"]["summary"].endswith("4.5% (seasonally adjusted).")
    assert "nonfarm_payrolls_change_thousands" not in s["empsit"]


def test_cache_refresh_backoff_and_disk(tmp_path):
    calls, now = [], [1_800_000_000.0]
    good = payload()

    def fetch(sids, start, end):
        calls.append((tuple(sids), start, end))
        if len(calls) == 2:
            raise OSError("down")
        return good

    f = latest.Latest(str(tmp_path), fetch=fetch, clock=lambda: now[0])
    assert f.refresh() and len(calls[0][0]) == len(latest.SERIES)
    assert f.get("cpi")["reference_period"] == "November 2026"
    now[0] += latest.REFRESH_SECONDS + 1
    assert not f.refresh() and f.last_error.startswith("OSError") and f.get("cpi")  # old copy kept
    assert f.next_try == now[0] + latest.RETRY_SECONDS
    again = latest.Latest(str(tmp_path), fetch=None)  # restart reads the last good copy from disk
    assert again.get("empsit")["unemployment_rate_pct"] == 4.5
    bad = latest.Latest("", fetch=lambda *a: {"status": "REQUEST_NOT_PROCESSED", "message": ["limit"]})
    assert not bad.refresh() and "limit" in bad.last_error and bad.get() == {}


def test_latest_shows_in_feed_endpoint_mcp_and_release_page():
    f = latest.Latest(fetch=lambda *a: payload())
    f.refresh()
    c, store = make(figures=f)
    ev = c.get("/api/v1/events?release=cpi").json()
    assert ev["answer"].startswith("The next CPI report is scheduled for")
    assert ev["answer"].endswith("+3.0% from a year earlier.") and ev["latest"]["change_from_year_earlier_pct"] == 2.7
    lt = c.get("/api/v1/latest?release=empsit").json()
    assert lt["data"]["empsit"]["unemployment_rate_pct"] == 4.5 and lt["next"]["empsit"].startswith("The next jobs")
    assert lt["sponsored"]["house_ad"] is True
    assert c.get("/api/v1/latest?release=gdp").status_code == 400
    assert set(c.get("/api/v1/latest").json()["data"]) == {"cpi", "empsit", "jolts", "ppi"}
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "get_latest_economic_data", "arguments": {"release": "jolts"}}}
    res = c.post("/mcp", json=msg).json()["result"]
    assert res["isError"] is False and "7.15 million" in res["content"][0]["text"]
    assert res["content"][1]["annotations"]["audience"] == ["user"]  # the ad stays in its own block
    page = c.get("/releases/cpi").text
    assert 'id="latest"' in page and "+2.7% from a year earlier" in page
    assert c.get("/health").json()["latest_figures"]["releases"] == ["cpi", "empsit", "jolts", "ppi"]
    day = store.public_daily(1)[0]
    assert day["mcp_calls"].get("get_latest_economic_data") == 1


def test_no_figures_yet_still_answers_dates():
    c, _ = make()
    ev = c.get("/api/v1/events?release=cpi").json()
    assert "latest" not in ev and ev["answer"].startswith("The next CPI report")
    lt = c.get("/api/v1/latest?release=cpi").json()
    assert lt["data"] == {} and lt["next"]["cpi"]
    assert "id=\"latest\"" not in c.get("/releases/cpi").text
