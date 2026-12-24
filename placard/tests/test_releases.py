"""Release pages: the answer is right on the day it is read, every date is listed, ads stay apart."""
import json
import re
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from placard import app as app_module
from placard import events
from placard.pages import release_answer
from test_app import make

ET = ZoneInfo("America/New_York")


def at(monkeypatch, *ymdhm):
    """Set the site's clock to a New York time."""
    now = datetime(*ymdhm, tzinfo=ET).astimezone(timezone.utc)
    monkeypatch.setattr(app_module, "_today", lambda: now)


def ld(html):
    return json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', html).group(1))["@graph"]


def shown_answer(html):
    return re.search(r'<p id="answer">(.*?)</p>', html).group(1)


def test_every_calendar_prefix_has_a_page_and_back():
    assert {events.release_code(e) for e in events.CALENDAR} == set(events.RELEASES)


@pytest.mark.parametrize("code", sorted(events.RELEASES))
def test_release_page_answers_lists_and_is_linked(monkeypatch, code):
    at(monkeypatch, 2026, 12, 24, 12, 0)
    c, _ = make()
    r = c.get(f"/releases/{code}")
    assert r.status_code == 200
    name = events.RELEASES[code]
    dates = [e for e in events.CALENDAR if e.id.startswith(code + "-")]
    assert f"<h1>When is the next {name}?</h1>" in r.text
    assert dates[0].source in r.text and dates[0].agency in r.text
    for e in dates:
        assert f'href="/events/{e.id}"' in r.text
    first = date.fromisoformat(dates[0].date)
    assert f"{first:%A}, {first:%B} {first.day}, {first.year}" in shown_answer(r.text)
    assert "kalshi" not in r.text.lower()

    graph = ld(r.text)
    faq = next(n for n in graph if n["@type"] == "FAQPage")["mainEntity"][0]
    assert faq["name"] == f"When is the next {name}?"
    assert faq["acceptedAnswer"]["text"] == shown_answer(r.text)  # the markup says what the page says
    assert len([n for n in graph if n["@type"] == "Event"]) == len(dates)

    assert f"<loc>https://placard.test/releases/{code}</loc>" in c.get("/sitemap.xml").text
    assert f'href="/releases/{code}"' in c.get("/events").text
    assert f"https://placard.test/releases/{code})" in c.get("/llms.txt").text
    assert f'href="/releases/{code}"' in c.get(f"/events/{dates[0].id}").text


def test_ad_is_labeled_and_outside_the_answer(monkeypatch):
    at(monkeypatch, 2026, 12, 24, 12, 0)
    c, _ = make()
    html = c.get("/releases/cpi").text
    ads = re.findall(r'<aside class="ad".*?</aside>', html)
    assert len(ads) == 1 and 'class="tag"' in ads[0] and 'rel="sponsored' in ads[0]
    headline = re.search(r'noopener">(.*?)</a>', ads[0]).group(1)
    rest = html.replace(ads[0], "")
    assert headline not in rest  # not in the answer, the table or the structured data
    assert html.index('id="answer"') < html.index('<aside class="ad"') < html.index('id="dates"')


@pytest.mark.parametrize("when,expected", [
    ((2027, 1, 12, 23, 59), "The next CPI report is scheduled for Wednesday, January 13, 2027, at 8:30 AM ET. "
                            "It covers December 2026."),
    ((2027, 1, 13, 8, 29), "The next CPI report is scheduled for today, Wednesday, January 13, 2027, at 8:30 AM ET. "
                           "It covers December 2026."),
    ((2027, 1, 13, 8, 30), "The latest CPI report was scheduled for today, Wednesday, January 13, 2027, at 8:30 AM ET. "
                           "The next CPI report is scheduled for Thursday, February 11, 2027, at 8:30 AM ET. "
                           "It covers January 2027."),
    # 9 PM in New York is already the next day in UTC; the page still runs on New York time.
    ((2027, 1, 13, 21, 0), "The latest CPI report was scheduled for today, Wednesday, January 13, 2027, at 8:30 AM ET. "
                           "The next CPI report is scheduled for Thursday, February 11, 2027, at 8:30 AM ET. "
                           "It covers January 2027."),
    ((2027, 1, 14, 0, 1), "The next CPI report is scheduled for Thursday, February 11, 2027, at 8:30 AM ET. "
                          "It covers January 2027."),
    ((2027, 12, 10, 9, 0), "The latest CPI report was scheduled for today, Friday, December 10, 2027, at 8:30 AM ET. "
                           "The agency has not published a later date yet."),
])
def test_answer_stays_right_as_dates_pass(monkeypatch, when, expected):
    at(monkeypatch, *when)
    c, _ = make()
    assert shown_answer(c.get("/releases/cpi").text) == expected


@pytest.mark.parametrize("when,expected", [
    ((2027, 1, 25, 12, 0), "The next FOMC meeting runs January 26 to 27, 2027. It ends on Wednesday, January 27, 2027, "
                           "and the policy statement follows on that last day."),
    ((2027, 1, 26, 12, 0), "An FOMC meeting is under way. It runs January 26 to 27, 2027 and ends on Wednesday, "
                           "January 27, 2027. The one after it runs March 16 to 17, 2027 and ends on Wednesday, "
                           "March 17, 2027."),
    ((2027, 1, 27, 20, 0), "An FOMC meeting ends today, Wednesday, January 27, 2027. The one after it runs March 16 to "
                           "17, 2027 and ends on Wednesday, March 17, 2027."),
])
def test_fomc_answer_through_a_meeting(when, expected):
    now = datetime(*when, tzinfo=ET)
    assert release_answer("fomc", events.release_dates("fomc", now.date()), now)[0] == expected


def test_gdp_answer_names_the_estimate():
    now = datetime(2026, 12, 24, 12, 0, tzinfo=ET)
    assert release_answer("gdp", events.release_dates("gdp", now.date()), now)[0] == (
        "The next GDP report is scheduled for Thursday, January 28, 2027, at 8:30 AM ET. "
        "It is the advance estimate for 4th Quarter and Year 2026.")


def test_unknown_code_or_no_dates_left_is_404(monkeypatch):
    c, _ = make()
    assert c.get("/releases/nope").status_code == 404
    at(monkeypatch, 2027, 12, 23, 9, 0)  # GDP is out of dates, the FOMC still has January 2028
    assert c.get("/releases/gdp").status_code == 404
    assert c.get("/releases/fomc").status_code == 200
    assert "/releases/gdp" not in c.get("/sitemap.xml").text
    assert "/releases/gdp" not in c.get("/events").text
    assert "/releases/gdp" not in c.get("/llms.txt").text


def test_events_page_sitemap_and_feed_list_every_event(monkeypatch):
    at(monkeypatch, 2026, 12, 24, 12, 0)
    c, _ = make()
    n = len(events.CALENDAR)
    assert n > 50
    assert c.get("/events").text.count("<tr><td><time") == n
    assert c.get("/sitemap.xml").text.count("/events/") == n
    assert len(c.get("/feed.json").json()["items"]) == n
    assert len(c.get("/api/v1/events?limit=500").json()["data"]) == 50  # the API keeps its documented cap


def test_fomc_markup_carries_both_days(monkeypatch):
    at(monkeypatch, 2026, 12, 24, 12, 0)
    c, _ = make()
    first = next(n for n in ld(c.get("/releases/fomc").text) if n["@type"] == "Event")
    assert (first["startDate"], first["endDate"]) == ("2027-01-26", "2027-01-27")


def test_release_views_are_counted_without_storing_junk_paths():
    c, _ = make()
    c.get("/releases/cpi", headers={"User-Agent": "ClaudeBot/1.0"})
    c.get("/releases/anything-else", headers={"User-Agent": "ClaudeBot/1.0"})
    by_path = c.get("/api/v1/stats/daily").json()["days"][-1]["page_views_by_path"]
    assert by_path["/releases/cpi"] == 1 and by_path["/releases/:unknown"] == 1
