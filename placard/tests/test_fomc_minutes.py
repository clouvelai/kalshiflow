"""/fomc-minutes: right before and after a release, and never calls a counted date a scheduled one."""
import re
from datetime import date, datetime

import pytest

from placard import events
from placard.pages import MINUTES_QUESTION, minutes_answer
from test_app import make
from test_releases import ET, at, ld, shown_answer

NEXT = ("The next FOMC minutes, for the January 26 to 27, 2027 meeting, are expected on Wednesday, February 17, 2027. "
        "That is three weeks after the meeting, the Federal Reserve's stated timing, and not a confirmed date.")


@pytest.mark.parametrize("when,answer", [
    ((2026, 12, 28, 20, 0), "The next FOMC minutes, for the December 8 to 9, 2026 meeting, are scheduled for "
                            "Wednesday, December 30, 2026, at 2:00 PM ET."),
    ((2026, 12, 30, 13, 59), "The next FOMC minutes, for the December 8 to 9, 2026 meeting, are scheduled for "
                             "today, Wednesday, December 30, 2026, at 2:00 PM ET."),
    ((2026, 12, 30, 14, 0), "The minutes of the December 8 to 9, 2026 meeting were scheduled for today, Wednesday, "
                            "December 30, 2026, at 2:00 PM ET. " + NEXT),
    ((2026, 12, 31, 0, 0), NEXT),
    ((2027, 2, 17, 23, 59), NEXT.replace("expected on", "expected today,")),  # no known time, so it stays all day
])
def test_answer_and_markup(monkeypatch, when, answer):
    at(monkeypatch, *when)
    c, _ = make()
    r = c.get("/fomc-minutes")
    assert r.status_code == 200 and f"<h1>{MINUTES_QUESTION}</h1>" in r.text
    assert shown_answer(r.text).replace("&#x27;", "'") == answer
    faq = next(n for n in ld(r.text) if n["@type"] == "FAQPage")["mainEntity"][0]
    assert faq["name"] == MINUTES_QUESTION and faq["acceptedAnswer"]["text"] == answer
    assert "kalshi" not in r.text.lower()


def test_expected_minutes_drop_off_after_their_day():
    assert "April 7, 2027" in minutes_answer(datetime(2027, 2, 18, 0, 0, tzinfo=ET))[0]


def test_past_the_last_meeting_still_answers(monkeypatch):
    at(monkeypatch, 2028, 3, 1, 9, 0)
    c, _ = make()
    r = c.get("/fomc-minutes")
    assert r.status_code == 200 and shown_answer(r.text) == "No later FOMC meeting is on our calendar yet."


def test_only_the_listed_release_is_scheduled(monkeypatch):
    at(monkeypatch, 2026, 12, 28, 20, 0)
    c, _ = make()
    html = c.get("/fomc-minutes").text
    rows = re.findall(r"<tr><td>.*?</tr>", html)
    meetings = [e for e in events.CALENDAR if e.id.startswith("fomc-")]
    assert len(rows) == len(meetings) + 1
    assert "December 30, 2026" in rows[0] and "2:00 PM ET" in rows[0] and "<td>Scheduled</td>" in rows[0]
    assert all("<td>Not published</td><td>Expected</td>" in row for row in rows[1:])
    assert events.FED_DECEMBER_SOURCE in html and events.FED_SOURCE in html


def test_expected_dates_are_three_weeks_after_the_meeting():
    for m in events.MINUTES:
        if not m.scheduled:
            assert (date.fromisoformat(m.date) - date.fromisoformat(m.meeting_end)).days == 21


def test_minutes_stay_out_of_the_feed_and_calendar(monkeypatch):
    at(monkeypatch, 2026, 12, 28, 20, 0)
    c, _ = make()
    for path in ("/api/v1/events?limit=50", "/feed.json", "/calendar.ics"):
        assert "minutes" not in c.get(path).text.lower()
    assert "2026-12-30" not in {e["date"] for e in c.get("/api/v1/events?limit=50").json()["data"]}


def test_one_labeled_ad_kept_apart():
    c, _ = make()
    html = c.get("/fomc-minutes").text
    ads = re.findall(r'<aside class="ad".*?</aside>', html)
    assert len(ads) == 1 and 'class="tag"' in ads[0] and 'rel="sponsored' in ads[0]
    assert re.search(r'noopener">(.*?)</a>', ads[0]).group(1) not in html.replace(ads[0], "")


def test_linked_and_counted():
    c, _ = make()
    assert "<loc>https://placard.test/fomc-minutes</loc>" in c.get("/sitemap.xml").text
    for page in ("/events", "/this-week"):
        assert 'href="/fomc-minutes"' in c.get(page).text
    assert "https://placard.test/fomc-minutes)" in c.get("/llms.txt").text
    c.get("/fomc-minutes", headers={"User-Agent": "ClaudeBot/1.0"})
    day = c.get("/api/v1/stats/daily").json()["days"][-1]
    assert day["page_views_by_path"]["/fomc-minutes"] == 1 and day["ai_page_views"] >= 1
