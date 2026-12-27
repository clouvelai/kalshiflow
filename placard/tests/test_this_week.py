"""/this-week: right on every day of the week, honest about what it leaves out, found by crawlers."""
import re
from datetime import date

import pytest

from placard import events
from placard.pages import WEEK_NOT_COVERED, WEEK_QUESTION, week_answer, week_events, week_start
from test_app import make
from test_releases import at, ld, shown_answer


@pytest.mark.parametrize("day,monday", [
    ((2026, 12, 25), (2026, 12, 21)),  # Friday
    ((2026, 12, 26), (2026, 12, 28)),  # Saturday looks ahead
    ((2026, 12, 27), (2026, 12, 28)),  # so does Sunday
    ((2026, 12, 28), (2026, 12, 28)),  # Monday
    ((2027, 1, 1), (2026, 12, 28)),    # across the new year
])
def test_week_start(day, monday):
    assert week_start(date(*day)) == date(*monday)


def section(html, name):
    return re.search(rf'<section id="{name}">(.*?)</section>', html, re.S).group(1)


def test_empty_week_says_so_and_names_what_is_next(monkeypatch):
    at(monkeypatch, 2026, 12, 27, 14, 0)
    c, _ = make()
    r = c.get("/this-week")
    assert r.status_code == 200
    assert shown_answer(r.text) == (
        "No CPI, PPI, PCE, GDP, JOLTS or jobs report and no FOMC meeting is on the calendar for the week of "
        "December 28, 2026. Next is the JOLTS report for November 2026 on Tuesday, January 5, 2027, at 10:00 AM ET. "
        + WEEK_NOT_COVERED)
    assert "<table" not in section(r.text, "this-week")
    following = section(r.text, "next-week")
    assert "Week of January 4, 2027" in following
    assert 'href="/events/jolts-2027-01-05"' in following and 'href="/events/empsit-2027-01-08"' in following
    assert "kalshi" not in r.text.lower()


@pytest.mark.parametrize("day", [2, 3, 4, 5, 8])  # the weekend before, then through Friday, after each release too
def test_week_with_releases_reads_the_same_all_week(monkeypatch, day):
    at(monkeypatch, 2027, 1, day, 18, 0)
    c, _ = make()
    html = c.get("/this-week").text
    assert shown_answer(html) == (
        "Scheduled for the week of January 4, 2027: the JOLTS report for November 2026 on Tuesday, January 5, at "
        "10:00 AM ET; the jobs report for December 2026 on Friday, January 8, at 8:30 AM ET. " + WEEK_NOT_COVERED)
    assert section(html, "this-week").count("<tr><td><time") == 2


def test_fomc_week_lists_the_meeting_gdp_and_pce():
    answer = week_answer(events.CALENDAR, date(2027, 1, 27))
    assert answer.startswith("Scheduled for the week of January 25, 2027: the FOMC meeting that runs January 26 to 27, "
                             "2027, with the policy statement on the last day; ")
    assert "the GDP report for 4th Quarter and Year 2026 on Thursday, January 28, at 8:30 AM ET" in answer
    assert "the PCE inflation report for December 2026 on Thursday, January 28, at 8:30 AM ET" in answer


def test_every_event_falls_in_its_own_week():
    for e in events.CALENDAR:
        d = date.fromisoformat(e.date)
        assert e in week_events(events.CALENDAR, week_start(d))


def test_past_the_calendar_still_answers(monkeypatch):
    at(monkeypatch, 2028, 3, 1, 9, 0)
    c, _ = make()
    r = c.get("/this-week")
    assert r.status_code == 200
    assert "The agencies have not published later dates yet." in shown_answer(r.text)


def test_markup_matches_the_page_and_the_ad_stays_apart(monkeypatch):
    at(monkeypatch, 2027, 1, 4, 9, 0)
    c, _ = make()
    html = c.get("/this-week").text
    graph = ld(html)
    faq = next(n for n in graph if n["@type"] == "FAQPage")["mainEntity"][0]
    assert faq["name"] == WEEK_QUESTION and f"<h1>{WEEK_QUESTION}</h1>" in html
    assert faq["acceptedAnswer"]["text"] == shown_answer(html)
    listed = re.findall(r'<tr><td><time.*?href="/events/(.*?)"', html)
    assert [n["@id"].rsplit("/", 1)[1] for n in graph if n["@type"] == "Event"] == listed
    ads = re.findall(r'<aside class="ad".*?</aside>', html)
    assert len(ads) == 1 and 'class="tag"' in ads[0] and 'rel="sponsored' in ads[0]
    assert re.search(r'noopener">(.*?)</a>', ads[0]).group(1) not in html.replace(ads[0], "")


def test_page_says_what_it_leaves_out():
    c, _ = make()
    coverage = section(c.get("/this-week").text, "coverage")
    for missing in ("jobless claims", "retail sales", "FOMC minutes"):
        assert missing in coverage and missing in WEEK_NOT_COVERED
    assert events.FED_CALENDAR in coverage and events.CENSUS_CALENDAR in coverage


def test_linked_and_counted():
    c, _ = make()
    assert "<loc>https://placard.test/this-week</loc>" in c.get("/sitemap.xml").text
    assert 'href="/this-week"' in c.get("/events").text
    assert "https://placard.test/this-week)" in c.get("/llms.txt").text
    c.get("/this-week", headers={"User-Agent": "ClaudeBot/1.0"})
    day = c.get("/api/v1/stats/daily").json()["days"][-1]
    assert day["page_views_by_path"]["/this-week"] == 1 and day["ai_page_views"] >= 1
