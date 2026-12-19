"""The free feed that brings agents in: scheduled US economic releases and policy meetings.

Every date here comes from a US government schedule (public domain) and carries its source.
No exchange data is used. Refresh this list from the sources below; never type dates from memory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

FED_SOURCE = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
BLS_EMPSIT_SOURCE = "https://www.bls.gov/schedule/news_release/empsit.htm"
BLS_SCHEDULE_SOURCE = "https://www.bls.gov/schedule/2027/home.htm"

EXPLAINERS = {
    "fomc": (
        "The Federal Open Market Committee sets the federal funds target range. "
        "The policy statement is released after the second day of the meeting."
    ),
    "fomc-sep": (
        "The Federal Open Market Committee sets the federal funds target range. "
        "This meeting comes with a Summary of Economic Projections (the 'dot plot')."
    ),
    "empsit": (
        "The Employment Situation report gives nonfarm payroll growth and the unemployment rate "
        "for the reference month."
    ),
    "cpi": "The Consumer Price Index measures the change in prices paid by urban consumers.",
}


@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    title: str
    date: str  # ISO date of the release, or of the final meeting day for FOMC
    time_et: str | None
    reference_period: str | None
    explainer: str
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


def _fomc(start: str, end: str, sep: bool, note: str = "") -> Event:
    title = f"FOMC meeting {start[5:]} to {end[5:]}" + (f" ({note})" if note else "")
    return Event(
        id=f"fomc-{end}",
        kind="fomc",
        title=title,
        date=end,
        time_et=None,
        reference_period=None,
        explainer=EXPLAINERS["fomc-sep" if sep else "fomc"],
        source=FED_SOURCE,
    )


def _empsit(release: str, ref: str) -> Event:
    return Event(
        id=f"empsit-{release}",
        kind="employment",
        title=f"Employment Situation, {ref}",
        date=release,
        time_et="08:30",
        reference_period=ref,
        explainer=EXPLAINERS["empsit"],
        source=BLS_EMPSIT_SOURCE,
    )


def _cpi(release: str, ref: str) -> Event:
    return Event(
        id=f"cpi-{release}",
        kind="inflation",
        title=f"Consumer Price Index, {ref}",
        date=release,
        time_et="08:30",
        reference_period=ref,
        explainer=EXPLAINERS["cpi"],
        source=BLS_SCHEDULE_SOURCE,
    )


# Read from the sources above on 2026-12-19.
CALENDAR: list[Event] = sorted(
    [
        _fomc("2027-01-26", "2027-01-27", sep=False),
        _fomc("2027-03-16", "2027-03-17", sep=True),
        _fomc("2027-04-27", "2027-04-28", sep=False),
        _fomc("2027-06-08", "2027-06-09", sep=True),
        _fomc("2027-07-27", "2027-07-28", sep=False),
        _fomc("2027-09-14", "2027-09-15", sep=True),
        _fomc("2027-10-26", "2027-10-27", sep=False, note="monetary policy strategy meeting"),
        _fomc("2027-11-16", "2027-11-17", sep=True),
        _empsit("2027-01-08", "December 2026"),
        _empsit("2027-02-05", "January 2027"),
        _empsit("2027-03-05", "February 2027"),
        _empsit("2027-04-02", "March 2027"),
        _empsit("2027-05-07", "April 2027"),
        _empsit("2027-06-04", "May 2027"),
        _empsit("2027-07-02", "June 2027"),
        _empsit("2027-08-06", "July 2027"),
        _empsit("2027-09-03", "August 2027"),
        _empsit("2027-10-08", "September 2027"),
        _empsit("2027-11-05", "October 2027"),
        _empsit("2027-12-03", "November 2027"),
        _cpi("2027-01-13", "December 2026"),
        _cpi("2027-02-11", "January 2027"),
        _cpi("2027-03-10", "February 2027"),
        _cpi("2027-04-13", "March 2027"),
        _cpi("2027-05-12", "April 2027"),
        _cpi("2027-06-10", "May 2027"),
    ],
    key=lambda e: (e.date, e.id),
)

KINDS = sorted({e.kind for e in CALENDAR})


def upcoming(today: date, limit: int = 10, kind: str | None = None) -> list[Event]:
    iso = today.isoformat()
    items = [e for e in CALENDAR if e.date >= iso and (kind is None or e.kind == kind)]
    return items[: max(1, min(limit, 50))]
