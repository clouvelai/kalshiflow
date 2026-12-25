"""Latest published figures for the BLS releases in the calendar: CPI, the jobs report, JOLTS and PPI.

Purpose: an agent that asks "when is the next CPI report?" usually wants "and what did the last one say?"
too. This module answers the second half from the official source, so one Overtad call does both.

Source: the BLS Public Data API, version 1 (no key; 25 requests a day per address, 25 series per
request). All series come in one request, refreshed at most every REFRESH_SECONDS and backed off
after a failure, so the server stays far under the limit. The last good copy is kept on disk so a
restart does not spend a request. BLS data is public domain.

Design: never blocks a response. Readers get the cached figures (or none) at once; a stale cache
starts one background refresh. Every figure carries its reference month, series id and source link.
GDP and PCE come from BEA, whose API needs a key, so they are not here yet.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import urllib.request
from datetime import date
from typing import Callable

logger = logging.getLogger("placard.latest")

BLS_API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
REFRESH_SECONDS = 6 * 3600
RETRY_SECONDS = 3600

# series id -> what it is. "sa" = seasonally adjusted (month-over-month), "nsa" = not adjusted (year-over-year).
SERIES = {
    "CUSR0000SA0": "CPI all items, SA",
    "CUUR0000SA0": "CPI all items, NSA",
    "CUUR0000SA0L1E": "CPI less food and energy, NSA",
    "LNS14000000": "Unemployment rate, SA",
    "CES0000000001": "Total nonfarm payrolls, SA, thousands",
    "JTS000000000000000JOL": "Job openings, SA, thousands",
    "WPSFD4": "PPI final demand, SA",
    "WPUFD4": "PPI final demand, NSA",
}

SOURCES = {
    "cpi": "https://www.bls.gov/cpi/",
    "empsit": "https://www.bls.gov/ces/",
    "jolts": "https://www.bls.gov/jlt/",
    "ppi": "https://www.bls.gov/ppi/",
}

Fetch = Callable[[list, int, int], dict]


def http_fetch(series: list, start_year: int, end_year: int) -> dict:
    body = json.dumps({"seriesid": series, "startyear": str(start_year), "endyear": str(end_year)}).encode()
    req = urllib.request.Request(BLS_API, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "Overtad/0.6 (+https://overtad.com)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def _points(payload: dict) -> dict[str, dict[tuple[int, int], float]]:
    """series id -> {(year, month): value}, monthly periods only, unavailable values dropped."""
    out: dict[str, dict[tuple[int, int], float]] = {}
    for s in (payload.get("Results") or {}).get("series", []):
        pts = {}
        for d in s.get("data", []):
            period = str(d.get("period", ""))
            if not (period.startswith("M") and period[1:].isdigit()) or period == "M13":
                continue
            try:
                pts[(int(d["year"]), int(period[1:]))] = float(str(d["value"]).replace(",", ""))
            except (KeyError, ValueError):
                continue  # "-" marks a value BLS did not publish
        out[s.get("seriesID", "")] = pts
    return out


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _label(ym: tuple[int, int]) -> str:
    return f"{MONTHS[ym[1] - 1]} {ym[0]}"


def _prev(ym: tuple[int, int]) -> tuple[int, int]:
    return (ym[0] - 1, 12) if ym[1] == 1 else (ym[0], ym[1] - 1)


def _pct(new: float, old: float) -> float:
    return round(100 * (new / old - 1), 1)


def summarize(payload: dict) -> dict:
    """Release code -> latest figures and one plain sentence. Missing pieces are left out, never guessed."""
    pts = _points(payload)
    out: dict[str, dict] = {}

    def latest(sid: str) -> tuple[int, int] | None:
        return max(pts.get(sid, {}), default=None)

    def change(sid_sa: str, sid_nsa: str) -> dict | None:
        ym = latest(sid_nsa) or latest(sid_sa)
        if not ym:
            return None
        res: dict = {"reference_period": _label(ym)}
        sa, nsa = pts.get(sid_sa, {}), pts.get(sid_nsa, {})
        if ym in sa and _prev(ym) in sa:
            res["change_from_prior_month_pct"] = _pct(sa[ym], sa[_prev(ym)])
        if ym in nsa and (ym[0] - 1, ym[1]) in nsa:
            res["change_from_year_earlier_pct"] = _pct(nsa[ym], nsa[(ym[0] - 1, ym[1])])
        return res if len(res) > 1 else None

    cpi = change("CUSR0000SA0", "CUUR0000SA0")
    if cpi:
        core_pts, ym = pts.get("CUUR0000SA0L1E", {}), latest("CUUR0000SA0")
        if ym and ym in core_pts and (ym[0] - 1, ym[1]) in core_pts:
            cpi["core_change_from_year_earlier_pct"] = _pct(core_pts[ym], core_pts[(ym[0] - 1, ym[1])])
        parts = []
        if "change_from_prior_month_pct" in cpi:
            parts.append(f"{cpi['change_from_prior_month_pct']:+.1f}% from the month before (seasonally adjusted)")
        if "change_from_year_earlier_pct" in cpi:
            parts.append(f"{cpi['change_from_year_earlier_pct']:+.1f}% from a year earlier")
        text = f"The latest CPI, for {cpi['reference_period']}, showed consumer prices " + " and ".join(parts)
        if "core_change_from_year_earlier_pct" in cpi:
            text += f"; prices excluding food and energy were {cpi['core_change_from_year_earlier_pct']:+.1f}% from a year earlier"
        cpi["summary"] = text + "."
        cpi["series"] = ["CUSR0000SA0", "CUUR0000SA0", "CUUR0000SA0L1E"]
        out["cpi"] = cpi

    ur, pay = pts.get("LNS14000000", {}), pts.get("CES0000000001", {})
    ym = latest("LNS14000000")
    if ym:
        emp: dict = {"reference_period": _label(ym), "unemployment_rate_pct": ur[ym]}
        text = f"The latest jobs report, for {_label(ym)}, put the unemployment rate at {ur[ym]:.1f}%"
        if ym in pay and _prev(ym) in pay:
            delta = round(pay[ym] - pay[_prev(ym)])
            emp["nonfarm_payrolls_change_thousands"] = delta
            text += f", with nonfarm payrolls {'up' if delta >= 0 else 'down'} {abs(delta):,} thousand"
        emp["summary"] = text + " (seasonally adjusted)."
        emp["series"] = ["LNS14000000", "CES0000000001"]
        out["empsit"] = emp

    jo = pts.get("JTS000000000000000JOL", {})
    ym = latest("JTS000000000000000JOL")
    if ym:
        out["jolts"] = {"reference_period": _label(ym), "job_openings_thousands": round(jo[ym]),
                        "summary": f"The latest JOLTS report, for {_label(ym)}, counted "
                                   f"{jo[ym] / 1000:.2f} million job openings (seasonally adjusted).",
                        "series": ["JTS000000000000000JOL"]}

    ppi = change("WPSFD4", "WPUFD4")
    if ppi:
        parts = []
        if "change_from_prior_month_pct" in ppi:
            parts.append(f"{ppi['change_from_prior_month_pct']:+.1f}% from the month before (seasonally adjusted)")
        if "change_from_year_earlier_pct" in ppi:
            parts.append(f"{ppi['change_from_year_earlier_pct']:+.1f}% from a year earlier")
        ppi["summary"] = (f"The latest PPI, for {ppi['reference_period']}, showed final-demand producer prices "
                          + " and ".join(parts) + ".")
        ppi["series"] = ["WPSFD4", "WPUFD4"]
        out["ppi"] = ppi

    for code, v in out.items():
        if code in ("cpi", "ppi"):
            v["method"] = ("Percent changes are computed from the published index levels and can differ from "
                           "the agency's headline figure by 0.1 point.")
        v["source"] = SOURCES[code]
        v["agency"] = "U.S. Bureau of Labor Statistics"
    return out


class Latest:
    """Cached latest figures. get() never waits on the network."""

    def __init__(self, data_dir: str = "", fetch: Fetch | None = http_fetch, clock: Callable[[], float] = time.time):
        self._fetch = fetch
        self._clock = clock
        self._path = os.path.join(data_dir, "latest-bls.json") if data_dir else ""
        self._lock = threading.Lock()
        self._busy = False
        self.figures: dict = {}
        self.fetched_at = 0.0
        self.next_try = 0.0
        self.last_error = ""
        if self._path and os.path.exists(self._path):
            try:
                with open(self._path, encoding="utf-8") as fh:
                    saved = json.load(fh)
                self.figures, self.fetched_at = saved.get("figures", {}), float(saved.get("fetched_at", 0))
                self.next_try = self.fetched_at + REFRESH_SECONDS
            except (OSError, ValueError):
                pass

    def refresh(self) -> bool:
        """One fetch, synchronously. Returns True when new figures were stored."""
        if self._fetch is None:
            return False
        now = self._clock()
        year = date.fromtimestamp(now).year
        try:
            payload = self._fetch(list(SERIES), year - 2, year)
            if payload.get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(str(payload.get("message") or payload.get("status"))[:200])
            figures = summarize(payload)
            if not figures:
                raise RuntimeError("no usable figures in the response")
        except Exception as exc:  # network, quota or format problems: keep the old copy
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            self.next_try = now + RETRY_SECONDS
            logger.warning("BLS refresh failed: %s", self.last_error)
            return False
        with self._lock:
            self.figures, self.fetched_at = figures, now
            self.next_try, self.last_error = now + REFRESH_SECONDS, ""
        if self._path:
            try:
                tmp = self._path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"figures": figures, "fetched_at": now}, fh)
                os.replace(tmp, self._path)
            except OSError:
                pass
        return True

    def _kick(self) -> None:
        if self._busy or self._fetch is None or self._clock() < self.next_try:
            return
        self._busy = True
        self.next_try = self._clock() + RETRY_SECONDS  # one attempt at a time, even under load

        def run():
            try:
                self.refresh()
            finally:
                self._busy = False

        try:
            asyncio.get_running_loop().run_in_executor(None, run)
        except RuntimeError:  # no event loop (tests, scripts)
            threading.Thread(target=run, daemon=True).start()

    def get(self, code: str | None = None) -> dict:
        self._kick()
        if code is None:
            return dict(self.figures)
        return self.figures.get(code, {})

    def status(self) -> dict:
        return {"fetched_at": self.fetched_at or None, "releases": sorted(self.figures),
                "last_error": self.last_error or None}
