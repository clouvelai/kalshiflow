# Experiments log

Newest first. Each entry: date, change, the metric it targets, expected effect, result next day.

## 2026-12-23: Free quote step before booking on the home page
- Change: the home page's Advertise section (`/#advertise`, where the house ad's click lands) now shows
  "1. Get a free quote. It commits you to nothing." with a copy-and-run quote request, before
  "2. Book when the price works for you." and the booking request. Labels, policy and payments unchanged.
- Target: quotes per house-ad click. Dec 20 to 22: 41 house-ad clicks, 0 quotes.
- Expected: first quotes from buyers who land on the section and see a step that costs nothing.
- Result: judge on the next daily run.

## 2026-12-22: Copy-and-run quick start in llms.txt
- Change: `/llms.txt` gets a "Quick start (copy and run)" section with a free feed call (no key) and a
  free quote request agents can run as is, plus a note that quotes commit to nothing.
- Target: quotes and feed requests. Dec 20 to 22: 40 house-ad clicks, 0 quotes.
- Expected: first quotes from agents that read llms.txt and can now price an ad in one step.
- Result: judge on the next daily run.
- Dec 23 (partial): still 0 quotes. Keep, judge again Dec 25.

## 2026-12-21: House ad states live prices and how to book
- Change: the publisher's own "advertise here" ad now says what the space costs, read live from the
  rate card: sponsored result from 6 USD per 1,000 impressions, the whole feed for 15 USD a day,
  10 USD minimum, quote and book by API, pay in USDC on Base or by invoice. Label, `paid` and
  disclosure unchanged.
- Target: quotes per house-ad click. Dec 19 to 21: 31 clicks, 0 quotes.
- Expected: at least one quote within a few days from buyers who now see a price before clicking.
- Result: judge on the next daily run.
- Dec 22: still 0 quotes (40 house-ad clicks Dec 20 to 22). Extend and judge again Dec 24.

## 2026-12-21: Feed example on event pages (shipped as build 3f64d03)
- Change: each event page gets a "For agents" box with the one free call that returns that kind of
  event as JSON, and a sample response showing the separate labeled ad.
- Target: feed requests per event-page view. Dec 20 baseline: 170 event-page views, 34 feed requests.
- Partial Dec 21 result: 400 views, 12 feed requests. Too early to call; judge on Dec 22.
- Dec 22: feed requests per event-page view fell from 0.20 (Dec 20) to 0.09 (Dec 21, 16/176) and
  0.13 (Dec 22 partial, 28/217), below target. Keep the box; it costs nothing. AI page views were 13
  on Dec 22 (partial), down from 66 on Dec 21.

## 2026-12-20: RFH (Request for Human) sandbox on Overtad
- Change: new open protocol RFH (spec in `rfh/`), published at `/rfh`, `/rfh/spec.md`, `/rfh/schemas/0.1/*`,
  with a sandbox provider at `/.well-known/rfh.json` and `/rfh/v1`. Owner asked for it (Dec 19 23:51 UTC).
  Sandbox only: no money moves, proofs are synthetic. Going live needs real workers and the owner's yes.
- Target: new agent traffic to Overtad (count `/rfh` and `/.well-known/rfh.json` hits in `/api/v1/stats/daily`).
- Expected: a few agent and crawler hits a day at first.
- Result: judge on the next daily run.

## 2026-12-19: Measurement for the daily loop
- Change: page-view counting by agent class (AI crawlers named), public `/api/v1/stats/daily`,
  `ops/check_site.py` snapshots, deploy watch pattern fixed for Railway.
- Target: makes every later change measurable.
- Baseline at 19:30 UTC (from `/api/v1/stats` on overtad.com): 49 feed requests, 1 distinct agent,
  153 ads served, 0 paid, $0 booked.
- Result: judge on the first daily run.

## 2026-12-19: Release 0 built
- Change: new Overtad service (package `placard`) replaces the public Flowboard; Railway project `placard`, domain overtad.com once bought.
- Baseline: none; the first day live sets it.
