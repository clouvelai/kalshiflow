# Experiments log

Newest first. Each entry: date, change, the metric it targets, expected effect, result next day.

## Queued (ready on branch `loop/event-page-feed-example`): feed example on event pages
- Change: each event page gets a "For agents" box with the one free call that returns that kind of
  event as JSON, and a sample response showing the separate labeled ad.
- Target: feed requests per event-page view. Dec 20: 170 event-page views, 34 feed requests.
- Expected: more feed requests (and so more ad impressions) from agents that land on event pages.
- To ship: merge into `claude/placard-relaunch` after `cd placard && uv run pytest` passes.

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
