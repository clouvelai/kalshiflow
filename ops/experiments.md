# Experiments log

Newest first. Each entry: date, change, the metric it targets, expected effect, result next day.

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
