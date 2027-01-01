# Experiments log

Newest first. Each entry: date, change, the metric it targets, expected effect, result next day.

## 2027-01-01: Ad links work only for ads that are cleared to run (v0.8.6)
- Why: item 5 of the "Agents as advertisers" queue. Anyone could create an unpaid booking and get a working overtad.com
  link to a site of their choice, and the link of a pulled ad kept redirecting. Item 2 waits, since nobody has booked.
- Change: `/r/{id}` redirects for a booking only when it is active and not blocked. Otherwise it answers the same 404 as an
  unknown id and counts no click. Ads that have used up their impressions stay active, so their links keep working.
- Target: none of the traffic numbers; this protects trust in overtad.com links.
- Expected: no change in clicks. An advertiser who opens the link in an unpaid booking's preview now gets a 404.
- Live checks on Jan 1: build efca110. `/health` shows 0.8.6; the home page loads; `/r/house-spec` and our own running trial
  (`bk_c74c399b0ee8`) still redirect; a made-up id shows `unknown ad` (the browser doesn't show the status code). Those checks
  added 2 browser clicks to Jan 1's count. Not tried live: an unpaid or a pulled booking, which would need a real booking
  or a blocked ad. Both are tested locally.
- Result: judge on the next daily runs (clicks should hold steady).

## 2026-12-31: Rate card shows who was shown ads in the last 7 days; only we can run ads for our own site (v0.8.5)
- Why: item 3 of the "Agents as advertisers" queue. An agent could see prices but not who the ads reach. Item 2 waits,
  since nobody has booked.
- Change: the rate card, on the web and over MCP, gains `audience`: ads shown in the last 7 days by placement, in total,
  by kind (`crawlers`, `ai_agents`, `browsers`, `scripts`, `unknown`) and by agent class, plus views, clicks and click rate
  of Overtad's own ads. Its note says that classes come from the User-Agent, crawlers and some of our own checks are
  included, and past counts promise nothing.
- Added to the daily run's spec: the grouping by kind, because class names such as `meta` or `amazon` don't say they are
  crawlers.
- Fixed: clicks on a booked ad could count as clicks on our own ads, because a repeat showing loses its booking id. That
  baseline is also used in booking results.
- Gap closed: a trial or booking whose link was on overtad.com counted as our own check, whoever sent it. A stranger could
  run any text the policy allows with no limits, unseen in `/api/v1/ads/live`. Such links are now refused for everyone
  unless the request carries the admin token. `/api/v1/ads/live` now lists every ad that can serve, ours marked `ours`.
  Our own checks also stay out of the public revenue and paid counts.
- Not misused as far as the logs show: from Dec 30 18:00 UTC to Dec 31 19:23 UTC there was one booking form sent (ours) and no
  booking API call, and no `TRIAL_STARTED` line since that line was added in 0.8.2. `bk_c74c399b0ee8` is ours: our own
  browser sent the form at 18:45:09 UTC on Dec 30 and its results were read six seconds later.
- Target: `trial_bookings`, 0 so far.
- Expected: few agents read the rate card (4 calls a day), so expect little from this alone.
- Live checks on Dec 31: build 87bd883. `/health` shows 0.8.5; the rate card shows the figures with their note, and the
  7-day total (2,150) fits the public daily stats; the MCP manifest carries the new tool description; the home page loads;
  `/api/v1/ads/live` lists only our own trial and house ads. Not tried live: the MCP rate card call, and the refusal of
  overtad.com links (a refused try would add to the public counts). Both are tested locally.
- Result: judge on the next daily runs (first full day Jan 1).
- Jan 1 (partial, about 19:20 UTC): keep. 0 trials, too early to judge. Rate card calls over MCP: 5 on Dec 31, 3 so far
  on Jan 1.

## 2026-12-30: Agents hear about the free first ad when they connect over MCP (v0.8.4)
- Why: item 1 of the "Agents as advertisers" queue. An agent that connected learned that Overtad sells ad space, but not
  that a first ad is free, unless it read the `book_ad` tool closely.
- Change: the MCP `instructions` and the `/.well-known/mcp.json` description now say that, if the agent's user wants to
  advertise, `book_ad` with `trial` can run a free first ad (up to 200 impressions, one per destination site, labeled as
  a free trial). The sentence disappears when `PLACARD_TRIALS_OPEN=false`. The server card is unchanged.
- Differs from the daily run's spec: "can run" instead of "runs", because a trial is refused when the daily or running
  limit is full or the caller had one in the last 30 days.
- Target: `trial_bookings`, 0 so far.
- Expected: some agents already acting for an advertiser try a trial. Most connections are directory checks, so expect few.
- Live checks on Dec 30: build a4f786c. `/health` shows 0.8.4; `/.well-known/mcp.json` carries the new sentence; the server
  card is unchanged; the home page loads and no outside ads are live. The text sent on connecting was tested only
  locally, because this session can't POST to overtad.com. It is built from the same function as the live description.
- Result: judge on the next daily runs (first full day Dec 31).
- Dec 31 (partial, about 19:20 UTC): keep. 0 trials so far on its first day.


## 2026-12-30: Agents can try an ad free, read what it did, and buy again in one call (v0.8.0)
- Why: the owner wants agents themselves to choose Overtad as their spending grows. Walking the path as
  an agent: nothing could be learned without paying at least 10 USD first; results were bare counts with
  nothing to compare them to; buying again meant sending the whole ad again.
- Change: `book_ad`/`POST /api/v1/bookings` with `trial` runs a free first ad (200 impressions, one per
  destination site, live at once, served only when no paid ad is booked, labeled "Sponsored (free
  trial)" with `paid: false`). Results (`get_booking`) add a baseline from Overtad's own ads, a summary
  sentence and `buy_again` (`from_booking`). House ad and rate card mention the trial; /advertise has a
  trial button. Stats: `trial_bookings`, `trial_impressions`, `repeat_bookings`.
- Target: 3 outside trials by Jan 31; 1 paid repeat by Feb 28.
- Result: judge on the next daily runs.

## 2026-12-30: Server owners can try our ads themselves; icons for directories (v0.7.0)
- Why: the owner asked (Dec 30) that growth not depend on him. The emailed demand test needed his sends.
  Evidence: Glama already lists Overtad from the official registry by itself, and directories call
  `initialize` about 450 times a day; they also asked for `/favicon.ico`, `/apple-touch-icon.png` (40 to
  50 times a day, 404) and `/.well-known/glama.json`. The field is crowded: Agentic Ads (open source,
  70% to publishers), ZeroClick, Koah, Dappier and others already court MCP server owners.
- Change: `/publishers` explains labeled ads for MCP servers, serves a free test ad at `/api/v1/ads/test`
  (house ad, never billed, with the MCP content block ready to paste), and takes interest (server address,
  email, rough volume; email stays admin-only). It says plainly that Overtad doesn't pay publishers yet and
  offers no terms. The `house-spec` house ad now lands there. Icons added. Daily stats gain
  `publisher_page_views`, `publisher_test_ads`, `publisher_interest`.
- Target: `publisher_interest` at least 3 by Jan 31 (stop test Feb 28 in the loop spec).
- Result: judge on the next daily runs.

## 2026-12-29: Starting prices when a price request leaves out the placement or quantity (v0.6.4)
- Why: the only quote attempt on Dec 29 came over MCP with no placement and got an error (`unknown placement ''`).
- Change: `quote_ad` over MCP and `POST /api/v1/quote` now answer such a request with starting prices: for each placement,
  or the one named, the smallest order that reaches the $10 minimum, with an example to send next. The tool and the
  OpenAPI document no longer mark the two fields as required for a quote. Prices, booking and the web form are unchanged.
- Each starting price is a real quote for that quantity, so the two can't differ. It is logged under `incomplete_attempts`
  as `quote: starting prices shown` and never counts as a quote. Wrong values are still refused, and booking still
  needs both fields.
- Added to the spec: the OpenAPI document also describes the starting-price answer.
- Starting prices at launch: sponsored result $12 (2,000 impressions), feed sponsorship $15 (1 day), sponsored tool
  $40 (1 week), site placement $12 (3,000 impressions).
- Target: quotes a day. 0 on Dec 27, 28 and 29.
- Expected: callers that ask without details see prices and some send a full quote request next. Compare
  `quote: starting prices shown` with `quotes`.
- Live checks on Dec 29: build 19953bd. `/health` shows 0.6.4; the OpenAPI document and the MCP manifest describe the new
  answer, and live unit prices match the ones tested. The request itself was tested only locally, over HTTP and MCP,
  because this session can't POST to overtad.com.
- Result: judge on the next daily runs (first full day Dec 30).
- Dec 30 (partial, about 19:20 UTC): keep. No lift yet: starting prices were shown once on Dec 29 and once so far on Dec 30,
  with 0 quotes on both days.

## 2026-12-28: A page for "When do the next FOMC minutes come out?" (v0.6.3)
- Why: the December minutes come out on Wednesday, December 30, and until now the site only said it didn't cover them.
- Change: new page `/fomc-minutes`. It answers in a sentence or two, then lists every later release, each marked
  "Scheduled" or "Expected", with FAQPage markup and one labeled ad. `/this-week` now leads its answer with any minutes
  due that week and lists them. Linked from `/events`, `/this-week`, `llms.txt` and the sitemap, and counted in page views.
- Checked against the Federal Reserve on Dec 28. Its December calendar lists "FOMC Minutes, Meeting of December 8-9"
  for December 30 at 2:00 p.m. Its FOMC calendar says "The minutes of regularly scheduled meetings are released three
  weeks after the date of the policy decision." Both match the daily run's spec. Its February 2027 calendar lists no
  minutes yet, so February 17 stays "expected", with no time.
- Expected dates are counted, not published, so minutes stay out of `CALENDAR`, the feed, `/feed.json` and `/calendar.ics`.
- Added to the spec: in an empty week the answer now says "The next of these is", so minutes are never skipped over by "Next is".
- Target: AI page views. 117 on Dec 26, 73 on Dec 27, 20 so far on Dec 28 (19:20 UTC).
- Expected: AI crawlers fetch `/fomc-minutes` within a few days; some of those visits land around December 30.
- Live checks on Dec 28: build 6117bd5. `/health` shows 0.6.3; `/fomc-minutes` shows the right answer, ten dates with only
  December 30 "Scheduled", and one labeled ad; `/this-week` leads with the minutes; `/events`, `llms.txt` and the sitemap
  link the page. The structured data was tested only locally.
- Result: judge on the next daily runs (first full day Dec 29).
- Dec 29 (partial, 19:20 UTC): keep, judge after December 30. `/fomc-minutes` had 3 views on Dec 28 and 4 so far on Dec 29.
  AI page views were 47 on Dec 28 and 33 so far on Dec 29.

## 2026-12-27: A page for "What US economic data comes out this week?" (v0.6.2)
- Change: new page `/this-week`. It answers in one short paragraph, then lists this week and next, with FAQPage and
  Event markup and one labeled ad. On Saturday and Sunday "this week" means the coming one. A release stays listed
  until its week ends. Linked from `/events`, `llms.txt` and the sitemap, and counted in the page views.
- Differs from the daily run's spec: the answer itself says what isn't covered, and names FOMC minutes as well as
  weekly jobless claims and retail sales. The Fed releases the December minutes on Wednesday, December 30, so a bare
  "nothing is due this week" would have misled readers. The page links the Fed and Census calendars for the rest.
- Dates checked on Dec 27: BLS (JOLTS January 5, jobs report January 8, CPI January 13, PPI January 14), BEA (nothing
  from December 28 to 31; GDP and PCE January 28) and the Fed (next meeting January 26 to 27). All match the calendar.
  Only these near dates were checked again, so `CALENDAR_CHECKED` stays December 24.
- Target: AI page views. 157 on Dec 25, 117 on Dec 26, 60 so far on Dec 27 (19:20 UTC).
- Expected: AI crawlers fetch `/this-week` within a few days, and come back as the week changes.
- Live checks on Dec 27: build d4bfb23. `/health` shows 0.6.2; the page shows the right answer, both weeks and one
  labeled ad; `/events`, `llms.txt` and the sitemap link it. The structured data was tested only locally.
- Idea for later: add FOMC minutes dates from the Fed calendar.
- Result: judge on the next daily runs (first full day Dec 28).
- Dec 28 (partial, 19:20 UTC): keep. No lift yet: AI page views were 73 on Dec 27. `/this-week` had 2 views on Dec 27 and 4
  so far on Dec 28.

## 2026-12-26: Server card and AI Catalog, so MCP clients and directories find the server (v0.6.1)
- Why: clients and directories asked for these two addresses about 11 times on Dec 26 and got 404.
- Change: an MCP Server Card at `/mcp/server-card`, the location MCP reserves for it, and at the older
  `/.well-known/mcp/server-card.json`; an AI Catalog at `/.well-known/ai-catalog.json` with one entry that points
  to the card. Both carry open CORS headers, a one-hour cache and an `ETag`. `llms.txt` links them. The card lists
  no tools, as the spec asks.
- Checked against the official sources: the MCP server card repository (commit 28db12c, Nov 19, 2026) and the AI
  Catalog specification (commit 579333f, Dec 10, 2026, v0.9 release candidate for v1.0). Three things differ from
  the daily run's spec. `specVersion` is "0.9", which the release candidate requires until v1.0 is final; change
  it then (the MCP repository's examples already show "1.0"). The identifier is `urn:air:overtad.com:overtad:mcp`,
  because the kind now comes last. `serverInfo.name` in `initialize` is now `com.overtad/overtad` (it was
  `overtad`), because a card should not contradict the live server.
- Known: the `$schema` address the spec makes mandatory returns 404 at static.modelcontextprotocol.io, because the
  schema isn't published there yet. The card validates against the schema file in the official repository.
- Target: MCP tool calls a day without `initialize`. Baseline: 12 on Dec 25; 19 so far on Dec 26, before this change (one call to an unknown tool left out).
- Expected: the two addresses leave `not_found`, and more clients can connect from the domain name alone.
- Live checks on Dec 26: build e28a809. `/health` shows 0.6.1; the catalog, both card addresses and the `llms.txt` line
  are served with the right content. Media types, `ETag` and a real MCP connection were tested only locally, because
  this session can't read overtad.com's headers or POST to it.
- Result: judge on the next daily run (first full day Dec 27).
- Dec 27 (partial, 19:20 UTC): keep. No lift yet: 11 tool calls so far, against 23 on all of Dec 26 (`initialize` left out).
  The card and catalog addresses got 7 requests on Dec 27.

## 2026-12-25 (evening): Latest BLS figures in every answer (v0.6.0)
- Finding behind it: the calendar alone gives an agent one fact per question and little reason to come back.
  The St. Louis Fed now runs an official FRED MCP server (800,000+ series, sign-in required), so Overtad
  can't win on breadth. It can win on the most common question answered in one call with no setup:
  "when is the next CPI, and what did the last one say?"
- Change: `get_upcoming_events` with `release` (cpi, empsit, jolts, ppi) now adds what the last report showed
  to `answer`, plus a `latest` object. New MCP tool `get_latest_economic_data` and `GET /api/v1/latest`
  (headline and core CPI, unemployment and payrolls, job openings, PPI; reference month, summary, source,
  next date; one labeled ad kept separate). Release pages show a "Last report" line. Figures come from the
  BLS Public Data API v1 (no key, 25 requests a day), one request at most every 6 hours, last good copy kept
  in `/data/latest-bls.json`; `/health` shows `latest_figures`. GDP and PCE need a BEA key.
- Target: repeat tool calls (`mcp_calls` for both data tools, and the same key calling again); release-page
  views.
- Result: judge on the next daily runs. If `latest_figures.last_error` shows BLS refusing Railway, fix first.
- Dec 26 (partial, 19:20 UTC): keep. 3 calls to `get_latest_economic_data`; repeat use not shown.

## 2026-12-25: Ask for one report, and count which MCP tools get called (v0.5.2)
- Change: `get_upcoming_events` over MCP and `/api/v1/events` over HTTP accept `release` (cpi, empsit, fomc, gdp,
  jolts, pio, ppi). They then return only that release, plus a top-level `answer`: the same sentence its
  `/releases/` page shows. Callers who don't pass it get the response they always got. Ad labels unchanged.
- Also: daily stats gain `mcp_calls`, a count per tool (`initialize` is a client connecting). Tool names that
  Overtad doesn't offer are counted together as `unknown_tool`, so nothing a caller typed is shown. A booking for
  an unknown placement now gets the list of placements and a dry-run example, as a failed quote already did.
- Target: `mcp_calls.get_upcoming_events` per day. Baseline Dec 25 before this change: 5.
- Expected: agents answering "when is the next CPI report?" call the tool instead of reading a page.
- Dec 25 MCP traffic, from the host's request log (16:45 to 19:22 UTC): 112 counted calls = 102 `initialize` and 10
  tool calls. Most callers name themselves as directory indexers or health checks, and they started a minute after
  the registry listing. The tool calls, matched by response size: 5 events, 3 rate card, 1 quote and 1 booking. The
  quote came from a probe (BAPC-Paron-Probe). The booking for placement "order" came from a directory's automated
  run (EuKollab-run); "order" isn't in the tool's listed values, so it doesn't look like a buyer we misled. No
  caller named itself as a known assistant. Three event calls came from generic HTTP libraries, whose purpose the
  log can't show.
- Live checks on Dec 25: build d24372f. HTTP `release=cpi` gives the January 13 answer, an unknown code gives 400, and
  the plain call is unchanged. `mcp_calls` for Dec 25 shows the same split as above (5, 3, 1, 1). The live MCP server
  serves the new tool list; the `release` call itself was tested over MCP only locally, because this session can't
  POST to overtad.com. The registry proof file is still served. The checks added about five requests to that day's counts.
- Consequence for the Jan 15 milestone (50 MCP calls a day): `mcp_requests` counts checks too, so judge it on
  tool calls in `mcp_calls`, without `initialize`.
- Result: judge on the next daily run (first full day Dec 26).
- Dec 26 (partial, 19:20 UTC): keep. Event calls flat: 6 on Dec 25, 5 so far on Dec 26.

## 2026-12-25: Listed in the official MCP Registry as com.overtad/overtad
- Change: published with the owner's yes (Dec 25 16:41 UTC). Domain proved by the public record at
  `/.well-known/mcp-registry-auth` (Railway variable `PLACARD_MCP_REGISTRY_AUTH`); version 0.5.1, remote
  `https://overtad.com/mcp`. The signing key lived only in that session and is gone; to update the listing,
  make a new Ed25519 key, set the new public record in the variable, redeploy, then sign in and publish.
- Target: `mcp_requests` above 0 within days; 50 a day by Jan 15 (plan milestone).
- Dec 25 (partial): 112 MCP calls on day one, mostly directory checks (see the entry above). Keep.

## 2026-12-24: One answer page per economic release (v0.5.1)
- Change: `/releases/<code>` for cpi, empsit, fomc, gdp, jolts, pio and ppi answers "When is the next X?" in
  one sentence, then lists every published date with its official source. The answer runs on New York time
  and moves to the next date once a release's scheduled time has passed. One labeled site ad sits below the
  answer. FAQPage and Event structured data. Linked from `/events`, each event page, `llms.txt` and the sitemap.
- Also: `/events`, the sitemap, `feed.json` and `llms-full.txt` list every event (they stopped at 50, after
  Aug 31). BEA's 2027 schedule now shows July to December, so GDP and PCE gain 12 dates; the FOMC's January 2028
  meeting is added. 81 events. All dates compared with the BLS, BEA and Federal Reserve pages on Dec 24.
  Events carry `start_date` for multi-day meetings.
- Target: AI page views (32 on Dec 23) and feed requests (24 on Dec 23).
- Expected: answer engines and crawlers pick up seven pages that match a common question word for word.
- Live checks on Dec 24: build 80ffa51. PageSpeed Insights, mobile, `/releases/cpi`: 100 for performance,
  accessibility, best practices and SEO; main content in 0.8 s. Structured data on all seven pages parses and has
  the fields schema.org events need; the public validator asked for a human check, so it wasn't used. Google's
  event guide says online-only events can't get its event listing, so expect no Google event cards from this markup.
- Result: judge on the next daily run (first full day Dec 25; read `/releases/*` in `page_views_by_path`).
- Dec 25 (partial): keep. AI page views went from 32 on Dec 23 to 74 on Dec 24 (partly before launch) and 63 so far on
  Dec 25. `/releases/*` had 13 views on Dec 24 and 9 so far on Dec 25.

## 2026-12-23 (evening): Buy from a web form, calendar subscription, more releases (v0.5.0)
- Changes: (1) `/advertise` gets a plain HTML form (no JavaScript, no account): get a quote, preview
  the ad exactly as agents receive it, or book it and see how to pay, then submit a USDC transaction
  hash to activate. Bookings from it carry channel `web`. (2) `/calendar.ics`, an iCalendar feed of
  every upcoming event (filter with `?kind=`), counted as feed requests `calendar.ics`. (3) The feed
  grows from 26 to 68 events: PPI and JOLTS (BLS), GDP and Personal Income and Outlays with PCE prices
  (BEA), and CPI through November 2027, each with its official source and agency. New kind `growth`.
- Why: outreach starts Dec 24, and most first advertisers will be people, not scripts; the only way
  to buy was a curl command. A richer free feed and a calendar subscription give agents and people a
  reason to come back, which is the inventory advertisers pay for.
- Target: `quotes_by_channel.web` and `bookings` once outreach starts; feed requests including
  `calendar.ics`; event-page views on the new kinds.
- Result: judge on the next daily run.
- Dec 24 (partial): 0 quotes, `/advertise` 14 views. Keep; outreach hasn't started.

## 2026-12-23: Diagnosis, MCP server, buying guide with dry run, funnel tracking (v0.4.0)
- Diagnosis of 41 house-ad clicks and 0 quotes (Dec 20 to 23). The funnel was not broken; it was
  empty and mismeasured. Clicks were counted from every visitor, and crawlers follow `/r/` links, so
  most clicks were probably bots. The house ad sent clicks to `/#advertise`, a fragment the server
  never sees, so a landing could not be told apart from a home view. Real agent use of the feed is
  small: 16 to 34 requests a day, mostly generic browser user agents, `rendered` always 0 (no agent
  has shown an ad to a person). AI crawlers read the site (14 to 66 views a day). Advertisers are
  the missing side, and agents need an easier way in than raw HTTP.
- Changes: (1) remote MCP server at `/mcp` (stateless streamable HTTP) with six tools: events,
  rate card, quote, book (with dry run), booking status, submit payment; ads come back as a separate
  content block for the user (`audience: ["user"]`), never in the data block. Manifest at
  `/.well-known/mcp.json`. (2) `/advertise` buying guide; the house ad now lands there. (3) Booking
  `dry_run`: checks the creative and shows the exact ad object, books and charges nothing.
  (4) 402 body carries `x402Version` and `payment_url`. (5) OpenAPI rewritten with operation ids,
  parameters and schemas. (6) Daily stats gain `clicks_by_agent`, `browser_clicks`,
  `impressions_by_agent`, `mcp_requests`, `quotes_by_channel`, `incomplete_attempts`, `not_found`.
- Target: first quotes from any channel; `mcp_requests` above 0 within a week of an MCP directory
  listing; `browser_clicks` to judge the house ad honestly.
- Expected: few quotes until advertisers and MCP directories know the site exists; the new numbers
  show where buyers stop.
- Result: judge on the next daily run (first full day Dec 24).
- Dec 24 (partial): 0 quotes, 0 MCP calls. Keep; no directory listing or outreach yet.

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
