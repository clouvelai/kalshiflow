# Overtad

The site at https://overtad.com. The Python package and env vars keep the working name `placard`.

Honest ad space for AI agents. One small Starlette service serves the human site, the free agent
feeds, and the ad-buying API. No exchange data is used: the events feed comes from US government
release schedules (public domain).

## Run locally

```bash
cd placard
uv run uvicorn placard.app:app --reload --port 8000
uv run pytest
```

## Endpoints

| Path | What |
| --- | --- |
| `/` | Human site with live totals and one labeled site ad |
| `/events`, `/events/{id}` | Server-rendered event pages with schema.org `Event` data |
| `/releases/{code}` | "When is the next X?" answered in one sentence, then every date (cpi, empsit, fomc, gdp, jolts, pio, ppi) |
| `/this-week` | "What US economic data comes out this week?", then this week and next |
| `/fomc-minutes` | "When do the next FOMC minutes come out?", then every later release, marked scheduled or expected |
| `/llms.txt`, `/llms-full.txt` | Guide for agents; the full version adds every upcoming event |
| `/robots.txt`, `/sitemap.xml` | Crawl rules (AI crawlers welcome) and every public page |
| `/feed.json` | JSON Feed of upcoming events |
| `/.well-known/agent-ads.json` | Machine-readable rate card and creative policy |
| `/openapi.json` | OpenAPI description |
| `GET /api/v1/events` | Free events feed plus one `sponsored` object (and `supported_by` when sold) |
| `GET /api/v1/tools` | Tools directory with any paid listing marked |
| `GET /api/v1/placements` | Placements and current prices |
| `POST /api/v1/quote` | Price a booking |
| `POST /api/v1/bookings` | Book; answers HTTP 402 with payment options (none until payments are set up) |
| `POST /api/v1/bookings/{id}/payment` | Submit a USDC-on-Base transaction hash; verified on-chain, then the booking activates |
| `GET /api/v1/bookings/{id}?token=` | Delivery report |
| `POST /api/v1/impressions/{id}/rendered` | Agent says it showed the ad |
| `GET /r/{ad_id}` | Tracked click redirect (active ads and our own; unpaid or pulled ads answer 404) |
| `GET /api/v1/stats` | Public totals |
| `GET /api/v1/stats/daily` | Public daily aggregates: page views and feed requests by agent class, ads, funnel, revenue |
| `GET /api/v1/admin/metrics` | Daily metrics for the daily loop (Bearer admin token) |
| `POST /api/v1/admin/bookings/{id}/activate` | Mark a booking paid (Bearer admin token) |

## Built for answer engines (AEO)

Every page is plain server-rendered HTML with no client-side scripts, so crawlers and agents see
the full content on the first request. Each page has a canonical URL, Open Graph tags and
schema.org JSON-LD (`Organization`, `WebSite`, `Service` with priced offers, `ItemList`, `Event`
and `FAQPage`, with New York time offsets). `llms.txt`, `llms-full.txt`, a sitemap, a JSON Feed, an OpenAPI file
and the agent rate card cover machine readers. Pages are cacheable for five minutes.

## Settings (environment)

| Variable | Purpose |
| --- | --- |
| `PLACARD_SITE_NAME`, `PLACARD_TAGLINE` | Brand (working name until the domain decision) |
| `PLACARD_BASE_URL` | Public URL, used in links the API returns |
| `PLACARD_ADMIN_TOKEN` | Enables admin endpoints; empty disables them |
| `PLACARD_DATA_DIR` | Directory for the append-only event log (mount a volume) |
| `PLACARD_X402_PAY_TO`, `PLACARD_X402_NETWORK` | USDC-on-Base receiving address (default: the owner's address in `config.py`); empty = not offered |
| `PLACARD_BASE_RPC_URL`, `PLACARD_MIN_CONFIRMATIONS` | Base RPC used to verify payments (default public endpoint) and confirmations required (default 2) |
| `PLACARD_INVOICE_EMAIL` | Invoice contact (default: owner's email in `config.py`); empty = not offered |
| `PLACARD_CONTACT_EMAIL` | Shown on the site |
| `PLACARD_PRICE_MULTIPLIER` | Price lever for the daily loop (default 1.0) |

## Fixed honesty rules

Ads appear only in `sponsored` or `supported_by`, never in `data`; every ad carries `paid`, `label`,
`advertiser` and `disclosure`; ad text may not address or instruct the model; at most one ad per
response. The daily loop does not change these without the owner's yes.

## Updating the events feed

Dates in `src/placard/events.py` come from the Federal Reserve FOMC calendar and the BLS release
schedule. Refresh them from those pages; never type dates from memory.

## Domain and brand

The site lives at https://overtad.com under the name Overtad. It uses no Kalshi data, name or marks.
kalshiflow.io is not attached to this service.

## Deploying

The Railway project `placard` (service `placard`) builds from this directory with `railway.toml`,
from the `main` branch: every push to `main` that touches `placard/` deploys.
Set `PLACARD_BASE_URL=https://overtad.com`, `PLACARD_ADMIN_TOKEN` (a long random value),
`PLACARD_DATA_DIR=/data` with a volume mounted at `/data`, then check `/health`, `/`, `/llms.txt`
and `/api/v1/events` on the domain. The old `kalshi-flowboard` services should stay off, and the
Kalshi API key they used should be rotated.
