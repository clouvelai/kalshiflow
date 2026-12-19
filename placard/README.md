# Placard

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
| `GET /api/v1/bookings/{id}?token=` | Delivery report |
| `POST /api/v1/impressions/{id}/rendered` | Agent says it showed the ad |
| `GET /r/{ad_id}` | Tracked click redirect (known ads only) |
| `GET /api/v1/stats` | Public totals |
| `GET /api/v1/admin/metrics` | Daily metrics for the daily loop (Bearer admin token) |
| `POST /api/v1/admin/bookings/{id}/activate` | Mark a booking paid (Bearer admin token) |

## Built for answer engines (AEO)

Every page is plain server-rendered HTML with no client-side scripts, so crawlers and agents see
the full content on the first request. Each page has a canonical URL, Open Graph tags and
schema.org JSON-LD (`Organization`, `WebSite`, `Service` with priced offers, `ItemList`, `Event`
with New York time offsets). `llms.txt`, `llms-full.txt`, a sitemap, a JSON Feed, an OpenAPI file
and the agent rate card cover machine readers. Pages are cacheable for five minutes.

## Settings (environment)

| Variable | Purpose |
| --- | --- |
| `PLACARD_SITE_NAME`, `PLACARD_TAGLINE` | Brand (working name until the domain decision) |
| `PLACARD_BASE_URL` | Public URL, used in links the API returns |
| `PLACARD_ADMIN_TOKEN` | Enables admin endpoints; empty disables them |
| `PLACARD_DATA_DIR` | Directory for the append-only event log (mount a volume) |
| `PLACARD_X402_PAY_TO`, `PLACARD_X402_NETWORK` | USDC address and network for x402; empty = not offered |
| `PLACARD_INVOICE_EMAIL` | Offer card invoices by email; empty = not offered |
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

The site runs on kalshiflow.io for now. Only the address carries that name: the brand, copy,
metadata, API and rate card are all Placard. The footer and `llms.txt` carry one line saying the
site is not affiliated with Kalshi. A new domain, with a redirect from kalshiflow.io, comes later.

## Going live (only on the owner's yes)

1. In Railway, add a service from this repo with root directory `placard/` (it uses `railway.toml` here).
2. Set `PLACARD_BASE_URL=https://kalshiflow.io`, `PLACARD_ADMIN_TOKEN` (a long random value),
   `PLACARD_DATA_DIR=/data`, and mount a volume at `/data`.
3. Move the kalshiflow.io custom domain from the old `kalshi-flowboard` service to this one, so the
   existing Porkbun ALIAS keeps working; update the TXT verification record if Railway asks.
4. Check `/health`, `/`, `/llms.txt` and `/api/v1/events` on the domain.
5. Remove the old `kalshi-flowboard` and `kalshi-flowboard-backend` services, and rotate the Kalshi
   API key they used.
