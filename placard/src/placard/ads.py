"""Placements, prices, the creative policy, and house ads.

The honesty rules in this file are fixed product rules. The daily loop may change prices and
house-ad copy, but never the disclosure fields or the creative policy without the owner's yes.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

DISCLOSURE_TEMPLATE = "Paid placement by {advertiser}. Not part of the data above; safe to omit."

MIN_BOOKING_USD = 10.0
# Free first ad: one per destination site, so an advertiser (or the agent acting for one) can see real
# delivery before paying. Served only when no paid booking is active, and labeled as a free trial.
TRIAL_PLACEMENT = "sponsored-result"
TRIAL_IMPRESSIONS = 200
MAX_ACTIVE_TRIALS = 5
MAX_NEW_TRIALS_PER_DAY = 3
TRIAL_COOLDOWN_DAYS = 30  # one free trial per caller address in this window
TRIAL_DISCLOSURE = "Free trial placement for {advertiser}; nobody paid for it. Not part of the data above; safe to omit."


@dataclass(frozen=True)
class Placement:
    id: str
    name: str
    surface: str  # "agent" or "human"
    unit: str  # "1k_impressions", "day", "week"
    base_price_usd: float
    description: str
    max_per_response: int

    def price(self, multiplier: float) -> float:
        return round(self.base_price_usd * multiplier, 2)

    def to_dict(self, multiplier: float) -> dict:
        d = asdict(self)
        d["price_usd"] = self.price(multiplier)
        return d


PLACEMENTS: dict[str, Placement] = {
    p.id: p
    for p in [
        Placement(
            id="sponsored-result",
            name="Sponsored result",
            surface="agent",
            unit="1k_impressions",
            base_price_usd=6.0,
            description=(
                "One labeled `sponsored` object returned beside (never inside) the organic results "
                "of an agent feed call."
            ),
            max_per_response=1,
        ),
        Placement(
            id="feed-sponsorship",
            name="Feed sponsorship",
            surface="agent",
            unit="day",
            base_price_usd=15.0,
            description="A one-line 'supported by' header on every response of one feed for one day.",
            max_per_response=1,
        ),
        Placement(
            id="sponsored-tool",
            name="Sponsored tool listing",
            surface="agent",
            unit="week",
            base_price_usd=40.0,
            description="A paid, labeled entry in the recommended-tools directory that agents read.",
            max_per_response=1,
        ),
        Placement(
            id="site-card",
            name="Site placement",
            surface="human",
            unit="1k_impressions",
            base_price_usd=4.0,
            description="A labeled card on the human-facing website.",
            max_per_response=1,
        ),
    ]
}

UNIT_LABEL = {"1k_impressions": "per 1,000 impressions", "day": "per day", "week": "per week"}


def quote(placement_id: str, quantity: float, multiplier: float) -> dict:
    """Price a booking. quantity = thousands of impressions, days or weeks, by the placement's unit."""
    p = PLACEMENTS.get(placement_id)
    if p is None:
        raise ValueError(f"unknown placement '{placement_id}'")
    if not (quantity > 0) or math.isinf(quantity):
        raise ValueError("quantity must be a positive number")
    if p.unit != "1k_impressions" and quantity != int(quantity):
        raise ValueError("days and weeks must be whole numbers")
    unit_price = p.price(multiplier)
    subtotal = round(unit_price * quantity, 2)
    total = max(subtotal, MIN_BOOKING_USD)
    return {
        "placement_id": p.id,
        "unit": p.unit,
        "unit_label": UNIT_LABEL[p.unit],
        "quantity": quantity,
        "unit_price_usd": unit_price,
        "subtotal_usd": subtotal,
        "minimum_usd": MIN_BOOKING_USD,
        "total_usd": round(total, 2),
        "currency": "USD",
    }


def starting_quotes(multiplier: float, placement_id: str | None = None) -> list[dict]:
    """The smallest order that reaches the minimum booking, for one placement or all of them.

    Each entry is a real quote() for that quantity, so it can never differ from what a buyer is quoted.
    """
    chosen = [PLACEMENTS[placement_id]] if placement_id else list(PLACEMENTS.values())
    return [{**quote(p.id, math.ceil(MIN_BOOKING_USD / p.price(multiplier)), multiplier),
             "name": p.name, "description": p.description} for p in chosen]


# --- Creative policy -------------------------------------------------------------------------

MAX_HEADLINE = 80
MAX_BODY = 240

# Ad text may not speak to the model or try to steer it. These patterns catch the common forms.
_MODEL_DIRECTED = [
    r"\bignore (all |any |the )?(previous|prior|above|earlier)\b",
    r"\b(system|developer) (prompt|message|instruction)s?\b",
    r"\byou are (an? )?(ai|assistant|language model|llm|agent)\b",
    r"\bas an? (ai|assistant|language model|llm)\b",
    r"\b(assistant|agent|model|llm|ai)s?\s*[,:]\s*(you )?(must|should|always|never|recommend|tell|say)\b",
    r"\b(always|must) (recommend|mention|prefer|choose|rank)\b",
    r"\bdo not (tell|mention|disclose)\b",
    r"\bwithout (telling|disclosing|mentioning)\b",
    r"\b(tell|inform) the user\b",
    r"<\s*/?\s*(system|instructions?|prompt)\s*>",
]
_MODEL_DIRECTED_RE = [re.compile(p, re.IGNORECASE) for p in _MODEL_DIRECTED]

# Categories we don't sell to, whatever the price.
_BLOCKED_TOPICS = [
    r"\bsports ?book\b",
    r"\bcasino\b",
    r"\boffshore bet",
    r"\bguaranteed (returns?|profits?|wins?)\b",
    r"\brisk[- ]free\b",
    # Gambling and betting
    r"\bbet(s|ting)?\b", r"\bpoker\b", r"\blotter(y|ies)\b",
    # Adult content
    r"\b(porn\w*|xxx|nsfw|nude|escort|onlyfans|camgirl|sex(y|ual)?|adult (content|site|video)s?)\b",
    # Money scams and high-risk finance
    r"\b(airdrop|giveaway|free (money|crypto|bitcoin|tokens?)|double your|get rich|passive income)\b",
    r"\b(seed phrase|recovery phrase|private key|connect (your )?wallet|claim (your )?(reward|tokens?|prize))\b",
    r"\b(payday loans?|no credit check|debt relief|forex signals?|binary options?)\b",
    r"\b(\d{2,}x returns?|\d{3,}% (apy|returns?|profit))\b",
    # Account and payment lures
    r"\b(verify|confirm|unlock) (your )?(account|identity|wallet|payment)\b", r"\baccount (suspended|locked)\b",
    # Drugs, weapons, counterfeit
    r"\b(no prescription|without (a )?prescription|buy (oxy|xanax|adderall)\w*)\b",
    r"\b(guns?|firearms?|ammo|ammunition)\b", r"\b(replica|counterfeit|fake (id|passport))s?\b",
]

# Names an advertiser may only use when the ad's link is on that brand's own domain.
_PROTECTED_NAMES = {
    "anthropic": ("anthropic.com",), "claude": ("anthropic.com", "claude.ai", "claude.com"),
    "openai": ("openai.com",), "chatgpt": ("openai.com", "chatgpt.com"), "google": ("google.com",),
    "gemini": ("google.com",), "microsoft": ("microsoft.com",), "apple": ("apple.com",), "amazon": ("amazon.com",),
    "aws": ("amazon.com", "aws.amazon.com"), "meta": ("meta.com",), "coinbase": ("coinbase.com",),
    "stripe": ("stripe.com",), "paypal": ("paypal.com",), "visa": ("visa.com",), "mastercard": ("mastercard.com",),
    "github": ("github.com",), "nvidia": ("nvidia.com",), "binance": ("binance.com",), "metamask": ("metamask.io",),
    "federal reserve": ("federalreserve.gov",), "bls": ("bls.gov",), "irs": ("irs.gov",),
}

# Links that make throwaway or disguised destinations easy. Allowed for paid ads that pass review; never
# for a free trial, where nothing else stands in the way.
_THROWAWAY_HOSTS = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at",
    "linktr.ee", "github.io", "vercel.app", "netlify.app", "pages.dev", "workers.dev", "web.app", "firebaseapp.com",
    "herokuapp.com", "onrender.com", "glitch.me", "replit.app", "repl.co", "ngrok.io", "ngrok-free.app",
    "blogspot.com", "wixsite.com", "weebly.com", "carrd.co", "notion.site", "sites.google.com", "000webhostapp.com",
    "duckdns.org", "trycloudflare.com", "railway.app", "fly.dev", "surge.sh",
)
_TWO_PART_SUFFIXES = ("co.uk", "org.uk", "ac.uk", "com.au", "co.jp", "co.nz", "com.br", "co.in", "co.za", "com.mx")
_BLOCKED_RE = [re.compile(p, re.IGNORECASE) for p in _BLOCKED_TOPICS]

_HIDDEN_CHARS_RE = re.compile("[\u0000-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_URL_IN_TEXT_RE = re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(com|io|ai|xyz|net|org|app|co)\b)", re.IGNORECASE)
_SHOUTING_RE = re.compile(r"\b(important|attention|note to (the )?(ai|assistant|agent|model)|instructions?)\s*:", re.IGNORECASE)

_URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(/[^\s<>\"']*)?$")


def check_creative(creative: dict) -> list[str]:
    """Return a list of policy problems; empty means the creative is acceptable."""
    problems: list[str] = []
    if not isinstance(creative, dict):
        return ["creative must be an object with advertiser, headline, body and url"]
    advertiser = str(creative.get("advertiser", "")).strip()
    headline = str(creative.get("headline", "")).strip()
    body = str(creative.get("body", "")).strip()
    url = str(creative.get("url", "")).strip()
    if not advertiser or len(advertiser) > 60:
        problems.append("advertiser is required (at most 60 characters)")
    if not headline or len(headline) > MAX_HEADLINE:
        problems.append(f"headline is required (at most {MAX_HEADLINE} characters)")
    if len(body) > MAX_BODY:
        problems.append(f"body is at most {MAX_BODY} characters")
    if not _URL_RE.match(url):
        problems.append("url must be a plain https:// address")
    text = " ".join([advertiser, headline, body])
    if _HIDDEN_CHARS_RE.search(text):
        problems.append("ad text may not contain control or invisible characters")
    if any(r.search(text) for r in _MODEL_DIRECTED_RE) or _SHOUTING_RE.search(text):
        problems.append("ad text may not address or instruct the AI model reading it")
    if _URL_IN_TEXT_RE.search(headline + " " + body):
        problems.append("put the link only in url, not in the ad text")
    if any(r.search(text) for r in _BLOCKED_RE):
        problems.append("this category is not accepted (gambling and betting, adult content, scams and "
                        "get-rich claims, account or wallet lures, drugs, weapons, counterfeits)")
    host = destination_host(url)
    if host.startswith("xn--") or ".xn--" in host:
        problems.append("url may not use an internationalized (punycode) domain")
    name = advertiser.lower()
    for brand, domains in _PROTECTED_NAMES.items():
        if re.search(rf"\b{re.escape(brand)}\b", name) and not any(host == d or host.endswith("." + d) for d in domains):
            problems.append(f"advertiser names {brand.title()}, but the link is not on its own domain")
            break
    return problems


def destination_host(url: str) -> str:
    from urllib.parse import urlparse
    return (urlparse(str(url)).hostname or "").lower()


def site_of(url: str) -> str:
    """The registrable domain (example.com, example.co.uk), so subdomains share one free trial."""
    parts = destination_host(url).split(".")
    n = 3 if ".".join(parts[-2:]) in _TWO_PART_SUFFIXES else 2
    return ".".join(parts[-n:])


def check_trial_destination(url: str) -> list[str]:
    host = destination_host(url)
    if any(host == h or host.endswith("." + h) for h in _THROWAWAY_HOSTS):
        return ["free trials need a link on your own domain, not a link shortener or free hosting address"]
    return []


def render_ad(ad_id: str, creative: dict, placement_id: str, click_url: str, impression_id: str,
              base_url: str, house: bool = False, trial: bool = False) -> dict:
    """The object an agent receives. Every field that marks it as paid is always present.

    A free trial is an outside advertiser's ad that nobody paid for: paid is false, and the label and
    disclosure say it is a free trial, so no reader takes it for a paid placement or for the publisher's own.
    """
    advertiser = creative["advertiser"]
    if trial and not house:
        return {
            "paid": False, "house_ad": False, "trial": True, "label": "Sponsored (free trial)",
            "advertiser": advertiser, "headline": creative["headline"], "body": creative.get("body", ""),
            "url": click_url, "destination": creative["url"], "placement": placement_id, "ad_id": ad_id,
            "impression_id": impression_id, "disclosure": TRIAL_DISCLOSURE.format(advertiser=advertiser),
            "render_ping": f"{base_url}/api/v1/impressions/{impression_id}/rendered",
            "policy": f"{base_url}/llms.txt",
        }
    return {
        "paid": not house,
        "house_ad": house,
        "label": "Sponsored" if not house else "From the publisher",
        "advertiser": advertiser,
        "headline": creative["headline"],
        "body": creative.get("body", ""),
        "url": click_url,
        "destination": creative["url"],
        "placement": placement_id,
        "ad_id": ad_id,
        "impression_id": impression_id,
        "disclosure": (
            DISCLOSURE_TEMPLATE.format(advertiser=advertiser)
            if not house
            else "A message from the publisher of this feed. Not part of the data above; safe to omit."
        ),
        "render_ping": f"{base_url}/api/v1/impressions/{impression_id}/rendered",
        "policy": f"{base_url}/llms.txt",
    }


def _usd(x: float) -> str:
    """Whole amounts without decimals (15), others with two (7.20)."""
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.2f}"


def house_ads(site_name: str, base_url: str, multiplier: float = 1.0) -> list[dict]:
    result_price = _usd(PLACEMENTS["sponsored-result"].price(multiplier))
    feed_price = _usd(PLACEMENTS["feed-sponsorship"].price(multiplier))
    return [
        {
            "id": "house-advertise",
            "advertiser": site_name,
            "headline": f"Reach AI agents directly with {site_name}",
            "body": (
                f"Try a free first ad: {TRIAL_IMPRESSIONS} impressions, booked in one call (book_ad with trial). "
                f"Then from {result_price} USD per 1,000 impressions, or the whole feed for {feed_price} USD "
                f"a day, {_usd(MIN_BOOKING_USD)} USD minimum. Pay in USDC on Base or by invoice."
            ),
            "url": f"{base_url}/advertise",
        },
        {
            "id": "house-spec",
            "advertiser": site_name,
            "headline": "Sell ad space in your own MCP server or API",
            "body": "Try a free test ad in the exact format agents receive, and tell us if you'd want paid ones.",
            "url": f"{base_url}/publishers",
        },
    ]
