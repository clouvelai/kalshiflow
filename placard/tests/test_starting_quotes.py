"""Starting prices: what an agent gets when it asks for a price without naming a placement or quantity."""

import pytest

from placard.ads import MIN_BOOKING_USD, PLACEMENTS, quote, starting_quotes
from test_app import GOOD, make
from test_mcp_and_buying import rpc_call, tool

PRICE_FIELDS = ("placement_id", "unit", "unit_label", "quantity", "unit_price_usd", "subtotal_usd",
                "minimum_usd", "total_usd", "currency")


def ask(c, body):
    return c.post("/api/v1/quote", json=body)


@pytest.mark.parametrize("multiplier", [0.5, 0.83, 1.0, 1.2, 1.44, 3.0])
def test_each_starting_price_is_the_smallest_order_that_reaches_the_minimum(multiplier):
    rows = starting_quotes(multiplier)
    assert [r["placement_id"] for r in rows] == list(PLACEMENTS)
    for r in rows:
        assert {k: r[k] for k in PRICE_FIELDS} == quote(r["placement_id"], r["quantity"], multiplier)
        assert r["subtotal_usd"] == r["total_usd"] >= MIN_BOOKING_USD  # nothing paid for and not received
        if r["quantity"] > 1:
            assert quote(r["placement_id"], r["quantity"] - 1, multiplier)["subtotal_usd"] < MIN_BOOKING_USD
        assert r["name"] and r["description"]


@pytest.mark.parametrize("multiplier", [1.0, 1.2])
def test_starting_prices_match_real_quotes_over_http_and_mcp(multiplier):
    c, store = make(price_multiplier=multiplier)
    over_http = ask(c, {}).json()
    res = tool(c, "quote_ad")
    assert res["isError"] is False and res["structuredContent"] == over_http
    assert len(over_http["starting_quotes"]) == len(PLACEMENTS)
    assert store.public_daily(1)[0]["quotes"] == 0
    for r in over_http["starting_quotes"]:
        order = {"placement_id": r["placement_id"], "quantity": r["quantity"]}
        for real in (ask(c, order).json(), tool(c, "quote_ad", order)["structuredContent"]):
            assert {k: r[k] for k in PRICE_FIELDS} == {k: real[k] for k in PRICE_FIELDS}
    assert ask(c, over_http["example"]).json()["total_usd"] > 0  # the example is itself a valid quote


@pytest.mark.parametrize("body, shown", [
    ({}, list(PLACEMENTS)),
    ({"placement_id": ""}, list(PLACEMENTS)),
    ({"placement_id": None, "quantity": None}, list(PLACEMENTS)),
    ({"quantity": 5}, list(PLACEMENTS)),
    ({"placement_id": "sponsored-tool"}, ["sponsored-tool"]),
    ({"placement_id": "sponsored-tool", "quantity": None}, ["sponsored-tool"]),
])
def test_missing_fields_show_starting_prices_and_never_count_as_a_quote(body, shown):
    c, store = make()
    r = ask(c, body)
    assert r.status_code == 200
    assert [q["placement_id"] for q in r.json()["starting_quotes"]] == shown
    assert "total_usd" not in r.json() and "Nothing is booked" in r.json()["message"]
    assert tool(c, "quote_ad", body)["structuredContent"] == r.json()
    day = store.public_daily(1)[0]
    assert day["quotes"] == 0 and day["quotes_by_channel"] == {} and day["bookings"] == 0
    assert day["incomplete_attempts"] == {"quote: starting prices shown": 2}
    assert not store.bookings


@pytest.mark.parametrize("body", [
    {"placement_id": "billboard"}, {"placement_id": "billboard", "quantity": 1},
    {"placement_id": ["sponsored-result"]}, {"placement_id": {}}, {"placement_id": 0},
    {"placement_id": "sponsored-result", "quantity": 0}, {"placement_id": "sponsored-result", "quantity": -1},
    {"placement_id": "sponsored-result", "quantity": ""}, {"placement_id": "sponsored-result", "quantity": "lots"},
    {"placement_id": "feed-sponsorship", "quantity": 1.5},
])
def test_wrong_values_are_still_refused(body):
    c, store = make()
    assert ask(c, body).status_code == 400
    assert tool(c, "quote_ad", body)["isError"] is True
    assert store.public_daily(1)[0]["quotes"] == 0


@pytest.mark.parametrize("body", [
    {}, {"creative": GOOD}, {"creative": GOOD, "dry_run": True}, {"placement_id": "", "quantity": 5, "creative": GOOD},
    {"placement_id": "sponsored-result", "creative": GOOD},
    {"placement_id": "sponsored-result", "quantity": None, "creative": GOOD},
    {"placement_id": "billboard", "quantity": 5, "creative": GOOD},
])
def test_booking_still_needs_a_placement_and_quantity(body):
    c, store = make()
    assert c.post("/api/v1/bookings", json=body).status_code == 400
    assert tool(c, "book_ad", body)["isError"] is True
    assert not store.bookings and store.public_daily(1)[0]["bookings"] == 0


def test_web_form_still_points_out_a_blank_field():
    c, store = make()
    for form in ({"action": "quote"}, {"action": "quote", "placement_id": "sponsored-result", "quantity": ""}):
        r = c.post("/advertise", data=form)
        assert r.status_code == 400 and "Please fix this first" in r.text
    assert "quote: starting prices shown" not in store.public_daily(1)[0]["incomplete_attempts"]


def test_schemas_say_what_is_optional():
    c, _ = make()
    tools = {t["name"]: t for t in rpc_call(c, "tools/list").json()["result"]["tools"]}
    assert "required" not in tools["quote_ad"]["inputSchema"]
    assert "no arguments" in tools["quote_ad"]["description"]
    # A free trial needs only creative, and a repeat booking only from_booking, so nothing is required.
    assert "required" not in tools["book_ad"]["inputSchema"] and "trial" in tools["book_ad"]["description"]
    spec = c.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert "required" not in schemas["QuoteRequest"]
    assert schemas["BookingRequest"]["allOf"][1]["required"] == ["placement_id", "quantity", "creative"]
    answer = spec["paths"]["/api/v1/quote"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert {r["$ref"].rsplit("/", 1)[1] for r in answer["anyOf"]} == {"Quote", "StartingQuotes"}
