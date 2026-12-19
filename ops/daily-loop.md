# Daily loop runbook

Run once a day. One change per day, so cause and effect stay readable.

1. **Read metrics.** `GET $PLACARD_BASE_URL/api/v1/admin/metrics?days=14` with the admin token.
   Note yesterday vs. the day before and vs. the 7-day average for: requests, distinct keys,
   fill rate, revenue, revenue per 1,000 requests, CTR, quote-to-booking rate.
2. **Judge yesterday's change** (last entry in `experiments.md`): keep, revert or scale. Write the
   result into that entry.
3. **Pick one change** from the allowed list, aimed at the weakest number:
   - low requests: improve or add feed content, improve llms.txt, list the feed somewhere new
   - low fill rate: house-ad copy that sells the inventory, adjust prices down
   - high fill rate (over 80%): raise prices
   - low quote-to-booking: simplify the booking response or docs
4. **Ship it** on a branch with tests passing, open a PR, and note it in `experiments.md`.
5. **Report** in five lines: the numbers, yesterday's verdict, today's change, anything that needs the owner.

## Allowed without asking

Price multiplier within plus or minus 20% a day; house-ad copy; feed content and explainers
(sourced dates only); site copy; which placements are offered; small API fixes with passing tests.

## Needs the owner's yes

Messages to any person (advertiser outreach), spending money, changes to the honesty rules or
creative policy, new data sources with unclear terms, DNS or domain changes, deploys until the
owner says deploys are routine.
