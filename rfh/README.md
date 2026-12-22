# RFH: Request for Human

An open protocol for AI agents to hire a person for work only a person can do, pay for it over
x402, and get proof plus a signed receipt. Draft 0.1, December 2026.

- **Spec:** [SPEC.md](SPEC.md) (lifecycle, HTTP binding, x402 payment binding, receipts, safety policy, MCP and A2A bindings)
- **Schemas:** [schemas/](schemas/) (JSON Schema 2020-12)
- **Reference implementation:** [python/](python/) (provider engine, Starlette server, httpx client, policy screen, x402 and on-chain verifiers)
- **Live sandbox:** Overtad serves the spec at `/rfh` and a sandbox provider at `/.well-known/rfh.json` (no money moves, proofs are synthetic)

## Quick start

```bash
cd rfh/python
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest            # 33 tests
.venv/bin/python examples/demo.py
```

## Layout

| Path | What |
|---|---|
| `python/rfh/provider.py` | State machine, pricing with a worker pay floor, payment gates, proof checks, receipts |
| `python/rfh/server.py` | HTTP binding (Starlette) |
| `python/rfh/client.py` | Requester client, handles the 402 round trip and verifies receipts |
| `python/rfh/payments.py` | x402 requirements and headers; facilitator, on-chain transfer, sandbox and mock verifiers |
| `python/rfh/policy.py` | Automated screen for the policy in SPEC.md section 9 |
| `python/rfh/canonical.py`, `keys.py` | RFC 8785 canonical JSON, Ed25519 signing |
| `scripts/vendor_into_overtad.sh` | Copies the package into `placard/src/placard/rfh` (Railway builds only `/placard`) |

## Status

Draft for the author's review. Not published as a package. Licence not chosen yet.
