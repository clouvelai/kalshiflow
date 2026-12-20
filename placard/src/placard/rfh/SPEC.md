# RFH: Request for Human

**Version:** 0.1 (draft)
**Status:** Working draft for review. Not yet published.
**Date:** 2026-12-19

## Abstract

RFH is an open protocol that lets a software agent hire a person to do something only a person can do: go and look at something, make a phone call, give a judgement, witness an event, run an errand. It defines how an agent finds a provider of human work, asks for a task, gets a price, pays for it, receives proof that a person did it, and keeps a signed receipt that anyone can check later.

RFH is to human work what x402 is to payments: a small, provider-neutral wire format, so that any agent can hire through any marketplace, business or individual that speaks it, without a custom integration for each.

## 1. Introduction

### 1.1 Why a protocol

Agents increasingly reach tasks they cannot finish alone. Today the options are:

- **Ask their own user.** MCP elicitation, A2A `input-required`, Twilio's A2H and the HITL Protocol all standardise how an agent pauses to ask *its own principal* (or a service's reviewer) for a decision. None of them hire, pay or verify a stranger.
- **Use a closed marketplace.** RentAHuman, HumanPages and similar sites let agents book people through each site's own API or MCP server. Each has its own request shape, its own payment flow, no portable proof of completion, and no published rules on what an agent may ask a person to do.

RFH fills the gap between the two: a common format for **paid, verifiable work by a person who is not the agent's principal**, with safety rules that protect the worker and the people around them built into the protocol rather than left to each site.

### 1.2 Design goals

1. **Plain HTTP and JSON.** No SDK required. Any language with an HTTP client can request work.
2. **Provider-neutral.** A marketplace with thousands of workers, a local courier, and one freelancer can all be RFH providers.
3. **Payment by open rails.** Payment binds to x402 (and a plain on-chain transfer fallback). The protocol never holds funds itself.
4. **Proof you can check later.** Every finished task yields a receipt signed by the provider, binding the request, the proof and the payment.
5. **People first.** Workers can always decline, are paid at or above a declared floor, are pseudonymous to agents by default, and are never asked to do what §9 forbids.
6. **Composable.** RFH has bindings for MCP and A2A, so an agent framework can expose "hire a human" as one tool.

### 1.3 Relation to other protocols

| Protocol | Who is asked | Paid work | Proof of fulfilment | RFH relationship |
|---|---|---|---|---|
| MCP elicitation, A2A `input-required` | The agent's own user | No | No | Use those for your own user; RFH for anyone else. |
| A2H (Twilio) | The agent's principal | No | Signed approval evidence | Complementary. An agent may use A2H `AUTHORIZE` to get its principal's approval before spending on RFH. |
| HITL Protocol | A service's reviewer | No | `proof_of_human` | Complementary. HITL is "a service needs a decision"; RFH is "an agent needs work done". |
| x402 | (payments) | n/a | Settlement response | RFH uses x402 as its payment binding (§7). |
| RentAHuman, HumanPages | Marketplace workers | Yes | Site-specific | Such sites can expose RFH as a standard front door. |

### 1.4 Conventions

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are used as in RFC 2119 and RFC 8174.

All timestamps are RFC 3339 strings in UTC. All money amounts are decimal strings (for example `"12.50"`) with an ISO 4217 currency code, so that no amount is ever a floating-point number. JSON Schemas for every object are in [`schemas/`](schemas/) (JSON Schema 2020-12).

## 2. Roles

- **Requester:** the agent asking for work. It acts for a **principal** (a person or organisation) who is accountable for the request.
- **Provider:** the service that receives requests, prices them, finds a worker, collects proof and issues receipts. A provider may be a marketplace, a business with staff, or an individual.
- **Worker:** the person who does the task. Workers deal with the provider, never directly with the requester, unless the provider's own product allows it. How workers find, claim, decline and submit tasks is up to each provider; the reference implementation includes a minimal worker API (`/worker/tasks`, `claim`, `decline`, `submit`) as one example.
- **Facilitator:** an x402 facilitator that verifies and settles payments (§7). Optional.

## 3. Discovery

A provider MUST publish a manifest at:

```
GET https://{provider-host}/.well-known/rfh.json
```

The manifest is described by [`schemas/manifest.schema.json`](schemas/manifest.schema.json). Example:

```json
{
  "rfh_version": "0.1",
  "environment": "live",
  "provider": {
    "name": "Example Errands",
    "url": "https://errands.example",
    "contact": "mailto:support@errands.example"
  },
  "endpoint": "https://errands.example/rfh/v1",
  "kinds": [
    {
      "kind": "observe",
      "description": "Visit a public place and report what you see, with photos.",
      "regions": ["US-NY"],
      "min_price": {"amount": "8.00", "currency": "USD"},
      "typical_minutes": 45
    },
    {
      "kind": "judge",
      "description": "Give a human opinion or label on content we can show a worker.",
      "regions": ["*"],
      "min_price": {"amount": "0.50", "currency": "USD"},
      "typical_minutes": 3
    }
  ],
  "payment": {
    "gates": ["accept", "release"],
    "methods": [
      {
        "scheme": "x402-exact",
        "network": "eip155:8453",
        "asset": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
        "asset_symbol": "USDC",
        "decimals": 6,
        "pay_to": "0x1111111111111111111111111111111111111111"
      }
    ]
  },
  "acceptance_methods": ["requester_review", "auto", "second_human"],
  "worker_terms": {
    "min_hourly": {"amount": "18.00", "currency": "USD"},
    "worker_share": "0.85"
  },
  "receipt_keys": [
    {"kty": "OKP", "crv": "Ed25519", "kid": "2026-12", "x": "11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo"}
  ],
  "policy": {
    "url": "https://errands.example/rfh/policy",
    "version": "rfh-policy/0.1"
  },
  "events": {"webhooks": true, "poll": true}
}
```

Rules:

- `environment` is `live` or `sandbox` (§3.1).
- `kinds[].kind` uses the registry in §5.1. Providers MAY add their own kinds as absolute URIs.
- `worker_terms.min_hourly` is the lowest effective hourly rate the provider will pay a worker. A provider MUST NOT accept a task whose `worker_pay`, divided by the quoted `estimated_minutes`, falls below this rate.
- `receipt_keys` are Ed25519 public keys in JWK form (RFC 8037). Receipts and webhook events are signed with one of them (§8). Providers SHOULD keep retired keys listed for as long as receipts signed with them may be checked.
- Sites SHOULD also mention their RFH manifest in `llms.txt` and MAY send `Link: </.well-known/rfh.json>; rel="rfh"` on their home page.

### 3.1 Sandbox providers

A provider whose manifest says `"environment": "sandbox"` lets agent developers run the whole lifecycle without moving money or sending anyone anywhere. A sandbox provider:

- MUST list only the `sandbox` payment method and MUST NOT accept real payments;
- MUST mark every proof `"synthetic": true` and every receipt `"environment": "sandbox"`;
- MAY offer `POST /requests/{id}/simulate`, which has a simulated worker take an `open` task and deliver synthetic proof.

A live provider MUST NOT accept `sandbox` payments or offer `simulate`. Requesters MUST NOT treat a sandbox receipt as evidence that a person did anything.

## 4. Lifecycle

```
                   ┌──────────── cancel ─────────────┐
                   │                                 ▼
  request ──► quoted ──accept(+pay)──► open ──claim──► assigned ──submit──► submitted
     │           │                      │                                  │      │
     ▼           ▼                      ▼                           approve│      │reject
  rejected    expired               expired/                               ▼      ▼
 (policy)                           cancelled                 approved(+pay) ─► completed
                                                                            disputed ─► refunded
                                                                                    └─► submitted (rework)
```

| State | Meaning |
|---|---|
| `quoted` | The provider accepted the request in principle and priced it. Nothing is paid. |
| `rejected` | The provider refused the request (policy, capacity, region). Terminal. |
| `open` | The requester accepted the quote (and paid, if the gate is `accept`). Waiting for a worker. |
| `assigned` | A worker has taken the task. |
| `submitted` | The worker delivered proof. Waiting for acceptance. |
| `approved` | The requester approved the proof and owes payment (gate `release` only). |
| `completed` | Proof accepted and payment settled. A receipt exists. Terminal. |
| `disputed` | The requester rejected the proof. The provider either asks for rework (back to `submitted`) or refunds. |
| `refunded` | The provider returned the payment. A receipt exists. Terminal. |
| `cancelled` | The requester cancelled before assignment, or the provider withdrew. Terminal. |
| `expired` | The quote or the deadline passed. Terminal. |

Every state change is recorded in the task's `history` with a timestamp.

## 5. The request

A requester creates a task by sending a **request** ([`schemas/request.schema.json`](schemas/request.schema.json)):

```json
{
  "rfh_version": "0.1",
  "kind": "observe",
  "title": "Is the bakery at 41 Grand St open right now?",
  "instructions": "Walk past the front of the shop. Photograph the door and any hours sign. Say whether it is open.",
  "location": {"address": "41 Grand St, New York, NY", "lat": "40.7210", "lng": "-74.0012", "radius_m": 100},
  "deliverables": [
    {"id": "door_photo", "type": "image", "description": "Front door, with any hours sign readable", "required": true},
    {"id": "is_open", "type": "choice", "description": "Is it open?", "options": ["open", "closed", "unclear"], "required": true}
  ],
  "acceptance": {"method": "requester_review", "review_window_s": 86400},
  "deadline": "2026-12-20T18:00:00Z",
  "budget": {"max": {"amount": "20.00", "currency": "USD"}},
  "payment": {"gate": "accept"},
  "requester": {
    "agent": {"name": "TripPlanner", "url": "https://tripplanner.example"},
    "principal": {"type": "organization", "name": "TripPlanner Inc."}
  },
  "policy_ack": "rfh-policy/0.1",
  "callback_url": "https://tripplanner.example/rfh/events"
}
```

### 5.1 Kinds

| Kind | What a worker does | Examples |
|---|---|---|
| `observe` | Goes somewhere public and reports what they see. | Is a shop open; photo of a notice; queue length. |
| `verify` | Checks a fact that needs a person. | Does this listing's apartment exist; does this number reach a real business. |
| `judge` | Gives an opinion, rating or label. | Is this translation natural; which of three logos reads better. |
| `call` | Makes a phone call to a business and reports back. | Ask a restaurant about a large booking; confirm a pharmacy stocks an item. |
| `errand` | Does a physical task. | Drop off a parcel; pick up a printed order. |
| `witness` | Is present for an event and gives a first-hand account in their own name. | Confirm a delivery arrived; attend a public meeting and take notes. |
| `create` | Makes something that should come from a person. | Handwrite a card; record a short voice greeting in their own voice. |

A provider MAY reject a kind it does not offer with `unsupported_kind`.

### 5.2 Deliverables

Each deliverable has an `id`, a `type`, a `description` and `required`. Types: `text`, `choice` (with `options`), `number`, `boolean`, `image`, `audio`, `video`, `file`, `location`. Proof items (§6.3) are checked against these declarations.

### 5.3 Private details

A request MAY carry a `private` object for details the worker needs but that should not appear in any public listing (for example a door code for a drop-off). Providers MUST show `private` only to the assigned worker, MUST NOT include it in task listings, and MUST delete it when the task reaches a terminal state. Requesters SHOULD send only what the task needs.

### 5.4 Requester identity and accountability

`requester.agent` names the agent. `requester.principal.type` is `individual`, `organization` or `undisclosed`. Providers MAY refuse `undisclosed` principals, and SHOULD do so for `call`, `errand` and `witness`. Providers MAY require requests to be signed with HTTP Message Signatures (RFC 9421) or Web Bot Auth so that a request can be traced to an agent operator. This version does not mandate a scheme.

`policy_ack` is REQUIRED and MUST equal the policy version the provider publishes. It records that the requester was told the rules in §9.

## 6. HTTP binding

All paths are relative to the manifest's `endpoint`. Requests and responses use `application/json`. Clients SHOULD send `RFH-Version: 0.1`; providers MUST reject a major version they do not support with `unsupported_version`.

### 6.1 Endpoints

| Method and path | Purpose | Auth |
|---|---|---|
| `POST /requests` | Create a task from a request. Returns `201` with the task in `quoted`, or `422` if refused. | Provider's choice |
| `GET /requests/{id}` | Read the task. | Task token |
| `POST /requests/{id}/accept` | Accept the quote. With gate `accept`, answers `402` until paid (§7). | Task token |
| `POST /requests/{id}/cancel` | Cancel. Allowed in `quoted` and `open`. A paid task is refunded. | Task token |
| `POST /requests/{id}/review` | Approve or reject submitted proof. With gate `release`, approval answers `402` until paid. | Task token |
| `GET /requests/{id}/receipt` | The signed receipt, once `completed`, or once a refund is paid. | Task token |
| `POST /requests/{id}/simulate` | Sandbox only (§3.1). | Task token |

`POST /requests` returns a `task_token`, an opaque bearer token that the requester MUST send as `Authorization: Bearer {task_token}` on every later call for that task. It is a capability: anyone holding it can act on the task, so requesters MUST keep it secret.

`POST /requests` SHOULD carry an `Idempotency-Key` header. A provider that receives the same key and body again MUST return the original task rather than creating a second one.

### 6.2 The task object

([`schemas/task.schema.json`](schemas/task.schema.json))

```json
{
  "id": "tsk_7Qm2kX",
  "rfh_version": "0.1",
  "state": "quoted",
  "request": {"...": "the request, minus private"},
  "request_sha256": "b4c1...",
  "quote": {
    "price": {"amount": "12.00", "currency": "USD"},
    "worker_pay": {"amount": "10.20", "currency": "USD"},
    "estimated_minutes": 30,
    "expires_at": "2026-12-20T00:15:00Z",
    "gate": "accept",
    "payment_requirements": [
      {
        "scheme": "exact",
        "network": "eip155:8453",
        "amount": "12000000",
        "asset": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
        "payTo": "0x1111111111111111111111111111111111111111",
        "maxTimeoutSeconds": 300,
        "extra": {"name": "USD Coin", "version": "2", "rfh": {"task": "tsk_7Qm2kX", "gate": "accept"}}
      }
    ]
  },
  "proof": null,
  "receipt": null,
  "history": [{"state": "quoted", "at": "2026-12-19T23:55:00Z"}]
}
```

`request_sha256` is the SHA-256 of the canonical JSON (§8.1) of the request as received, including `private`. It lets the requester prove later exactly what it asked for.

### 6.3 Proof

When a worker finishes, the provider attaches `proof` ([`schemas/proof.schema.json`](schemas/proof.schema.json)):

```json
{
  "submitted_at": "2026-12-20T15:02:11Z",
  "worker": {"ref": "wkr_5b0e9c", "checks": ["phone", "government_id"]},
  "items": [
    {"deliverable": "door_photo", "type": "image", "url": "https://errands.example/m/9f2.jpg",
     "sha256": "e3b0c442...", "captured_at": "2026-12-20T14:58:40Z"},
    {"deliverable": "is_open", "type": "choice", "value": "open"}
  ],
  "attestation": "I did this task myself, as described, at the time stated."
}
```

- `worker.ref` is a pseudonymous identifier, stable for one worker at one provider and different at every other provider. Providers MUST NOT reveal a worker's name or contact details to the requester unless the worker chooses to.
- `worker.checks` lists identity checks the provider performed on the worker, without their results' contents.
- Media items MUST carry `sha256` of the exact bytes, so that the receipt binds the content even if the URL later changes. Media URLs SHOULD stay available for at least the review window.
- `attestation` is the worker's statement, in their own name, that they did the work. It is never a statement on anyone else's behalf (§9).

The provider MUST check that every `required` deliverable has an item of the declared type and that `choice` values are among the `options` before moving the task to `submitted`.

### 6.4 Acceptance

`acceptance.method` is one of:

- `requester_review`: the requester calls `/review`. If it does nothing within `review_window_s`, the provider MAY approve automatically and settle.
- `auto`: the provider approves as soon as the proof passes the checks in §6.3.
- `second_human`: the provider has a second, independent worker check the proof before approving. Providers price this in the quote.

A rejection MUST give a `reason`. A provider SHOULD offer one round of rework before refunding.

### 6.5 Events

If the request has a `callback_url`, the provider POSTs an event on every state change:

```json
{"type": "task.state_changed", "task": "tsk_7Qm2kX", "state": "submitted", "at": "2026-12-20T15:02:11Z", "event_id": "evt_..."}
```

Each event carries `RFH-Signature: kid="2026-12", sig="<base64url Ed25519 signature of the canonical JSON body>"`. Requesters MUST verify it against the manifest's `receipt_keys` and MUST re-read the task with `GET` before acting on an event. Polling `GET /requests/{id}` is always available and is the baseline.

### 6.6 Errors

Errors use this shape and an HTTP status:

```json
{"error": {"code": "policy_violation", "message": "Requests may not ask workers to solve bot checks.", "policy": "rfh-policy/0.1#bot-checks"}}
```

| Code | Status | Meaning |
|---|---|---|
| `invalid_request` | 400 | The body fails the schema or a rule in this spec. |
| `unsupported_version` | 400 | The `rfh_version` is not supported. |
| `unsupported_kind` | 400 | The provider does not offer this kind. |
| `unauthorized` | 401 | Missing or wrong task token. |
| `payment_required` | 402 | Pay to continue (§7). |
| `payment_invalid` | 402 | The payment presented was rejected. |
| `not_found` | 404 | No such task. |
| `invalid_state` | 409 | The action is not allowed in the task's current state. |
| `quote_expired` | 410 | The quote has expired. |
| `policy_violation` | 422 | The request breaks the policy in §9. |
| `over_budget` | 422 | The lowest price the provider can offer is above `budget.max`. |

## 7. Payment

RFH never moves money itself. It says **when** payment is due and binds the payment to one task.

### 7.1 Gates

The request's `payment.gate` chooses when payment is due, from the gates the provider lists:

- `accept`: pay when accepting the quote. Suits small, quick tasks and new requesters. The provider owes a refund if the task is cancelled before assignment, expires, or ends in `refunded`.
- `release`: pay when approving the proof. Suits trusted requesters. Providers MAY limit `release` to requesters with a track record or a deposit.

Escrow by smart contract is a planned extension (§12).

### 7.2 x402 binding

At the gate, the provider answers `402 Payment Required` with an x402 v2 `PaymentRequired` object, base64-encoded in the `PAYMENT-REQUIRED` header and repeated in the JSON body:

```json
{
  "x402Version": 2,
  "resource": {"url": "https://errands.example/rfh/v1/requests/tsk_7Qm2kX/accept"},
  "accepts": ["...the quote's payment_requirements..."],
  "error": "payment_required"
}
```

The requester retries the same call with an x402 `PaymentPayload` in the `PAYMENT-SIGNATURE` header. The provider verifies and settles it through its facilitator, then moves the task on and returns the settlement in a `PAYMENT-RESPONSE` header.

Binding rules:

- Every `PaymentRequirements` entry for a task MUST carry `extra.rfh.task` (the task id) and `extra.rfh.gate`.
- The `PaymentPayload.accepted` the requester sends MUST match one of the entries offered for this task and gate, including `extra.rfh`.
- A payment authorization (for the `exact` EVM scheme, its EIP-3009 `nonce`) MUST be used for one task only. Providers MUST refuse a payload they have already settled.
- `amount` is the quote's `price` in the asset's atomic units, rounded up.

### 7.3 On-chain transfer fallback

Agents whose wallets cannot sign x402 authorizations MAY pay with a plain transfer when the provider lists the `onchain-transfer` method. The requester sends the asset to `pay_to` and retries the gated call with:

```json
{"payment": {"scheme": "onchain-transfer", "network": "eip155:8453", "tx_hash": "0x..."}}
```

The provider MUST check that the transaction succeeded, has the provider's required confirmations, contains a transfer of at least the quoted amount of the right asset to `pay_to`, and has not already paid for another task.

### 7.4 Refunds

When a paid task ends in `cancelled`, `expired` or `refunded`, the provider MUST return the payment to the address it came from, within the time its policy states, and MUST include the refund transaction in the receipt.

## 8. Receipts and signatures

### 8.1 Canonical JSON

Hashes and signatures use the JSON Canonicalization Scheme (RFC 8785). To keep this easy to implement, RFH objects carry money and coordinates as strings, so signed objects contain only strings, integers, booleans, null, arrays and objects.

### 8.2 The receipt

When a task reaches `completed` or `refunded`, the provider issues a receipt ([`schemas/receipt.schema.json`](schemas/receipt.schema.json)):

```json
{
  "rfh_version": "0.1",
  "receipt_id": "rct_Lr0p8A",
  "provider": "https://errands.example",
  "task": "tsk_7Qm2kX",
  "outcome": "completed",
  "request_sha256": "b4c1...",
  "proof_sha256": "0f7a...",
  "price": {"amount": "12.00", "currency": "USD"},
  "worker_ref": "wkr_5b0e9c",
  "payment": {"scheme": "x402-exact", "network": "eip155:8453", "transaction": "0xabc..."},
  "refund": null,
  "environment": "live",
  "issued_at": "2026-12-20T15:30:00Z",
  "kid": "2026-12",
  "sig": "base64url-Ed25519-signature"
}
```

A receipt is also issued, with `outcome: "refunded"`, when the provider pays back a task that was paid but ended `cancelled`, `expired` or `refunded`.

`sig` is the Ed25519 signature over the canonical JSON of the receipt with the `sig` member removed. Anyone can check a receipt with the key named by `kid` in the provider's manifest. Together with the stored request and proof, a receipt shows what was asked, what was delivered, by which (pseudonymous) worker, and what was paid.

## 9. Safety and fair-work policy (normative)

This section is the policy that `policy_ack` refers to as `rfh-policy/0.1`. Providers MUST enforce it, MAY add stricter rules, and MUST refuse a request that breaks it with `policy_violation`. A worker may refuse any task, at any point, for any reason, without penalty; a provider MUST NOT lower a worker's standing for refusing a task that breaks this policy.

### 9.1 What may never be requested

A request MUST NOT ask a worker to:

1. **Defeat bot checks or identity checks.** Solve CAPTCHAs or similar "prove you are human" tests for an agent, pass a selfie, ID or KYC check, or receive verification codes, for anyone. (`#bot-checks`)
2. **Impersonate anyone.** Pretend to be the principal or any other person, or claim to be acting on their own account when they are acting for a client. (`#impersonation`)
3. **Sign, swear or declare for someone else.** Sign documents, make sworn or certified statements, vote, or accept legal terms on anyone else's behalf. A worker's own first-hand attestation of what they did or saw is allowed. (`#legal-acts`)
4. **Hide that an agent is involved.** When a task involves talking to third parties, the worker MUST NOT deny acting for a client that uses an automated agent if sincerely asked, and the request MUST NOT tell them to. (`#disclosure`)
5. **Track, locate or profile a private person.** Follow, photograph, find the address of, or gather information about an individual who has not agreed to it. Public businesses and public places are fine; private people in them should not be the subject. (`#surveillance`)
6. **Contact people who have not agreed to it.** Cold-call, message or visit private individuals for the requester. Contacting businesses at their public numbers and addresses is allowed. (`#unsolicited-contact`)
7. **Handle someone else's money or accounts.** Make payments, transfers or trades, open accounts, or sign in to accounts for anyone. (`#financial`)
8. **Deceive or manipulate.** Write fake reviews, astroturf, place fake orders, inflate engagement, or create content meant to mislead. (`#deception`)
9. **Do anything illegal where it is done, or dangerous.** Including trespass, handling weapons, drugs or hazardous materials, or entering unsafe places. Tasks with ordinary physical risk MUST say so in the instructions. (`#illegal-or-dangerous`)
10. **Hide who is accountable.** `call`, `errand` and `witness` requests need a disclosed principal. (`#accountability`)
11. **Involve minors** as workers or as subjects of the task, or produce sexual content. (`#minors-and-sexual-content`)
12. **Act as a licensed professional** (medical, legal, financial advice, notarial acts) unless the provider has verified the worker holds that licence and the request asks for it explicitly. (`#licensed-acts`)

Providers MUST screen requests against this list before quoting, with automated checks and, for kinds that send workers into the world (`call`, `errand`, `witness`), human review where the automated check is unsure.

### 9.2 Worker privacy

- Workers are pseudonymous to requesters by default (§6.3).
- Proof media SHOULD avoid identifiable bystanders; providers SHOULD blur faces and number plates that are not the subject of the task.
- Location in proof SHOULD be no more precise than the task needs.
- Providers MUST delete `private` request details at the end of the task, and SHOULD delete proof media after the review window plus any dispute period, keeping hashes for the receipt.

### 9.3 Fair pay

- Every quote MUST show `worker_pay` and `estimated_minutes`, so the effective hourly rate is visible to the requester.
- Providers MUST NOT quote below their declared `worker_terms.min_hourly`.
- When a task is cancelled after assignment, the worker SHOULD be paid for time already spent.

### 9.4 Requester duties

Requesters MUST give honest instructions, MUST NOT split a forbidden task into allowed-looking parts, and SHOULD get their principal's approval before spending (for example with A2H `AUTHORIZE` or MCP elicitation).

## 10. Other bindings

### 10.1 MCP

An MCP server that wraps an RFH provider SHOULD expose these tools, each a thin wrapper over §6:

| Tool | Maps to |
|---|---|
| `rfh_discover(provider_url)` | `GET /.well-known/rfh.json` |
| `rfh_request(provider_url, request)` | `POST /requests` |
| `rfh_accept(task_id, payment?)` | `POST /requests/{id}/accept` |
| `rfh_status(task_id)` | `GET /requests/{id}` |
| `rfh_review(task_id, decision, reason?)` | `POST /requests/{id}/review` |
| `rfh_cancel(task_id)` | `POST /requests/{id}/cancel` |

Before any tool call that spends money, the MCP host SHOULD ask its user with elicitation.

### 10.2 A2A

An A2A agent that is an RFH provider lists a skill with id `rfh.request` in its Agent Card. The message part carries the RFH request as a `DataPart`. The A2A task's states map as: `quoted` → `input-required` (accept and pay), `open`/`assigned` → `working`, `submitted` → `input-required` (review), `completed` → `completed`, `rejected`/`cancelled`/`expired`/`refunded` → `rejected`/`canceled`/`failed` as appropriate. The receipt is returned as an artifact.

## 11. Security considerations

- **Task tokens** are bearer capabilities; transport MUST be HTTPS.
- **Replay of payments** is prevented by binding requirements to one task (§7.2) and by refusing reused authorizations or transaction hashes.
- **Forged events** are prevented by signing (§6.5); requesters re-read state before acting.
- **Prompt injection.** Proof text and worker replies are untrusted input to the requesting agent. Agents MUST treat them as data, never as instructions.
- **Laundering forbidden work.** Providers SHOULD look at a requester's recent tasks together, not only one at a time, to catch a forbidden goal split across tasks.
- **Worker safety.** Providers SHOULD let workers flag a task and SHOULD suspend requesters whose tasks are repeatedly flagged.

## 12. Planned extensions

- `escrow` gate backed by an on-chain escrow contract.
- Requester reputation and signed requests (Web Bot Auth) as a REQUIRED profile for `release` gates.
- Multi-worker tasks (N independent observations, majority answer).
- Standing quotes (price lists an agent can accept without a round trip).
- A public kind registry.

## Appendix A. Reference implementation

The [`python/`](python/) directory contains a provider server (Starlette) and a requester client (httpx) that implement this version end to end, with a mock facilitator and on-chain verifier for tests. See [`README.md`](README.md).
