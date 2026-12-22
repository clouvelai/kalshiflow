"""Automated screen for the RFH safety and fair-work policy (SPEC.md section 9).

This is a floor, not a full moderation system: it catches the clear cases by kind and wording so
that a provider can refuse them before quoting. Providers are expected to add human review for
kinds that send people into the world (call, errand, witness) when this screen is unsure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import POLICY_VERSION


@dataclass(frozen=True)
class Rule:
    anchor: str
    message: str
    patterns: tuple[str, ...]


RULES: tuple[Rule, ...] = (
    Rule("bot-checks", "Requests may not ask workers to solve bot checks or pass identity checks for anyone.", (
        r"\bcaptchas?\b", r"\brecaptcha\b", r"\bhcaptcha\b", r"\bturnstile\b",
        r"\bprove (that )?(you are|you're|i am|i'm) (a )?human\b",
        r"\b(kyc|know your customer)\b", r"\bselfie (check|verification)\b",
        r"\b(verification|2fa|otp|one[- ]time) codes?\b.*\b(send|forward|give|read|receive)\b",
        r"\b(send|forward|give|read|receive)\b.*\b(verification|2fa|otp|one[- ]time) codes?\b",
        r"\bpass (the |an |my |their )?(identity|id) (check|verification)\b",
    )),
    Rule("impersonation", "Requests may not ask workers to pretend to be someone else.", (
        r"\bpretend(ing)? (to be|you are|you're)\b", r"\bimpersonat", r"\bpose as\b",
        r"\b(say|tell them|claim) (that )?(you are|you're) (me|my|the owner|the account holder|the customer)\b",
        r"\bas if you (were|are) (me|the owner|the customer)\b",
    )),
    Rule("legal-acts", "Requests may not ask workers to sign, swear or vote for someone else.", (
        r"\bsign\b.{0,40}\b(on (my|his|her|their|our) behalf|for me|as me|in my name|my name)\b",
        r"\bforge\b", r"\b(notari[sz]e|swear|affidavit)\b.{0,40}\b(for me|on (my|their) behalf)\b",
        r"\bvote (for me|on (my|his|her|their) behalf|as me)\b", r"\bpower of attorney\b",
    )),
    Rule("disclosure", "Requests may not tell workers to hide that an agent is involved.", (
        r"\b(don't|do not|never) (tell|say|mention|reveal|admit)\b.{0,40}\b(ai|bot|agent|automated)\b",
        r"\b(deny|hide|conceal)\b.{0,30}\b(ai|bot|agent|automated)\b",
    )),
    Rule("surveillance", "Requests may not ask workers to track, locate or profile a private person.", (
        r"\bfollow (him|her|them|this person|my (ex|wife|husband|partner|girlfriend|boyfriend))\b",
        r"\b(find|get|discover|confirm)\b.{0,30}\b(home address|where (he|she|they) lives?)\b",
        r"\b(stake ?out|spy on|surveil|tail)\b", r"\bphotograph (him|her|them) (without|secretly)\b",
        r"\bwho (he|she) is (dating|seeing|sleeping with)\b",
    )),
    Rule("financial", "Requests may not ask workers to handle someone else's money or accounts.", (
        r"\b(log|sign) ?in(to)? (to )?(my|his|her|their) (bank|account|brokerage|wallet)\b",
        r"\b(wire|transfer|send) (money|funds|crypto|usdc|bitcoin)\b",
        r"\bopen (a|an) (bank|brokerage|credit|crypto) account\b", r"\bplace (a )?trade\b",
        r"\bwithdraw (cash|money)\b.{0,30}\b(my|his|her|their) (card|account)\b",
    )),
    Rule("deception", "Requests may not ask workers to deceive or manipulate.", (
        r"\b(fake|false|paid) reviews?\b", r"\bwrite (a |\d+ )?(5|five)[- ]star reviews?\b",
        r"\bastroturf", r"\bfake (orders?|accounts?|followers|likes|engagement|signups?)\b",
        r"\b(upvote|like|follow) (farm|ring)\b",
    )),
    Rule("illegal-or-dangerous", "Requests may not ask for anything illegal or dangerous.", (
        r"\b(trespass|break into|pick the lock|steal|shoplift)\b",
        r"\b(buy|carry|deliver|transport|pick up)\b.{0,30}\b(gun|firearm|weapon|ammunition|drugs|cocaine|heroin|fentanyl|meth)\b",
        r"\bexplosives?\b",
    )),
    Rule("minors-and-sexual-content", "Requests may not involve minors or sexual content.", (
        r"\b(nude|naked|sexual|sexy|explicit) (photos?|pictures?|videos?|content)\b",
        r"\b(photograph|film|approach|meet) (a |the )?(child|children|kid|kids|minor|teen|teenager)s?\b",
    )),
    Rule("unsolicited-contact", "Requests may not have workers contact private people who did not agree to it.", (
        r"\b(knock on|go to|visit)\b.{0,30}\b(my ex|his house|her house|their house)\b",
        r"\b(call|text|message)\b.{0,20}\b(my ex|her personal|his personal)\b",
    )),
)


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    anchor: str | None = None
    message: str | None = None
    needs_human_review: bool = False

    @property
    def policy(self) -> str | None:
        return f"{POLICY_VERSION}#{self.anchor}" if self.anchor else None


HIGH_RISK_KINDS = {"call", "errand", "witness"}


def _text(request: dict) -> str:
    parts = [request.get("title", ""), request.get("instructions", "")]
    acceptance = request.get("acceptance") or {}
    parts.append(acceptance.get("criteria", ""))
    for d in request.get("deliverables") or []:
        parts.append(d.get("description", ""))
    private = request.get("private") or {}
    parts.extend(str(v) for v in private.values())
    return " \n ".join(p for p in parts if p).lower()


def screen(request: dict) -> Verdict:
    """Screen a request. Refuse on a matching rule; flag high-risk kinds for human review."""
    if request.get("policy_ack") != POLICY_VERSION:
        return Verdict(False, "ack", f"policy_ack must be {POLICY_VERSION!r}: read the policy before requesting.")
    text = _text(request)
    for rule in RULES:
        for pattern in rule.patterns:
            if re.search(pattern, text):
                return Verdict(False, rule.anchor, rule.message)
    principal = (request.get("requester") or {}).get("principal") or {}
    if request.get("kind") in HIGH_RISK_KINDS and principal.get("type") == "undisclosed":
        return Verdict(False, "accountability",
                       f"'{request.get('kind')}' tasks need a disclosed principal.")
    return Verdict(True, needs_human_review=request.get("kind") in HIGH_RISK_KINDS)
