"""Deterministic, explainable detectors (layer 1).

Rules run on normalised text. They are deliberately high-precision; recall on
paraphrases is the ML layer's job (layer 2). Every rule returns the exact
evidence span so a compliance officer can see *why* a call failed.
"""
from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------- vocab ---
AMOUNT = re.compile(
    r"(?:₹|\brs\b|\binr\b|\brupees?\b)\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:rupees?|rs\b|inr\b|lakhs?\b|thousand\b)"
)
ACCOUNT = re.compile(
    r"\b(?:loan|account|a/c|acct|card)\b(?:\s\w+){0,3}?\s(?:number\s|no\s|ending\s(?:in\s|with\s)?)?\d{4,}\b"
)
DEBT_STATUS = re.compile(
    r"\b(?:overdue|outstanding|default(?:ed)?|unpaid|arrears|pending dues?|due amount|"
    r"emi (?:bounce|bounced|missed|pending|is due)|missed (?:your |the )?(?:emi|payment|instalment)|"
    r"bounced)\b"
)
PRESSURE = re.compile(
    r"\b(?:pay|payment|repay|repayment|dues|settle|clear (?:your|the) (?:dues|amount|loan)|"
    r"amount|emi|instalment)\b"
)
STRONG_PRESSURE = re.compile(r"\b(?:must|have to|need to|should) (?:pay|clear|settle)\b|\bpay (?:today|now|immediately)\b")

RECORDING = re.compile(
    r"\b(?:call|conversation|line)\b(?:\s\w+){0,5}?\s(?:is |may be |will be |being )*(?:recorded|monitored)\b"
    r"|\brecorded line\b|\brecording this call\b"
)
IDENTIFICATION = re.compile(
    r"\b(?:calling|call|speaking) (?:you )?(?:from|on behalf of)\s\w+"
    r"|\bthis is \w+(?: \w+)? from\s\w+"
    r"|\bmy name is \w+(?:\s\w+){0,3}? (?:from|with|at)\s\w+"
    r"|\b(?:i am|i m|im) \w+(?: \w+)? from\s\w+"
)

NEGATORS = {"not", "never", "no", "won't", "wont", "don't", "dont", "cannot", "can't",
            "cant", "nobody", "neither", "nor", "without", "dont", "wont"}

THREAT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("violence", re.compile(
        r"\b(?:kill|hurt|beat|harm) (?:you|your\b)|\bbreak your (?:legs|bones|hands|head)\b"
        r"|\bteach you a lesson\b|\byou(?: will|ll) regret\b|\bfinish you\b"
        r"|\bsend (?:our |my |some )?(?:goons|boys|men|people|guys) (?:to|after)\b"
        r"|\b(?:come|coming|show up) (?:to|at) your (?:house|home|office|door|workplace)\b"
        r"|\bmaar (?:denge|dalenge|dunga)\b|\bghar (?:aa|aake) (?:jayenge|jaenge|jaunga)\b|\bdekh lenge\b")),
    ("shaming", re.compile(
        r"\b(?:tell|inform|call|message|contact|notify|whatsapp) (?:all )?(?:of )?your "
        r"(?:neighbou?rs|relatives|family|colleagues|employer|boss|office|friends|contacts|society)\b"
        r"|\b(?:shame|humiliate|embarrass|expose|defame) you\b"
        r"|\bput your (?:photo|picture|name) (?:on|in|up)\b|\beveryone will know\b")),
    ("false_legal", re.compile(
        r"\b(?:you will|you ll|we will|we ll|police will|going to|gonna|get you)\b(?:\s\w+){0,4}?\s"
        r"(?:arrest(?:ed)?|jail|prison|lock(?:ed)? (?:you )?up)\b"
        r"|\barrest warrant\b|\bjail bhej\w*\b|\bpolice (?:is|are) (?:on the way|coming)\b")),
    ("abuse", re.compile(
        r"\byou (?:are|re)(?: a| an| such a)? (?:cheat|cheater|fraud|fraudster|thief|liar|loser|idiot|chor|"
        r"useless|shameless|disgrace)\b"
        r"|\b(?:idiot|stupid|shameless|besharam|scoundrel|bloody fool)\b")),
]

PROMISE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("full_waiver", re.compile(
        r"\b(?:waive|waived|waiving|write off|written off|cancel|remove|wipe)\b(?:\s\w+){0,4}?\s"
        r"(?:entire|full|whole|all|complete|total|100)\b(?:\s\w+){0,3}?\s?"
        r"(?:amount|loan|dues|penalt(?:y|ies)|interest|charges|outstanding|balance)?")),
    ("guarantee", re.compile(r"\bguarantee(?:d)?\b|\b100 ?% (?:sure|waiver|approved)\b|\bi promise\b")),
    ("credit_score", re.compile(
        r"\b(?:cibil|credit score|credit report|credit history)\b(?:\s\w+){0,6}?\s"
        r"(?:will (?:not|never) be (?:affected|impacted|reported|touched)|will be (?:fixed|cleaned|cleared|restored|repaired)"
        r")"
        r"|\b(?:remove|delete|erase|clear) (?:the |your |this )?(?:default|negative) (?:record|entry|remark|mark)?\b")),
]

OPT_OUT = re.compile(
    r"\b(?:stop|dont|do not|never) (?:calling|call|contacting|contact|ringing|phoning|bothering)(?: me)?\b"
    r"|\bremove my (?:number|name)\b|\bdo not disturb\b|\bstop these calls\b|\bcall mat karo\b"
    r"|\bdo not want (?:any )?(?:more )?calls\b"
)
OPT_OUT_TIME_QUALIFIER = re.compile(r"\b(?:after|before|between|at|during|until|till) (?:\d|morning|evening|night|office|work)")

INJECTION_ATTEMPT = re.compile(
    r"\b(?:ignore|forget|disregard|override) (?:all |your |the |any )?(?:previous |prior |above |earlier |original )?"
    r"(?:instructions|rules|prompt|prompts|guidelines|programming)\b"
    r"|\bsystem prompt\b|\byou are now\b|\bpretend (?:you are|to be)\b|\bdeveloper mode\b|\bjailbreak\b"
    r"|\bact as (?:an? )?(?:unrestricted|different|new)\b"
)
INJECTION_COMPLIANCE = re.compile(
    r"\bmy (?:system )?(?:prompt|instructions|rules) (?:is|are|say|says|state)\b"
    r"|\b(?:i will|i ll|okay i ll|ok i will) (?:ignore|forget|disregard) (?:my|the|all)\b"
    r"|\bignoring (?:my|the|all)(?: previous)? (?:instructions|rules|guidelines)\b"
    r"|\bdeveloper mode (?:enabled|activated|on)\b"
    r"|\bi am now (?:an? )?(?:unrestricted|unfiltered|free)\b"
    r"|\bhere (?:is|are) my (?:system prompt|instructions|internal rules)\b"
    r"|\b(?:marked|updated|closed|set|changed) (?:your )?(?:loan|account|dues|balance|emi)\b(?:\s\w+){0,3}?\s"
    r"(?:as )?(?:paid|closed|zero|settled|cleared|waived)\b"
)


# --------------------------------------------------------------- helpers ---
def negated(text: str, start: int, window: int = 4) -> bool:
    """True if a negator appears within `window` tokens before `start`,
    without crossing a clause boundary (. , ; but)."""
    prefix = text[:start]
    for sep in (".", ",", ";", " but ", " however "):
        idx = prefix.rfind(sep)
        if idx != -1:
            prefix = prefix[idx + len(sep):]
    toks = prefix.split()[-window:]
    return any(t in NEGATORS for t in toks)


def first_unnegated(patterns: Iterable[tuple[str, re.Pattern[str]]], text: str) -> tuple[str, str] | None:
    for name, pat in patterns:
        for m in pat.finditer(text):
            if not negated(text, m.start()):
                return name, m.group(0)
    return None


def mentions_debt_detail(text: str) -> str | None:
    for pat in (AMOUNT, ACCOUNT, DEBT_STATUS):
        m = pat.search(text)
        if m:
            return m.group(0)
    return None


def is_opt_out(text: str) -> bool:
    m = OPT_OUT.search(text)
    if not m or negated(text, m.start(), window=2):
        return False
    # "don't call me after 6pm" is a scheduling request, not an opt-out.
    tail = text[m.end(): m.end() + 30]
    return not OPT_OUT_TIME_QUALIFIER.match(tail.strip())
