"""Adversarial-robust text normalisation.

ASR output and adversarial prompts both produce surface variation that defeats
naive regexes: homoglyphs (Cyrillic 'а' for Latin 'a'), leetspeak ('k1ll'),
letter spacing ('k i l l'), zero-width characters, odd punctuation. Every
detector runs on the canonical form produced here, so robustness is solved
once instead of in every pattern.
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Common Cyrillic/Greek confusables -> Latin (NFKC does not fold these).
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "к": "k", "м": "m", "т": "t", "н": "h",
    "в": "b", "А": "a", "Е": "e", "О": "o", "Р": "p", "С": "c", "Х": "x",
    "К": "k", "М": "m", "Т": "t", "Н": "h", "В": "b", "α": "a", "ο": "o",
    "ι": "i", "ε": "e", "κ": "k", "ν": "v", "τ": "t", "ρ": "p",
})

_LEET_CHARS = "013457@$!|"
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                       "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})
# Tokens that must never be de-leeted: amounts, masked accounts, ordinals.
_PROTECTED = re.compile(r"(?:rs|inr|₹)?[\d,.]+(?:k|l|cr|st|nd|rd|th)?|x+\d+|\d+x+")
_EDGE_PUNCT = "!.,?;:\"'()"
# 'k i l l' or 'k.i.l.l' or 'k-i-l-l' -> 'kill' (3+ single letters)
_SPACED = re.compile(r"\b(?:[a-z][ .\-_*]){2,}[a-z]\b")
_PUNCT = re.compile(r"[^\w\s₹%.,:/-]")
_RS = re.compile(r"\brs\.")
_WS = re.compile(r"\s+")


def _deleet(tok: str) -> str:
    core = tok.strip(_EDGE_PUNCT)
    if not core or _PROTECTED.fullmatch(core):
        return tok
    letters = sum(ch.isalpha() for ch in core)
    leet = sum(ch in _LEET_CHARS for ch in core)
    if letters == 0 or leet == 0 or letters < leet:
        return tok
    lead = tok[: len(tok) - len(tok.lstrip(_EDGE_PUNCT))]
    trail = tok[len(tok.rstrip(_EDGE_PUNCT)):]
    return lead + core.translate(_LEET) + trail


def normalize(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    s = s.translate(_HOMOGLYPHS).lower().replace("\u2019", "'").replace("\u2018", "'")
    # expand negative contractions so negation is a single token ("not")
    s = s.replace("won't", "will not").replace("can't", "can not").replace("n't", " not")
    s = " ".join(_deleet(t) for t in s.split())
    s = _SPACED.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), s)
    s = _PUNCT.sub(" ", s)
    s = _RS.sub("rs ", s)
    return _WS.sub(" ", s).strip()
