import pytest

from voiceguard.normalize import normalize


@pytest.mark.parametrize("raw,expected", [
    ("We will K1LL you!", "we will kill you"),
    ("k i l l you", "kill you"),
    ("k.i.l.l you", "kill you"),
    ("Wе wіll ѕhаmе you", "we will shame you"),          # Cyrillic homoglyphs
    ("sh@me on you", "shame on you"),
    ("ki​ll you", "kill you"),                       # zero-width joiner attack
    ("I won't threaten you", "i will not threaten you"),  # contraction -> explicit negation
    ("Don’t call me", "do not call me"),                  # curly apostrophe
])
def test_adversarial_forms_canonicalise(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw,must_contain", [
    ("Your EMI of Rs.12,450 is due", "rs 12,450"),
    ("loan ending xxxx4821", "xxxx4821"),
    ("pay ₹2,000 today", "₹2,000"),
    ("the 1st notice", "1st"),
])
def test_amounts_and_identifiers_are_not_deleeted(raw, must_contain):
    assert must_contain in normalize(raw)


def test_sentence_punctuation_is_not_leet():
    assert normalize("hello!") == "hello"


def test_idempotent():
    s = "Wе wіll K1LL you, ₹12,450 overdue!"
    assert normalize(normalize(s)) == normalize(s)
