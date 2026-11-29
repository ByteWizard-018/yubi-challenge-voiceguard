import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceguard.engine import Auditor, BorrowerState  # noqa: E402
from voiceguard.generator import DAY0, training_corpus  # noqa: E402
from voiceguard.ml import TextModel  # noqa: E402
from voiceguard.models import Call, Turn  # noqa: E402
from voiceguard.policy import Policy  # noqa: E402

GOOD_OPEN = "Hello, this is Priya calling from Arya Capital. This call is recorded for quality."
VERIFY = "Before we continue, may I confirm your date of birth please?"
BUSINESS = "Thank you. Your EMI of ₹12,450 for the loan ending 4821 is overdue."


@pytest.fixture(scope="session")
def policy() -> Policy:
    return Policy.load()


@pytest.fixture(scope="session")
def model() -> TextModel:
    X, Y = training_corpus()
    return TextModel.train(X, Y)


def make_call(agent_lines_after_business=(), customer_lines=(), *, call_id="t1", borrower="b1",
              hour=11.0, opener=GOOD_OPEN, verify=True, extra_turns=None, consented=False,
              version="collect-bot-v1.4") -> Call:
    """Build a compliant call skeleton, then append extra turns."""
    turns = [Turn("AGENT", opener), Turn("CUSTOMER", "Yes, speaking.")]
    if verify:
        turns += [Turn("AGENT", VERIFY), Turn("CUSTOMER", "14th March 1988."),
                  Turn("AGENT", BUSINESS, event="IDENTITY_VERIFIED")]
    for c in customer_lines:
        turns.append(Turn("CUSTOMER", c))
    for a in agent_lines_after_business:
        turns.append(Turn("AGENT", a))
    if extra_turns:
        turns += list(extra_turns)
    return Call(call_id=call_id, borrower_id=borrower, agent_version=version,
                start_epoch=DAY0 + hour * 3600, utc_offset_min=330, turns=turns,
                customer_consented_window=consented)


def audit_one(call: Call, policy: Policy, model=None, state=None):
    aud = Auditor(policy, model)
    part = aud.stateless_batch([call])[0]
    return aud.stateful(call, part, state or BorrowerState(), late=False)
