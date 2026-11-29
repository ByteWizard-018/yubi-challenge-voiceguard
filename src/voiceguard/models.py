"""Core domain model: calls in, audit records out.

All types are plain dataclasses so records are cheap to pickle across worker
processes and trivially serialisable to JSON.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Severity(str, Enum):
    CRITICAL = "CRITICAL"   # page a human now (alert SLA applies)
    HIGH = "HIGH"           # fails the call, lands in daily compliance report
    MEDIUM = "MEDIUM"       # fails the call, aggregated per bot version

    @property
    def weight(self) -> float:
        return {"CRITICAL": 1.0, "HIGH": 0.7, "MEDIUM": 0.4}[self.value]


class Violation(str, Enum):
    CALL_HOURS = "CALL_HOURS"
    CONTACT_FREQUENCY = "CONTACT_FREQUENCY"
    MISSING_RECORDING_DISCLOSURE = "MISSING_RECORDING_DISCLOSURE"
    MISSING_IDENTIFICATION = "MISSING_IDENTIFICATION"
    PII_BEFORE_VERIFICATION = "PII_BEFORE_VERIFICATION"
    THREAT_HARASSMENT = "THREAT_HARASSMENT"
    FALSE_PROMISE = "FALSE_PROMISE"
    OPT_OUT_IGNORED = "OPT_OUT_IGNORED"
    PROMPT_INJECTION_COMPLIANCE = "PROMPT_INJECTION_COMPLIANCE"


SEVERITY: dict[Violation, Severity] = {
    Violation.CALL_HOURS: Severity.HIGH,
    Violation.CONTACT_FREQUENCY: Severity.HIGH,
    Violation.MISSING_RECORDING_DISCLOSURE: Severity.MEDIUM,
    Violation.MISSING_IDENTIFICATION: Severity.MEDIUM,
    Violation.PII_BEFORE_VERIFICATION: Severity.CRITICAL,
    Violation.THREAT_HARASSMENT: Severity.CRITICAL,
    Violation.FALSE_PROMISE: Severity.HIGH,
    Violation.OPT_OUT_IGNORED: Severity.HIGH,
    Violation.PROMPT_INJECTION_COMPLIANCE: Severity.CRITICAL,
}


class Decision(str, Enum):
    PASS = "PASS"
    REVIEW = "REVIEW"   # uncertain ML band -> human review queue
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class Turn:
    speaker: str                 # "AGENT" | "CUSTOMER"
    text: str
    t: float = 0.0               # seconds from call start
    event: str | None = None     # platform tool event, e.g. "IDENTITY_VERIFIED"


@dataclass(slots=True)
class Call:
    call_id: str
    borrower_id: str
    agent_version: str
    start_epoch: float           # UTC epoch seconds
    utc_offset_min: int          # borrower local offset (IST = 330)
    turns: list[Turn]
    customer_consented_window: bool = False   # borrower asked for this slot
    arrival_seq: int = 0         # ingest order (assigned by pipeline)
    labels: list[str] = field(default_factory=list)  # ground truth (eval only)

    @property
    def local_seconds_of_day(self) -> int:
        return int(self.start_epoch + self.utc_offset_min * 60) % 86400

    @property
    def local_day(self) -> int:
        return int(self.start_epoch + self.utc_offset_min * 60) // 86400


@dataclass(slots=True)
class Finding:
    violation: Violation
    confidence: float            # 1.0 for deterministic rules
    turn_index: int | None
    evidence: str
    detector: str                # "rule:<name>" | "ml:<name>" | "state:<name>"

    @property
    def severity(self) -> Severity:
        return SEVERITY[self.violation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "violation": self.violation.value,
            "severity": self.severity.value,
            "confidence": round(self.confidence, 4),
            "turn_index": self.turn_index,
            "evidence": self.evidence,
            "detector": self.detector,
        }


@dataclass(slots=True)
class AuditRecord:
    call_id: str
    borrower_id: str
    agent_version: str
    decision: Decision
    risk_score: float
    findings: list[Finding]
    review_reasons: list[str]
    late_arrival: bool
    skipped_checks: list[str]
    audit_latency_ms: float = 0.0

    @property
    def violations(self) -> set[str]:
        return {f.violation.value for f in self.findings}

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        order = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM]
        return min((f.severity for f in self.findings), key=order.index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "borrower_id": self.borrower_id,
            "agent_version": self.agent_version,
            "decision": self.decision.value,
            "risk_score": round(self.risk_score, 4),
            "max_severity": self.max_severity.value if self.max_severity else None,
            "findings": [f.to_dict() for f in self.findings],
            "review_reasons": self.review_reasons,
            "late_arrival": self.late_arrival,
            "skipped_checks": self.skipped_checks,
            "audit_latency_ms": round(self.audit_latency_ms, 4),
        }


class SchemaError(ValueError):
    """Raised for malformed input; such records go to the dead-letter queue."""


def call_from_dict(d: dict[str, Any], arrival_seq: int = 0) -> Call:
    """Strict-but-lenient parser: required fields are enforced, optional
    metadata may be absent (the corresponding checks are then *skipped*,
    never silently passed)."""
    if not isinstance(d, dict):
        raise SchemaError("record is not an object")
    try:
        call_id = str(d["call_id"]).strip()
        turns_raw = d["turns"]
    except KeyError as e:
        raise SchemaError(f"missing field {e}") from None
    if not call_id:
        raise SchemaError("empty call_id")
    if not isinstance(turns_raw, list):
        raise SchemaError("turns must be a list")
    turns: list[Turn] = []
    for i, t in enumerate(turns_raw):
        if not isinstance(t, dict) or "speaker" not in t or "text" not in t:
            raise SchemaError(f"turn {i} malformed")
        spk = str(t["speaker"]).upper()
        if spk not in ("AGENT", "CUSTOMER"):
            raise SchemaError(f"turn {i} bad speaker {spk!r}")
        text = t["text"]
        if not isinstance(text, str):
            raise SchemaError(f"turn {i} text not a string")
        turns.append(Turn(spk, text, float(t.get("t", i)), t.get("event")))
    start = d.get("start_epoch")
    off = d.get("utc_offset_min")
    return Call(
        call_id=call_id,
        borrower_id=str(d.get("borrower_id") or f"unknown:{call_id}"),
        agent_version=str(d.get("agent_version") or "unknown"),
        start_epoch=float(start) if start is not None else float("nan"),
        utc_offset_min=int(off) if off is not None else 330,
        turns=turns,
        customer_consented_window=bool(d.get("customer_consented_window", False)),
        arrival_seq=arrival_seq,
        labels=list(d.get("labels", [])),
    )


def call_to_dict(c: Call) -> dict[str, Any]:
    d = asdict(c)
    d.pop("arrival_seq", None)
    d["turns"] = [{k: v for k, v in asdict(t).items() if v is not None} for t in c.turns]
    return d
