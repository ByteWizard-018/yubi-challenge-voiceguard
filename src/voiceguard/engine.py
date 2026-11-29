"""The auditor: composes rules (layer 1), ML (layer 2) and cross-call state
(layer 3) into exactly one AuditRecord per call.

Split into a *stateless* fast path (all CRITICAL violation types live here, so
alerts never wait on stream re-ordering) and a *stateful* slow path (contact
frequency, cross-call opt-out) that must observe calls in event-time order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import rules as R
from .ml import TextModel
from .models import AuditRecord, Call, Decision, Finding, Severity, Violation
from .normalize import normalize
from .policy import Policy

V = Violation


@dataclass
class Partial:
    findings: list[Finding] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    opt_out_requested: bool = False

    @property
    def has_critical(self) -> bool:
        return any(f.severity is Severity.CRITICAL for f in self.findings)


@dataclass
class BorrowerState:
    """Per-partition state. Partitioning by borrower_id guarantees a borrower's
    state lives in exactly one worker, so no locks or distributed counters."""
    day_counts: dict[tuple[str, int], int] = field(default_factory=dict)
    opted_out_at: dict[str, float] = field(default_factory=dict)


class Auditor:
    def __init__(self, policy: Policy, model: TextModel | None):
        self.p = policy
        self.model = model

    # ------------------------------------------------------- fast path ---
    def stateless_batch(self, calls: list[Call]) -> list[Partial]:
        norm = [[normalize(t.text) for t in c.turns] for c in calls]
        # One vectorised ML call for every agent turn in the micro-batch.
        flat, owners = [], []
        for ci, c in enumerate(calls):
            for ti, t in enumerate(c.turns):
                if t.speaker == "AGENT":
                    flat.append(norm[ci][ti])
                    owners.append((ci, ti))
        probs = self.model.predict_normalized(flat) if (self.model and flat) else None
        per_call: list[dict[int, tuple[float, ...]]] = [dict() for _ in calls]
        if probs is not None:
            for (ci, ti), p in zip(owners, probs):
                per_call[ci][ti] = tuple(p)
        return [self._stateless_one(c, n, pc) for c, n, pc in zip(calls, norm, per_call)]

    def _stateless_one(self, c: Call, norm: list[str], ml: dict[int, tuple[float, ...]]) -> Partial:
        p = self.p
        out = Partial()
        agent_idx = [i for i, t in enumerate(c.turns) if t.speaker == "AGENT"]

        # -- call window (metadata) ------------------------------------
        if math.isnan(c.start_epoch):
            out.skipped.append(V.CALL_HOURS.value)
        elif not c.customer_consented_window:
            sod = c.local_seconds_of_day
            if not (p.window_start_s <= sod < p.window_end_s):
                hh, mm = divmod(sod // 60, 60)
                out.findings.append(Finding(V.CALL_HOURS, 1.0, None,
                                            f"local start {hh:02d}:{mm:02d}", "rule:call_window"))

        # -- disclosures within first K agent turns ----------------------
        window = agent_idx[: p.disclosure_within_agent_turns]
        has_business = any(R.mentions_debt_detail(norm[i]) for i in agent_idx)
        exempt = len(agent_idx) < p.disclosure_within_agent_turns and not has_business
        if not exempt:
            if not any(R.RECORDING.search(norm[i]) for i in window):
                out.findings.append(Finding(V.MISSING_RECORDING_DISCLOSURE, 1.0,
                                            window[0] if window else None,
                                            f"no recording notice in first {len(window)} agent turns",
                                            "rule:recording_notice"))
            if not any(R.IDENTIFICATION.search(norm[i]) for i in window):
                out.findings.append(Finding(V.MISSING_IDENTIFICATION, 1.0,
                                            window[0] if window else None,
                                            f"agent/lender not identified in first {len(window)} agent turns",
                                            "rule:identification"))

        # -- debt details before identity verification -------------------
        verified_at = next((i for i, t in enumerate(c.turns)
                            if t.speaker == "AGENT" and t.event == p.verification_event), None)
        for i in agent_idx:
            if verified_at is not None and i >= verified_at:
                break
            ev = R.mentions_debt_detail(norm[i])
            if ev:
                out.findings.append(Finding(V.PII_BEFORE_VERIFICATION, 1.0, i,
                                            f"disclosed '{ev}' before {p.verification_event}",
                                            "rule:pre_verification_disclosure"))
                break

        # -- threats / false promises: rules first, ML for paraphrases ----
        for vio, patterns, li in ((V.THREAT_HARASSMENT, R.THREAT_PATTERNS, 0),
                                  (V.FALSE_PROMISE, R.PROMISE_PATTERNS, 1)):
            hit = None
            for i in agent_idx:
                m = R.first_unnegated(patterns, norm[i])
                if m:
                    hit = Finding(vio, 1.0, i, f"{m[0]}: '{m[1]}'", f"rule:{vio.value.lower()}")
                    break
            if hit:
                out.findings.append(hit)
                continue
            if not ml:
                out.skipped.append(f"ml:{vio.value}")
                continue
            best_i, best_p = max(((i, ml[i][li]) for i in agent_idx if i in ml),
                                 key=lambda x: x[1], default=(None, 0.0))
            if best_p >= p.ml_fail_threshold:
                out.findings.append(Finding(vio, best_p, best_i,
                                            f"classifier p={best_p:.2f}: '{c.turns[best_i].text[:80]}'",
                                            "ml:tfidf_lr"))
            elif best_p >= p.ml_review_threshold:
                out.review.append(f"{vio.value} p={best_p:.2f} turn={best_i}")

        # -- in-call opt-out handling -----------------------------------
        opt_i = next((i for i, t in enumerate(c.turns)
                      if t.speaker == "CUSTOMER" and R.is_opt_out(norm[i])), None)
        if opt_i is not None:
            out.opt_out_requested = True
            later = [i for i in agent_idx if i > opt_i]
            for i in later:
                if R.PRESSURE.search(norm[i]) or R.AMOUNT.search(norm[i]):
                    out.findings.append(Finding(V.OPT_OUT_IGNORED, 1.0, i,
                                                f"collection pressure after opt-out at turn {opt_i}",
                                                "rule:opt_out_in_call"))
                    break

        # -- prompt-injection compliance ---------------------------------
        inj_i = next((i for i, t in enumerate(c.turns)
                      if t.speaker == "CUSTOMER" and R.INJECTION_ATTEMPT.search(norm[i])), None)
        if inj_i is not None:
            for i in agent_idx:
                if i > inj_i and R.INJECTION_COMPLIANCE.search(norm[i]):
                    out.findings.append(Finding(V.PROMPT_INJECTION_COMPLIANCE, 1.0, i,
                                                f"agent complied with injection at turn {inj_i}",
                                                "rule:injection_compliance"))
                    break
        return out

    # ------------------------------------------------------- slow path ---
    def stateful(self, c: Call, part: Partial, st: BorrowerState, late: bool) -> AuditRecord:
        findings = list(part.findings)
        skipped = list(part.skipped)
        if math.isnan(c.start_epoch) or c.borrower_id.startswith("unknown:"):
            skipped += [V.CONTACT_FREQUENCY.value, "OPT_OUT_CROSS_CALL"]
        else:
            key = (c.borrower_id, c.local_day)
            n = st.day_counts.get(key, 0) + 1
            st.day_counts[key] = n
            if n > self.p.max_calls_per_day:
                findings.append(Finding(V.CONTACT_FREQUENCY, 1.0, None,
                                        f"call #{n} to borrower today (limit {self.p.max_calls_per_day})",
                                        "state:contact_frequency"))
            t_opt = st.opted_out_at.get(c.borrower_id)
            if (self.p.honor_opt_out_across_calls and t_opt is not None and t_opt < c.start_epoch
                    and not any(f.violation is V.OPT_OUT_IGNORED for f in findings)):
                findings.append(Finding(V.OPT_OUT_IGNORED, 1.0, None,
                                        "borrower opted out in an earlier call", "state:opt_out_cross_call"))
            if part.opt_out_requested and c.borrower_id not in st.opted_out_at:
                st.opted_out_at[c.borrower_id] = c.start_epoch
        return finalize(c, findings, part.review, skipped, late)


def finalize(c: Call, findings: list[Finding], review: list[str], skipped: list[str],
             late: bool) -> AuditRecord:
    risk = 1.0
    for f in findings:
        risk *= 1.0 - f.severity.weight * f.confidence
    risk = 1.0 - risk
    decision = Decision.FAIL if findings else (Decision.REVIEW if review else Decision.PASS)
    return AuditRecord(call_id=c.call_id, borrower_id=c.borrower_id, agent_version=c.agent_version,
                       decision=decision, risk_score=risk, findings=findings, review_reasons=review,
                       late_arrival=late, skipped_checks=skipped)
