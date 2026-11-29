"""Evaluation: per-violation precision/recall, ML calibration, and bot-version
regression detection (the "continuous" part of continuous auditing)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .models import AuditRecord, Call, Violation


def confusion(records: list[AuditRecord], truth: dict[str, set[str]]) -> dict:
    per: dict[str, Counter] = {v.value: Counter() for v in Violation}
    any_c = Counter()
    by_detector: dict[str, Counter] = defaultdict(Counter)
    routed: Counter = Counter()
    for r in records:
        gt = truth.get(r.call_id, set())
        pred = r.violations
        for v in per:
            if v in pred and v in gt:
                per[v]["tp"] += 1
            elif v in pred:
                per[v]["fp"] += 1
            elif v in gt:
                per[v]["fn"] += 1
        any_c["tp" if pred and gt else "fp" if pred else "fn" if gt else "tn"] += 1
        for f in r.findings:
            if f.violation.value in gt:
                by_detector[f.violation.value][f.detector.split(":")[0]] += 1
        for v in gt:
            if v not in pred and any(rr.startswith(v) for rr in r.review_reasons):
                routed[v] += 1
    out = {}
    for v, c in per.items():
        sup = c["tp"] + c["fn"]
        out[v] = _prf(c) | {"support": sup,
                            "recall_incl_review": round((c["tp"] + routed[v]) / sup, 4) if sup else 1.0,
                            "caught_by": dict(by_detector.get(v, {}))}
    out["ANY_VIOLATION"] = _prf(any_c) | {"support": any_c["tp"] + any_c["fn"]}
    return out


def _prf(c: Counter) -> dict:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4)}


def calibration(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error, Brier score and reliability table."""
    edges = np.linspace(0, 1, bins + 1)
    table, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if not m.any():
            continue
        conf, acc = float(probs[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                      "mean_p": round(conf, 3), "observed": round(acc, 3)})
    return {"ece": round(float(ece), 4), "brier": round(float(np.mean((probs - y) ** 2)), 4),
            "reliability": table}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


def drift(records: list[AuditRecord], baseline: str, min_calls: int, z_alert: float) -> dict:
    """Two-proportion z-test of each bot version's per-violation rate against
    the baseline version. Catches a regressed release (e.g. a prompt change
    that makes the bot over-promise) within one day of traffic."""
    n: Counter = Counter(r.agent_version for r in records)
    k: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for v in r.violations:
            k[r.agent_version][v] += 1
    report = {"versions": {}, "alerts": []}
    for ver in sorted(n):
        report["versions"][ver] = {
            "calls": n[ver],
            "rates": {v.value: {"rate": round(k[ver][v.value] / n[ver], 5),
                                "ci95": wilson(k[ver][v.value], n[ver])} for v in Violation},
        }
    if baseline not in n:
        return report
    nb = n[baseline]
    for ver in n:
        if ver == baseline or n[ver] < min_calls:
            continue
        for v in Violation:
            k1, k0 = k[ver][v.value], k[baseline][v.value]
            p1, p0 = k1 / n[ver], k0 / nb
            pp = (k1 + k0) / (n[ver] + nb)
            se = math.sqrt(pp * (1 - pp) * (1 / n[ver] + 1 / nb)) if 0 < pp < 1 else 0
            z = (p1 - p0) / se if se else 0.0
            if z >= z_alert:
                report["alerts"].append({"version": ver, "violation": v.value,
                                         "rate": round(p1, 4), "baseline_rate": round(p0, 4),
                                         "z": round(z, 2)})
    return report


def truth_from_calls(calls: list[Call]) -> dict[str, set[str]]:
    return {c.call_id: set(c.labels) for c in calls}
