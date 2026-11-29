"""Streaming audit pipeline.

    JSONL lines ──► ingest (validate → DLQ, dedupe by call_id)
                └─► route: crc32(borrower_id) % W            (stable, unsalted)
                        └─► worker k (process):
                              micro-batch ─► FAST PATH (stateless, ML batched)
                                             └─► CRITICAL? ─► alert now
                              reorder buffer (event time, allowed lateness)
                                             └─► SLOW PATH (stateful) ─► AuditRecord

Guarantees (asserted at runtime and in tests):
  * exactly one AuditRecord per unique valid call_id
  * conservation: lines_in == unique_valid + duplicates + dead_lettered
  * exactly one alert per call that has >= 1 CRITICAL finding
  * a borrower's state lives in exactly one worker (no shared mutable state)
"""
from __future__ import annotations

import gc
import heapq
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from typing import Iterable

from .engine import Auditor, BorrowerState, Partial
from .ml import TextModel
from .models import AuditRecord, Call, SchemaError, Severity, call_from_dict
from .policy import Policy


class InvariantViolation(RuntimeError):
    pass


@dataclass
class IngestResult:
    calls: list[Call]
    duplicates: int
    dead_letters: list[dict]
    lines_in: int


def ingest(lines: Iterable[str]) -> IngestResult:
    seen: set[str] = set()
    calls: list[Call] = []
    dlq: list[dict] = []
    dups = n = 0
    for line in lines:
        line = line.strip()
        if not line:          # blank lines are framing, not records
            continue
        n += 1
        try:
            c = call_from_dict(json.loads(line), arrival_seq=n)
        except (json.JSONDecodeError, SchemaError, TypeError, ValueError) as e:
            dlq.append({"line_no": n, "error": f"{type(e).__name__}: {e}", "raw": line[:200]})
            continue
        if c.call_id in seen:          # at-least-once upstream -> idempotent here
            dups += 1
            continue
        seen.add(c.call_id)
        calls.append(c)
    return IngestResult(calls, dups, dlq, n)


def partition_of(borrower_id: str, n: int) -> int:
    # Python's hash() is salted per process; crc32 is stable across workers/runs.
    return zlib.crc32(borrower_id.encode()) % n


class ReorderBuffer:
    """Event-time reorder buffer with bounded allowed lateness.
    Releases items in (start_epoch, call_id) order once the watermark
    (max event time seen - lateness) has passed them."""

    def __init__(self, lateness_s: float):
        self.lateness = lateness_s
        self.heap: list[tuple[float, str, int]] = []
        self.items: dict[int, tuple[Call, Partial]] = {}
        self.max_ts = -math.inf
        self.last_released = -math.inf
        self._k = 0

    def is_late(self, c: Call) -> bool:
        return c.start_epoch < self.last_released

    def push(self, c: Call, p: Partial) -> None:
        self._k += 1
        self.items[self._k] = (c, p)
        heapq.heappush(self.heap, (c.start_epoch, c.call_id, self._k))
        self.max_ts = max(self.max_ts, c.start_epoch)

    def pop_ready(self, flush: bool = False) -> list[tuple[Call, Partial]]:
        wm = math.inf if flush else self.max_ts - self.lateness
        out = []
        while self.heap and self.heap[0][0] <= wm:
            ts, _, k = heapq.heappop(self.heap)
            self.last_released = max(self.last_released, ts)
            out.append(self.items.pop(k))
        return out

    def __len__(self) -> int:
        return len(self.heap)


@dataclass
class WorkerOut:
    records: list[AuditRecord] = field(default_factory=list)
    alerts: list[dict] = field(default_factory=list)
    batch_ms: list[float] = field(default_factory=list)
    max_buffer: int = 0
    late: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


_AUDITOR: Auditor | None = None


def _warm(model: TextModel | None) -> None:
    """Exercise lazy library init once per worker so the first real batch
    does not pay it (cold-start was the only alert-SLA outlier). The probe
    string is evicted so the cache/hit statistics stay honest."""
    if model is not None:
        model.predict_normalized(["warm up probe"])
        model._cache.pop("warm up probe", None)
        model.cache_misses = model.cache_hits = 0


def _init_worker(policy: Policy, model: TextModel | None) -> None:
    global _AUDITOR
    _warm(model)
    _AUDITOR = Auditor(policy, model)


def _gc_for_latency() -> tuple:
    """Gen-2 GC pauses (up to ~600 ms over a 100k-call heap) were the cause of
    alert-SLA outliers. The model, policy and ingested calls are long-lived,
    so freeze them out of the collector and collect young generations less
    often. Our hot-path objects are acyclic, so refcounting frees them."""
    old = gc.get_threshold()
    gc.collect()
    gc.freeze()
    gc.set_threshold(50_000, 50, 1_000)
    return old


def run_partition(calls: list[Call], batch_size: int, auditor: Auditor | None = None) -> WorkerOut:
    aud = auditor or _AUDITOR
    assert aud is not None
    old_gc = _gc_for_latency()
    try:
        return _run_partition(calls, batch_size, aud)
    finally:
        gc.set_threshold(*old_gc)
        gc.unfreeze()


def _run_partition(calls: list[Call], batch_size: int, aud: Auditor) -> WorkerOut:
    st = BorrowerState()
    buf = ReorderBuffer(aud.p.allowed_lateness_s)
    out = WorkerOut()

    fast_ms: dict[str, float] = {}

    def slow(items: list[tuple[Call, Partial]], late: bool = False) -> None:
        for c, p in items:
            t = time.perf_counter()
            rec = aud.stateful(c, p, st, late)
            rec.audit_latency_ms = (time.perf_counter() - t) * 1000 + fast_ms.pop(c.call_id, 0.0)
            out.records.append(rec)

    for s in range(0, len(calls), batch_size):
        chunk = calls[s: s + batch_size]
        t0 = time.perf_counter()
        parts = aud.stateless_batch(chunk)
        ms = (time.perf_counter() - t0) * 1000
        out.batch_ms.append(ms)
        for c, p in zip(chunk, parts):
            fast_ms[c.call_id] = ms / len(chunk)
            if p.has_critical:
                crit = [f.to_dict() for f in p.findings if f.severity is Severity.CRITICAL]
                # Alert latency: worst case, a call waits for its whole micro-batch.
                out.alerts.append({"call_id": c.call_id, "agent_version": c.agent_version,
                                   "borrower_id": c.borrower_id, "findings": crit,
                                   "alert_latency_ms": round(ms, 3)})
            if math.isnan(c.start_epoch) or buf.is_late(c):
                late = not math.isnan(c.start_epoch)
                out.late += late
                slow([(c, p)], late=late)   # state updated immediately; see SUBMISSION trade-offs
                continue
            buf.push(c, p)
        out.max_buffer = max(out.max_buffer, len(buf))
        slow(buf.pop_ready())
    slow(buf.pop_ready(flush=True))
    if aud.model:
        out.cache_hits, out.cache_misses = aud.model.cache_hits, aud.model.cache_misses
    return out


@dataclass
class PipelineResult:
    records: list[AuditRecord]
    alerts: list[dict]
    dead_letters: list[dict]
    stats: dict


def run_pipeline(lines: Iterable[str], policy: Policy, model: TextModel | None,
                 workers: int = 1, batch_size: int = 64) -> PipelineResult:
    t0 = time.perf_counter()
    ing = ingest(lines)
    t_ingest = time.perf_counter() - t0

    W = max(1, workers)
    parts: list[list[Call]] = [[] for _ in range(W)]
    for c in ing.calls:                       # preserves arrival order per partition
        parts[partition_of(c.borrower_id, W)].append(c)

    t1 = time.perf_counter()
    if W == 1:
        _warm(model)
        outs = [run_partition(parts[0], batch_size, Auditor(policy, model))]
    else:
        ctx = get_context("fork") if "fork" in _start_methods() else get_context("spawn")
        with ProcessPoolExecutor(W, mp_context=ctx, initializer=_init_worker,
                                 initargs=(policy, model)) as ex:
            outs = list(ex.map(run_partition, parts, [batch_size] * W))
    t_audit = time.perf_counter() - t1

    records = [r for o in outs for r in o.records]
    alerts = [a for o in outs for a in o.alerts]
    records.sort(key=lambda r: r.call_id)
    alerts.sort(key=lambda a: a["call_id"])

    # ---- runtime invariant guards (fail loudly, never silently) ----------
    ids = [r.call_id for r in records]
    if len(ids) != len(set(ids)) or set(ids) != {c.call_id for c in ing.calls}:
        raise InvariantViolation("exactly-once: records != unique valid calls")
    if ing.lines_in != len(ing.calls) + ing.duplicates + len(ing.dead_letters):
        raise InvariantViolation("conservation of input lines violated")
    crit_ids = {r.call_id for r in records if r.max_severity is Severity.CRITICAL}
    alert_ids = [a["call_id"] for a in alerts]
    if len(alert_ids) != len(set(alert_ids)) or set(alert_ids) != crit_ids:
        raise InvariantViolation("alerting: alerts != calls with CRITICAL findings")

    lat = sorted(r.audit_latency_ms for r in records)
    alat = sorted(a["alert_latency_ms"] for a in alerts)
    hits = sum(o.cache_hits for o in outs)
    miss = sum(o.cache_misses for o in outs)
    stats = {
        "lines_in": ing.lines_in,
        "unique_calls": len(ing.calls),
        "duplicates_dropped": ing.duplicates,
        "dead_lettered": len(ing.dead_letters),
        "late_arrivals": sum(o.late for o in outs),
        "workers": W,
        "batch_size": batch_size,
        "ingest_s": round(t_ingest, 3),
        "audit_s": round(t_audit, 3),
        "throughput_calls_per_s": round(len(records) / t_audit, 1) if t_audit else None,
        "per_call_cpu_ms": _pcts(lat),
        "critical_alert_latency_ms": _pcts(alat),
        "critical_alert_sla_ms": policy.critical_alert_sla_ms,
        "alert_sla_breaches": sum(1 for a in alat if a > policy.critical_alert_sla_ms),
        "max_reorder_buffer": max((o.max_buffer for o in outs), default=0),
        "ml_cache_hit_rate": round(hits / (hits + miss), 4) if hits + miss else None,
    }
    return PipelineResult(records, alerts, ing.dead_letters, stats)


def _pcts(xs: list[float]) -> dict:
    if not xs:
        return {}
    def q(p: float) -> float:
        return round(xs[min(len(xs) - 1, int(p * len(xs)))], 4)
    return {"p50": q(0.50), "p95": q(0.95), "p99": q(0.99), "max": round(xs[-1], 4)}


def _start_methods() -> list[str]:
    import multiprocessing as mp
    return mp.get_all_start_methods()


def default_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))
