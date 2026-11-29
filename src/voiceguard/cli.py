"""Command-line entry point.

  python -m voiceguard run    --n 100000            # generate -> audit -> evaluate -> report
  python -m voiceguard audit  --input calls.jsonl   # audit any JSONL (out-of-sample data)
  python -m voiceguard bench  --n 100000 --workers 1,2,4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .evaluate import evaluate_text_model
from .generator import GenConfig, Generator, arrival_stream, training_corpus
from .metrics import confusion, drift, truth_from_calls
from .ml import TextModel
from .pipeline import default_workers, run_pipeline
from .policy import Policy
from .report import write_outputs

INVARIANTS = [
    "exactly one audit record per unique valid call_id (duplicates dropped idempotently)",
    "conservation: lines_in = unique_valid + duplicates + dead_lettered",
    "exactly one critical alert per call with >=1 CRITICAL finding",
    "borrower state owned by exactly one worker (stable crc32 partitioning)",
]


def _train() -> TextModel:
    X, Y = training_corpus()
    return TextModel.train(X, Y)


def _summary(res, policy: Policy, extra: dict) -> dict:
    return {
        "policy_pack": "collections-IN-v1",
        "pipeline": res.stats,
        "decisions": dict(Counter(r.decision.value for r in res.records)),
        "drift": drift(res.records, policy.drift_baseline_version, policy.drift_min_calls,
                       policy.drift_z_alert),
        "invariants": INVARIANTS,
        **extra,
    }


def _print(summary: dict) -> None:
    st = summary["pipeline"]
    print(f"\n== VoiceGuard: {st['unique_calls']:,} calls audited in {st['audit_s']}s "
          f"({st['throughput_calls_per_s']:,} calls/s, {st['workers']} workers)")
    print(f"   decisions: {summary['decisions']}  duplicates dropped: {st['duplicates_dropped']}  "
          f"dead-lettered: {st['dead_lettered']}  late: {st['late_arrivals']}")
    print(f"   critical alert latency ms: {st['critical_alert_latency_ms']}  SLA breaches: {st['alert_sla_breaches']}")
    if "accuracy" in summary:
        print(f"\n   {'violation':30s} {'prec':>6s} {'recall':>7s} {'+review':>8s} {'support':>8s}")
        for k, v in summary["accuracy"].items():
            print(f"   {k:30s} {v['precision']:6.3f} {v['recall']:7.3f} "
                  f"{v.get('recall_incl_review', v['recall']):8.3f} {v['support']:8d}")
    for a in summary["drift"]["alerts"]:
        print(f"   DRIFT ALERT {a['version']} {a['violation']}: {a['rate']} vs {a['baseline_rate']} (z={a['z']})")
    print("   invariants: all runtime guards passed\n")


def cmd_run(a) -> int:
    t0 = time.perf_counter()
    policy = Policy.load(a.policy)
    cfg = GenConfig(n_calls=a.n, seed=a.seed)
    calls = Generator(cfg).generate()
    lines = list(arrival_stream(calls, cfg))
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    (data / "eval_stream.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    model = _train()
    t_train = time.perf_counter() - t1
    res = run_pipeline(lines, policy, model, workers=a.workers or default_workers(), batch_size=a.batch)
    summary = _summary(res, policy, {
        "accuracy": confusion(res.records, truth_from_calls(calls)),
        "ml_heldout": evaluate_text_model(model),
        "timings_s": {"generate": round(t_gen, 2), "train": round(t_train, 2),
                      "total": round(time.perf_counter() - t0, 2)},
        "environment": _env(),
    })
    write_outputs(Path(a.out), res.records, res.alerts, res.dead_letters, summary)
    _print(summary)
    print(f"   outputs: {a.out}/ (report.md, dashboard.html, audit_records.jsonl, alerts.jsonl, ...)")
    print(f"   total wall time: {summary['timings_s']['total']}s")
    return 0


def cmd_audit(a) -> int:
    policy = Policy.load(a.policy)
    model = _train()
    with open(a.input, encoding="utf-8") as f:
        res = run_pipeline(f, policy, model, workers=a.workers or default_workers(), batch_size=a.batch)
    summary = _summary(res, policy, {"environment": _env()})
    write_outputs(Path(a.out), res.records, res.alerts, res.dead_letters, summary)
    _print(summary)
    return 0


def cmd_bench(a) -> int:
    policy = Policy.load(a.policy)
    cfg = GenConfig(n_calls=a.n, seed=a.seed)
    lines = list(arrival_stream(Generator(cfg).generate(), cfg))
    rows = []
    for w in [int(x) for x in a.workers_list.split(",")]:
        for cache in (True, False):
            model = _train()
            if not cache:
                model.cache_size = 0
            res = run_pipeline(lines, policy, model, workers=w, batch_size=a.batch)
            st = res.stats
            rows.append({"workers": w, "ml_cache": cache, "calls": st["unique_calls"],
                         "audit_s": st["audit_s"], "calls_per_s": st["throughput_calls_per_s"],
                         "per_call_ms_p99": st["per_call_cpu_ms"]["p99"],
                         "alert_ms_p99": st["critical_alert_latency_ms"].get("p99")})
            print(json.dumps(rows[-1]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "bench.json").write_text(json.dumps({"rows": rows, "environment": _env()}, indent=2))
    return 0


def _env() -> dict:
    import os
    import platform
    import numpy
    import sklearn
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpus": os.cpu_count(), "numpy": numpy.__version__, "sklearn": sklearn.__version__}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceguard")
    ap.add_argument("--policy", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=100_000)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--batch", type=int, default=64)
    r.add_argument("--out", default="reports")
    r.add_argument("--data", default="data")
    r.set_defaults(fn=cmd_run)
    au = sub.add_parser("audit")
    au.add_argument("--input", required=True)
    au.add_argument("--workers", type=int, default=0)
    au.add_argument("--batch", type=int, default=64)
    au.add_argument("--out", default="reports/audit")
    au.set_defaults(fn=cmd_audit)
    b = sub.add_parser("bench")
    b.add_argument("--n", type=int, default=100_000)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--workers-list", default="1,2")
    b.add_argument("--batch", type=int, default=64)
    b.add_argument("--out", default="reports")
    b.set_defaults(fn=cmd_bench)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
