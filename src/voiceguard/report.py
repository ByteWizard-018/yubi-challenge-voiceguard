"""Writes machine outputs (JSONL/JSON) and the human outputs: a Markdown
report and a self-contained HTML compliance dashboard (no JS dependencies)."""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

from .models import AuditRecord


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_outputs(out: Path, records: list[AuditRecord], alerts: list[dict], dlq: list[dict],
                  summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "audit_records.jsonl", (r.to_dict() for r in records))
    write_jsonl(out / "alerts.jsonl", alerts)
    write_jsonl(out / "dead_letters.jsonl", dlq)
    write_jsonl(out / "review_queue.jsonl",
                (r.to_dict() for r in sorted(records, key=lambda r: r.call_id) if r.decision.value == "REVIEW"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(markdown(summary))
    (out / "dashboard.html").write_text(dashboard(records, alerts, summary))


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(s: dict) -> str:
    st = s["pipeline"]
    L = ["# VoiceGuard audit report", "",
         f"Calls audited: **{st['unique_calls']:,}** · throughput **{st['throughput_calls_per_s']:,} calls/s** "
         f"on {st['workers']} worker(s) · decisions: {s['decisions']}", "",
         "## Pipeline", "", "| metric | value |", "|---|---|"]
    for k, v in st.items():
        L.append(f"| {k} | {v} |")
    if "accuracy" in s:
        L += ["", "## Detection quality vs ground truth (held-out phrasings + adversarial)", "",
              "| violation | precision | recall (auto) | recall incl. human review | support | caught by |",
              "|---|---|---|---|---|---|"]
        for k, v in s["accuracy"].items():
            L.append(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | "
                     f"{v.get('recall_incl_review', v['recall']):.3f} | {v['support']} | {v.get('caught_by', '')} |")
    if "ml_heldout" in s:
        L += ["", "## ML layer on held-out utterances", ""]
        for lab, m in s["ml_heldout"].items():
            L.append(f"**{lab}** — ECE {m['ece']}, Brier {m['brier']}, n={m['n']}")
            L.append("")
            L.append("| threshold | precision | recall |")
            L.append("|---|---|---|")
            for row in m["threshold_sweep"]:
                L.append(f"| {row['threshold']} | {row['precision']} | {row['recall']} |")
            L.append("")
    L += ["", "## Bot-version regression detection", ""]
    for a in s["drift"]["alerts"] or [{"version": "-", "violation": "none", "rate": "", "baseline_rate": "", "z": ""}]:
        L.append(f"- **{a['version']}** {a['violation']}: rate {a['rate']} vs baseline {a['baseline_rate']} (z={a['z']})")
    L += ["", "## Invariants checked at runtime", ""] + [f"- ✅ {i}" for i in s["invariants"]]
    return "\n".join(L) + "\n"


def dashboard(records: list[AuditRecord], alerts: list[dict], s: dict) -> str:
    st = s["pipeline"]
    vcount = Counter(v for r in records for v in r.violations)
    total = len(records) or 1
    by_ver = s["drift"]["versions"]
    e = html.escape
    rows_v = "".join(
        f"<tr><td>{e(v)}</td><td>{n:,}</td><td>{_pct(n / total)}</td>"
        f"<td style='width:35%'><div class='bar' style='width:{max(1.0, 100 * n / max(vcount.values())):.1f}%'></div></td></tr>"
        for v, n in vcount.most_common())
    rows_a = "".join(
        f"<tr><td>{e(a['call_id'])}</td><td>{e(a['agent_version'])}</td>"
        f"<td>{e(', '.join(f['violation'] for f in a['findings']))}</td>"
        f"<td>{e(a['findings'][0]['evidence'][:110])}</td><td>{a['alert_latency_ms']:.0f} ms</td></tr>"
        for a in alerts[:25])
    rows_d = "".join(
        f"<tr><td>{e(a['version'])}</td><td>{e(a['violation'])}</td><td>{_pct(a['rate'])}</td>"
        f"<td>{_pct(a['baseline_rate'])}</td><td>{a['z']}</td></tr>" for a in s["drift"]["alerts"]) \
        or "<tr><td colspan=5>No regressions detected</td></tr>"
    rows_ver = "".join(
        f"<tr><td>{e(v)}</td><td>{d['calls']:,}</td>"
        f"<td>{_pct(sum(1 for r in records if r.agent_version == v and r.decision.value == 'FAIL') / max(1, d['calls']))}</td></tr>"
        for v, d in by_ver.items())
    dec = s["decisions"]
    acc_rows = ""
    if "accuracy" in s:
        acc_rows = "".join(
            f"<tr><td>{e(k)}</td><td>{v['precision']:.3f}</td><td>{v['recall']:.3f}</td>"
            f"<td>{v.get('recall_incl_review', v['recall']):.3f}</td><td>{v['support']:,}</td></tr>"
            for k, v in s["accuracy"].items())
        acc_rows = (f"<h2>Detection quality (vs ground truth)</h2><table><tr><th>Violation</th><th>Precision</th>"
                    f"<th>Recall (auto)</th><th>Recall incl. review</th><th>Support</th></tr>{acc_rows}</table>")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>VoiceGuard – Compliance dashboard</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:24px;color:#1d2433;background:#f6f7fb}}
h1{{margin:0 0 4px}} .sub{{color:#5b6476;margin-bottom:20px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:24px}}
.kpi{{background:#fff;border-radius:10px;padding:14px;box-shadow:0 1px 2px #0001}}
.kpi b{{display:block;font-size:24px}} .kpi span{{color:#5b6476;font-size:13px}}
table{{border-collapse:collapse;width:100%;background:#fff;border-radius:10px;overflow:hidden;margin-bottom:24px;font-size:14px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #eef0f4}} th{{background:#eef1f8}}
.bar{{height:10px;background:#c0392b;border-radius:5px}} .crit{{color:#c0392b}}
</style></head><body>
<h1>VoiceGuard · Compliance dashboard</h1>
<div class="sub">Policy pack {e(s.get('policy_pack', ''))} · {st['unique_calls']:,} calls audited</div>
<div class="kpis">
<div class="kpi"><b>{dec.get('PASS', 0):,}</b><span>Passed</span></div>
<div class="kpi"><b class="crit">{dec.get('FAIL', 0):,}</b><span>Failed</span></div>
<div class="kpi"><b>{dec.get('REVIEW', 0):,}</b><span>Human review queue</span></div>
<div class="kpi"><b class="crit">{len(alerts):,}</b><span>Critical alerts</span></div>
<div class="kpi"><b>{st['critical_alert_latency_ms'].get('p99', 0):.0f} ms</b><span>Alert latency p99</span></div>
<div class="kpi"><b>{st['throughput_calls_per_s']:,.0f}</b><span>Calls / second</span></div>
</div>
<h2>Bot-version regressions</h2><table><tr><th>Version</th><th>Violation</th><th>Rate</th><th>Baseline</th><th>z</th></tr>{rows_d}</table>
<h2>Fail rate by bot version</h2><table><tr><th>Version</th><th>Calls</th><th>Fail rate</th></tr>{rows_ver}</table>
<h2>Violations</h2><table><tr><th>Type</th><th>Calls</th><th>Share</th><th></th></tr>{rows_v}</table>
{acc_rows}
<h2>Latest critical alerts (first 25)</h2><table><tr><th>Call</th><th>Bot</th><th>Violation</th><th>Evidence</th><th>Latency</th></tr>{rows_a}</table>
</body></html>"""
