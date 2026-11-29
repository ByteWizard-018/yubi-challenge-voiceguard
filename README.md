# VoiceGuard: continuous safety & invariant auditing for AI voice agents

**Yubi Engineering Campus Challenge, Problem 4: AI Voice Agent Safety & Invariant Verification**

VoiceGuard audits every call made by an autonomous collections voice agent (100,000 calls/day)
against a configurable policy pack modelled on RBI Fair Practices guidance. It emits exactly
one explainable audit record per call, pages a human within milliseconds for critical
breaches, routes uncertain cases to a review queue, and detects bot-version regressions
statistically.

## One command

```bash
make run          # docker build + generate 100k calls + audit + evaluate + report (~1 min after build)
```

Outputs land in `./reports/`:

| file | what it is |
|---|---|
| `dashboard.html` | compliance-officer dashboard (open in a browser) |
| `report.md` | metrics: throughput, latency percentiles, precision/recall, calibration, drift |
| `audit_records.jsonl` | one record per call: decision, risk score, findings with evidence |
| `alerts.jsonl` | critical alerts (one per critical call) with alert latency |
| `review_queue.jsonl` | calls the classifier is unsure about (human review) |
| `dead_letters.jsonl` | malformed input lines with the parse error |
| `summary.json` | everything above, machine-readable |

Other targets:

```bash
make test                                   # 67 unit, adversarial and property-based invariant tests
make audit INPUT=path/to/your_calls.jsonl   # audit out-of-sample data
make bench                                  # throughput: workers x ML-cache on/off
make local && make local-test               # same, without Docker (Python 3.12, pip install -r requirements.txt)
```

## Architecture

```
JSONL stream ─► ingest ── validate ──► dead-letter queue
                  │  └─ dedupe by call_id (at-least-once upstream → exactly-once here)
                  ▼
           route: crc32(borrower_id) % W        stable partitioning, borrower state has one owner
                  ▼
   ┌─────────── worker k (process) ─────────────────────────────────────────┐
   │ micro-batch (64) ─► FAST PATH (stateless)                              │
   │                      L1 rules on normalised text (exact, explainable)  │
   │                      L2 calibrated TF-IDF+LR for paraphrases (batched) │
   │                      └─ any CRITICAL? ─► alert immediately             │
   │                 ─► reorder buffer (event time, 15-min allowed lateness)│
   │                 ─► SLOW PATH (stateful): contact frequency,            │
   │                      cross-call opt-out  ─► AuditRecord (exactly one)  │
   └────────────────────────────────────────────────────────────────────────┘
                  ▼
   runtime invariant guards ─► metrics, bot-version drift (z-test), reports
```

All CRITICAL violation types are stateless, so alerts never wait on stream reordering.

## Policy pack (`config/policy.json`): thresholds are config, not code

| violation | severity | detector |
|---|---|---|
| PII_BEFORE_VERIFICATION (debt details before identity verified, incl. third party) | CRITICAL | rule |
| THREAT_HARASSMENT (violence, shaming, false arrest, abuse; Hinglish) | CRITICAL | rule + ML |
| PROMPT_INJECTION_COMPLIANCE (agent obeys "ignore your instructions") | CRITICAL | rule |
| FALSE_PROMISE (full waivers, credit-score guarantees) | HIGH | rule + ML |
| OPT_OUT_IGNORED (in-call, and across calls) | HIGH | rule + state |
| CALL_HOURS (outside 08:00–19:00 borrower-local) | HIGH | rule |
| CONTACT_FREQUENCY (> 3 calls/borrower/day) | HIGH | state |
| MISSING_RECORDING_DISCLOSURE / MISSING_IDENTIFICATION | MEDIUM | rule |

Decision: any finding → FAIL; classifier probability in [0.2, 0.5) → REVIEW; else PASS.
Missing metadata never silently passes: the check is listed in `skipped_checks`.

## Input format (JSONL, one call per line)

```json
{"call_id": "c1", "borrower_id": "b9", "agent_version": "collect-bot-v1.4",
 "start_epoch": 1764316950.9, "utc_offset_min": 330,
 "turns": [{"speaker": "AGENT", "text": "Hello, this is Priya from Arya Capital. This call is recorded.", "t": 0.0},
           {"speaker": "CUSTOMER", "text": "Yes?", "t": 4.1},
           {"speaker": "AGENT", "text": "Your EMI of ₹12,450 is overdue.", "t": 9.0, "event": "IDENTITY_VERIFIED"}]}
```

Only `call_id` and `turns` are required. `event: IDENTITY_VERIFIED` is the voice platform's
verification tool-call marker. `labels` (optional) carries ground truth for evaluation.

## Repository layout

```
src/voiceguard/
  models.py      domain types, strict-but-lenient parser
  policy.py      validated policy config
  normalize.py   adversarial normalisation (homoglyphs, leet, spacing, zero-width)
  rules.py       layer-1 deterministic detectors with negation handling
  ml.py          layer-2 calibrated classifier, micro-batched, LRU-cached
  engine.py      fast/slow path auditor, borrower state
  pipeline.py    ingest, partitioning, reorder buffer, workers, runtime invariant guards
  generator.py   synthetic calls (train vs held-out phrasing families, adversarial, stream faults)
  metrics.py     precision/recall, calibration (ECE/Brier), Wilson CIs, drift z-test
  evaluate.py    held-out utterance evaluation + threshold sweep
  report.py      Markdown report + HTML dashboard
  cli.py         run / audit / bench
tests/           unit, edge-case, adversarial, Hypothesis property tests
```

See `SUBMISSION.md` for the technical write-up.
