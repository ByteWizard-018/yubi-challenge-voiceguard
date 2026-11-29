**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Bharath Yanadi
**Institution & Roll Identifier:** IIT Madras | CS23B066
**GitHub Repository Link:** `https://github.com/ByteWizard-018/yubi-challenge-voiceguard`
**Target Commit Hash:** `df707512b9ce3d2144502e63532e921c68c340f1`

## 1. Problem Definition
An autonomous collections voice agent makes 100k calls/day, each to be audited against regulatory and internal policy. A missed critical breach (threats, leaking debt details to a relative, obeying a prompt injection) is a legal incident; a false alarm wastes reviewer time. The auditor must be **exactly-once, explainable, fast on critical paths, and honest about uncertainty**.

## 2. Solution Approach with Use Case
1. A transcript (with events and metadata) arrives on a stream, possibly duplicated, late or corrupt.
2. VoiceGuard validates it (corrupt → dead-letter queue) and dedupes by `call_id`.
3. Rules (L1) and ML (L2) run on normalised text; a CRITICAL finding pages compliance in ~30 ms.
4. Stateful checks (contact frequency, cross-call opt-out) run in event-time order.
5. Exactly one record: PASS/REVIEW/FAIL, risk score, per-finding evidence.
6. Daily: dashboard, review queue, and **bot-version regression alerts** (an over-promising canary is caught at z=12.8).

**Trade-offs:** rules wherever exactness is possible (auditable); ML only for paraphrase. No LLM in the loop: offline-impossible, non-deterministic, dominant cost. It belongs on the REVIEW band only.

## 3. User Interface
`reports/dashboard.html`: KPIs, critical alerts with evidence, violation mix, per-version fail rates and drift alerts. Reviewers work from `review_queue.jsonl`.

## 4. System Architecture & Technical Approach
- **Formulation:** each policy is a predicate over (transcript, events, metadata, borrower history). Text is canonicalised first: NFKC, homoglyph folding, leet/spacing/zero-width removal, contraction expansion (negation becomes `not`).
- **Layer 2:** char(2–5)+word(1–2) TF-IDF → one-vs-rest logistic regression, sigmoid-calibrated. Fail at p≥0.5, review at [0.2, 0.5), chosen from a held-out threshold sweep.
- **Partitioning:** `crc32(borrower_id) % W` (Python `hash()` is salted per process). Each borrower's state has one owner, so no locks.
- **Reorder buffer:** min-heap on (event_time, call_id), 15-minute allowed lateness. Critical types are stateless, so alerts never wait on it.
- **Micro-batching (64):** one vectorised ML call per batch, plus dedupe and LRU cache (scripted bots repeat lines; 82% hits).

## 5. Invariants, Concurrency & Edge Conditions
Runtime-guarded (pipeline raises) and property-tested with Hypothesis over shuffled, duplicated, corrupt streams:
- exactly one record per unique valid `call_id`; `lines_in = unique + duplicates + dead_lettered`
- exactly one alert per call with ≥1 CRITICAL finding
- verdicts identical across worker counts and batch sizes
- contact-frequency count `max(0, n−limit)` per borrower-day under **any** arrival order
- monotonicity: adding a violating turn never lowers risk
- totality on arbitrary Unicode; determinism; missing metadata → `skipped_checks`, never a silent pass

Edge cases: 07:59:59/19:00:00, non-IST offsets, hang-ups, third-party pickups, negated threats, abusive *customers*, scheduling requests vs opt-outs, refused vs obeyed injections, obfuscated/Hinglish threats.

## 6. Empirical Benchmarks
2 vCPU x86_64, Python 3.12.13, scikit-learn 1.5.2; 100k synthetic calls (seed 7), 0.5% duplicates, 0.1% corrupt, 0.1% hours-late.

| workers | calls/s | per-call CPU p99 | alert p50 / p99 / max |
|---|---|---|---|
| 1 | 2,273 | 0.71 ms | 27 / 42 / 48 ms |
| 2 | 3,049 | 0.67 ms | 27 / 43 / 62 ms |

Required load is 1.16 calls/s (~2,600× headroom). Detection on **held-out phrasings + 25% adversarial obfuscation**: 7 structural types P=R=1.000; threats P 1.000, R 0.804 (0.856 incl. review); false promises P 0.893, R 0.332 (**0.993 incl. review**); ECE 0.077/0.089. Contact frequency: 4 mis-attributed hours-late arrivals (count invariant holds).

## 7. Trade-Off Analysis & Scalability Limits
- Batch 256 gives +15% throughput but alert p99 of 130 ms; 64 keeps 5× SLA headroom.
- Gen-2 GC pauses caused 1 s alert outliers; `gc.freeze()` plus higher thresholds cut max 1,000 → 48 ms.
- Allowed lateness trades stateful correctness against memory (buffer ≤1,140 calls); later arrivals are flagged `late_arrival`.
- **At 10×** (1M/day) compute is trivial; bottlenecks are the in-memory dedupe set/state (unbounded across days), single-node ingest and review volume (~46k/day). Remediation: Kafka partitioned by borrower, Redis/RocksDB idempotency store with TTL, state snapshots, an LLM judge on the REVIEW band only, embeddings for paraphrase recall.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for code, tests and write-up; I reviewed, ran and own every change.
- **Conservation bug:** AI-written `ingest` decremented `enumerate`'s counter on blank lines, which `enumerate` silently overwrote. The Hypothesis conservation property found a falsifying stream in seconds; fixed with an explicit counter.
- **Wrong policy semantics:** the AI allowed "soft" pressure in the first post-opt-out turn (recall 0.72). Found by grouping false negatives; now any pressure after opt-out violates (recall 1.000).
- **Spurious feature:** training used one lender name, so unseen names pushed a harmless greeting into REVIEW (queue precision 28%). Entity augmentation halved the queue (precision 55%).
- **Normaliser:** first version de-leeted punctuation (`hello!` → `helloi`); caught by smoke tests.
