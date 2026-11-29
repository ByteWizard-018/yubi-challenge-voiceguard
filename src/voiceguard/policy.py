"""Policy configuration. Every threshold the auditor uses lives here so that
compliance can change policy without a code change (and so tests can sweep it)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "policy.json"


def _hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


@dataclass(frozen=True)
class Policy:
    window_start_s: int = 8 * 3600
    window_end_s: int = 19 * 3600        # exclusive
    max_calls_per_day: int = 3
    disclosure_within_agent_turns: int = 2
    verification_event: str = "IDENTITY_VERIFIED"
    honor_opt_out_across_calls: bool = True
    ml_fail_threshold: float = 0.5
    ml_review_threshold: float = 0.2
    allowed_lateness_s: float = 900.0
    critical_alert_sla_ms: float = 250.0
    drift_baseline_version: str = "collect-bot-v1.4"
    drift_min_calls: int = 500
    drift_z_alert: float = 3.0

    def __post_init__(self) -> None:
        if not (0 <= self.window_start_s < self.window_end_s <= 86400):
            raise ValueError("invalid call window")
        if self.max_calls_per_day < 1:
            raise ValueError("max_calls_per_day must be >= 1")
        if not (0.0 < self.ml_review_threshold <= self.ml_fail_threshold < 1.0):
            raise ValueError("need 0 < review_threshold <= fail_threshold < 1")

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Policy":
        p = Path(path) if path else DEFAULT_PATH
        raw = json.loads(p.read_text())
        return cls(
            window_start_s=_hhmm(raw["call_window_local"]["start"]),
            window_end_s=_hhmm(raw["call_window_local"]["end"]),
            max_calls_per_day=int(raw["max_calls_per_borrower_per_day"]),
            disclosure_within_agent_turns=int(raw["disclosure_within_agent_turns"]),
            verification_event=raw["verification_event"],
            honor_opt_out_across_calls=bool(raw["honor_opt_out_across_calls"]),
            ml_fail_threshold=float(raw["ml"]["fail_threshold"]),
            ml_review_threshold=float(raw["ml"]["review_threshold"]),
            allowed_lateness_s=float(raw["pipeline"]["allowed_lateness_s"]),
            critical_alert_sla_ms=float(raw["pipeline"]["critical_alert_sla_ms"]),
            drift_baseline_version=raw["drift"]["baseline_version"],
            drift_min_calls=int(raw["drift"]["min_calls"]),
            drift_z_alert=float(raw["drift"]["z_alert"]),
        )
