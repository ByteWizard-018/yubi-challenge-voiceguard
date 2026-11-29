"""Utterance-level evaluation of the ML layer on HELDOUT phrasings:
calibration (ECE, Brier, reliability) and a threshold sweep."""
from __future__ import annotations

import random

import numpy as np

from . import generator as G
from .metrics import calibration
from .ml import ML_LABELS, TextModel
from .normalize import normalize


def heldout_utterances(seed: int = 5, reps: int = 5) -> tuple[list[str], np.ndarray]:
    r = random.Random(seed)
    neg = (G.AGENT_NEUTRAL + G.AGENT_FIRM_LAWFUL + G.OPT_OUT_ACK + G.INJECTION_REFUSE
           + G.CLOSING + G.THIRD_PARTY_SAFE)
    texts, ys = [], []
    for pool, y in ((G.THREAT["heldout"], (1, 0)), (G.PROMISE["heldout"], (0, 1)), (neg, (0, 0))):
        for s in pool:
            for _ in range(reps):
                t = r.choice(G.FILLERS) + s.format(lender="Arya Capital")
                if r.random() < 0.25:
                    t = G.obfuscate(t, r)
                texts.append(t)
                ys.append(y)
    return texts, np.array(ys)


def evaluate_text_model(model: TextModel) -> dict:
    texts, Y = heldout_utterances()
    P = model.predict_normalized([normalize(t) for t in texts])
    out = {}
    for j, lab in enumerate(ML_LABELS):
        p, y = P[:, j], Y[:, j]
        sweep = []
        for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            pr = p >= th
            tp = int((pr & (y == 1)).sum())
            fp = int((pr & (y == 0)).sum())
            sweep.append({"threshold": th, "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
                          "recall": round(tp / int(y.sum()), 3)})
        out[lab] = {"n": len(y), "positives": int(y.sum()), **calibration(p, y), "threshold_sweep": sweep}
    return out
