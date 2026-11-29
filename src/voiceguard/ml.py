"""Layer 2: calibrated lightweight text classifier for paraphrased violations.

Why not an LLM judge here?
  * The evaluation container is offline and must finish in < 3 minutes.
  * Determinism: identical input must give an identical verdict (auditability).
  * Cost: at 100k calls/day x ~5 agent turns an LLM judge is the dominant cost;
    in production it belongs on the small REVIEW band only (see SUBMISSION.md).

Model: TF-IDF (char 2-5 within word boundaries + word 1-2 grams) -> one-vs-rest
logistic regression, sigmoid-calibrated. Char n-grams give robustness to
residual ASR/obfuscation noise; word bigrams capture short negations.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .models import Violation
from .normalize import normalize

ML_LABELS = (Violation.THREAT_HARASSMENT.value, Violation.FALSE_PROMISE.value)


@dataclass
class TextModel:
    features: FeatureUnion
    heads: dict[str, CalibratedClassifierCV]
    cache_size: int = 50_000
    _cache: "OrderedDict[str, tuple[float, ...]]" = field(default_factory=OrderedDict, repr=False)
    cache_hits: int = 0
    cache_misses: int = 0

    @classmethod
    def train(cls, texts: list[str], labels: list[list[str]], seed: int = 0) -> "TextModel":
        norm = [normalize(t) for t in texts]
        feats = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                     sublinear_tf=True, max_features=60_000)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1,
                                     sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ])
        X = feats.fit_transform(norm)
        heads = {}
        for lab in ML_LABELS:
            y = np.array([lab in ls for ls in labels], dtype=int)
            base = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000,
                                      random_state=seed)
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            clf.fit(X, y)
            heads[lab] = clf
        return cls(features=feats, heads=heads)

    def predict_normalized(self, norm_texts: list[str]) -> np.ndarray:
        """Return array [n, len(ML_LABELS)] of calibrated probabilities.

        Voice bots are scripted, so utterances repeat heavily. We dedupe
        within the micro-batch and keep a bounded LRU across batches; only
        unseen strings hit the vectoriser (one vectorised call per batch).
        """
        out = np.zeros((len(norm_texts), len(ML_LABELS)))
        todo: dict[str, list[int]] = {}
        for i, t in enumerate(norm_texts):
            hit = self._cache.get(t)
            if hit is not None:
                self._cache.move_to_end(t)
                out[i] = hit
                self.cache_hits += 1
            else:
                todo.setdefault(t, []).append(i)
        if todo:
            uniq = list(todo)
            self.cache_misses += len(uniq)
            X = self.features.transform(uniq)
            probs = np.column_stack([self.heads[l].predict_proba(X)[:, 1] for l in ML_LABELS])
            for t, p in zip(uniq, probs):
                tp = tuple(float(v) for v in p)
                for i in todo[t]:
                    out[i] = tp
                if self.cache_size:
                    self._cache[t] = tp
                    if len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return out
