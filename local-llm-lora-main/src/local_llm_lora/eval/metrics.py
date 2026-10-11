"""Tiny, dependency-free text metrics.

Hand-rolled BLEU-4 with smoothing, ROUGE-L longest-common-subsequence F1,
and exact-match. Avoids :mod:`nltk` / :mod:`rouge_score` so the library
stays install-light.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tiny Unicode-aware tokenizer (lowercased)."""

    return [t.lower() for t in _TOKEN_RE.findall(text)]


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def normalize(text: str) -> str:
    return " ".join(tokenize(text)).strip()


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu4(prediction: str, reference: str, *, smoothing: float = 0.1) -> float:
    """Sentence-level BLEU-4 with additive smoothing."""

    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    p_ns: list[float] = []
    for n in range(1, 5):
        pred_ng = _ngrams(pred_tokens, n)
        ref_ng = _ngrams(ref_tokens, n)
        if not pred_ng:
            p_ns.append(0.0)
            continue
        overlap = sum((pred_ng & ref_ng).values())
        total = max(1, sum(pred_ng.values()))
        p_ns.append((overlap + smoothing) / (total + smoothing))

    if any(p == 0 for p in p_ns):
        return 0.0

    brevity_penalty = min(1.0, math.exp(1.0 - len(ref_tokens) / max(len(pred_tokens), 1)))
    score = brevity_penalty * math.exp(sum(math.log(p) for p in p_ns) / 4.0)
    return float(score)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    dp_row = [0] * (len(b) + 1)
    for token in a:
        prev = 0
        for j, other in enumerate(b, start=1):
            current = dp_row[j]
            dp_row[j] = prev + 1 if token == other else max(dp_row[j], dp_row[j - 1])
            prev = current
    return dp_row[-1]


def rouge_l(prediction: str, reference: str, *, beta: float = 1.0) -> float:
    """ROUGE-L F-measure based on LCS."""

    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    beta_sq = beta * beta
    return float((1 + beta_sq) * precision * recall / (recall + beta_sq * precision + 1e-12))


def aggregate(metric_per_example: Sequence[float]) -> dict[str, float]:
    """Return ``mean``, ``std``, ``min``, ``max`` for a list of scores."""

    if not metric_per_example:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    n = len(metric_per_example)
    mean = sum(metric_per_example) / n
    var = sum((x - mean) ** 2 for x in metric_per_example) / n
    return {
        "mean": float(mean),
        "std": float(math.sqrt(var)),
        "min": float(min(metric_per_example)),
        "max": float(max(metric_per_example)),
        "n": float(n),
    }


__all__ = ["aggregate", "bleu4", "exact_match", "normalize", "rouge_l", "tokenize"]