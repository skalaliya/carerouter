"""Predict module — a deterministic few-shot predictor over demonstrations.

This stands in for `dspy.Predict` + an LM. It classifies a message by the
majority label of its nearest demonstrations (token-overlap similarity). With no
demonstrations it falls back to a fixed prior, so optimization measurably helps.
Documented seam: replace `Predict.forward` with a real dspy.Predict call.
"""

from __future__ import annotations

import re

from carerouter import CATEGORIES
from carerouter.data import Example

_PRIOR = CATEGORIES[0]  # unoptimized fallback label


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class Predict:
    def __init__(self, demos: list[Example] | None = None, k: int = 3) -> None:
        self.demos = demos or []
        self.k = k

    def forward(self, message: str) -> tuple[str, float]:
        if not self.demos:
            return _PRIOR, 0.0
        scored = sorted(
            ((_similarity(message, d.message), d) for d in self.demos),
            key=lambda x: x[0],
            reverse=True,
        )[: self.k]
        if scored[0][0] == 0.0:
            return _PRIOR, 0.0
        votes: dict[str, float] = {}
        for sim, demo in scored:
            votes[demo.category] = votes.get(demo.category, 0.0) + sim
        best = max(votes, key=votes.get)
        confidence = round(votes[best] / sum(votes.values()), 4)
        return best, confidence

    def __call__(self, message: str) -> str:
        return self.forward(message)[0]
