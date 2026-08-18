"""BootstrapFewShot-style optimizer.

Compiles a module by searching over demonstrations against a validation metric,
the same shape as dspy.BootstrapFewShot. Two phases:

1. Coverage seeding — for each label, add the training example that most improves
   validation accuracy. A few-shot classifier can't beat the prior until every
   label is represented, so seeding by class is what gets optimization off the
   ground.
2. Refinement — greedily add any remaining example that strictly improves
   validation accuracy, up to `max_demos`.
"""

from carerouter import CATEGORIES
from carerouter.data import Example
from carerouter.metric import accuracy
from carerouter.predictor import Predict


def bootstrap_few_shot(
    trainset: list[Example], valset: list[Example], max_demos: int = 8
) -> Predict:
    chosen: list[Example] = []

    # Phase 1 — coverage seeding: best example per label, up to max_demos.
    for category in CATEGORIES:
        if len(chosen) >= max_demos:
            break
        candidates = [e for e in trainset if e.category == category and e not in chosen]
        best, best_val = None, -1.0
        for cand in candidates:
            val = accuracy(Predict([*chosen, cand]), valset)
            if val > best_val:
                best, best_val = cand, val
        if best is not None:
            chosen.append(best)

    # Phase 2 — refinement: add further examples that strictly improve
    # validation accuracy, up to max_demos.
    best_val = accuracy(Predict(chosen), valset)
    for cand in trainset:
        if len(chosen) >= max_demos:
            break
        if cand in chosen:
            continue
        val = accuracy(Predict([*chosen, cand]), valset)
        if val > best_val:
            chosen.append(cand)
            best_val = val

    return Predict(chosen)
