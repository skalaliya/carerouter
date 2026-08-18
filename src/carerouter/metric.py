"""Metric — exact-match accuracy, the objective the optimizer maximises."""

from carerouter.data import Example
from carerouter.predictor import Predict


def accuracy(module: Predict, examples: list[Example]) -> float:
    if not examples:
        return 0.0
    correct = sum(module(ex.message) == ex.category for ex in examples)
    return round(correct / len(examples), 4)
