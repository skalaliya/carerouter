from carerouter.data import TEST, TRAIN, VAL
from carerouter.metric import accuracy
from carerouter.optimizer import bootstrap_few_shot
from carerouter.predictor import Predict


def test_optimization_improves_test_accuracy():
    baseline = accuracy(Predict(demos=[]), TEST)
    optimized = bootstrap_few_shot(TRAIN, VAL)
    opt_acc = accuracy(optimized, TEST)
    # The compiled module must beat the unoptimized baseline by a clear margin.
    assert opt_acc > baseline
    assert opt_acc >= 0.8


def test_optimizer_selects_some_demos():
    optimized = bootstrap_few_shot(TRAIN, VAL)
    assert 0 < len(optimized.demos) <= 8


def test_optimizer_respects_max_demos():
    optimized = bootstrap_few_shot(TRAIN, VAL, max_demos=3)
    assert len(optimized.demos) <= 3
