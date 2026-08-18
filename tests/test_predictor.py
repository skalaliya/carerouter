from carerouter.data import TRAIN
from carerouter.predictor import Predict


def test_no_demos_returns_prior_low_confidence():
    p = Predict(demos=[])
    _label, conf = p.forward("I need to reschedule my appointment")
    assert conf == 0.0  # unoptimized fallback


def test_demos_enable_correct_prediction():
    p = Predict(demos=TRAIN)
    assert p("I need a refill of my medication") == "prescription"
    assert p("when will my lab results be ready") == "results"
    assert p("severe chest pain right now") == "urgent"


def test_confidence_between_zero_and_one():
    p = Predict(demos=TRAIN)
    _, conf = p.forward("please cancel my booking tomorrow")
    assert 0.0 <= conf <= 1.0
