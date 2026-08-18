"""Compile the router and report baseline vs optimized test accuracy."""

from carerouter.data import TEST, TRAIN, VAL
from carerouter.metric import accuracy
from carerouter.optimizer import bootstrap_few_shot
from carerouter.predictor import Predict


def compile_router() -> Predict:
    return bootstrap_few_shot(TRAIN, VAL)


def main() -> None:
    baseline = Predict(demos=[])
    optimized = compile_router()

    base_acc = accuracy(baseline, TEST)
    opt_acc = accuracy(optimized, TEST)

    print(f"baseline (0 demos)   test accuracy: {base_acc:.2f}")
    print(f"optimized (k demos)  test accuracy: {opt_acc:.2f}")
    print(f"selected demonstrations: {len(optimized.demos)}")
    print(f"improvement: +{(opt_acc - base_acc) * 100:.0f} points")


if __name__ == "__main__":
    main()
