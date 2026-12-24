"""Measure a uniformly random agent as the lower baseline."""

import json
from pathlib import Path

import numpy as np

from evaluation import TEST_SEEDS, evaluate

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "random_baseline.json"
N_ACTIONS = 6


def main() -> None:
    rng = np.random.default_rng(0)
    result = evaluate(lambda state: int(rng.integers(N_ACTIONS)), TEST_SEEDS)
    summary = result.summary()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2) + "\n")
    for name, value in summary.items():
        print(f"{name:13} {value:.3f}")


if __name__ == "__main__":
    main()
