"""Prove that training works before the long runs.

    python -m ocer.training.check_training --config configs/train_D.yaml

1. The model can learn 20 examples by heart, so the loss and the labels are connected.
2. A run that is stopped and continued gives the same losses as one that is not.
"""

import tempfile
from pathlib import Path

import numpy as np

from ocer.config import config_from_args, make_parser
from ocer.training.examples import epoch_examples, load_training_questions, slots_of
from ocer.training.train import Reranker, fit


def no_evaluation(_model):
    return 0.0, lambda: None


def check_overfit(new_model, examples, texts, settings: dict, seed: int, folder: Path) -> bool:
    settings = {**settings, "epochs": 40, "learning_rate": 5e-5, "save_every_epoch": False}
    losses = fit(new_model(), lambda _: examples, texts, settings, seed, folder, "overfit",
                 no_evaluation)["losses"]
    batches = len(losses) // settings["epochs"]
    first, last = np.mean(losses[:batches]), np.mean(losses[-batches:])
    passed = bool(last < 0.1 and last < first / 10)
    print(f"Learn {len(examples)} examples: loss {first:.3f} -> {last:.3f} "
          f"{'PASSED' if passed else 'FAILED'}", flush=True)
    return passed


def check_resume(new_model, examples, texts, settings: dict, seed: int, folder: Path) -> bool:
    settings = {**settings, "epochs": 2}
    run = (lambda _: examples, texts, settings, seed)
    whole = fit(new_model(), *run, folder / "whole", "resume", no_evaluation)["losses"]
    middle = len(whole) // 4
    assert fit(new_model(), *run, folder / "parts", "resume", no_evaluation,
               stop_after=middle) is None
    parts = fit(new_model(), *run, folder / "parts", "resume", no_evaluation, resume=True)["losses"]
    difference = max(abs(a - b) for a, b in zip(whole, parts, strict=True))
    passed = bool(difference < 0.02)
    print(f"Stop and continue: largest loss difference {difference:.5f} "
          f"{'PASSED' if passed else 'FAILED'}", flush=True)
    return passed


def main() -> None:
    args = make_parser("Check training on a few examples.").parse_args()
    config = config_from_args(args)
    settings, seed = config["training"], config["seed"]
    questions, texts = load_training_questions(config)
    examples = epoch_examples(questions, slots_of(config), seed, 0)

    def new_model():
        return Reranker(config["models"]["reranker"], settings["max_length"], settings["fp16"])

    with tempfile.TemporaryDirectory() as folder:
        results = [check_overfit(new_model, examples[:20], texts, settings, seed,
                                 Path(folder) / "overfit"),
                   check_resume(new_model, examples[:64], texts, settings, seed, Path(folder))]
    if not all(results):
        raise SystemExit("A training check failed. Do not start the long runs.")


if __name__ == "__main__":
    main()
