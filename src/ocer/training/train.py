"""Train one version of the reranker with one seed.

    python -m ocer.training.train --config configs/train_D.yaml --seed 1 --resume

After every epoch it ranks the validation questions, and it keeps the model with the
best nDCG@10. With --resume it continues after a disconnect, or starts if there is
nothing to continue.
"""

import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np

from ocer.config import config_from_args, make_parser
from ocer.evaluation.evaluate import evaluate_run
from ocer.io import atomic_path, should_skip, write_jsonl
from ocer.paths import ocer_dir
from ocer.retrieval.common import load_passages, load_questions, rank, run_dir
from ocer.training.examples import (
    epoch_examples, load_training_questions, load_types, slots_of, with_type,
)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def random_state() -> dict:
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_random_state(state: dict) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def loss_of(scores, margin: float, weight: float):
    """`scores` has one row per example: positive, 2 random passages, 2 slots."""
    import torch

    target = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
    ranking = torch.nn.functional.cross_entropy(scores[:, :3], target)
    slots = (margin - scores[:, :1] + scores[:, 3:]).clamp(min=0).mean()
    return ranking + weight * slots


class Reranker:
    def __init__(self, name: str, max_length: int, fp16: bool):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fp16 = fp16 and self.device == "cuda"
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=1, dtype=torch.float32).to(self.device)

    def scores(self, pairs: list[tuple[str, str]]):
        """One raw score per (question, passage). Only the passage is ever cut."""
        import torch

        inputs = self.tokenizer([q for q, _ in pairs], [p for _, p in pairs], padding=True,
                                truncation="only_second", max_length=self.max_length,
                                return_tensors="pt").to(self.device)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.fp16):
            logits = self.model(**inputs).logits
        return logits.squeeze(-1).float()

    def predict(self, pairs: list[tuple[str, str]], batch_size: int) -> np.ndarray:
        import torch

        self.model.eval()
        result = np.zeros(len(pairs))
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                result[batch] = self.scores([pairs[i] for i in batch]).cpu().numpy()
        return result

    def save(self, folder: Path) -> None:
        """Save a half-precision copy: 18 trained models have to fit in 20 GB."""
        new = folder.with_name(folder.name + ".new")
        shutil.rmtree(new, ignore_errors=True)
        half = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(new, state_dict=half)
        self.tokenizer.save_pretrained(new)
        shutil.rmtree(folder, ignore_errors=True)
        new.rename(folder)


def rank_split(model: Reranker, questions: list[dict], papers: dict[str, list[dict]],
               types: dict[str, str], batch_size: int) -> list[dict]:
    pairs = [(with_type(q["question"], types[q["question_id"]]), p["text"])
             for q in questions for p in papers[q["paper_id"]]]
    scores, rows, start = model.predict(pairs, batch_size), [], 0
    for q in questions:
        passages = papers[q["paper_id"]]
        rows.append(rank(q, passages, scores[start:start + len(passages)]))
        start += len(passages)
    return rows


def fit(model: Reranker, make_examples, texts: dict[str, str], settings: dict, seed: int,
        folder: Path, fingerprint: str, evaluate, resume: bool = False,
        stop_at: float | None = None, stop_after: int | None = None) -> dict | None:
    """Train, and return the log. Returns None if it stopped early with its state saved.

    make_examples(epoch) gives the examples. evaluate(model) gives (score, save), where
    save() is called if the score is the best so far.
    """
    import torch

    size, group = settings["batch_size"], settings["accumulate"]
    per_epoch = math.ceil(len(make_examples(0)) / size)
    total = math.ceil(per_epoch / group) * settings["epochs"]
    warmup = max(1, round(total * settings["warmup"]))
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler(model.device, enabled=model.fp16)
    log = {"fingerprint": fingerprint, "losses": [], "epochs": [], "best": None}
    epoch = batch = 0
    path = folder / "state.pt"

    if resume and path.exists():
        # Our own file: it holds random states, which weights_only does not allow.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["log"]["fingerprint"] != fingerprint:
            raise SystemExit(f"{path} was made with other settings or data. Use --overwrite.")
        model.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        restore_random_state(state["random"])
        log, epoch, batch = state["log"], state["epoch"], state["batch"]
        print(f"Continuing at epoch {epoch + 1}, batch {batch + 1}", flush=True)

    def save_state() -> None:
        with atomic_path(path) as tmp:
            torch.save({"model": model.model.state_dict(), "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
                        "random": random_state(), "log": log, "epoch": epoch, "batch": batch}, tmp)

    saved = time.monotonic()
    while epoch < settings["epochs"]:
        examples = make_examples(epoch)
        model.model.train()
        while batch < per_epoch:
            part = examples[batch * size:(batch + 1) * size]
            scores = model.scores([(e.text, texts[p]) for e in part for p in e.passages])
            loss = loss_of(scores.view(len(part), -1), settings["margin"], settings["lambda"])
            if not torch.isfinite(loss):
                raise RuntimeError("The loss is not a number. Training stopped.")
            # The last group of an epoch can be smaller.
            first = batch - batch % group
            scaler.scale(loss / min(group, per_epoch - first)).backward()
            log["losses"].append(round(loss.item(), 5))
            batch += 1
            if batch % group and batch < per_epoch:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            now = time.monotonic()
            stop = (stop_at and now > stop_at) or (stop_after and len(log["losses"]) >= stop_after)
            if stop or now - saved > 60 * settings["save_every_minutes"]:
                save_state()
                saved = now
            if stop:
                print("STOPPED at the limit, not finished. Progress is saved.", flush=True)
                return None
        score, save_best = evaluate(model)
        recent = log["losses"][-per_epoch:]
        log["epochs"].append({"epoch": epoch + 1, "loss": round(float(np.mean(recent)), 4),
                              "score": score})
        if log["best"] is None or score > log["best"]["score"]:
            log["best"] = {"epoch": epoch + 1, "score": score}
            save_best()
        print(f"Epoch {epoch + 1}: loss {np.mean(recent):.4f}, validation {score:.4f}", flush=True)
        epoch, batch = epoch + 1, 0
        if settings.get("save_every_epoch", True):
            save_state()
            saved = time.monotonic()
    return log


def main() -> None:
    parser = make_parser("Train one version with one seed.")
    parser.add_argument("--resume", action="store_true", help="continue from the saved state")
    parser.add_argument("--max-minutes", type=float, help="save and stop after this long")
    args = parser.parse_args()
    started = time.monotonic()
    config = config_from_args(args)
    settings, seed = config["training"], config["seed"]
    name = f"{config['version']}_seed{seed}"
    folder = ocer_dir() / "training" / (f"limit{args.limit}" if args.limit else "full") / name
    if should_skip(folder / "log.json", args.overwrite):
        return
    if args.overwrite:
        shutil.rmtree(folder, ignore_errors=True)  # only this run's own files
    if (folder / "state.pt").exists() and not args.resume:
        raise SystemExit(f"{folder} has an unfinished run. Use --resume or --overwrite.")
    folder.mkdir(parents=True, exist_ok=True)

    train_questions, texts = load_training_questions(config, args.limit)
    slots = slots_of(config)
    validation = load_questions("validation", args.limit)
    papers, types = load_passages(validation), load_types("validation")
    start_model = config["models"]["reranker"]
    fingerprint = hashlib.sha256(json.dumps(
        [settings, slots, seed, start_model, epoch_examples(train_questions, slots, seed, 0)]
    ).encode()).hexdigest()[:12]
    print(f"{name}: slots {slots}, {len(train_questions)} questions, "
          f"{sum(len(q.positives) for q in train_questions)} examples per epoch", flush=True)
    set_seed(seed)
    model = Reranker(start_model, settings["max_length"], settings["fp16"])

    def evaluate(current: Reranker):
        rows = rank_split(current, validation, papers, types,
                          config["retrieval"]["rerank_batch_size"])

        def save() -> None:
            current.save(folder / "model")
            write_jsonl(run_dir("validation", args.limit) / f"{name}.jsonl", rows)

        return evaluate_run(rows, validation, config["evaluation"])["nDCG@10"], save

    log = fit(model, lambda epoch: epoch_examples(train_questions, slots, seed, epoch), texts,
              settings, seed, folder, fingerprint, evaluate, args.resume,
              stop_at=started + 60 * args.max_minutes if args.max_minutes else None)
    if log is None:
        return
    with atomic_path(folder / "log.json") as tmp:
        tmp.write_text(json.dumps({"config": config, "seed": seed, **log}, indent=1),
                       encoding="utf-8")
    (folder / "state.pt").unlink(missing_ok=True)
    print(f"Finished {name} in {(time.monotonic() - started) / 60:.1f} minutes. "
          f"Best: epoch {log['best']['epoch']}, nDCG@10 {log['best']['score']:.4f}")


if __name__ == "__main__":
    main()
