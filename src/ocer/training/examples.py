"""Choose the training questions and the negatives that each version sees.

    python -m ocer.training.examples --config configs/base.yaml

prints how many questions there are and how hard each version's negatives are.
"""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from ocer.config import config_from_args, load_config, make_parser
from ocer.io import read_jsonl
from ocer.labels.ai_label import label_dir, label_rows
from ocer.retrieval.common import load_passages, load_questions, run_dir

VERSIONS = ("R", "H", "A", "B", "C", "D")
TYPED = ("type_negative", "support_negative")
SLOTS = ("random", "unmarked", "any_negative", *TYPED)
RANDOM_NEEDED = 4  # 2 for every version, and 2 more for the slots of version R


@dataclass
class TrainingQuestion:
    question_id: str
    text: str
    positives: list[str]
    pools: dict[str, list[str]] = field(default_factory=dict)


class Example(NamedTuple):
    question_id: str
    text: str
    passages: list[str]  # positive, random, random, slot 1, slot 2


def with_type(question: str, question_type: str) -> str:
    return f"[{question_type.upper()}] {question}"


def load_types(split: str) -> dict[str, str]:
    path = label_dir(split) / "question_tags.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run ocer.labels.ai_label on this split first.")
    return {row["question_id"]: row["type"] for row in read_jsonl(path)}


def build_questions(questions: list[dict], papers: dict[str, list[dict]], types: dict[str, str],
                    labels: list[dict], min_words: int) -> list[TrainingQuestion]:
    """Keep the questions that every version can use, so all versions train on the same ones."""
    by_question = defaultdict(dict)
    for row in labels:
        by_question[row["question_id"]][row["passage_id"]] = row
    kept = []
    for q in questions:
        rows = by_question[q["question_id"]]
        if not rows or not next(iter(rows.values()))["type_confirmed"]:
            continue
        pools = {name: sorted(i for i, r in rows.items() if r["label"] == name) for name in TYPED}
        pools["any_negative"] = sorted(pools["type_negative"] + pools["support_negative"])
        # What people usually train on: high-ranked passages that nobody marked.
        pools["unmarked"] = sorted(i for i, r in rows.items()
                                   if not r["is_gold"] and r["words"] >= min_words)
        used = {i for i, r in rows.items() if r["label"] != "unsure"}
        pools["random"] = [p["passage_id"] for p in papers[q["paper_id"]]
                           if p["passage_id"] not in used and len(p["text"].split()) >= min_words]
        if all(pools[name] for name in TYPED) and len(pools["random"]) >= RANDOM_NEEDED:
            kept.append(TrainingQuestion(
                q["question_id"], with_type(q["question"], types[q["question_id"]]),
                sorted(q["gold_passage_ids"]), pools))
    return kept


def load_training_questions(config: dict, limit: int | None = None
                            ) -> tuple[list[TrainingQuestion], dict[str, str]]:
    """Return the questions and the text of every passage of their papers."""
    path = label_dir("train") / "passage_scores.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Add the output of the labeling notebook first.")
    questions = load_questions("train")
    papers = load_passages(questions)
    # Labels are made from the scores here, so they always follow the current config.
    labels = label_rows(list(read_jsonl(path)), config["ai_labels"])
    kept = build_questions(questions, papers, load_types("train"), labels,
                           config["ai_labels"]["min_passage_words"])[:limit]
    return kept, {p["passage_id"]: p["text"] for group in papers.values() for p in group}


def fill_slots(slots: tuple[str, str], question: TrainingQuestion, taken: list[str],
               spare: list[str], rng: random.Random) -> list[str]:
    """One passage per slot, all different. Typed slots go first, as they have fewer choices."""
    chosen: dict[int, str] = {}
    for i in sorted(range(len(slots)), key=lambda i: slots[i] not in TYPED):
        pool = spare if slots[i] == "random" else question.pools[slots[i]]
        chosen[i] = rng.choice([p for p in pool if p not in (*taken, *chosen.values())])
    return [chosen[i] for i in range(len(slots))]


def epoch_examples(questions: list[TrainingQuestion], slots: tuple[str, str], seed: int,
                   epoch: int) -> list[Example]:
    """One example per marked passage.

    The order, the positives and the 2 random passages are the same in every version.
    """
    examples = []
    for q in questions:
        for positive in q.positives:
            rng = random.Random(f"{seed}-{epoch}-{q.question_id}-{positive}")
            sample = rng.sample(q.pools["random"], RANDOM_NEEDED)
            examples.append(Example(q.question_id, q.text, [
                positive, *sample[:2], *fill_slots(slots, q, sample[:2], sample[2:], rng)]))
    random.Random(f"{seed}-{epoch}").shuffle(examples)
    return examples


def slots_of(config: dict) -> tuple[str, str]:
    slots = (config["slots"]["slot1"], config["slots"]["slot2"])
    if not set(slots) <= set(SLOTS):
        raise SystemExit(f"Unknown slot in {slots}. Allowed: {', '.join(SLOTS)}")
    return slots


def main() -> None:
    args = make_parser("Describe the training examples of every version.").parse_args()
    config = config_from_args(args)
    questions, _ = load_training_questions(config, args.limit)
    print(f"{len(questions)} questions, {sum(len(q.positives) for q in questions)} positives")

    ranks = {run: {(r["question_id"], p): i for r in read_jsonl(run_dir("train") / f"{run}.jsonl")
                   for i, p in enumerate(r["passage_ids"], start=1)} for run in ("B1", "B2", "B3")}
    labels = {(r["question_id"], r["passage_id"]): r["label"] for r in label_rows(
        list(read_jsonl(label_dir("train") / "passage_scores.jsonl")), config["ai_labels"])}
    print("\nThe two slots of each version, over 3 epochs\n\n| Version | Rank in B1 | B2 | B3 "
          "| type_negative | support_negative | possible_positive | one of each |\n|"
          + "---|" + "---:|" * 7)
    for version in VERSIONS:
        slots = slots_of(load_config(Path(args.config).parent / f"train_{version}.yaml"))
        pairs = [[(e.question_id, p) for p in e.passages[3:]] for epoch in range(3)
                 for e in epoch_examples(questions, slots, config["seed"], epoch)]
        flat = [pair for two in pairs for pair in two]
        kinds = Counter(labels.get(pair, "not labeled") for pair in flat)
        both = sum({labels.get(pair) for pair in two} == set(TYPED) for two in pairs)
        cells = [f"{sum(ranks[run][pair] for pair in flat) / len(flat):.1f}" for run in ranks]
        cells += [f"{kinds[k] / len(flat):.0%}" for k in (*TYPED, "possible_positive")]
        print(f"| {version} | " + " | ".join([*cells, f"{both / len(pairs):.0%}"]) + " |")


if __name__ == "__main__":
    main()
