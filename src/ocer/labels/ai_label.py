"""Label question types and passages with a local language model.

    python -m ocer.labels.ai_label --config configs/base.yaml --split train

Needs the B1, B2 and B3 runs of the same split and limit. Progress is saved as it
goes: run the same command again to continue after a disconnect.

QASPER's marked evidence stays the only source of positives. The model labels it
too, without being told that it is marked, which shows how often it agrees with people.
"""

import time
from collections import Counter
from pathlib import Path

import numpy as np

from ocer.config import config_from_args
from ocer.io import read_jsonl, should_skip, write_jsonl
from ocer.labels.llm import load_chooser
from ocer.labels.prompts import (
    PASSAGE_ANSWERS, QUESTION_TAGS, passage_prompt, prompt_id, question_prompt,
)
from ocer.paths import ocer_dir
from ocer.retrieval.common import load_passages, load_questions, retrieval_parser, run_dir

RUNS = ("B1", "B2", "B3")
NEGATIVES = ("type_negative", "support_negative")
LABELS = ("positive", "possible_positive", "partial", *NEGATIVES, "unsure")
QUESTIONS_PER_STEP = 20


def label_dir(split: str, limit: int | None = None) -> Path:
    return ocer_dir() / "labels" / (f"{split}_limit{limit}" if limit else split)


def pick(probabilities: np.ndarray, names: tuple[str, ...]) -> tuple[str, float]:
    best = int(np.argmax(probabilities))
    return names[best], round(float(probabilities[best]), 4)


def final_label(is_gold: bool, answer: str, confidence: float, minimum: float) -> str:
    """Only people decide what is positive. An unmarked passage that seems to answer
    the question becomes `possible_positive`, which is used neither way."""
    if is_gold:
        return "positive"
    if confidence < minimum:
        return "unsure"
    return "possible_positive" if answer == "answers" else answer


def make_pool(question: dict, rankings: list[list[str]], top_k: int) -> list[str]:
    """The top passages of every baseline plus the marked evidence, without repeats."""
    found = [passage_id for ranking in rankings for passage_id in ranking[:top_k]]
    return sorted({*found, *question["gold_passage_ids"]})


def tag_questions(questions: list[dict], titles: dict[str, str], choose) -> list[dict]:
    rows = [{"question_id": q["question_id"], "paper_id": q["paper_id"]} for q in questions]
    for tag, (meaning, _) in QUESTION_TAGS.items():
        prompts = [question_prompt(tag, titles[q["paper_id"]], q["question"]) for q in questions]
        for row, probabilities in zip(rows, choose(prompts, len(meaning)), strict=True):
            row[tag], row[f"{tag}_confidence"] = pick(probabilities, tuple(meaning))
    return rows


def label_passages(questions: list[dict], types: dict[str, str], pools: dict[str, list[str]],
                   passages: dict[str, dict], choose, settings: dict) -> list[dict]:
    items = [(q, passages[i]) for q in questions for i in pools[q["question_id"]]]
    prompts = [passage_prompt(q["question"], types[q["question_id"]], p["title"], p["section"],
                              " ".join(p["text"].split()[:settings["max_passage_words"]]))
               for q, p in items]
    rows = []
    for (q, p), probabilities in zip(items, choose(prompts, len(PASSAGE_ANSWERS)), strict=True):
        answer, confidence = pick(probabilities, PASSAGE_ANSWERS)
        is_gold = p["passage_id"] in q["gold_passage_ids"]
        rows.append({
            "question_id": q["question_id"], "passage_id": p["passage_id"],
            "label": final_label(is_gold, answer, confidence, settings["min_confidence"]),
            "ai_answer": answer, "confidence": confidence,
            "source": "qasper" if is_gold else "llm", "human_checked": False,
        })
    return rows


def share(count: int, total: int) -> str:
    return f"{count} of {total} ({count / total:.0%})" if total else "0 of 0"


def report(questions: list[dict], rows: list[dict], runs: dict[str, dict[str, list[str]]]) -> str:
    lines = ["AI labels, not checked by a person", ""]
    for tag, (meaning, _) in QUESTION_TAGS.items():
        counts = Counter(q[tag] for q in questions)
        lines.append(f"Question {tag}: " + ", ".join(
            f"{name} {counts[name]} ({counts[name] / len(questions):.0%})" for name in meaning))

    counts = Counter(r["label"] for r in rows)
    lines += ["", f"Labeled {len(rows):,} passages: "
              + ", ".join(f"{name} {counts[name]:,}" for name in LABELS)]

    gold = Counter(r["ai_answer"] for r in rows if r["source"] == "qasper")
    total = sum(gold.values())
    lines += ["", "Agreement with people, on evidence marked in QASPER:",
              f"  AI says it answers, fully or partly: "
              f"{share(gold['answers'] + gold['partial'], total)}",
              f"  AI wrongly says right kind, no answer: {share(gold['support_negative'], total)}",
              f"  AI wrongly says wrong kind: {share(gold['type_negative'], total)}"]

    labels = {(r["question_id"], r["passage_id"]): r["label"] for r in rows}
    labeled = {r["question_id"] for r in rows}
    lines += ["", "Share of each baseline's top 5:"]
    for name, rankings in runs.items():
        top = Counter(labels[q, p] for q in labeled for p in rankings[q][:5])
        lines.append(f"  {name}: " + ", ".join(
            f"{label} {top[label] / max(1, sum(top.values())):.0%}" for label in LABELS))

    per_question = Counter((r["question_id"], r["label"]) for r in rows)
    enough = sum(all(per_question[q, n] >= 2 for n in NEGATIVES) for q in labeled)
    lines += ["", f"Questions with at least 2 of each negative kind: "
              f"{share(enough, len(questions))}"]
    return "\n".join(lines)


def examples(questions: list[dict], rows: list[dict], passages: dict[str, dict],
             types: dict[str, str], per_label: int) -> str:
    """A few labels of each kind to read, each from a different question if possible."""
    text = {q["question_id"]: q["question"] for q in questions}
    lines = []
    for label in ("possible_positive", "partial", *NEGATIVES):
        found = {r["question_id"]: r for r in rows if r["label"] == label}
        for row in list(found.values())[:per_label]:
            words = " ".join(passages[row["passage_id"]]["text"].split()[:60])
            lines.append(f"\n[{label}, {row['confidence']:.2f}] {row['passage_id']}\n"
                         f"  Q ({types[row['question_id']]}): {text[row['question_id']]}\n"
                         f"  P: {words}")
    return "\n".join(lines)


def load_progress(path: Path, version: str, overwrite: bool) -> list[dict]:
    if overwrite or not path.exists():
        return []
    rows = list(read_jsonl(path))
    if any(r["version"] != version for r in rows):
        raise SystemExit(f"{path} was made with another prompt, model or setting. "
                         "Use --overwrite to start again.")
    return rows


def main() -> None:
    parser = retrieval_parser("Label questions and passages with a language model.")
    parser.add_argument("--examples", type=int, default=0, help="print N examples of each label")
    args = parser.parse_args()
    if args.split == "test":
        raise SystemExit("The test split stays untouched until stage 6.")
    config = config_from_args(args)
    settings = config["ai_labels"]
    name = config["models"]["labeler"]
    top_k = config["retrieval"]["pool_top_k"]
    version = (f"{prompt_id(name)}-k{top_k}-c{settings['min_confidence']}"
               f"-w{settings['max_passage_words']}")

    questions = load_questions(args.split, args.limit)
    papers = load_passages(questions)
    passages = {p["passage_id"]: p for group in papers.values() for p in group}
    titles = {paper_id: group[0]["title"] for paper_id, group in papers.items()}
    runs = {}
    for run in RUNS:
        path = run_dir(args.split, args.limit) / f"{run}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} not found. Run the baselines on this split first.")
        runs[run] = {r["question_id"]: r["passage_ids"] for r in read_jsonl(path)}

    folder = label_dir(args.split, args.limit)
    tags_path, final = folder / "question_tags.jsonl", folder / "passage_labels.jsonl"
    progress = folder / "passage_labels.part.jsonl"
    if should_skip(final, args.overwrite):
        tags = load_progress(tags_path, version, False)
        rows = load_progress(final, version, False)
        types = {t["question_id"]: t["type"] for t in tags}
    else:
        tags = load_progress(tags_path, version, args.overwrite)
        rows = load_progress(progress, version, args.overwrite)
        choose = load_chooser(name, settings["batch_size"])
        if not tags:
            tags = [{**t, "source": "llm", "human_checked": False, "version": version}
                    for t in tag_questions(questions, titles, choose)]
            write_jsonl(tags_path, tags)
            print(f"Tagged {len(tags)} questions")
        types = {t["question_id"]: t["type"] for t in tags}

        done = {r["question_id"] for r in rows}
        # `other` has no kind of information to look for, so these are left out of training.
        todo = [q for q in questions
                if q["question_id"] not in done and types[q["question_id"]] != "other"]
        pools = {q["question_id"]: make_pool(
            q, [runs[run][q["question_id"]] for run in RUNS], top_k) for q in todo}
        remaining = sum(len(pool) for pool in pools.values())
        print(f"Labeling {remaining:,} passages for {len(todo)} questions ({len(done)} done before)")
        start = saved = time.monotonic()
        labeled = 0
        for i in range(0, len(todo), QUESTIONS_PER_STEP):
            new = label_passages(todo[i:i + QUESTIONS_PER_STEP], types, pools, passages, choose,
                                 settings)
            rows += [{**r, "version": version} for r in new]
            labeled += len(new)
            now = time.monotonic()
            if now - saved > 60 * settings["save_every_minutes"]:
                write_jsonl(progress, rows)
                saved = now
                left = (remaining - labeled) * (now - start) / labeled / 60
                print(f"Saved {labeled:,} of {remaining:,} passages, about {left:.0f} minutes left")
        write_jsonl(final, rows)
        progress.unlink(missing_ok=True)
        if labeled:
            print(f"Speed: {60 * labeled / (time.monotonic() - start):,.0f} passages per minute")
        print(f"Saved {final}")

    text = report(tags, rows, runs)
    print("\n" + text)
    if args.examples:
        print(examples(questions, rows, passages, types, args.examples))


if __name__ == "__main__":
    main()
