"""Label question types and passages with a local language model.

    python -m ocer.labels.ai_label --config configs/base.yaml --split train

Needs the B1, B2 and B3 runs of the same split and limit. Progress is saved as it
goes: run the same command again to continue after a disconnect.

The model answers three questions about each passage: does it give the answer that people
wrote, does it contain the kind of information the question wants, and is it mainly about
that kind? The scores are saved, so the limits in the config can be changed without running the model again.

QASPER's marked evidence stays the only source of positives. The model scores it too,
without being told that it is marked, which shows how often it agrees with people.
"""

import time
from collections import Counter
from pathlib import Path

import numpy as np

from ocer.config import config_from_args
from ocer.io import read_jsonl, should_skip, write_jsonl
from ocer.labels.llm import load_chooser
from ocer.labels.prompts import (
    QUESTION_TAGS, TYPE_MEANING, answer_prompt, kind_prompt, main_kind_prompt, prompt_id,
    question_prompt,
)
from ocer.paths import ocer_dir
from ocer.retrieval.common import load_passages, load_questions, retrieval_parser, run_dir

RUNS = ("B1", "B2", "B3")
NEGATIVES = ("type_negative", "support_negative")
LABELS = ("positive", "possible_positive", *NEGATIVES, "unsure")
QUESTIONS_PER_STEP = 20
LIMITS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def label_dir(split: str, limit: int | None = None) -> Path:
    return ocer_dir() / "labels" / (f"{split}_limit{limit}" if limit else split)


def pick(probabilities: np.ndarray, names: tuple[str, ...]) -> tuple[str, float]:
    best = int(np.argmax(probabilities))
    return names[best], round(float(probabilities[best]), 4)


def final_label(row: dict, settings: dict) -> str:
    """Only people decide what is positive. An unmarked passage that seems to give the
    answer becomes `possible_positive`, which is used neither way."""
    if row["is_gold"]:
        return "positive"
    if row["answer_score"] >= settings["answer_limit"]:
        return "possible_positive"
    if row["words"] < settings["min_passage_words"]:
        return "unsure"  # fragments such as "models." teach nothing
    is_main = row["main_score"] >= settings["main_yes"]
    if row["kind_score"] >= settings["kind_yes"] and is_main:
        return "support_negative"
    if row["kind_score"] <= settings["kind_no"] and not is_main:
        return "type_negative"
    return "unsure"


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


def score_passages(questions: list[dict], types: dict[str, str], pools: dict[str, list[str]],
                   passages: dict[str, dict], choose, max_words: int) -> list[dict]:
    """The three scores, from 0 to 1, for every question and pool passage."""
    items = [(q, passages[i]) for q in questions for i in pools[q["question_id"]]]
    texts = {p["passage_id"]: " ".join(p["text"].split()[:max_words]) for _, p in items}
    answers = choose([answer_prompt(q["question"], q["answers"], p["title"], p["section"],
                                    texts[p["passage_id"]]) for q, p in items], 2)
    # The kind does not depend on the question, so each passage is asked once per kind.
    keys = sorted({(types[q["question_id"]], p["passage_id"]) for q, p in items})
    kinds = dict(zip(keys, choose([kind_prompt(kind, passages[i]["title"], passages[i]["section"],
                                               texts[i]) for kind, i in keys], 2), strict=True))
    ids = sorted(texts)
    mains = dict(zip(ids, choose([main_kind_prompt(passages[i]["title"], passages[i]["section"],
                                                   texts[i]) for i in ids], len(TYPE_MEANING)),
                     strict=True))
    position = {kind: i for i, kind in enumerate(TYPE_MEANING)}
    return [{"question_id": q["question_id"], "passage_id": p["passage_id"],
             "words": len(p["text"].split()),
             "is_gold": p["passage_id"] in q["gold_passage_ids"],
             "answer_score": round(float(answer[0]), 4),
             "kind_score": round(float(kinds[types[q["question_id"]], p["passage_id"]][0]), 4),
             "main_score": round(float(
                 mains[p["passage_id"]][position[types[q["question_id"]]]]), 4)}
            for (q, p), answer in zip(items, answers, strict=True)]


def label_rows(scores: list[dict], settings: dict) -> list[dict]:
    """`type_confirmed` is true if some marked evidence is mainly about the question's type.

    If none is, the type is probably wrong, and so are the question's negatives.
    """
    confirmed = {row["question_id"] for row in scores
                 if row["is_gold"] and row["main_score"] >= settings["main_yes"]}
    return [{**row, "label": final_label(row, settings),
             "type_confirmed": row["question_id"] in confirmed,
             "source": "qasper" if row["is_gold"] else "llm", "human_checked": False}
            for row in scores]


def share(count: int, total: int) -> str:
    return f"{count} of {total} ({count / total:.0%})" if total else "0 of 0"


def limit_table(rows: list[dict], score: str) -> list[str]:
    """How many marked and unmarked passages reach each limit. A useful score separates them."""
    marked = [r[score] for r in rows if r["is_gold"]]
    others = [r[score] for r in rows if not r["is_gold"]]
    return ["  limit | marked by people | not marked"] + [
        f"  {limit:5.2f} | {sum(s >= limit for s in marked) / max(1, len(marked)):16.0%}"
        f" | {sum(s >= limit for s in others) / max(1, len(others)):10.0%}" for limit in LIMITS]


def report(questions: list[dict], rows: list[dict], runs: dict[str, dict[str, list[str]]],
           settings: dict) -> str:
    lines = ["AI labels, not checked by a person", ""]
    for tag, (meaning, _) in QUESTION_TAGS.items():
        counts = Counter(q[tag] for q in questions)
        lines.append(f"Question {tag}: " + ", ".join(
            f"{name} {counts[name]} ({counts[name] / len(questions):.0%})" for name in meaning))

    counts = Counter(r["label"] for r in rows)
    lines += ["", f"Labeled {len(rows):,} passages: "
              + ", ".join(f"{name} {counts[name]:,}" for name in LABELS)]

    gold = [r for r in rows if r["is_gold"]]
    says_answer = sum(r["answer_score"] >= settings["answer_limit"] for r in gold)
    says_kind = sum(r["kind_score"] >= settings["kind_yes"] for r in gold)
    lines += ["", "Agreement with people, on evidence marked in QASPER:",
              f"  AI says it gives the answer or part of it: {share(says_answer, len(gold))}",
              f"  AI says it has the kind of information wanted: {share(says_kind, len(gold))}",
              "", "Passages at or above each limit, `gives the answer`:",
              *limit_table(rows, "answer_score"),
              "", "Passages at or above each limit, `right kind of information`:",
              *limit_table(rows, "kind_score"),
              "", "Passages at or above each limit, `mainly about the right kind`:",
              *limit_table(rows, "main_score")]

    labels = {(r["question_id"], r["passage_id"]): r["label"] for r in rows}
    labeled = {r["question_id"] for r in rows}
    lines += ["", "Share of each baseline's top 5:"]
    for name, rankings in runs.items():
        top = Counter(labels[q, p] for q in labeled for p in rankings[q][:5])
        lines.append(f"  {name}: " + ", ".join(
            f"{label} {top[label] / max(1, sum(top.values())):.0%}" for label in LABELS))

    per_question = Counter((r["question_id"], r["label"]) for r in rows)
    confirmed = {r["question_id"] for r in rows if r["type_confirmed"]}
    lines += ["", f"Questions whose type fits the marked evidence: "
              f"{share(len(confirmed), len(questions))}"]
    for least in (1, 2):
        enough = sum(all(per_question[q, n] >= least for n in NEGATIVES) for q in confirmed)
        lines.append(f"  and with at least {least} of each negative kind: "
                     f"{share(enough, len(questions))}")
    return "\n".join(lines)


def examples(questions: list[dict], rows: list[dict], passages: dict[str, dict],
             tags: list[dict], per_label: int) -> str:
    """Some tags and labels to read, each from a different question if possible."""
    text = {q["question_id"]: q["question"] for q in questions}
    types = {t["question_id"]: t["type"] for t in tags}
    lines = ["", "Question tags:"]
    lines += [f"  {t['type']} | {t['operation']} | {text[t['question_id']]}" for t in tags[:40]]
    groups = {"marked by people, but AI says no answer":
              [r for r in rows if r["is_gold"] and r["answer_score"] < 0.5]}
    groups |= {name: [r for r in rows if r["label"] == name] for name in LABELS[1:]}
    for name, group in groups.items():
        for row in list({r["question_id"]: r for r in group}.values())[:per_label]:
            words = " ".join(passages[row["passage_id"]]["text"].split()[:60])
            lines.append(f"\n[{name}] {row['passage_id']} answer {row['answer_score']:.2f}, "
                         f"kind {row['kind_score']:.2f}, main {row['main_score']:.2f}\n"
                         f"  Q ({types[row['question_id']]}): {text[row['question_id']]}\n"
                         f"  P: {words}")
    return "\n".join(lines)


def save_tags(path: Path, questions: list[dict], titles: dict[str, str], choose,
              version: str) -> list[dict]:
    tags = [{**t, "source": "llm", "human_checked": False, "version": version}
            for t in tag_questions(questions, titles, choose)]
    write_jsonl(path, tags)
    print(f"Tagged {len(tags)} questions")
    return tags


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
    parser.add_argument("--max-minutes", type=float,
                        help="save and stop after this long; run again to continue")
    parser.add_argument("--tags-only", action="store_true",
                        help="tag the questions only, which needs no baseline runs")
    args = parser.parse_args()
    if args.split == "test":
        raise SystemExit("The test split stays untouched until stage 6.")
    config = config_from_args(args)
    settings = config["ai_labels"]
    name = config["models"]["labeler"]
    top_k = config["retrieval"]["pool_top_k"]
    version = f"{prompt_id(name)}-k{top_k}-w{settings['max_passage_words']}"

    questions = load_questions(args.split, args.limit)
    papers = load_passages(questions)
    passages = {p["passage_id"]: p for group in papers.values() for p in group}
    titles = {paper_id: group[0]["title"] for paper_id, group in papers.items()}
    folder = label_dir(args.split, args.limit)
    tags_path, final = folder / "question_tags.jsonl", folder / "passage_scores.jsonl"
    progress = folder / "passage_scores.part.jsonl"
    if args.tags_only:
        if not should_skip(tags_path, args.overwrite):
            choose = load_chooser(name, settings["batch_size"])
            save_tags(tags_path, questions, titles, choose, version)
        return
    runs = {}
    for run in RUNS:
        path = run_dir(args.split, args.limit) / f"{run}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} not found. Run the baselines on this split first.")
        runs[run] = {r["question_id"]: r["passage_ids"] for r in read_jsonl(path)}

    if should_skip(final, args.overwrite):
        tags = load_progress(tags_path, version, False)
        rows = load_progress(final, version, False)
    else:
        tags = load_progress(tags_path, version, args.overwrite)
        rows = load_progress(progress, version, args.overwrite)
        choose = load_chooser(name, settings["batch_size"])
        if not tags:
            tags = save_tags(tags_path, questions, titles, choose, version)
        types = {t["question_id"]: t["type"] for t in tags}

        done = {r["question_id"] for r in rows}
        # `other` has no kind of information to look for, so these are left out of training.
        todo = [q for q in questions
                if q["question_id"] not in done and types[q["question_id"]] != "other"]
        pools = {q["question_id"]: make_pool(
            q, [runs[run][q["question_id"]] for run in RUNS], top_k) for q in todo}
        remaining = sum(len(pool) for pool in pools.values())
        print(f"Scoring {remaining:,} passages for {len(todo)} questions, {len(done)} done before")
        start = saved = time.monotonic()
        labeled = 0
        for i in range(0, len(todo), QUESTIONS_PER_STEP):
            new = score_passages(todo[i:i + QUESTIONS_PER_STEP], types, pools, passages, choose,
                                 settings["max_passage_words"])
            rows += [{**r, "version": version} for r in new]
            labeled += len(new)
            now = time.monotonic()
            if now - saved > 60 * settings["save_every_minutes"]:
                write_jsonl(progress, rows)
                saved = now
                left = (remaining - labeled) * (now - start) / labeled / 60
                print(f"Saved {labeled:,} of {remaining:,} passages, about {left:.0f} minutes left",
                      flush=True)
            if args.max_minutes and labeled < remaining and now - start > 60 * args.max_minutes:
                write_jsonl(progress, rows)
                print(f"STOPPED at the time limit, not finished: {labeled:,} of {remaining:,} "
                      "passages done in this run. Progress is saved. Run again to continue.")
                return
        write_jsonl(final, rows)
        progress.unlink(missing_ok=True)
        if labeled:
            print(f"Speed: {60 * labeled / (time.monotonic() - start):,.0f} passages per minute")

    # Labels are always made again from the scores, so changed limits take effect.
    rows = label_rows(rows, settings)
    write_jsonl(folder / "passage_labels.jsonl", rows)
    print(f"Saved labels in {folder}\n\n" + report(tags, rows, runs, settings))
    if args.examples:
        print(examples(questions, rows, passages, tags, args.examples))


if __name__ == "__main__":
    main()
