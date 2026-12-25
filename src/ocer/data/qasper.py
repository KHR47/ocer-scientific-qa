"""Turn QASPER into passages.jsonl and questions.jsonl.

One paragraph is one passage. Evidence is matched to paragraphs by text.

    python -m ocer.data.qasper --config configs/base.yaml --limit 20
"""

import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from ocer.config import config_from_args, make_parser
from ocer.io import atomic_path, read_jsonl, should_skip, write_jsonl
from ocer.paths import ocer_dir

SPLITS = ("train", "validation", "test")
PAPER_COLUMNS = {"id", "title", "full_text", "qas"}
MIN_MATCH_RATE = 0.90


def normalize(text: str) -> str:
    return " ".join(text.split())


def as_records(value) -> list[dict]:
    """Return a list of dicts. Parquet stores such a list as a dict of lists."""
    if isinstance(value, dict):
        return [dict(zip(value, items)) for items in zip(*value.values(), strict=True)]
    return value


def answer_text(answer: dict) -> str:
    """One annotator's answer as text, in the same way as QASPER's own evaluator."""
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"])
    if answer["free_form_answer"]:
        return answer["free_form_answer"]
    if answer["yes_no"] is not None:
        return "Yes" if answer["yes_no"] else "No"
    return ""


def process_paper(paper: dict, split: str) -> tuple[list[dict], list[dict], Counter]:
    """Return the paper's passages, its usable questions, and counts for the report."""
    counts = Counter(papers=1)
    passages, headings = [], set()
    ids_by_text: dict[str, list[str]] = {}
    for section in as_records(paper["full_text"]):
        name = section["section_name"] or ""
        headings.add(normalize(name))
        for paragraph in section["paragraphs"]:
            key = normalize(paragraph)
            if not key:
                continue
            passage_id = f"{paper['id']}_{len(passages):04d}"
            ids_by_text.setdefault(key, []).append(passage_id)
            passages.append({
                "passage_id": passage_id, "paper_id": paper["id"], "title": paper["title"],
                "section": name, "text": paragraph.strip(), "split": split,
            })
    counts["passages"] = len(passages)

    questions = []
    for qa in as_records(paper["qas"]):
        counts["questions_total"] += 1
        answered = [a["answer"] for a in as_records(qa["answers"])
                    if not a["answer"]["unanswerable"]]
        if not answered:
            counts["dropped_unanswerable"] += 1
            continue

        gold, answers = set(), []
        has_float = has_unmatched = False
        for answer in answered:
            text = answer_text(answer)
            if text and text not in answers:
                answers.append(text)
            for evidence in answer["evidence"]:
                key = normalize(evidence)
                if not key:
                    continue
                if key.startswith("FLOAT SELECTED"):
                    counts["evidence_table_or_figure"] += 1
                    has_float = True
                elif key in ids_by_text:
                    # Identical paragraphs in one paper cannot be told apart, so all are gold.
                    counts["evidence_matched"] += 1
                    gold.update(ids_by_text[key])
                else:
                    kind = "heading" if key in headings else "other"
                    counts[f"evidence_unmatched_{kind}"] += 1
                    has_unmatched = True

        if not gold:
            reason = ("evidence_unmatched" if has_unmatched
                      else "only_table_or_figure" if has_float else "no_evidence_given")
            counts[f"dropped_{reason}"] += 1
            continue
        counts["questions_kept"] += 1
        counts["kept_but_also_uses_table_or_figure"] += has_float
        questions.append({
            "question_id": qa["question_id"], "paper_id": paper["id"],
            "question": qa["question"], "operation": None, "answers": answers,
            "gold_passage_ids": sorted(gold), "split": split,
        })
    return passages, questions, counts


def match_rate(counts: dict) -> float | None:
    """Share of text evidence, tables and figures excluded, that matched a passage."""
    matched = counts.get("evidence_matched", 0)
    total = matched + sum(counts.get(f"evidence_unmatched_{k}", 0) for k in ("heading", "other"))
    return matched / total if total else None


def check_no_leakage(papers_by_split: dict[str, dict[str, str]]) -> None:
    """Fail if a paper ID or title is in two splits. Maps split -> {paper_id: title}."""
    seen: dict[tuple[str, str], str] = {}
    for split, papers in papers_by_split.items():
        for paper_id, title in papers.items():
            for key in (("id", paper_id), ("title", normalize(title).lower())):
                if key[1] and seen.setdefault(key, split) != split:
                    raise ValueError(f"Paper {key} is in both {seen[key]} and {split}")


def build(papers_by_split: dict[str, Iterable[dict]], out: Path) -> None:
    """Process every split, check the result, then write the three output files."""
    passages, questions, report, papers = [], [], {}, {}
    for split, rows in papers_by_split.items():
        counts, papers[split] = Counter(), {}
        for paper in rows:
            if paper["id"] in papers[split]:
                raise ValueError(f"Paper {paper['id']} is repeated in {split}")
            papers[split][paper["id"]] = paper["title"]
            new_passages, new_questions, new_counts = process_paper(paper, split)
            passages += new_passages
            questions += new_questions
            counts.update(new_counts)
        report[split] = {**counts, "match_rate": match_rate(counts)}
    check_no_leakage(papers)
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Some question IDs are repeated")

    write_jsonl(out / "passages.jsonl", passages)
    write_jsonl(out / "questions.jsonl", questions)
    # Written last: its presence means the other files are complete.
    with atomic_path(out / "report.json") as tmp:
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")


def print_report(out: Path) -> None:
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    names = dict.fromkeys(k for counts in report.values() for k in counts if k != "match_rate")
    print(f"\n{'':38}" + "".join(f"{split:>12}" for split in report))
    for name in sorted(names):
        print(f"{name:38}" + "".join(f"{c.get(name, 0):12,}" for c in report.values()))
    rates = {split: counts["match_rate"] for split, counts in report.items()}
    print(f"{'evidence match rate':38}"
          + "".join(f"{'n/a' if r is None else f'{r:.1%}':>12}" for r in rates.values()))
    print("\nNo paper ID or title is in two splits.")
    for split, rate in rates.items():
        if rate is not None and rate < MIN_MATCH_RATE:
            print(f"WARNING: {split} match rate is below {MIN_MATCH_RATE:.0%}. Investigate first.")


def print_samples(out: Path, seed: int, n: int = 10) -> None:
    """Print random question-evidence pairs. Test questions are left unseen."""
    questions = [q for q in read_jsonl(out / "questions.jsonl") if q["split"] != "test"]
    texts = {p["passage_id"]: p for p in read_jsonl(out / "passages.jsonl")}
    rng = random.Random(seed)
    print(f"\n{n} random question-evidence pairs (train and validation only)")
    for i, q in enumerate(rng.sample(questions, min(n, len(questions))), start=1):
        passage = texts[rng.choice(q["gold_passage_ids"])]
        print(f"\n--- {i}. {q['split']}, {passage['passage_id']}, "
              f"{len(q['gold_passage_ids'])} gold passage(s)")
        print(f"Question: {q['question']}")
        print(f"Answers:  {' | '.join(q['answers'])}")
        print(f"Section:  {passage['section']}")
        print(f"Evidence: {passage['text']}")


def shorten(value, length: int = 100, items: int = 2):
    """Cut long strings and lists so that one row fits on the screen."""
    if isinstance(value, str):
        return value if len(value) <= length else value[:length] + "..."
    if isinstance(value, dict):
        return {k: shorten(v, length, items) for k, v in value.items()}
    if isinstance(value, list):
        extra = [f"... {len(value) - items} more"] if len(value) > items else []
        return [shorten(v, length, items) for v in value[:items]] + extra
    return value


def load_papers(name: str, revision: str, limit: int | None) -> dict[str, Iterable[dict]]:
    """Load QASPER from Hugging Face, showing its real schema and one row."""
    from datasets import load_dataset

    dataset = load_dataset(name, revision=revision)
    missing = PAPER_COLUMNS - set(dataset["train"].column_names)
    print(f"Schema of {name}:\n{dataset['train'].features}\n\nOne row:")
    print(json.dumps(shorten(dataset["train"][0]), indent=1, ensure_ascii=False))
    if missing or set(SPLITS) - set(dataset):
        raise ValueError(f"Unexpected schema: missing columns {missing}, splits {list(dataset)}")
    return {split: dataset[split].select(range(min(limit or len(dataset[split]),
                                                   len(dataset[split]))))
            for split in SPLITS}


def main() -> None:
    args = make_parser("Build QASPER passages and questions.").parse_args()
    config = config_from_args(args)
    # A quick test gets its own folder, so it is never mistaken for the full data.
    out = ocer_dir() / "data" / (f"qasper_limit{args.limit}" if args.limit else "qasper")
    if not should_skip(out / "report.json", args.overwrite):
        source = config["data"]["qasper"]
        build(load_papers(source["name"], source["revision"], args.limit), out)
    print_report(out)
    print_samples(out, config["seed"])
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
