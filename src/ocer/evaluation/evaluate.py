"""Compare all saved runs of a split in one table.

    python -m ocer.evaluation.evaluate --config configs/base.yaml --split validation
"""

import argparse
import json

from ocer.config import config_from_args
from ocer.evaluation.metrics import ndcg_at, precision_at, recall_at, reciprocal_rank
from ocer.io import atomic_path, read_jsonl
from ocer.retrieval.common import load_questions, retrieval_parser, run_dir


def question_metrics(ranked: list[str], gold: set[str], settings: dict) -> dict[str, float]:
    return {
        **{f"P@{k}": precision_at(ranked, gold, k) for k in settings["precision_at"]},
        **{f"R@{k}": recall_at(ranked, gold, k) for k in settings["recall_at"]},
        "MRR": reciprocal_rank(ranked, gold),
        **{f"nDCG@{k}": ndcg_at(ranked, gold, k) for k in settings["ndcg_at"]},
    }


def evaluate_run(run: list[dict], questions: list[dict], settings: dict) -> dict[str, float]:
    """Average each metric over the questions in the run."""
    gold = {q["question_id"]: set(q["gold_passage_ids"]) for q in questions}
    ids = [row["question_id"] for row in run]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(gold):
        raise ValueError("The run is empty, or has repeated or unknown questions")
    rows = [question_metrics(r["passage_ids"], gold[r["question_id"]], settings) for r in run]
    return {"questions": len(rows),
            **{name: sum(r[name] for r in rows) / len(rows) for name in rows[0]}}


def as_table(results: dict[str, dict]) -> str:
    names = list(next(iter(results.values())))
    lines = ["| Method | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for method, values in results.items():
        cells = [f"{v:,}" if isinstance(v, int) else f"{v:.3f}" for v in values.values()]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser: argparse.ArgumentParser = retrieval_parser("Evaluate saved runs.")
    args = parser.parse_args()
    if args.split == "test":
        parser.error("the test split is evaluated once, in stage 6, after all choices are frozen")
    settings = config_from_args(args)["evaluation"]
    folder = run_dir(args.split, args.limit)
    paths = sorted(folder.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No runs in {folder}")
    questions = load_questions(args.split, args.limit)
    results = {p.stem: evaluate_run(list(read_jsonl(p)), questions, settings) for p in paths}

    table = as_table(results)
    print(f"\nSplit: {args.split}, {len(questions)} questions, search within the paper\n\n{table}")
    if len({r["questions"] for r in results.values()}) > 1:
        print("\nWARNING: the runs cover different questions, so rows are not comparable.")
    with atomic_path(folder / "results.json") as tmp:
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with atomic_path(folder / "results.md") as tmp:
        tmp.write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved in {folder}")


if __name__ == "__main__":
    main()
