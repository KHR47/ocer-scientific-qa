"""B1: BM25 keyword search within the question's paper.

    python -m ocer.retrieval.bm25 --config configs/base.yaml --split validation
"""

import re

from rank_bm25 import BM25Okapi

from ocer.io import should_skip
from ocer.retrieval.common import (
    load_passages, load_questions, rank, retrieval_parser, run_dir, save_run,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def search(questions: list[dict], papers: dict[str, list[dict]]) -> list[dict]:
    """Each paper is its own collection, so word rarity is measured within the paper."""
    indexes = {paper_id: BM25Okapi([tokenize(p["text"]) for p in passages])
               for paper_id, passages in papers.items()}
    return [rank(q, papers[q["paper_id"]],
                 indexes[q["paper_id"]].get_scores(tokenize(q["question"])))
            for q in questions]


def main() -> None:
    args = retrieval_parser("Run BM25 (B1).").parse_args()
    out = run_dir(args.split, args.limit) / "B1.jsonl"
    if should_skip(out, args.overwrite):
        return
    questions = load_questions(args.split, args.limit)
    save_run(out, search(questions, load_passages(questions)))


if __name__ == "__main__":
    main()
