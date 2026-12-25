"""B3: off-the-shelf reranker over every passage of the question's paper.

    python -m ocer.retrieval.rerank --config configs/base.yaml --split validation
"""

import sys

from ocer.config import config_from_args
from ocer.io import should_skip
from ocer.retrieval.common import (
    load_passages, load_questions, rank, retrieval_parser, run_dir, save_run,
)


def load_scorer(name: str, max_length: int, batch_size: int):
    """Return a function that gives one raw score per (question, passage) pair."""
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {name} on {device}")
    model = CrossEncoder(name, device=device, max_length=max_length)
    if device == "cuda":
        model.half()

    def score(pairs: list[tuple[str, str]]):
        # Raw scores: the default sigmoid rounds high scores to the same value in fp16.
        return model.predict(pairs, batch_size=batch_size, show_progress_bar=sys.stderr.isatty(),
                             activation_fn=torch.nn.Identity())

    return score


def search(questions: list[dict], papers: dict[str, list[dict]], score) -> list[dict]:
    pairs = [(q["question"], p["text"]) for q in questions for p in papers[q["paper_id"]]]
    print(f"Scoring {len(pairs):,} pairs")
    scores = score(pairs)
    rows, start = [], 0
    for q in questions:
        passages = papers[q["paper_id"]]
        rows.append(rank(q, passages, scores[start:start + len(passages)]))
        start += len(passages)
    return rows


def main() -> None:
    args = retrieval_parser("Run the off-the-shelf reranker (B3).").parse_args()
    config = config_from_args(args)
    out = run_dir(args.split, args.limit) / "B3.jsonl"
    if should_skip(out, args.overwrite):
        return
    questions = load_questions(args.split, args.limit)
    score = load_scorer(config["models"]["reranker"], config["retrieval"]["rerank_max_length"],
                        config["retrieval"]["rerank_batch_size"])
    save_run(out, search(questions, load_passages(questions), score))


if __name__ == "__main__":
    main()
