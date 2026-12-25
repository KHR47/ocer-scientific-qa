"""B2 (BGE) and B4 (RATIO): vector search within the question's paper.

    python -m ocer.retrieval.dense --config configs/base.yaml --split validation --method B2
"""

import sys
from pathlib import Path

import numpy as np

from ocer.config import config_from_args
from ocer.io import atomic_path, should_skip
from ocer.retrieval.common import (
    load_passages, load_questions, rank, retrieval_parser, run_dir, save_run,
)

# Copied exactly from the model cards. Do not reword.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RATIO_QUERY_PREFIX = {
    "address": "search_query: Instruct: Given a scientific statement describing a research problem or limitation, retrieve a passage that addresses, solves, or mitigates that problem.\nQuery: ",
    "broaden": "search_query: Instruct: Given a specific scientific statement, retrieve a passage that generalizes it into a broader claim, principle, or framing.\nQuery: ",
    "specify": "search_query: Instruct: Given a general scientific statement, retrieve a passage that makes it more concrete through a specific instance, detail, or special case.\nQuery: ",
}
RATIO_PASSAGE_PREFIX = "search_document: "

MODEL_KEY = {"B2": "dense", "B4": "ratio"}


def usable_questions(method: str, questions: list[dict]) -> list[dict]:
    """RATIO needs an operation in its prompt, so B4 skips questions without one."""
    if method == "B2":
        return questions
    return [q for q in questions if q["operation"] in RATIO_QUERY_PREFIX]


def query_input(method: str, question: dict) -> str:
    prefix = BGE_QUERY_PREFIX if method == "B2" else RATIO_QUERY_PREFIX[question["operation"]]
    return prefix + question["question"]


def passage_input(method: str, passage: dict) -> str:
    return passage["text"] if method == "B2" else RATIO_PASSAGE_PREFIX + passage["text"]


def load_encoder(name: str, batch_size: int):
    """Return a function that turns texts into normalized float32 vectors."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {name} on {device}")
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = 512
    if device == "cuda":
        model.half()

    def encode(texts: list[str]) -> np.ndarray:
        vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=sys.stderr.isatty())
        vectors = np.asarray(vectors, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return encode


def search(method: str, questions: list[dict], papers: dict[str, list[dict]], encode,
           vectors_path: Path) -> list[dict]:
    """Embed everything, save the passage vectors, and rank by dot product."""
    passages = [p for paper in papers.values() for p in paper]
    vectors = encode([passage_input(method, p) for p in passages])
    with atomic_path(vectors_path) as tmp, tmp.open("wb") as f:
        np.savez(f, passage_ids=np.array([p["passage_id"] for p in passages]), vectors=vectors)

    start, by_paper = 0, {}
    for paper_id, paper in papers.items():
        by_paper[paper_id] = vectors[start:start + len(paper)]
        start += len(paper)
    query_vectors = encode([query_input(method, q) for q in questions])
    return [rank(q, papers[q["paper_id"]], by_paper[q["paper_id"]] @ vector)
            for q, vector in zip(questions, query_vectors, strict=True)]


def main() -> None:
    parser = retrieval_parser("Run vector search (B2 or B4).")
    parser.add_argument("--method", choices=MODEL_KEY, default="B2")
    args = parser.parse_args()
    config = config_from_args(args)
    folder = run_dir(args.split, args.limit)
    out = folder / f"{args.method}.jsonl"
    if should_skip(out, args.overwrite):
        return
    questions = usable_questions(args.method, load_questions(args.split, args.limit))
    if not questions:
        raise SystemExit("No question has a tagged operation yet. B4 can run after stage 3a.")
    encode = load_encoder(config["models"][MODEL_KEY[args.method]],
                          config["retrieval"]["encode_batch_size"])
    save_run(out, search(args.method, questions, load_passages(questions), encode,
                         folder / f"{args.method}_passages.npz"))


if __name__ == "__main__":
    main()
