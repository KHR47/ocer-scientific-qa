"""Shared by all retrieval methods: loading data, ranking, and saving runs.

Every method scores all passages of the question's own paper, so all methods
see exactly the same candidates.

A run file has one line per question:
{"question_id": "", "passage_ids": [best first], "scores": [...]}
"""

import argparse
from pathlib import Path

import numpy as np

from ocer.config import make_parser
from ocer.io import read_jsonl, write_jsonl
from ocer.paths import ocer_dir

SPLITS = ("train", "validation", "test")


def retrieval_parser(description: str) -> argparse.ArgumentParser:
    parser = make_parser(description)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    return parser


def run_dir(split: str, limit: int | None = None) -> Path:
    """Folder for a split's runs. Quick tests get their own, so results never mix."""
    return ocer_dir() / "runs" / (f"{split}_limit{limit}" if limit else split)


def load_questions(split: str, limit: int | None = None) -> list[dict]:
    path = ocer_dir() / "data" / "qasper" / "questions.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run ocer.data.qasper first.")
    return [q for q in read_jsonl(path) if q["split"] == split][:limit]


def load_passages(questions: list[dict]) -> dict[str, list[dict]]:
    """Return {paper_id: passages in reading order} for the papers of these questions."""
    papers: dict[str, list[dict]] = {q["paper_id"]: [] for q in questions}
    for passage in read_jsonl(ocer_dir() / "data" / "qasper" / "passages.jsonl"):
        if passage["paper_id"] in papers:
            papers[passage["paper_id"]].append(passage)
    return papers


def rank(question: dict, passages: list[dict], scores) -> dict:
    """Sort passages by score, best first. Ties keep reading order."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(passages),) or not np.isfinite(scores).all():
        raise ValueError(f"Bad scores for question {question['question_id']}")
    order = np.argsort(-scores, kind="stable")
    return {
        "question_id": question["question_id"],
        "passage_ids": [passages[i]["passage_id"] for i in order],
        "scores": [round(float(scores[i]), 6) for i in order],
    }


def save_run(path: Path, rows: list[dict]) -> None:
    write_jsonl(path, rows)
    print(f"Saved {len(rows)} ranked questions in {path}")
