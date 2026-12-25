import sys

import numpy as np
import pytest

from ocer.evaluation import evaluate
from ocer.io import read_jsonl, write_jsonl
from ocer.retrieval import bm25, check_reranker, dense, rerank
from ocer.retrieval.common import load_passages, load_questions, rank

TEXTS = {"P1": ["We use cats.", "The dataset has dogs.", "Nothing here."],
         "P2": ["Birds sing.", "The dataset has fish.", "Nothing here."]}
PAPERS = {paper: [{"passage_id": f"{paper}_{i}", "paper_id": paper, "text": t, "split": "validation"}
                  for i, t in enumerate(texts)] for paper, texts in TEXTS.items()}
# The order differs from the papers, to catch mixed-up offsets.
QUESTIONS = [
    {"question_id": "q1", "paper_id": "P2", "question": "fish dataset?", "operation": "specify",
     "gold_passage_ids": ["P2_1"], "split": "validation"},
    {"question_id": "q2", "paper_id": "P1", "question": "which dogs?", "operation": None,
     "gold_passage_ids": ["P1_1"], "split": "validation"},
    {"question_id": "q3", "paper_id": "P1", "question": "cats?", "operation": "other",
     "gold_passage_ids": ["P1_0"], "split": "validation"},
]
WORDS = ["cats", "dogs", "fish", "birds"]


def fake_encode(texts):
    vectors = np.array([[w in t.lower() for w in WORDS] + [0.1] for t in texts], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def check(rows):
    assert [r["question_id"] for r in rows] == ["q1", "q2", "q3"]
    assert [r["passage_ids"][0] for r in rows] == ["P2_1", "P1_1", "P1_0"]
    for row, question in zip(rows, QUESTIONS):
        assert sorted(row["passage_ids"]) == [p["passage_id"] for p in PAPERS[question["paper_id"]]]
        assert row["scores"] == sorted(row["scores"], reverse=True)


def test_rank_breaks_ties_by_reading_order_and_rejects_bad_scores():
    assert rank(QUESTIONS[1], PAPERS["P1"], [1, 2, 1])["passage_ids"] == ["P1_1", "P1_0", "P1_2"]
    for scores in ([1, 2], [1, 2, float("nan")]):
        with pytest.raises(ValueError):
            rank(QUESTIONS[1], PAPERS["P1"], scores)


def test_bm25():
    check(bm25.search(QUESTIONS, PAPERS))


def test_dense_ranks_and_saves_vectors(tmp_path):
    path = tmp_path / "B2.npz"
    check(dense.search("B2", QUESTIONS, PAPERS, fake_encode, path))
    with np.load(path) as saved:
        assert list(saved["passage_ids"]) == ["P1_0", "P1_1", "P1_2", "P2_0", "P2_1", "P2_2"]
        assert saved["vectors"].shape == (6, 5)


def test_rerank():
    def score(pairs):
        return np.array([sum(w in q and w in p.lower() for w in WORDS) for q, p in pairs])
    check(rerank.search(QUESTIONS, PAPERS, score))


def test_prompts():
    q = QUESTIONS[0]
    assert dense.query_input("B2", q) == (
        "Represent this sentence for searching relevant passages: fish dataset?")
    assert dense.passage_input("B2", PAPERS["P1"][0]) == "We use cats."
    assert dense.query_input("B4", q).startswith("search_query: Instruct: Given a general")
    assert dense.query_input("B4", q).endswith("special case.\nQuery: fish dataset?")
    assert dense.passage_input("B4", PAPERS["P1"][0]) == "search_document: We use cats."
    assert dense.usable_questions("B4", QUESTIONS) == [q]
    assert dense.usable_questions("B2", QUESTIONS) == QUESTIONS


def test_commands_from_files_to_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OCER_DIR", str(tmp_path / "out"))
    config = tmp_path / "c.yaml"
    config.write_text("evaluation: {precision_at: [5], recall_at: [5, 10], ndcg_at: [10]}\n",
                      encoding="utf-8")
    data = tmp_path / "out" / "data" / "qasper"
    test_question = {**QUESTIONS[0], "question_id": "t", "split": "test"}
    write_jsonl(data / "questions.jsonl", [*QUESTIONS, test_question])
    write_jsonl(data / "passages.jsonl", [p for paper in PAPERS.values() for p in paper])
    assert load_questions("validation", 2) == QUESTIONS[:2]
    assert load_passages(QUESTIONS[1:]) == {"P1": PAPERS["P1"]}

    monkeypatch.setattr(sys, "argv", ["x", "--config", str(config)])
    bm25.main()
    check(list(read_jsonl(tmp_path / "out" / "runs" / "validation" / "B1.jsonl")))
    evaluate.main()
    assert "| B1 | 3 |" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["x", "--config", str(config), "--split", "test"])
    with pytest.raises(SystemExit):
        evaluate.main()


def test_reranker_check_finds_differences():
    def scorer(bonus):
        return lambda pairs: np.array([(w := len(p)) + bonus * (w % 2) for _, p in pairs], float)
    saved = rerank.search(QUESTIONS, PAPERS, scorer(0))
    assert check_reranker.compare_runs(saved, saved) == {
        "mean_difference": 0, "max_difference": 0, "same_top5": 1}
    other = check_reranker.compare_runs(saved, rerank.search(QUESTIONS, PAPERS, scorer(3)))
    assert other["max_difference"] == 3
