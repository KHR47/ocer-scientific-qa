import math

import pytest

from ocer.evaluation.evaluate import as_table, evaluate_run
from ocer.evaluation.metrics import ndcg_at, precision_at, recall_at, reciprocal_rank

# Gold passages a, b, c are at ranks 2 and 5, and c is at rank 11.
RANKED = ["x1", "a", "x2", "x3", "b", "x4", "x5", "x6", "x7", "x8", "c"]
GOLD = {"a", "b", "c"}


def test_hand_calculated_example():
    assert precision_at(RANKED, GOLD, 5) == 2 / 5
    assert recall_at(RANKED, GOLD, 5) == 2 / 3
    assert recall_at(RANKED, GOLD, 10) == 2 / 3
    assert recall_at(RANKED, GOLD, 11) == 1
    assert reciprocal_rank(RANKED, GOLD) == 1 / 2
    # Gain: 1/log2(3) + 1/log2(6) = 0.63093 + 0.38685 = 1.01778
    # Ideal, ranks 1 to 3: 1 + 0.63093 + 0.5 = 2.13093
    assert ndcg_at(RANKED, GOLD, 10) == pytest.approx(1.01778 / 2.13093, abs=1e-5)


def test_limits():
    assert ndcg_at(["a", "b", "c", "x"], GOLD, 10) == pytest.approx(1)
    assert ndcg_at(["x"], GOLD, 10) == reciprocal_rank(["x"], GOLD) == 0
    many = {str(i) for i in range(14)}  # more gold passages than k
    assert ndcg_at([str(i) for i in range(14)], many, 10) == pytest.approx(1)
    assert recall_at([str(i) for i in range(14)], many, 5) == 5 / 14


def test_evaluate_run_averages_and_checks_questions():
    settings = {"precision_at": [5], "recall_at": [5, 10], "ndcg_at": [10]}
    questions = [{"question_id": "1", "gold_passage_ids": ["a"]},
                 {"question_id": "2", "gold_passage_ids": ["b"]}]
    run = [{"question_id": "1", "passage_ids": ["a", "b"]},
           {"question_id": "2", "passage_ids": ["a", "b"]}]
    result = evaluate_run(run, questions, settings)
    assert result["questions"] == 2
    assert result["MRR"] == 0.75
    assert result["nDCG@10"] == pytest.approx((1 + 1 / math.log2(3)) / 2)
    assert "| B1 | 2 | 0.200 | 1.000 | 1.000 | 0.750 |" in as_table({"B1": result})
    with pytest.raises(ValueError):
        evaluate_run(run + run[:1], questions, settings)
    with pytest.raises(ValueError):
        evaluate_run(run, questions[:1], settings)
