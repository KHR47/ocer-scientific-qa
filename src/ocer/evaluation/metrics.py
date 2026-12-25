"""Retrieval metrics for one question. A passage is either gold or not."""

import math


def precision_at(ranked: list[str], gold: set[str], k: int) -> float:
    return sum(p in gold for p in ranked[:k]) / k


def recall_at(ranked: list[str], gold: set[str], k: int) -> float:
    return sum(p in gold for p in ranked[:k]) / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    return next((1 / i for i, p in enumerate(ranked, start=1) if p in gold), 0.0)


def ndcg_at(ranked: list[str], gold: set[str], k: int) -> float:
    gain = sum(1 / math.log2(i + 1) for i, p in enumerate(ranked[:k], start=1) if p in gold)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return gain / ideal
