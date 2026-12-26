from pathlib import Path

import pytest

from ocer.config import load_config
from ocer.training.examples import VERSIONS, build_questions, epoch_examples, slots_of

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
LONG = "word " * 12
LABELS = {"gold": "positive", "maybe": "possible_positive", "s1": "support_negative",
          "t1": "type_negative", "t2": "type_negative", "u1": "unsure"}


def make(confirmed=True, drop=(), extra=6):
    rows = [{"question_id": "q", "passage_id": p, "label": label, "is_gold": p == "gold",
             "words": 12, "type_confirmed": confirmed} for p, label in LABELS.items()
            if p not in drop]
    ids = [*LABELS, *(f"x{i}" for i in range(extra))]
    papers = {"P": [{"passage_id": i, "text": LONG} for i in ids]
              + [{"passage_id": "short", "text": "models."}]}
    question = {"question_id": "q", "paper_id": "P", "question": "How?", "gold_passage_ids": ["gold"]}
    return build_questions([question], papers, {"q": "data"}, rows, 10)


def test_pools():
    question, = make()
    assert question.text == "[DATA] How?" and question.positives == ["gold"]
    assert question.pools["any_negative"] == ["s1", "t1", "t2"]
    assert question.pools["unmarked"] == ["maybe", "s1", "t1", "t2", "u1"]
    assert question.pools["random"] == ["u1", *(f"x{i}" for i in range(6))]


@pytest.mark.parametrize("change", [{"confirmed": False}, {"drop": ["s1"]},
                                    {"drop": ["t1", "t2"]}, {"extra": 2}])
def test_questions_that_some_version_cannot_use_are_dropped(change):
    assert make(**change) == []


def test_versions_share_everything_but_the_slots():
    questions = make()
    all_examples = {}
    for version in VERSIONS:
        slots = slots_of(load_config(CONFIGS / f"train_{version}.yaml"))
        all_examples[version] = [e for epoch in range(50)
                                 for e in epoch_examples(questions, slots, 1, epoch)]
        for example in all_examples[version]:
            assert example.passages[0] == "gold" and len(set(example.passages)) == 5
            for slot, passage in zip(slots, example.passages[3:]):
                assert passage in questions[0].pools[slot]
    first = [e.passages[:3] for e in all_examples["A"]]
    assert all([e.passages[:3] for e in examples] == first for examples in all_examples.values())
    assert any("maybe" in e.passages for e in all_examples["H"])
    assert not any("maybe" in e.passages for v in "RABCD" for e in all_examples[v])
    assert len({tuple(p) for p in first}) > 1  # new passages every epoch
