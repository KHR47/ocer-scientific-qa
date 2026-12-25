import sys

import numpy as np
import pytest

from ocer.io import read_jsonl, write_jsonl
from ocer.labels import ai_label
from ocer.labels.prompts import (
    PASSAGE_ANSWERS, TYPE_MEANING, letters, passage_prompt, prompt_id, question_prompt,
)

TEXTS = ["ANSWER one.", "SOME of it.", "KIND only.", "KIND again.", "Off topic.", "Off again."]
PASSAGES = [{"passage_id": f"P_{i}", "paper_id": "P", "title": "T", "section": "S", "text": t,
             "split": "train"} for i, t in enumerate(TEXTS)]
QUESTIONS = [{"question_id": f"q{i}", "paper_id": "P", "question": text, "operation": None,
              "gold_passage_ids": ["P_0"], "split": "train"}
             for i, text in enumerate(["How many?", "Which other thing?", "How much?"])]


def fake_choose(prompts, n):
    """Reads the passage text, so a mixed-up order gives wrong labels."""
    result = np.full((len(prompts), n), 0.01)
    for row, prompt in zip(result, prompts):
        if n == len(PASSAGE_ANSWERS):
            if "Passage:" in prompt:
                best = next((i for i, w in enumerate(["ANSWER", "SOME", "KIND"]) if w in prompt), 3)
            else:
                best = 3  # operation: other
        else:
            best = 5 if "Question: Which other" in prompt else 1
        row[best] = 0.9
    return result


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("OCER_DIR", str(tmp_path))
    data = tmp_path / "data" / "qasper"
    write_jsonl(data / "questions.jsonl", QUESTIONS)
    write_jsonl(data / "passages.jsonl", PASSAGES)
    for run in ai_label.RUNS:
        write_jsonl(tmp_path / "runs" / "train" / f"{run}.jsonl",
                    [{"question_id": q["question_id"], "passage_ids": [f"P_{i}" for i in range(6)],
                      "scores": [0] * 6} for q in QUESTIONS])
    monkeypatch.setattr(ai_label, "load_chooser", lambda *_: fake_choose)
    return tmp_path


def run_main(monkeypatch, *extra, split="train"):
    monkeypatch.setattr(sys, "argv", ["x", "--config", "configs/base.yaml", "--split", split, *extra])
    ai_label.main()


def test_prompts():
    for kind in TYPE_MEANING:
        assert TYPE_MEANING[kind] in passage_prompt("Q", kind, "T", "S", "text")
    assert "F. other" in question_prompt("type", "T", "Q")
    assert letters(4) == "ABCD"
    assert prompt_id("a") == prompt_id("a") != prompt_id("b")


@pytest.mark.parametrize("gold, answer, confidence, expected", [
    (True, "type_negative", 0.9, "positive"),       # people decide what is positive
    (True, "answers", 0.1, "positive"),
    (False, "answers", 0.9, "possible_positive"),   # and only people
    (False, "partial", 0.9, "partial"),
    (False, "support_negative", 0.9, "support_negative"),
    (False, "type_negative", 0.4, "unsure"),
])
def test_final_label(gold, answer, confidence, expected):
    assert ai_label.final_label(gold, answer, confidence, 0.5) == expected


def test_pool_has_top_passages_and_evidence_once():
    question = {"gold_passage_ids": ["z", "a"]}
    assert ai_label.make_pool(question, [["a", "b", "c"], ["b", "d", "e"]], 2) == ["a", "b", "d", "z"]


def test_full_run(workspace, monkeypatch, capsys):
    run_main(monkeypatch, "--examples", "1")
    folder = workspace / "labels" / "train"
    rows = list(read_jsonl(folder / "passage_labels.jsonl"))
    # q1 is `other`, so it is skipped.
    assert [r["question_id"] for r in rows] == ["q0"] * 6 + ["q2"] * 6
    assert [r["label"] for r in rows[:6]] == [
        "positive", "partial", "support_negative", "support_negative", "type_negative",
        "type_negative"]
    assert not any(r["human_checked"] for r in rows)
    assert [r["source"] for r in rows[:2]] == ["qasper", "llm"]
    text = capsys.readouterr().out
    assert "fully or partly: 2 of 2 (100%)" in text
    assert "each negative kind: 2 of 3 (67%)" in text
    assert "B1: positive 20%, possible_positive 0%, partial 20%, type_negative 20%, " \
           "support_negative 40%" in text
    assert "Q (data): How" in text


def test_continues_after_a_disconnect(workspace, monkeypatch):
    run_main(monkeypatch)
    folder = workspace / "labels" / "train"
    final, part = folder / "passage_labels.jsonl", folder / "passage_labels.part.jsonl"
    complete = list(read_jsonl(final))
    write_jsonl(part, complete[:6])
    final.unlink()
    asked = []

    def counting(prompts, n):
        asked.extend(prompts)
        return fake_choose(prompts, n)

    monkeypatch.setattr(ai_label, "load_chooser", lambda *_: counting)
    run_main(monkeypatch)
    assert len(asked) == 6
    assert list(read_jsonl(final)) == complete and not part.exists()


def test_refuses_to_mix_versions_and_to_touch_test(workspace, monkeypatch):
    run_main(monkeypatch)
    tags = workspace / "labels" / "train" / "question_tags.jsonl"
    write_jsonl(tags, [{**t, "version": "old"} for t in read_jsonl(tags)])
    with pytest.raises(SystemExit, match="another prompt"):
        run_main(monkeypatch)
    with pytest.raises(SystemExit, match="test split"):
        run_main(monkeypatch, split="test")
