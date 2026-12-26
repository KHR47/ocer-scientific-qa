import sys

import numpy as np
import pytest

from ocer.io import read_jsonl, write_jsonl
from ocer.labels import ai_label
from ocer.labels.prompts import (
    TYPE_MEANING, answer_prompt, kind_prompt, letters, main_kind_prompt, prompt_id,
    question_prompt,
)

FILL = " and nine more words to make it long enough here"
TEXTS = [t + FILL for t in ("ANSWER", "SOME", "KIND", "KIND", "Off", "Off")]
PASSAGES = [{"passage_id": f"P_{i}", "paper_id": "P", "title": "T", "section": "S", "text": t,
             "split": "train"} for i, t in enumerate(TEXTS)]
QUESTIONS = [{"question_id": f"q{i}", "paper_id": "P", "question": text, "operation": None,
              "answers": ["ten"],
              "gold_passage_ids": ["P_0"], "split": "train"}
             for i, text in enumerate(["How many?", "Which other thing?", "How much?"])]


SETTINGS = {"answer_limit": 0.5, "kind_yes": 0.9, "main_yes": 0.5, "kind_no": 0.1,
            "min_passage_words": 10}


def fake_choose(prompts, n):
    """Reads the passage text, so a mixed-up order gives wrong labels."""
    result = np.full((len(prompts), n), 0.02)
    for row, prompt in zip(result, prompts):
        if "Their answer" in prompt:
            best = 0 if "ANSWER" in prompt or "SOME" in prompt else 1
        elif "Does this passage contain" in prompt:
            best = 0 if "KIND" in prompt or "ANSWER" in prompt else 1
        elif "mainly about" in prompt:
            best = 1 if "KIND" in prompt or "ANSWER" in prompt else 0
        elif n == 4:
            best = 3  # operation: other
        else:
            best = 5 if "Question: Which other" in prompt else 1
        row[best] = 0.95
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
        assert TYPE_MEANING[kind] in kind_prompt(kind, "T", "S", "text")
    assert "- ten\n- 10\n" in answer_prompt("Q", ["ten", "10"], "T", "S", "text")
    assert "F. other" in question_prompt("type", "T", "Q")
    assert "F. other" in main_kind_prompt("T", "S", "text")
    assert letters(4) == "ABCD"
    assert prompt_id("a") == prompt_id("a") != prompt_id("b")


@pytest.mark.parametrize("gold, answer, kind, main, words, expected", [
    (True, 0.0, 0.0, 0.0, 1, "positive"),              # people decide what is positive
    (False, 0.9, 0.9, 0.9, 50, "possible_positive"),   # and only people
    (False, 0.5, 0.0, 0.0, 50, "possible_positive"),
    (False, 0.4, 0.9, 0.5, 50, "support_negative"),
    (False, 0.4, 0.9, 0.4, 50, "unsure"),              # only mentions the right kind
    (False, 0.4, 0.5, 0.9, 50, "unsure"),
    (False, 0.4, 0.1, 0.4, 50, "type_negative"),
    (False, 0.4, 0.1, 0.5, 50, "unsure"),
    (False, 0.4, 0.1, 0.0, 9, "unsure"),               # too short
])
def test_final_label(gold, answer, kind, main, words, expected):
    row = {"is_gold": gold, "answer_score": answer, "kind_score": kind, "main_score": main,
           "words": words}
    assert ai_label.final_label(row, SETTINGS) == expected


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
        "positive", "possible_positive", "support_negative", "support_negative", "type_negative",
        "type_negative"]
    assert not any(r["human_checked"] for r in rows)
    assert [r["source"] for r in rows[:2]] == ["qasper", "llm"]
    text = capsys.readouterr().out
    assert "the answer or part of it: 2 of 2 (100%)" in text
    assert "fits the marked evidence: 2 of 3 (67%)" in text
    assert "at least 2 of each negative kind: 2 of 3 (67%)" in text
    assert "B1: positive 20%, possible_positive 20%, type_negative 20%, " \
           "support_negative 40%" in text
    assert "Q (data): How" in text and "other | other | Which other thing?" in text
    assert "   0.50 |             100% |        20%" in text


def test_continues_after_a_disconnect(workspace, monkeypatch):
    run_main(monkeypatch)
    folder = workspace / "labels" / "train"
    final, part = folder / "passage_scores.jsonl", folder / "passage_scores.part.jsonl"
    complete = list(read_jsonl(final))
    write_jsonl(part, complete[:6])
    final.unlink()
    asked = []

    def counting(prompts, n):
        asked.extend(prompts)
        return fake_choose(prompts, n)

    monkeypatch.setattr(ai_label, "load_chooser", lambda *_: counting)
    run_main(monkeypatch)
    assert len(asked) == 18  # one question left: 6 passages, 3 prompts each
    assert list(read_jsonl(final)) == complete and not part.exists()


def test_stops_at_the_time_limit_and_continues(workspace, monkeypatch, capsys):
    monkeypatch.setattr(ai_label, "QUESTIONS_PER_STEP", 1)
    run_main(monkeypatch, "--max-minutes", "0.0000001")
    folder = workspace / "labels" / "train"
    assert "STOPPED" in capsys.readouterr().out
    assert len(list(read_jsonl(folder / "passage_scores.part.jsonl"))) == 6
    assert not (folder / "passage_scores.jsonl").exists()
    run_main(monkeypatch)
    assert len(list(read_jsonl(folder / "passage_labels.jsonl"))) == 12


def test_tags_only_needs_no_runs(workspace, monkeypatch):
    for path in (workspace / "runs" / "train").iterdir():
        path.unlink()
    run_main(monkeypatch, "--tags-only")
    folder = workspace / "labels" / "train"
    assert [p.name for p in folder.iterdir()] == ["question_tags.jsonl"]
    assert [t["type"] for t in read_jsonl(folder / "question_tags.jsonl")] == [
        "data", "other", "data"]


def test_type_is_confirmed_by_any_marked_passage():
    row = {"answer_score": 0, "kind_score": 0, "words": 50}
    scores = [{**row, "question_id": q, "is_gold": gold, "main_score": main} for q, gold, main in [
        ("a", True, 0.1), ("a", True, 0.5), ("a", False, 0.0),
        ("b", True, 0.4), ("b", False, 0.9)]]
    confirmed = [r["type_confirmed"] for r in ai_label.label_rows(scores, SETTINGS)]
    assert confirmed == [True, True, True, False, False]


def test_changed_limits_need_no_model(workspace, monkeypatch):
    run_main(monkeypatch)
    scores = list(read_jsonl(workspace / "labels" / "train" / "passage_scores.jsonl"))
    monkeypatch.setattr(ai_label, "load_chooser", lambda *_: pytest.fail("model loaded"))
    run_main(monkeypatch)
    strict = ai_label.label_rows(scores, {**SETTINGS, "answer_limit": 0.0})
    assert {r["label"] for r in strict} == {"positive", "possible_positive"}


def test_refuses_to_mix_versions_and_to_touch_test(workspace, monkeypatch):
    run_main(monkeypatch)
    tags = workspace / "labels" / "train" / "question_tags.jsonl"
    write_jsonl(tags, [{**t, "version": "old"} for t in read_jsonl(tags)])
    with pytest.raises(SystemExit, match="another prompt"):
        run_main(monkeypatch)
    with pytest.raises(SystemExit, match="test split"):
        run_main(monkeypatch, split="test")
