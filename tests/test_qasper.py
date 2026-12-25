import json

import pytest

from ocer.data.qasper import as_records, build, check_no_leakage, match_rate, process_paper
from ocer.io import read_jsonl


def answer(evidence=(), unanswerable=False, spans=(), free="", yes_no=None):
    return {"answer": {"unanswerable": unanswerable, "extractive_spans": list(spans),
                       "yes_no": yes_no, "free_form_answer": free, "evidence": list(evidence)}}


def make_paper(*answer_lists, paper_id="P1", title="A title"):
    return {
        "id": paper_id, "title": title,
        "full_text": [
            {"section_name": "Intro", "paragraphs": ["First  paragraph.\n", "", "Repeated."]},
            {"section_name": None, "paragraphs": ["Repeated.", "Last."]},
        ],
        "qas": [{"question": f"q{i}?", "question_id": f"{paper_id}-q{i}", "answers": answers}
                for i, answers in enumerate(answer_lists)],
    }


def test_passages_skip_empty_paragraphs():
    passages, _, _ = process_paper(make_paper(), "train")
    assert [p["passage_id"] for p in passages] == ["P1_0000", "P1_0001", "P1_0002", "P1_0003"]
    assert passages[0]["text"] == "First  paragraph."
    assert passages[2]["section"] == ""
    assert set(passages[0]) == {"passage_id", "paper_id", "title", "section", "text", "split"}


def test_evidence_is_combined_and_matched_after_normalizing():
    paper = make_paper([
        answer(["First paragraph."], spans=["a", "b"]),
        answer(["Repeated.", "FLOAT SELECTED: Table 1"], yes_no=False),
        answer(["Last."], unanswerable=True),
    ])
    _, questions, counts = process_paper(paper, "test")
    assert questions == [{
        "question_id": "P1-q0", "paper_id": "P1", "question": "q0?", "operation": None,
        "answers": ["a, b", "No"],
        # "Last." came from an "unanswerable" annotation. "Repeated." is in the paper twice.
        "gold_passage_ids": ["P1_0000", "P1_0001", "P1_0002"], "split": "test",
    }]
    assert counts["kept_but_also_uses_table_or_figure"] == 1


def test_every_dropped_question_has_one_reason():
    paper = make_paper(
        [answer(unanswerable=True)],
        [answer(["FLOAT SELECTED: Table 1"], free="x")],
        [answer([], free="x")],
        [answer(["Intro"], free="x")],
        [answer(["Not in the paper."], free="x")],
        [answer(["Last."], free="x")],
    )
    _, questions, counts = process_paper(paper, "train")
    assert len(questions) == counts["questions_kept"] == 1
    assert counts["dropped_unanswerable"] == 1
    assert counts["dropped_only_table_or_figure"] == 1
    assert counts["dropped_no_evidence_given"] == 1
    assert counts["dropped_evidence_unmatched"] == 2
    assert counts["evidence_unmatched_heading"] == counts["evidence_unmatched_other"] == 1
    assert match_rate(counts) == pytest.approx(1 / 3)


def test_parquet_layout_gives_the_same_result():
    paper = make_paper([answer(["Last."], free="x")], [answer(["Repeated."], free="y")])

    def columns(rows):
        return {key: [row[key] for row in rows] for key in rows[0]}

    parquet = {**paper, "full_text": columns(paper["full_text"])}
    parquet["qas"] = columns([{**q, "answers": columns(q["answers"])} for q in paper["qas"]])
    assert process_paper(parquet, "train") == process_paper(paper, "train")
    assert as_records({"a": [], "b": []}) == []


def test_leakage_is_caught_by_id_and_by_title():
    check_no_leakage({"train": {"1": "One"}, "test": {"2": "Two"}})
    with pytest.raises(ValueError, match="both train and test"):
        check_no_leakage({"train": {"1": "One"}, "test": {"1": "Other"}})
    with pytest.raises(ValueError, match="both train and test"):
        check_no_leakage({"train": {"1": "One"}, "test": {"2": "ONE "}})


def test_build_writes_all_files(tmp_path):
    papers = {s: [make_paper([answer(["Last."], free="x")], paper_id=s, title=s)]
              for s in ("train", "validation", "test")}
    build(papers, tmp_path)
    assert len(list(read_jsonl(tmp_path / "passages.jsonl"))) == 12
    assert [q["split"] for q in read_jsonl(tmp_path / "questions.jsonl")] == list(papers)
    assert json.loads((tmp_path / "report.json").read_text())["test"]["match_rate"] == 1
