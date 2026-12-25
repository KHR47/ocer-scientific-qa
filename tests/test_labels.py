import pytest

from ocer.labels.make_sheet import operation_rows
from ocer.labels.sheets import OPERATION_COLUMNS, read_sheet, write_sheet
from ocer.labels.validate import operation_problems, report_operations, wilson

QUESTIONS = [{"question_id": f"q{i}", "paper_id": "P", "question": f"What, is\n β{i}?"}
             for i in range(20)]
IDS = {q["question_id"] for q in QUESTIONS}


def sheet(tags=()):
    rows = operation_rows(QUESTIONS, {"P": 'A "title"'}, seed=1)
    for row, tag in zip(rows, tags):
        row["operation"] = tag
    return rows


def test_rows_are_shuffled_the_same_way_every_time():
    ids = [r["question_id"] for r in sheet()]
    assert set(ids) == IDS and ids != sorted(ids)
    assert ids == [r["question_id"] for r in operation_rows(QUESTIONS[::-1], {"P": ""}, seed=1)]
    assert sheet()[0]["question"].startswith("What, is β")


def test_round_trip_and_never_overwrites(tmp_path):
    path = tmp_path / "s.csv"
    write_sheet(path, OPERATION_COLUMNS, sheet())
    rows = read_sheet(path, OPERATION_COLUMNS)
    assert rows == [{k: str(v) for k, v in r.items()} for r in sheet()]
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="human labels"):
        write_sheet(path, OPERATION_COLUMNS, [])
    assert path.read_bytes() == before


def test_reads_files_saved_by_excel(tmp_path):
    path = tmp_path / "s.csv"
    header = ";".join(OPERATION_COLUMNS)
    path.write_bytes(f"{header}\r\n1;q1;Título, x;Why?;Address ;\r\n".encode("cp1252"))
    row, = read_sheet(path, OPERATION_COLUMNS)
    assert (row["paper_title"], row["operation"]) == ("Título, x", "Address")
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no column"):
        read_sheet(path, OPERATION_COLUMNS)


def test_problems():
    assert operation_problems(sheet(["Address", "other"]), IDS) == []
    rows = sheet(["adress"])
    rows[1]["question_id"] = "zzz"
    rows[2]["question_id"] = rows[3]["question_id"]
    text = "\n".join(operation_problems(rows, IDS))
    for expected in ("'adress' is not allowed", "unknown question_id 'zzz'", "appears 2 times",
                     "2 questions are missing"):
        assert expected in text


def test_report():
    text = report_operations(sheet(["Address", "other", "other", "other"]))
    assert "Tagged 4 of 20" in text
    assert "| address | 1 | 25.0% |" in text and "| other | 3 | 75.0% |" in text
    assert "WARNING" not in text
    assert "WARNING: 2 questions" in report_operations(sheet(["address", "", "", "other"]))
    assert report_operations(sheet()) == "Tagged 0 of 20 questions"


def test_wilson_known_value():
    # 10 of 100: the published Wilson interval is 5.5% to 17.4%.
    assert wilson(10, 100) == pytest.approx((0.055, 0.174), abs=5e-4)
    assert wilson(0, 10)[0] == 0
