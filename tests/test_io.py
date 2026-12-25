import pytest

from ocer.io import read_jsonl, should_skip, write_jsonl


def test_round_trip_keeps_non_ascii_and_unix_newlines(tmp_path):
    path = tmp_path / "new_folder" / "rows.jsonl"
    rows = [{"text": "বাংলা β → naïve"}, {"text": "two\nlines", "n": None}]
    assert write_jsonl(path, rows) == 2
    assert list(read_jsonl(path)) == rows
    raw = path.read_bytes()
    assert "বাংলা".encode() in raw
    assert b"\r" not in raw
    assert raw.count(b"\n") == 2


def test_failed_write_keeps_old_file_and_leaves_no_temp(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"id": "old"}])

    def broken():
        yield {"id": "new"}
        raise RuntimeError("disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        write_jsonl(path, broken())
    assert list(read_jsonl(path)) == [{"id": "old"}]
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_json_reports_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\n\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        list(read_jsonl(path))


def test_should_skip(tmp_path):
    path = tmp_path / "rows.jsonl"
    assert not should_skip(path)
    write_jsonl(path, [])
    assert should_skip(path)
    assert not should_skip(path, overwrite=True)
