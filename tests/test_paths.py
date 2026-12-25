from pathlib import Path

import pytest

from ocer.paths import ocer_dir


@pytest.mark.parametrize("value", [None, ""])
def test_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("OCER_DIR", raising=False)
    else:
        monkeypatch.setenv("OCER_DIR", value)
    assert ocer_dir() == Path("outputs")


def test_override_is_read_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setenv("OCER_DIR", str(tmp_path))
    assert ocer_dir() == tmp_path
