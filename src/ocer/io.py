"""JSONL reading and disconnect-safe writing."""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield a temporary path that replaces `path` only if the block succeeds.

    The temporary file is in the same folder, because a rename is only atomic
    within one filesystem.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Safely write rows as JSONL and return how many were written."""
    count = 0
    with atomic_path(path) as tmp:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one dict per non-empty line."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {number}: invalid JSON ({error})") from error


def should_skip(path: str | Path, overwrite: bool = False) -> bool:
    """Return True, and say so, when `path` exists and must not be rebuilt."""
    if overwrite or not Path(path).exists():
        return False
    print(f"Skipping: {path} already exists (use --overwrite to rebuild it)")
    return True
