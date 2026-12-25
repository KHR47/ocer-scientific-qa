"""Reading and writing the CSV files that people fill in."""

import csv
import io
from pathlib import Path

from ocer.io import atomic_path

LABELS_DIR = Path("labels")
# The allowed values of each tag column.
TAGS = {
    "type": ("method", "data", "evaluation", "result", "background", "other"),
    "operation": ("address", "broaden", "specify", "other"),
}
QUESTION_COLUMNS = ("number", "question_id", "paper_title", "question", *TAGS, "notes")


def questions_path(folder: Path, split: str) -> Path:
    return folder / f"question_types_{split}.csv"


def write_sheet(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Write a new sheet. Never replaces a file, because it may hold human labels."""
    if path.exists():
        raise SystemExit(f"{path} already exists and may hold human labels. "
                         "Move or rename it yourself if you really want a new one.")
    with atomic_path(path) as tmp:
        # utf-8-sig makes Excel read non-English characters correctly.
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def read_sheet(path: Path, columns: tuple[str, ...]) -> list[dict]:
    """Read a sheet, including one saved by Excel in an older encoding or with semicolons."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    missing = set(columns) - set(reader.fieldnames or ())
    if missing:
        raise SystemExit(f"{path} has no column named {', '.join(sorted(missing))}")
    return [{name: (row[name] or "").strip() for name in columns} for row in reader]
