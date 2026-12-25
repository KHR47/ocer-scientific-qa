"""Check the question tags and report the share of each value.

    python -m ocer.labels.validate --config configs/base.yaml --split validation
"""

import math
from collections import Counter
from pathlib import Path

from ocer.labels.sheets import LABELS_DIR, QUESTION_COLUMNS, TAGS, questions_path, read_sheet
from ocer.retrieval.common import load_questions, retrieval_parser


def question_problems(rows: list[dict], known_ids: set[str]) -> list[str]:
    """Return a message for every mistake in the sheet."""
    problems = []
    seen = Counter(row["question_id"] for row in rows)
    for row in rows:
        for column, allowed in TAGS.items():
            if row[column] and row[column].lower() not in allowed:
                problems.append(f"number {row['number']}: '{row[column]}' is not allowed "
                                f"in column '{column}'")
        if row["question_id"] not in known_ids:
            problems.append(f"number {row['number']}: unknown question_id '{row['question_id']}'")
    problems += [f"question_id {i} appears {n} times" for i, n in seen.items() if n > 1]
    missing = len(known_ids - set(seen))
    if missing:
        problems.append(f"{missing} questions are missing from the sheet")
    return problems


def wilson(count: int, total: int) -> tuple[float, float]:
    """95% confidence interval for a share."""
    z = 1.96
    share = count / total
    middle = share + z * z / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def report_tags(rows: list[dict], column: str) -> str:
    tags = [row[column].lower() for row in rows]
    done = [t for t in tags if t]
    lines = [f"{column}: tagged {len(done)} of {len(rows)} questions"]
    if not done:
        return lines[0]
    lines += ["", "| Tag | Questions | Share | 95% interval |", "|---|---:|---:|---:|"]
    for name in TAGS[column]:
        count = done.count(name)
        low, high = wilson(count, len(done))
        lines.append(f"| {name} | {count} | {count / len(done):.1%} | {low:.1%} to {high:.1%} |")
    # The rows are shuffled, so tagging in order gives a random sample.
    skipped = tags[:len(tags) - next(i for i, t in enumerate(reversed(tags)) if t)].count("")
    if skipped:
        lines += ["", f"WARNING: {skipped} questions were skipped. Tag in order without skipping, "
                      "or these shares may be biased."]
    return "\n".join(lines)


def main() -> None:
    parser = retrieval_parser("Check the question tags.")
    parser.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    args = parser.parse_args()
    path = questions_path(args.labels_dir, args.split)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run ocer.labels.make_sheet first.")
    rows = read_sheet(path, QUESTION_COLUMNS)
    problems = question_problems(rows, {q["question_id"] for q in load_questions(args.split)})
    if problems:
        print("\n".join(problems[:30]))
        raise SystemExit(f"{len(problems)} problem(s) found in {path}")
    print("\n\n".join(report_tags(rows, column) for column in TAGS))


if __name__ == "__main__":
    main()
