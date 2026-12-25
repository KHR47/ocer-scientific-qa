"""Create blank CSV sheets for people to fill in.

    python -m ocer.labels.make_sheet --config configs/base.yaml --split validation
"""

import random
from pathlib import Path

from ocer.config import config_from_args
from ocer.labels.sheets import LABELS_DIR, QUESTION_COLUMNS, TAGS, questions_path, write_sheet
from ocer.retrieval.common import load_passages, load_questions, retrieval_parser


def question_rows(questions: list[dict], titles: dict[str, str], seed: int) -> list[dict]:
    """Shuffle, so that the first N rows are a random sample whatever N is."""
    questions = sorted(questions, key=lambda q: q["question_id"])
    random.Random(seed).shuffle(questions)
    return [{"number": i, "question_id": q["question_id"], "paper_title": titles[q["paper_id"]],
             "question": " ".join(q["question"].split()), **dict.fromkeys(TAGS, ""), "notes": ""}
            for i, q in enumerate(questions, start=1)]


def main() -> None:
    parser = retrieval_parser("Create the question tagging sheet.")
    parser.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    args = parser.parse_args()
    config = config_from_args(args)
    questions = load_questions(args.split, args.limit)
    titles = {paper_id: passages[0]["title"]
              for paper_id, passages in load_passages(questions).items()}
    path = questions_path(args.labels_dir, args.split)
    write_sheet(path, QUESTION_COLUMNS, question_rows(questions, titles, config["seed"]))
    print(f"Wrote {len(questions)} questions to {path}")


if __name__ == "__main__":
    main()
