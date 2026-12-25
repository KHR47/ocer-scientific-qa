"""Check B3 by scoring a sample again, in full precision and without CrossEncoder.

This follows the Transformers example in the model card, so a mistake in
rerank.py or a problem with fp16 would show up as different scores.

    python -m ocer.retrieval.check_reranker --config configs/base.yaml --limit 50
"""

import numpy as np

from ocer.config import config_from_args
from ocer.evaluation.evaluate import as_table, evaluate_run
from ocer.io import read_jsonl
from ocer.retrieval.common import load_passages, load_questions, retrieval_parser, run_dir
from ocer.retrieval.rerank import search

CARD_PAIRS = [
    ("what is panda?", "hi"),
    ("what is panda?", "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear "
                       "or simply panda, is a bear species endemic to China."),
]


def load_card_scorer(name: str, max_length: int, batch_size: int):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).float().to(device).eval()

    def score(pairs):
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = [list(pair) for pair in pairs[i:i + batch_size]]
            inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt",
                               max_length=max_length).to(device)
            with torch.no_grad():
                scores.append(model(**inputs).logits.view(-1).float().cpu().numpy())
        return np.concatenate(scores)

    return score


def compare_runs(saved: list[dict], checked: list[dict]) -> dict[str, float]:
    """Compare two runs over the same questions and passages."""
    differences, same_top5 = [], 0
    for a, b in zip(saved, checked, strict=True):
        if a["question_id"] != b["question_id"]:
            raise ValueError("The runs have different questions")
        scores = dict(zip(b["passage_ids"], b["scores"]))
        differences += [abs(s - scores[p]) for p, s in zip(a["passage_ids"], a["scores"])]
        same_top5 += set(a["passage_ids"][:5]) == set(b["passage_ids"][:5])
    return {"mean_difference": float(np.mean(differences)),
            "max_difference": float(np.max(differences)),
            "same_top5": same_top5 / len(saved)}


def main() -> None:
    args = retrieval_parser("Check the B3 reranker run.").parse_args()
    if args.split == "test":
        raise SystemExit("Checks use the validation split, not the test split.")
    config = config_from_args(args)
    questions = load_questions(args.split, args.limit or 50)
    wanted = {q["question_id"] for q in questions}
    saved = [r for r in read_jsonl(run_dir(args.split) / "B3.jsonl") if r["question_id"] in wanted]

    score = load_card_scorer(config["models"]["reranker"],
                             config["retrieval"]["rerank_max_length"],
                             config["retrieval"]["rerank_batch_size"])
    unrelated, related = score(CARD_PAIRS)
    print(f"Model card example: unrelated {unrelated:.2f}, related {related:.2f}")
    checked = search(questions, load_passages(questions), score)
    result = compare_runs(saved, checked)
    print(f"Score difference: mean {result['mean_difference']:.4f}, "
          f"max {result['max_difference']:.4f}")
    print(f"Same top 5: {result['same_top5']:.0%} of {len(questions)} questions\n")
    settings = config["evaluation"]
    print(as_table({"B3 saved (fp16)": evaluate_run(saved, questions, settings),
                    "B3 checked (fp32)": evaluate_run(checked, questions, settings)}))


if __name__ == "__main__":
    main()
