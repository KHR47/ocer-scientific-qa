"""Prompts for the AI labeler. Every prompt is answered with one letter."""

import hashlib

SYSTEM = "You label data for research on scientific papers. Answer with one letter only."

# The definitions follow labels/README.md. Examples come from the training split.
TYPE_MEANING = {
    "method": "how the approach or a system works, how it is built, or what it uses",
    "data": "datasets: their source, size, language, content or annotation",
    "evaluation": "how something was tested: baselines, metrics, tasks or experiments",
    "result": "what came out: scores, comparisons or findings",
    "background": "reasons, definitions, earlier work, limitations or future work",
    "other": "none of these",
}
TYPE_RULES = """Rules:
- A question about a dataset is data, even if the dataset is used for testing.
- "Which baselines?" is evaluation. "How much better than the baseline?" is result.
- "How do they measure X?" is evaluation. "How much X?" is result.
- How any system is built is method, even a baseline. Which systems are compared is evaluation.
- Work done before this paper, such as the previous state of the art, is background.
- "Why?" is background, unless the answer is a measured finding.
- A yes/no question gets the type of the information needed to answer it.

Examples:
- "How are meta vertices computed?" is method.
- "How many annotators were there?" is data.
- "What human evaluation metrics were used?" is evaluation.
- "By how much do they outperform standard BERT?" is result.
- "Why is big data not appropriate for this task?" is background."""

OPERATION_MEANING = {
    "address": "a way to solve or reduce a problem or obstacle that the question states",
    "broaden": "the more general concept or principle behind something specific in the question",
    "specify": "concrete instances or applications of a general concept named in the question",
    "other": "anything else, mainly plain facts about this paper",
}
OPERATION_RULES = """Rules:
- A number, a yes/no answer, or a detail of the paper's own setup (which dataset, baseline, metric, language or model size) is other.
- "How do they do X?" is address only if X is a problem. If X is just a step in the work, it is other."""

QUESTION_TAGS = {
    "type": (TYPE_MEANING, TYPE_RULES),
    "operation": (OPERATION_MEANING, OPERATION_RULES),
}

# The order matches the letters A to D in passage_prompt.
PASSAGE_ANSWERS = ("answers", "partial", "support_negative", "type_negative")


def letters(count: int) -> str:
    return "ABCDEFGH"[:count]


def question_prompt(tag: str, title: str, question: str) -> str:
    meaning, rules = QUESTION_TAGS[tag]
    options = "\n".join(f"{letter}. {name}: {text}"
                        for letter, (name, text) in zip(letters(len(meaning)), meaning.items()))
    return (f"What kind of information would answer this question about a paper?\n\n{options}\n\n"
            f"{rules}\n\nPaper: {title}\nQuestion: {question}\n\nLetter:")


def passage_prompt(question: str, question_type: str, title: str, section: str, text: str) -> str:
    wanted = TYPE_MEANING[question_type]
    return (f"Does this passage answer the question?\n\nPaper: {title}\nQuestion: {question}\n"
            f"The question wants this kind of information: {wanted}.\n\n"
            f"Section: {section}\nPassage: {text}\n\n"
            "A. The passage answers the question.\n"
            "B. The passage gives only part of the answer.\n"
            "C. The passage does not answer the question, but it does contain the kind of "
            "information the question wants.\n"
            "D. The passage does not answer the question, and it contains a different kind of "
            "information.\n\nLetter:")


def prompt_id(model: str) -> str:
    """Changes when the model or any prompt changes, so old and new labels never mix."""
    parts = [model, SYSTEM, *(question_prompt(tag, "", "") for tag in QUESTION_TAGS),
             *(passage_prompt("", name, "", "", "") for name in TYPE_MEANING)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:8]
