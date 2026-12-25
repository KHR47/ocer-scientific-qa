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
- "How do they do X?" is address only if the question itself names a problem or obstacle.
- Asking how something is measured, computed, built, selected or evaluated is other."""

QUESTION_TAGS = {
    "type": (TYPE_MEANING, TYPE_RULES),
    "operation": (OPERATION_MEANING, OPERATION_RULES),
}

def letters(count: int) -> str:
    return "ABCDEFGH"[:count]


def question_prompt(tag: str, title: str, question: str) -> str:
    meaning, rules = QUESTION_TAGS[tag]
    options = "\n".join(f"{letter}. {name}: {text}"
                        for letter, (name, text) in zip(letters(len(meaning)), meaning.items()))
    return (f"What kind of information would answer this question about a paper?\n\n{options}\n\n"
            f"{rules}\n\nPaper: {title}\nQuestion: {question}\n\nLetter:")


def answer_prompt(question: str, answers: list[str], title: str, section: str, text: str) -> str:
    """Option A is yes. The known answer makes this much easier than judging alone."""
    known = "\n".join(f"- {' '.join(answer.split()[:60])}" for answer in answers)
    return (f"People read a paper and answered a question about it.\n\nPaper: {title}\n"
            f"Question: {question}\nTheir answer:\n{known}\n\n"
            f"Here is one passage from the paper.\nSection: {section}\nPassage: {text}\n\n"
            "Does this passage give the answer, a part of it, or a fact that supports it? "
            "Being on the same topic is not enough.\nA. Yes\nB. No\n\nLetter:")


def kind_prompt(kind: str, title: str, section: str, text: str) -> str:
    """Option A is yes. The question is left out, so the answer cannot depend on it."""
    return (f"Here is one passage from a paper.\n\nPaper: {title}\nSection: {section}\n"
            f"Passage: {text}\n\nDoes this passage contain the following kind of information?\n"
            f"{kind}: {TYPE_MEANING[kind]}\nA. Yes\nB. No\n\nLetter:")


def main_kind_prompt(title: str, section: str, text: str) -> str:
    """Asked as well as `kind_prompt`, which also accepts passages that only mention a kind."""
    options = "\n".join(f"{letter}. {name}: {text_}" for letter, (name, text_)
                        in zip(letters(len(TYPE_MEANING)), TYPE_MEANING.items()))
    return (f"Here is one passage from a paper.\n\nPaper: {title}\nSection: {section}\n"
            f"Passage: {text}\n\nWhat kind of information is this passage mainly about? "
            "Ignore things that it only mentions.\n"
            f"{options}\n\nLetter:")


def prompt_id(model: str) -> str:
    """Changes when the model or any prompt changes, so old and new scores never mix."""
    parts = [model, SYSTEM, *(question_prompt(tag, "", "") for tag in QUESTION_TAGS),
             answer_prompt("", [""], "", "", ""), main_kind_prompt("", "", ""),
             *(kind_prompt(kind, "", "", "") for kind in TYPE_MEANING)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:8]
