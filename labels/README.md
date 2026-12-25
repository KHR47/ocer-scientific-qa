# Human labels

Hand-made labels live here and are committed to git. Only a person may set
`human_checked` to `true`.

## Passage labels

| Label | Meaning | Used as |
|---|---|---|
| `positive` | Right operation and contains evidence that answers the question | Positive |
| `op_negative` | Same topic, wrong operation | Operation negative |
| `support_negative` | Right operation, but no evidence that answers the question | Support negative |
| `partial` | Useful piece of a multi-passage answer | **Never a negative** |
| `irrelevant` | Different topic | Generic negative |
| `unsure` | Cannot decide | Excluded |

If a passage has both the wrong operation and no support, label it `op_negative`.

## Question tags

**Optional.** An AI model now tags the questions with the same rules (`ocer.labels.ai_label`).
This sheet is only needed if a person wants to check its tags.

Open `question_types_<split>.csv` and fill in two columns, `type` and
`operation`. Leave the other columns unchanged; `notes` is free.

**Start at number 1 and do not skip rows.** The rows are in random order, so you
can stop at any point and the tagged rows are still a random sample. Aim for the
first 100.

### Column `type`

Ask: **what kind of information would answer this question?**

| Tag | The question wants | Example |
|---|---|---|
| `method` | How the approach works, or what it uses | How are meta vertices computed? |
| `data` | Datasets: source, size, language, annotation | How many annotators were there? |
| `evaluation` | How it was tested: baselines, metrics, tasks, experiments | What human evaluation metrics were used? |
| `result` | What came out: scores, comparisons, findings | By how much do they outperform standard BERT? |
| `background` | Reasons, definitions, earlier work, limits, future work | Why is big data not appropriate for this task? |
| `other` | None of these | Does the API connect to other frameworks? |

Rules for unclear cases:

1. A question about a dataset is `data`, even if the dataset is used for testing.
2. "Which baselines?" is `evaluation`. "How much better than the baseline?" is `result`.
3. "How do they measure X?" is `evaluation`. "How much X?" is `result`.
4. How any system is built is `method`, even a baseline. Which systems are compared is `evaluation`.
5. Work done before this paper, such as the previous state of the art, is `background`.
6. "Why?" is `background`, unless the answer is a measured finding.
7. A yes/no question gets the type of the information needed to answer it.
8. If two tags still fit, choose the main one and write the other in `notes`.

### Column `operation`

These are RATIO's three operations. **Expect to write `other` most of the time.**
The column measures how well they fit scientific questions (RQ1).

| Tag | The question wants | Example |
|---|---|---|
| `address` | A way to solve or reduce a stated problem | How can labeled-data scarcity in Bangla NLP be addressed? |
| `broaden` | The more general concept, problem or principle behind something specific | What broader machine learning problem does labeled-data scarcity represent? |
| `specify` | Concrete instances or applications of a general concept named in the question | What are specific applications of low-resource learning in Bangla NLP? |
| `other` | Anything else, mainly plain facts about this paper | What accuracy does the model reach? |

1. A number, a yes/no answer, or a detail of the paper's own setup (which dataset,
   baseline, metric, language or model size) is `other`.
2. "How do they do X?" is `address` only if X is a problem or obstacle. If X is
   just a step in the work, such as collecting data, it is `other`.

### Check your work

```powershell
.venv\Scripts\python -m ocer.labels.validate --config configs/base.yaml --split validation
```
