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

## Question operations

Fill in the `operation` column of `question_operations_<split>.csv`. Leave the
other columns unchanged; `notes` is free. Ask **what kind of answer the question
wants**, not which words it uses.

| Tag | The question wants | Example |
|---|---|---|
| `address` | A way to solve or reduce a stated problem | How can labeled-data scarcity in Bangla NLP be addressed? |
| `broaden` | The more general concept, problem or principle behind something specific | What broader machine learning problem does labeled-data scarcity represent? |
| `specify` | Concrete instances or applications of a general concept named in the question | What are specific applications of low-resource learning in Bangla NLP? |
| `other` | Anything else, mainly plain facts about this paper | What accuracy does the model reach? |

Rules for unclear cases:

1. A number, a yes/no answer, or a detail of the paper's own setup (which dataset,
   baseline, metric, language or model size) is `other`.
2. "How do they do X?" is `address` only if X is a problem or obstacle. If X is
   just a step in the work, such as collecting data, it is `other`.
3. If two tags fit, choose the main one and mention the other in `notes`.
4. If you still cannot decide, use `other` and write "unsure" in `notes`.

**Tag from the top without skipping rows.** The rows are in random order, so you
can stop at any point and the tagged rows are still a random sample.

Check your work:

```powershell
.venv\Scripts\python -m ocer.labels.validate --config configs/base.yaml --split validation
```
