# OCER Implementation Plan

Instructions for the Claude Code agent. Background: `Nahid proposal.pdf`.

**Goal:** test whether training a reranker on two kinds of negatives (wrong operation, no answer support) retrieves better evidence for scientific questions than training without them.

---

## 1. Rules for the agent

1. Work on **one stage at a time**. Stop at the end of each stage, show the results, and wait for approval.
2. Do not build anything listed under "Out of scope" (section 6).
3. Never invent results, labels or dataset columns. Before using a dataset, print its real schema and one row. If this plan is wrong about a schema, follow the data and say so.
4. Code lives in `src/ocer/`. Notebooks only clone, install, and call scripts.
5. Never mark a label as human-checked. Only the user does that.
6. Never commit tokens, datasets or model weights.
7. Never tune anything on the test split.
8. If a result looks surprisingly good, check for leakage before reporting it.

## 2. Environment

| Where | Used for | Hardware |
|---|---|---|
| Windows PC | Writing code, unit tests | CPU only, PyTorch may not be installed |
| Google Colab (free) | Data, baselines, short runs | Usually a T4, 16 GB |
| Kaggle (free) | Full training runs | Usually 2x T4; use one GPU |

**Compatibility requirements**

- Use `pathlib` and `encoding="utf-8"` everywhere. No hard-coded paths.
- Read all output locations from the `OCER_DIR` environment variable. Default: `./outputs`.
  - Colab: `/content/drive/MyDrive/ocer`
  - Kaggle: `/kaggle/working/ocer`
- **Do not install, pin or upgrade `torch` in `requirements.txt`.** Colab and Kaggle already provide a GPU build.
- Import `torch` only inside functions or modules that need it, so data and metric tests run on the PC without it.
- Use `fp16` on the T4, not `bf16`. Fall back to CPU when there is no GPU.
- Every script supports `--config`, `--limit N` (quick test) and `--seed`.
- Long jobs save progress at least every 15 minutes and support `--resume`. A resumed run must restore the model, optimizer, scheduler, scaler, step and random state.
- Write files to a temporary name first, then rename, so a disconnect cannot leave a broken file.
- Skip work whose output already exists, unless `--overwrite` is given.

## 3. Repository layout

```
Research_work/
├── CLAUDE.md                  # short version of sections 1 and 2
├── IMPLEMENTATION_PLAN.md
├── requirements.txt           # no torch
├── pyproject.toml             # makes `pip install -e .` work
├── configs/
│   ├── base.yaml              # models, sizes, seeds
│   └── train_{A,B,C,D}.yaml   # the four training versions
├── src/ocer/
│   ├── paths.py               # OCER_DIR handling
│   ├── io.py                  # JSONL read and safe write
│   ├── data/qasper.py
│   ├── data/ratio.py
│   ├── labels/make_sheet.py   # creates CSVs for the user to label
│   ├── labels/draft.py        # LLM draft labels
│   ├── labels/validate.py
│   ├── retrieval/bm25.py
│   ├── retrieval/dense.py
│   ├── retrieval/rerank.py
│   ├── training/dataset.py
│   ├── training/losses.py
│   ├── training/train.py
│   ├── generation/answer.py
│   └── evaluation/metrics.py, evaluate.py, compare.py
├── notebooks/
│   ├── colab_run.ipynb
│   └── kaggle_train.ipynb
├── labels/                    # human labels, COMMITTED to git
└── tests/                     # small fake data, no downloads
```

`labels/` is separate from `data/` because `data/` is git-ignored and hand-made labels must never be lost.

## 4. Data formats

All files are JSONL.

**`passages.jsonl`**
```json
{"passage_id": "PAPERID_0012", "paper_id": "PAPERID", "title": "", "section": "", "text": "", "split": "train"}
```

**`questions.jsonl`**
```json
{"question_id": "", "paper_id": "", "question": "", "operation": null, "answers": [], "gold_passage_ids": [], "split": "train"}
```

`operation` is one of `address`, `broaden`, `specify`, `other`, or `null` when not tagged.

**`passage_labels.jsonl`**
```json
{"question_id": "", "passage_id": "", "label": "positive", "evidence_quote": "", "source": "llm_draft", "human_checked": false}
```

| Label | Meaning | Used as |
|---|---|---|
| `positive` | Right operation and contains evidence that answers the question | Positive |
| `op_negative` | Same topic, wrong operation | Operation negative |
| `support_negative` | Right operation, but no evidence that answers the question | Support negative |
| `partial` | Useful piece of a multi-passage answer | **Never a negative** |
| `irrelevant` | Different topic | Generic negative |
| `unsure` | Cannot decide | Excluded |

If a passage has both the wrong operation and no support, label it `op_negative`.

---

## 5. Stages

### Stage 0: Project skeleton

- Create the layout, configs, `CLAUDE.md`, `.gitignore` and `colab_run.ipynb`.
- The notebook must: mount Drive, set `OCER_DIR`, clone or pull the repo, run `pip install -e .`, print the GPU name, and run the tests.
- For a private repo, read the GitHub token from Colab Secrets. Never print it or leave it in a saved URL.

**Done when:** `pytest` passes on the PC without PyTorch, and the notebook runs from top to bottom on Colab.

### Stage 1: QASPER data

- Load `allenai/qasper` with `revision="refs/convert/parquet"`. If that fails, report the error and propose a fix.
- One paragraph is one passage. Do not split or merge paragraphs, because QASPER's evidence is marked by paragraph.
- Match evidence to passages by text after normalizing whitespace. Skip evidence that comes from tables or figures (it usually starts with `FLOAT SELECTED`).
- Combine evidence from all annotators of a question.
- Drop unanswerable questions and questions with no matched text evidence. Report how many were dropped and why.
- Keep the official splits. Assert that no paper appears in two splits.

**Done when:** a report shows papers, passages, questions per split, and the evidence match rate, and 10 random question-evidence pairs are printed for the user to read. If the match rate is below 90%, investigate before moving on.

### Stage 2: Baselines

First setting: search only within the question's own paper. QASPER questions were written about one paper, so many make no sense across all papers.

| ID | Method | Model |
|---|---|---|
| B1 | BM25 | `rank-bm25` |
| B2 | Vector search | `BAAI/bge-small-en-v1.5` |
| B3 | Off-the-shelf reranker | `BAAI/bge-reranker-base` |
| B4 | RATIO retriever | `maayans/modernbert-embed-large__ratio-all` |

- Read each model card and use its exact query and document prompts. B4 needs the operation in its prompt, so run it only on questions with a tagged operation.
- Store normalized embeddings as NumPy arrays and search with a dot product. No vector database is needed at this size.
- Metrics: Precision@5, Recall@5, Recall@10, MRR, nDCG@10. Test each one against a hand-calculated example.

**Done when:** B1 to B3 are in one results table on the validation split, with the number of questions shown.

### Stage 3: Labels and the go/no-go check

**3a. Tag the questions.**
- Export validation and test questions to CSV for the user to tag as address, broaden, specify or other.
- Report the share of each type. This is the first evidence for RQ1.
- If a type is too rare, report it and ask the user to write questions for it. Never generate test questions automatically.

**3b. Label the passages.**
- For each tagged, non-`other` question, pool the top 10 passages from B1 to B4 and remove duplicates.
- Shuffle them and hide which method found each one.
- Export to CSV with the label definitions from section 4. Start with 100 validation questions.
- `validate.py` checks that every label is allowed and every `evidence_quote` really appears in the passage.
- Have a second person label at least 20% and report Cohen's kappa. If it is below 0.6, stop and refine the definitions.

**3c. Go/no-go check.**
- For each baseline, report how many of the top 5 passages are `op_negative` and how many are `support_negative`.

**STOP. The user decides whether to continue.** Suggested rule: if the two types together fill less than about 20% of the top 5, there is little for OCER to fix, and the research question should be reconsidered before training.

### Stage 4: Training data

**4a. RATIO sample**
- Load `maayans/RATIO` in streaming mode. Print the schema and three rows first.
- Sample up to 15,000 pairs for each operation from its training split.
- Streaming returns rows in stored order, so shuffle with a large buffer, and record the seed.

**4b. QASPER training labels**
- Tag training questions and draft passage labels with an open model that fits a T4, such as `Qwen/Qwen2.5-7B-Instruct` in 4-bit.
- QASPER's marked evidence is `positive`. The model only labels the other retrieved passages.
- Require a JSON answer with a label and a quote. Retry once if it is invalid, then mark it `unsure`.
- Measure the draft labels against the human labels from stage 3b. Report precision for each negative type.
- The user checks a random 200 training labels.

**STOP** if precision for either negative type is below about 80%. Improve the prompt before training.

### Stage 5: Train OCER

**Model:** a cross-encoder starting from `BAAI/bge-reranker-base`, giving **one score** per pair. Use `cross-encoder/ms-marco-MiniLM-L6-v2` for quick tests.

**Input:** `[ADDRESS] question text` paired with the passage. Maximum 512 tokens, cutting only the passage.

**Loss**
```
L         = L_ret + lambda1 * L_op + lambda2 * L_support
L_ret     = cross-entropy of the positive against 2 generic negatives
L_op      = mean(max(0, m1 - s_pos + s_slot1))    # 2 passages
L_support = mean(max(0, m2 - s_pos + s_slot2))    # 2 passages
```

**The four versions.** Everything is identical except what fills the two slots:

| Version | Slot 1 | Slot 2 |
|---|---|---|
| A | generic | generic |
| B | operation negatives | generic |
| C | generic | support negatives |
| **D (OCER)** | **operation negatives** | **support negatives** |

This keeps the loss and the number of negatives equal, so any difference comes from the *type* of negative.

- Train all four on the **same questions**. If a question lacks a typed negative, exclude it from all four versions, and report how many remain.
- Generic negatives are random passages from the same paper that are not `positive`, `partial`, `unsure` or a typed negative.
- Step 1: pretrain once on the RATIO sample with random negatives. All four versions start from this same checkpoint.
- Step 2: fine-tune each version on QASPER.
- Starting values: learning rate 2e-5, margins 1.0 on raw scores, lambdas 1.0, `fp16`, gradient accumulation. Tune on validation only, with the same tuning budget for each version.
- Choose the best checkpoint by validation nDCG@10. Use 3 seeds per version.
- Before full training: overfit 20 examples to near-zero loss, then stop and resume a run to prove that `--resume` works.

**Done when:** all runs are finished, with configs, seeds and logs saved.

### Stage 6: Evaluation

- All rerankers score **exactly the same candidate passages**.
- Compare B1 to B4 and A to D on the human-labeled test questions.
- Add two metrics: wrong-operation rate@5 and no-support rate@5.
- Report the mean and spread over 3 seeds, and 95% confidence intervals from a paired bootstrap that resamples **papers**, not questions.
- Report results with the human-tagged operation and with a predicted operation. The second is the realistic setting.
- Run the test split once, after all choices are frozen.

**Main comparisons**

| Comparison | Question it answers |
|---|---|
| D vs A | Do typed negatives help at all? |
| D vs B and D vs C | Are both types needed? |
| D vs B4 | Does QA adaptation beat the original RATIO? |

**Done when:** a results table and a list of 20 failure cases are saved. Report negative results as clearly as positive ones.

### Stage 7: Answer generation

- Generator: `Qwen/Qwen2.5-3B-Instruct` in `fp16`, greedy decoding, same prompt for every retriever.
- Context budgets: 512, 1024 and 2048 tokens of evidence.
- Label the passages `[P1]`, `[P2]` and so on, and require citations. The model must be allowed to say the evidence is insufficient.
- Metrics: answer F1, citation correctness, latency and tokens used. The user rates faithfulness on 50 answers without seeing which retriever was used.

**Done when:** the table covers B2, B4, A and D at all three budgets.

---

## 6. Out of scope for now

Knowledge graph, EGT-KG, Step-Back, Typed-RAG, FollowIR, Promptriever, search across all papers, PeerQA, any web interface, and any paid API. Add these only after stage 6 shows a useful result, and only when the user asks.

## 7. Commands

```bash
python -m ocer.data.qasper --config configs/base.yaml --limit 20
python -m ocer.retrieval.bm25 --config configs/base.yaml --split validation
python -m ocer.evaluation.evaluate --config configs/base.yaml --split validation
python -m ocer.training.train --config configs/train_D.yaml --seed 1 --resume
```

## 8. Report format at the end of every stage

1. What was built, with file names
2. Commands to run it on Colab
3. Results, with the number of examples
4. Problems, assumptions and anything that differs from this plan
5. What the user must do next
