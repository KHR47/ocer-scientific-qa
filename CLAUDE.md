# OCER

Tests whether training a reranker on wrong-operation and no-support negatives
retrieves better evidence for scientific questions. `IMPLEMENTATION_PLAN.md` is
the full plan; read the current stage there before working on it.

## Rules

1. Work on one stage at a time. At the end, stop, show results and wait for approval.
2. Do not build anything in the plan's "Out of scope" section.
3. Never invent results, labels or dataset columns. Print a dataset's real schema and one row before using it. If the plan is wrong, follow the data and say so.
4. Code lives in `src/ocer/`. Notebooks only clone, install and call scripts.
5. Never mark a label as human-checked. Only the user does that.
6. Never commit tokens, datasets or model weights.
7. Never tune anything on the test split.
8. If a result looks surprisingly good, check for leakage before reporting it.

## Environment

- Windows PC (CPU, no torch): code and unit tests. Colab T4: data, baselines, short runs. Kaggle T4: full training, one GPU.
- Use `pathlib` and `encoding="utf-8"`. No hard-coded paths.
- Get the output folder from `ocer.paths.ocer_dir()` (`OCER_DIR`, default `./outputs`).
- Never put torch, or packages that depend on it such as `sentence-transformers`, in `requirements.txt`. They go in a separate `models` extra in `pyproject.toml`, from stage 2.
- Import torch inside the functions that need it. `tests/test_no_torch.py` checks this.
- Use `fp16`, not `bf16`. Fall back to CPU without a GPU.
- Build script arguments with `ocer.config.make_parser` (`--config`, `--limit`, `--seed`, `--overwrite`).
- Write files through `ocer.io.atomic_path` or `write_jsonl`. Skip existing output with `should_skip`.
- Long jobs save at least every 15 minutes and support `--resume`, restoring model, optimizer, scheduler, scaler, step and random state.

## Commands (Windows PC)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

## Report at the end of every stage

1. What was built, with file names
2. Commands to run it on Colab
3. Results, with the number of examples
4. Problems, assumptions and differences from the plan
5. What the user must do next
