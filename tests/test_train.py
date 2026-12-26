"""Trains a tiny model. Skipped where torch is not installed, such as the Windows PC."""

import json
import sys

import numpy as np
import pytest

from ocer.io import read_jsonl, write_jsonl
from ocer.training import train
from ocer.training.examples import Example

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

SETTINGS = {"epochs": 3, "batch_size": 4, "accumulate": 2, "learning_rate": 5e-3, "warmup": 0.1,
            "weight_decay": 0.0, "margin": 1.0, "lambda": 1.0, "save_every_minutes": 99}
WORDS = [f"w{i}" for i in range(40)]
TEXTS = {f"p{i}": f"{WORDS[i]} {WORDS[(i * 7) % 40]}" for i in range(40)}
EXAMPLES = [Example(f"q{i}", WORDS[i], [f"p{(i + j * 3) % 40}" for j in range(5)])
            for i in range(18)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    folder = tmp_path_factory.mktemp("tiny")
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "word", *WORDS])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    raw.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]").save_pretrained(folder)
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=64, num_labels=1)).save_pretrained(folder)
    return str(folder)


def fit(tiny, folder, evaluate=lambda _: (0.0, lambda: None), settings=SETTINGS, examples=EXAMPLES,
        **options):
    model = train.Reranker(tiny, 32, fp16=False)
    return model, train.fit(model, lambda _: examples, TEXTS, settings, 1, folder, "same",
                            evaluate, **options)


def test_loss_by_hand():
    scores = torch.tensor([[2.0, 0.0, 0.0, 1.5, -1.0]])
    ranking = -np.log(np.exp(2) / (np.exp(2) + 2))
    assert train.loss_of(scores, 1.0, 1.0).item() == pytest.approx(ranking + 0.25)
    assert train.loss_of(scores, 1.0, 0.0).item() == pytest.approx(ranking)


def test_learns_and_keeps_the_best_epoch(tiny, tmp_path):
    values, saves = iter([0.2, 0.9, 0.5]), []
    _, log = fit(tiny, tmp_path, lambda m: (next(values), lambda: saves.append(1)),
                 {**SETTINGS, "epochs": 3})
    assert log["best"] == {"epoch": 2, "score": 0.9} and len(saves) == 2
    _, log = fit(tiny, tmp_path / "long", settings={**SETTINGS, "epochs": 150},
                 examples=EXAMPLES[:6])
    assert np.mean(log["losses"][-2:]) < 0.1 * np.mean(log["losses"][:2])


def test_same_losses_as_a_simple_loop(tiny, tmp_path):
    """The simple loop shares no training code with fit()."""
    _, log = fit(tiny, tmp_path)
    torch.manual_seed(1)
    model = train.Reranker(tiny, 32, fp16=False)
    torch.manual_seed(1)
    model.model.train()
    optimizer = torch.optim.AdamW(model.model.parameters(), weight_decay=0.0)
    batches = [EXAMPLES[i:i + 4] for i in range(0, 18, 4)]
    losses, step = [], 0
    for group in [batches[:2], batches[2:4], batches[4:]] * 3:  # 9 steps, 1 of warmup
        optimizer.param_groups[0]["lr"] = 5e-3 * (9 - step) / 8 if step else 5e-3
        total = 0
        for batch in group:
            s = model.scores([(e.text, TEXTS[p]) for e in batch for p in e.passages]).view(-1, 5)
            ranking = (torch.logsumexp(s[:, :3], 1) - s[:, 0]).mean()
            loss = ranking + (torch.relu(1 - s[:, 0] + s[:, 3])
                              + torch.relu(1 - s[:, 0] + s[:, 4])).mean() / 2
            losses.append(loss.item())
            total = total + loss / len(group)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        step += 1
    assert log["losses"] == pytest.approx(losses, abs=1e-3)


@pytest.mark.parametrize("stop_after", [2, 5, 7])  # inside, at the end of, and after epoch 1
def test_stopped_run_continues_exactly(tiny, tmp_path, stop_after):
    whole_model, whole = fit(tiny, tmp_path / "whole")
    assert fit(tiny, tmp_path / "parts", stop_after=stop_after)[1] is None
    torch.manual_seed(999)
    parts_model, parts = fit(tiny, tmp_path / "parts", resume=True)
    assert parts == whole
    for a, b in zip(whole_model.model.parameters(), parts_model.model.parameters()):
        assert torch.equal(a, b)


def test_refuses_a_state_from_other_settings(tiny, tmp_path):
    fit(tiny, tmp_path, stop_after=2)
    model = train.Reranker(tiny, 32, fp16=False)
    with pytest.raises(SystemExit, match="other settings"):
        train.fit(model, lambda _: EXAMPLES, TEXTS, SETTINGS, 1, tmp_path, "different",
                  lambda _: (0.0, None), resume=True)


def test_saved_model_scores_the_same(tiny, tmp_path):
    model, _ = fit(tiny, tmp_path)
    pairs = [(e.text, TEXTS[p]) for e in EXAMPLES for p in e.passages]
    model.save(tmp_path / "model")
    again = train.Reranker(str(tmp_path / "model"), 32, fp16=False)
    assert again.predict(pairs, 7) == pytest.approx(model.predict(pairs, 3), abs=0.02)


def test_whole_script(tiny, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OCER_DIR", str(tmp_path))
    questions, passages, scores, tags = [], [], [], {"train": [], "validation": []}
    for n in range(8):
        split = "train" if n < 4 else "validation"
        ids = [f"P{n}_{i}" for i in range(14)]
        questions.append({"question_id": f"q{n}", "paper_id": f"P{n}", "question": WORDS[n],
                          "operation": None, "answers": ["x"], "gold_passage_ids": ids[:1],
                          "split": split})
        passages += [{"passage_id": p, "paper_id": f"P{n}", "title": "T", "section": "S",
                      "text": f"{WORDS[n if i == 0 else 20 + i]} " + "word " * 11, "split": split}
                     for i, p in enumerate(ids)]
        tags[split].append({"question_id": f"q{n}", "type": "data"})
        if split == "train":
            for i, (gold, kind, main) in enumerate([(True, 1, 1), (False, 1, 1), (False, 0, 0)]):
                scores.append({"question_id": f"q{n}", "passage_id": ids[i], "words": 12,
                               "is_gold": gold, "answer_score": 0.0, "kind_score": kind,
                               "main_score": main})
    write_jsonl(tmp_path / "data/qasper/questions.jsonl", questions)
    write_jsonl(tmp_path / "data/qasper/passages.jsonl", passages)
    write_jsonl(tmp_path / "labels/train/passage_scores.jsonl", scores)
    for split, rows in tags.items():
        write_jsonl(tmp_path / f"labels/{split}/question_tags.jsonl", rows)

    config = train.config_from_args
    monkeypatch.setattr(train, "config_from_args", lambda args: {
        **config(args), "models": {"reranker": tiny}})

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["x", "--config", "configs/train_D.yaml", "--seed", "2",
                                          *extra])
        train.main()

    run("--resume", "--max-minutes", "0.0000001")
    folder = tmp_path / "training/full/D_seed2"
    assert "STOPPED" in capsys.readouterr().out and (folder / "state.pt").exists()
    with pytest.raises(SystemExit, match="unfinished"):
        run()
    run("--resume")
    log = json.loads((folder / "log.json").read_text(encoding="utf-8"))
    assert len(log["epochs"]) == 4 and log["seed"] == 2 and log["config"]["version"] == "D"
    assert (folder / "model/config.json").exists() and not (folder / "state.pt").exists()
    rows = list(read_jsonl(tmp_path / "runs/validation/D_seed2.jsonl"))
    assert [len(r["passage_ids"]) for r in rows] == [14] * 4
    run()
    assert "Skipping" in capsys.readouterr().out
