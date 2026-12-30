import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train_encoder import (
    EncoderConfig,
    load_classifier,
    longest_first,
    predict_with_saved_model,
    train_and_evaluate,
)

REPO = Path(__file__).resolve().parents[1]


def test_longest_first_restores_the_original_order():
    datasets = pytest.importorskip("datasets")
    ids = [[1], [1, 2, 3], [1, 2], [4, 5, 6]]
    ordered, restore = longest_first(datasets.Dataset.from_dict({"input_ids": ids}))
    assert [len(x) for x in ordered["input_ids"]] == [3, 3, 2, 1]
    assert [ordered["input_ids"][i] for i in restore] == ids


def test_4bit_without_lora_is_rejected():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="needs LoRA"):
        load_classifier("unused", EncoderConfig(run_name="t", model_id="m", load_in_4bit=True), tokenizer=None)


def test_4bit_training_saves_weights_that_reload_to_the_same_predictions(tmp_path, monkeypatch):
    """Tiny random Qwen3 on the CPU: quantize, train, save, reload, predict."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("bitsandbytes")
    tokenizers = pytest.importorskip("tokenizers")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("LANGCODE_CKPT_DIR", str(tmp_path / "ckpt"))

    words = [f"w{i}" for i in range(40)]
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "hello", "world", *words])}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    base = tmp_path / "base"
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>").save_pretrained(base)
    tiny = transformers.Qwen3Config(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, pad_token_id=0,
    )
    transformers.Qwen3ForSequenceClassification(tiny).save_pretrained(base)

    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for split, n in (("train", 32), ("dev", 12), ("devtest", 12)):
        rows = {"id": [f"{split}-{i}" for i in range(n)]}
        rows["prompt"] = [" ".join(rng.choice(words, rng.integers(2, 20))) for _ in range(n)]
        if split != "devtest":
            rows["label"] = ["S", "U"] * (n // 2)
        pd.DataFrame(rows).to_csv(data / f"{split}.csv", index=False)

    cfg = EncoderConfig(
        run_name="tiny", model_id=str(base), max_length=16, tail_ratio=0.75, epochs=1, train_batch_size=4,
        eval_batch_size=4, grad_accum_steps=2, bf16=False, gradient_checkpointing=True, lora_r=4, lora_alpha=8,
        load_in_4bit=True, group_by_length=True, save_best_model=True, train_on_train_plus_dev=True,
        max_eval_samples=12,
    )
    train_and_evaluate(cfg, REPO, data_dir=data, out_dir=tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_train"] == 44 and np.isfinite(summary["epoch_history"][0]["eval_loss"])

    p_reload = predict_with_saved_model(tmp_path / "ckpt" / "saved_models" / "tiny_s42", pd.read_csv(data / "devtest.csv"))
    np.testing.assert_allclose(p_reload, np.load(tmp_path / "out" / "probs_devtest.npy"), atol=1e-4)
    assert len(set(p_reload.round(5))) > 1
