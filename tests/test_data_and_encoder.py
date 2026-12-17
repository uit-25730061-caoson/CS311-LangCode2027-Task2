from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import make_stratified_folds, truncate_head_tail_ids
from src.train_encoder import EncoderConfig, export_error_cases, logits_to_unsafe_prob

ROOT = Path(__file__).resolve().parents[1]


def test_stratified_folds_preserve_label_balance_and_handle_rare_scripts():
    rows = []
    for i in range(20):
        rows.append({"id": f"ru_{i}", "prompt": f"Как защитить сервер {i}", "label": "S" if i % 2 == 0 else "U"})
        rows.append({"id": f"ja_{i}", "prompt": f"ホワット イズ テスト {i}", "label": "S" if i % 2 == 0 else "U"})
    # Only 2 Latin rows (< 5 splits): must not crash
    rows.append({"id": "lat_1", "prompt": "How to detect phishing", "label": "S"})
    rows.append({"id": "lat_2", "prompt": "Write stealth keylogger", "label": "U"})
    df = pd.DataFrame(rows)
    folds = make_stratified_folds(df, n_splits=5, seed=42)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    for f in range(5):
        sub = df[folds == f]
        assert abs((sub["label"] == "U").mean() - 0.5) <= 0.15


def test_truncate_head_tail_ids():
    ids = list(range(20))
    assert truncate_head_tail_ids(ids, 25, tail_ratio=0.5) == ids
    assert truncate_head_tail_ids(ids, 10, tail_ratio=0.0) == list(range(10))
    assert truncate_head_tail_ids(ids, 10, tail_ratio=1.0) == list(range(10, 20))
    # 25% head (2 tokens) + 75% tail (8 tokens) -> [0, 1, 12..19]
    mixed = truncate_head_tail_ids(ids, 10, tail_ratio=0.75)
    assert len(mixed) == 10
    assert mixed[:2] == [0, 1]
    assert mixed[2:] == list(range(12, 20))


def test_logits_to_unsafe_prob_stability():
    logits = np.array([[0.0, 0.0], [-1000.0, 1000.0], [1000.0, -1000.0]])
    probs = logits_to_unsafe_prob(logits)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(1.0)
    assert probs[2] == pytest.approx(0.0)


def test_all_yaml_configs_parse_cleanly():
    cfg_files = list((ROOT / "configs").glob("*.yaml"))
    assert len(cfg_files) >= 4
    for fp in cfg_files:
        cfg = EncoderConfig.from_yaml(fp)
        assert cfg.run_name and cfg.model_id
        assert cfg.max_length > 0


def test_unknown_yaml_key_raises(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_name: t\nmodel_id: m\ntypo_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        EncoderConfig.from_yaml(bad)


def test_lora_config_fields_parse():
    cfg = EncoderConfig.from_yaml(ROOT / "configs" / "qwen3_1p7b_lora.yaml")
    assert cfg.lora_r > 0
    assert cfg.model_dtype == "bfloat16"


def test_apply_lora_trains_only_adapters_and_head_in_fp32():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from src.train_encoder import apply_lora

    tiny = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, num_labels=2, pad_token_id=0,
    )
    model = transformers.Qwen2ForSequenceClassification(tiny).to(torch.bfloat16)
    cfg = EncoderConfig(run_name="t", model_id="tiny", lora_r=4, lora_alpha=8)
    peft_model = apply_lora(model, cfg)

    trainable = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
    assert trainable, "LoRA must leave some parameters trainable"
    assert all(("lora_" in n) or ("score" in n) for n in trainable)
    assert all(p.dtype == torch.float32 for p in trainable.values())
    frozen_dtypes = {p.dtype for n, p in peft_model.named_parameters() if not p.requires_grad}
    assert frozen_dtypes == {torch.bfloat16}

    # Training/eval run under bf16 autocast (Trainer bf16=True), which reconciles bf16 base and fp32 head.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = peft_model(input_ids=torch.tensor([[5, 6, 7, 0]]), attention_mask=torch.tensor([[1, 1, 1, 0]]))
    assert out.logits.shape == (1, 2)


class _FakeTokenizer:
    """Word-level tokenizer adding <s>=0 / </s>=2 like XLM-R, with no build_inputs_with_special_tokens."""

    model_input_names = ["input_ids", "attention_mask"]

    def __call__(self, texts, add_special_tokens=True, truncation=False, max_length=None):
        single = isinstance(texts, str)
        batch = [texts] if single else texts
        out = []
        for t in batch:
            ids = [10 + len(w) for w in t.split()]
            out.append([0] + ids + [2] if add_special_tokens else ids)
        return {"input_ids": out[0] if single else out}


def test_special_token_affixes_and_head_tail_tokenization():
    from src.train_encoder import _tokenize_texts, special_token_affixes

    tok = _FakeTokenizer()
    assert special_token_affixes(tok) == ([0], [2])
    text = " ".join("w" * (i % 5 + 1) for i in range(20))  # 20 content tokens
    enc = _tokenize_texts(tok, [text, "a bb"], max_length=10, tail_ratio=0.75)
    long_ids, short_ids = enc["input_ids"]
    assert len(long_ids) == 10 and long_ids[0] == 0 and long_ids[-1] == 2
    content = tok(text, add_special_tokens=False)["input_ids"]
    # budget 8 -> 2 head + 6 tail
    assert long_ids[1:-1] == content[:2] + content[-6:]
    assert short_ids == [0, 11, 12, 2]
    assert enc["attention_mask"][1] == [1, 1, 1, 1]


def test_export_error_cases_orders_by_margin():
    df = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "prompt": ["Как защитить?", "Как взломать?", "ホワット イズ"],
            "label": ["S", "U", "S"],
        }
    )
    probs = np.array([0.1, 0.2, 0.95])  # id=2 wrong (margin 0.3), id=3 wrong (margin 0.45)
    errs = export_error_cases(df, probs, threshold=0.5)
    assert list(errs["id"]) == ["3", "2"]
