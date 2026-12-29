import pandas as pd
import pytest

from scripts.predict import read_probs_for_ids
from src.train_encoder import EncoderConfig, config_for_prediction, grad_accum_per_process, mean_cross_entropy


@pytest.mark.parametrize("bf16_native, expected", [(True, (True, False, "bfloat16")), (False, (False, True, "float16"))])
def test_bf16_model_predicts_in_fp16_without_native_bf16(monkeypatch, bf16_native, expected):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kw: bf16_native)
    cfg = config_for_prediction(EncoderConfig(run_name="r", model_id="m", bf16=True, model_dtype="bfloat16"))
    assert (cfg.bf16, cfg.fp16, cfg.model_dtype) == expected


def test_read_probs_aligns_by_id(tmp_path):
    fp = tmp_path / "probs.csv"
    pd.DataFrame({"id": ["b", "a", "c"], "p_unsafe": [0.2, 0.1, 0.3]}).to_csv(fp, index=False)
    assert read_probs_for_ids(fp, pd.Series(["a", "b", "c"])).tolist() == [0.1, 0.2, 0.3]


def test_read_probs_rejects_missing_and_duplicate_ids(tmp_path):
    fp = tmp_path / "probs.csv"
    pd.DataFrame({"id": ["a"], "p_unsafe": [0.1]}).to_csv(fp, index=False)
    with pytest.raises(ValueError, match="no probability"):
        read_probs_for_ids(fp, pd.Series(["a", "z"]))
    pd.DataFrame({"id": ["a", "a"], "p_unsafe": [0.1, 0.2]}).to_csv(fp, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        read_probs_for_ids(fp, pd.Series(["a"]))


def test_grad_accum_keeps_effective_batch_size():
    cfg = EncoderConfig(run_name="r", model_id="m", train_batch_size=4, grad_accum_steps=8)
    assert [grad_accum_per_process(cfg, n) * n for n in (1, 2, 4)] == [8, 8, 8]
    with pytest.raises(ValueError, match="divisible"):
        grad_accum_per_process(cfg, 3)


def test_mean_cross_entropy():
    # log(2) when undecided; fp16 logits must not overflow
    assert mean_cross_entropy([[0.0, 0.0], [3.0, 3.0]], [0, 1]) == pytest.approx(0.693147, abs=1e-5)
    assert mean_cross_entropy([[800.0, -800.0]], [0]) == pytest.approx(0.0)
