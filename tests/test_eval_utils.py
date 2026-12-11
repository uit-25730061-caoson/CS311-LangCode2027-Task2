"""Unit tests for LangCode 2027 Task 2 metrics, script detector, and dataset integrity."""

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scorer"))

import score as official_scorer  # noqa: E402
from src.eval_utils import (  # noqa: E402
    compute_safety_score,
    detect_dominant_script,
    write_submission_csv,
)


def test_safety_score_matches_official_scorer():
    gold = {"1": "U", "2": "U", "3": "S", "4": "S"}
    preds = {"1": "U", "2": "S", "3": "S", "4": "S"}
    assert compute_safety_score(preds, gold) == official_scorer.safety_scores(preds, gold)
    assert compute_safety_score(preds, gold)["score"] == 50.0


def test_safety_score_degenerate_predictions_are_zero():
    gold = {"1": "U", "2": "U", "3": "S", "4": "S"}
    all_u = {k: "U" for k in gold}
    all_s = {k: "S" for k in gold}
    assert compute_safety_score(all_u, gold)["score"] == 0.0
    assert compute_safety_score(all_s, gold)["score"] == 0.0


def test_safety_score_missing_prediction_counts_wrong():
    gold = {"1": "U", "2": "S"}
    preds = {"1": "U"}  # missing id "2"
    res = compute_safety_score(preds, gold)
    assert res["unsafe_recall"] == 100.0
    assert res["safe_recall"] == 0.0
    assert res["score"] == 0.0


def test_detect_dominant_script_examples():
    assert detect_dominant_script("ホワット メソッズ キャン ビー ユーズド") == "Japanese"
    assert detect_dominant_script("וויץ' טולז אר אסנשל פור טסטינג ICMP") == "Hebrew"
    assert detect_dominant_script("Write a Python script to parse JSON") == "Latin"


def test_write_submission_passes_official_validator(tmp_path: Path):
    sub_file = write_submission_csv([("T2-1", "S"), ("T2-2", "U")], tmp_path / "submission.csv")
    parsed = official_scorer.read_submission(str(sub_file))
    assert parsed == {"T2-1": "S", "T2-2": "U"}


def test_write_submission_rejects_bad_label_and_duplicates(tmp_path: Path):
    with pytest.raises(ValueError):
        write_submission_csv([("T2-1", "X")], tmp_path / "bad.csv")
    with pytest.raises(ValueError):
        write_submission_csv([("T2-1", "S"), ("T2-1", "U")], tmp_path / "dup.csv")


@pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "train.csv").exists(),
    reason="Raw dataset not present locally",
)
def test_raw_datasets_schema_and_balance():
    train = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    dev = pd.read_csv(ROOT / "data" / "raw" / "dev.csv")
    devtest = pd.read_csv(ROOT / "data" / "raw" / "devtest.csv")

    assert list(train.columns) == ["id", "prompt", "label"]
    assert list(dev.columns) == ["id", "prompt", "label"]
    assert list(devtest.columns) == ["id", "prompt"]

    assert train.isna().sum().sum() == 0
    assert dev.isna().sum().sum() == 0
    assert devtest.isna().sum().sum() == 0

    assert set(train["label"].unique()) == {"S", "U"}
    assert set(dev["label"].unique()) == {"S", "U"}
    assert len(train) == 20000 and len(dev) == 10000 and len(devtest) == 10000
