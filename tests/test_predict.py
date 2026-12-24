import pandas as pd
import pytest

from scripts.predict import read_probs_for_ids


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
