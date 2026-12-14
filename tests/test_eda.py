"""Unit tests for EDA helper functions."""

import pandas as pd

from src.eda import (
    compute_latin_ratio,
    compute_split_overlaps,
    enrich_dataframe,
    summarize_by_script,
    summarize_split,
)


def test_compute_latin_ratio_cases():
    assert compute_latin_ratio("Python SQL") == 1.0
    assert compute_latin_ratio("12345 !@#") == 0.0
    ratio = compute_latin_ratio("ホワット SQL")
    assert 0.3 < ratio < 0.6


def test_enrich_and_summarize_split():
    df = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "prompt": [
                "ホワット SQL injection",
                "וויץ' ICMP lab",
                "ホワット SQL injection",
            ],
            "label": ["U", "S", "U"],
        }
    )
    enriched = enrich_dataframe(df)
    assert list(enriched["script"]) == ["Japanese", "Hebrew", "Japanese"]

    summary = summarize_split(enriched, "mini")
    assert summary["num_rows"] == 3
    assert summary["unique_prompts"] == 2
    assert summary["duplicate_prompts"] == 1
    assert summary["label_counts"] == {"U": 2, "S": 1}

    by_script = summarize_by_script(enriched, "mini")
    assert set(by_script["script"]) == {"Japanese", "Hebrew"}


def test_compute_split_overlaps():
    a = pd.DataFrame({"prompt": ["p1", "p2"]})
    b = pd.DataFrame({"prompt": ["p2", "p3"]})
    overlaps = compute_split_overlaps({"train": a, "dev": b})
    assert overlaps == {"train_vs_dev": 1}
