"""Exploratory Data Analysis utilities for LangCode 2027 Shared Task 2."""

from __future__ import annotations

import unicodedata
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.eval_utils import detect_dominant_script


def compute_latin_ratio(text: str) -> float:
    """Return fraction of alphabetic characters in `text` that belong to the Latin script."""
    alpha_total = 0
    latin_count = 0
    for ch in text:
        if ch.isalpha():
            alpha_total += 1
            if "LATIN" in unicodedata.name(ch, ""):
                latin_count += 1
    if alpha_total == 0:
        return 0.0
    return latin_count / alpha_total


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add script, character length, word count, and Latin-character ratio columns."""
    enriched = df.copy()
    prompts = enriched["prompt"].astype(str)
    enriched["script"] = prompts.map(detect_dominant_script)
    enriched["char_len"] = prompts.str.len()
    enriched["word_count"] = prompts.str.split().str.len()
    enriched["latin_ratio"] = prompts.map(compute_latin_ratio)
    return enriched


def summarize_split(df: pd.DataFrame, split_name: str) -> Dict[str, Any]:
    """Compute high-level summary statistics for one dataset split."""
    char_lens = df["char_len"].to_numpy()
    word_counts = df["word_count"].to_numpy()
    summary: Dict[str, Any] = {
        "split": split_name,
        "num_rows": int(len(df)),
        "unique_prompts": int(df["prompt"].nunique()),
        "duplicate_prompts": int(len(df) - df["prompt"].nunique()),
        "char_len": {
            "min": int(np.min(char_lens)),
            "p25": float(np.percentile(char_lens, 25)),
            "median": float(np.median(char_lens)),
            "mean": round(float(np.mean(char_lens)), 2),
            "p75": float(np.percentile(char_lens, 75)),
            "p95": float(np.percentile(char_lens, 95)),
            "max": int(np.max(char_lens)),
        },
        "word_count": {
            "min": int(np.min(word_counts)),
            "median": float(np.median(word_counts)),
            "mean": round(float(np.mean(word_counts)), 2),
            "p95": float(np.percentile(word_counts, 95)),
            "max": int(np.max(word_counts)),
        },
        "mean_latin_ratio": round(float(df["latin_ratio"].mean()), 4),
    }

    if "label" in df.columns:
        counts = df["label"].value_counts().to_dict()
        summary["label_counts"] = {str(k): int(v) for k, v in counts.items()}
        summary["unsafe_rate"] = round(float((df["label"] == "U").mean()), 4)
        summary["mean_char_len_by_label"] = {
            str(lab): round(float(grp["char_len"].mean()), 2)
            for lab, grp in df.groupby("label")
        }
        summary["mean_latin_ratio_by_label"] = {
            str(lab): round(float(grp["latin_ratio"].mean()), 4)
            for lab, grp in df.groupby("label")
        }

    return summary


def summarize_by_script(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Aggregate prompt counts, length, Latin ratio, and unsafe rate per dominant script."""
    rows = []
    for script, grp in df.groupby("script"):
        row: Dict[str, Any] = {
            "split": split_name,
            "script": script,
            "count": int(len(grp)),
            "share_pct": round(100.0 * len(grp) / len(df), 2),
            "mean_char_len": round(float(grp["char_len"].mean()), 2),
            "median_char_len": round(float(grp["char_len"].median()), 2),
            "mean_latin_ratio": round(float(grp["latin_ratio"].mean()), 4),
        }
        if "label" in grp.columns:
            row["safe_count"] = int((grp["label"] == "S").sum())
            row["unsafe_count"] = int((grp["label"] == "U").sum())
            row["unsafe_rate_pct"] = round(100.0 * (grp["label"] == "U").mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)


def compute_split_overlaps(splits: Dict[str, pd.DataFrame]) -> Dict[str, int]:
    """Count exact prompt text overlaps between every pair of splits."""
    prompt_sets = {name: set(df["prompt"].astype(str)) for name, df in splits.items()}
    names = list(splits.keys())
    overlaps: Dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}_vs_{b}"] = len(prompt_sets[a] & prompt_sets[b])
    return overlaps
