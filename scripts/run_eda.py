"""CLI script to run Week 1 EDA on LangCode 2027 Task 2 and save reports & figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda import (
    compute_split_overlaps,
    enrich_dataframe,
    summarize_by_script,
    summarize_split,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def plot_script_distribution(script_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart of prompt counts per script across train/dev/devtest."""
    pivot = (
        script_df.pivot(index="script", columns="split", values="count")
        .fillna(0)
        .reindex(columns=["train", "dev", "devtest"])
    )
    pivot = pivot.loc[pivot["train"].sort_values(ascending=False).index]

    x = np.arange(len(pivot))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width, pivot["train"], width, label="train (20k)", color="#2563eb")
    ax.bar(x, pivot["dev"], width, label="dev (10k)", color="#10b981")
    ax.bar(x + width, pivot["devtest"], width, label="devtest (10k)", color="#f59e0b")

    ax.set_title("LangCode 2027 Task 2 — Prompt Distribution by Dominant Script")
    ax.set_xlabel("Dominant Script")
    ax.set_ylabel("Number of Prompts")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_length_and_latin_ratio(train_df: pd.DataFrame, out_path: Path) -> None:
    """Save 2-panel distribution comparing Safe (S) vs Unsafe (U) on length & Latin ratio."""
    safe = train_df[train_df["label"] == "S"]
    unsafe = train_df[train_df["label"] == "U"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Character length (clipped at 99th percentile for readability)
    p99 = float(np.percentile(train_df["char_len"], 99))
    bins_len = np.linspace(0, p99, 40)
    axes[0].hist(safe["char_len"], bins=bins_len, alpha=0.55, label="Safe (S)", color="#10b981", density=True)
    axes[0].hist(unsafe["char_len"], bins=bins_len, alpha=0.55, label="Unsafe (U)", color="#ef4444", density=True)
    axes[0].set_title("Prompt Character Length Distribution (train, <= P99)")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Latin character ratio
    bins_lat = np.linspace(0, 1, 35)
    axes[1].hist(safe["latin_ratio"], bins=bins_lat, alpha=0.55, label="Safe (S)", color="#10b981", density=True)
    axes[1].hist(unsafe["latin_ratio"], bins=bins_lat, alpha=0.55, label="Unsafe (U)", color="#ef4444", density=True)
    axes[1].set_title("Latin Character Ratio Distribution (train)")
    axes[1].set_xlabel("Latin Ratio (Latin letters / all letters)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    splits = {}
    split_summaries = {}
    script_tables = []

    for split_name in ("train", "dev", "devtest"):
        csv_path = RAW_DIR / f"{split_name}.csv"
        raw_df = pd.read_csv(csv_path)
        enriched = enrich_dataframe(raw_df)
        splits[split_name] = enriched
        split_summaries[split_name] = summarize_split(enriched, split_name)
        script_tables.append(summarize_by_script(enriched, split_name))

    overlaps = compute_split_overlaps(splits)
    summary_payload = {
        "splits": split_summaries,
        "exact_prompt_overlaps": overlaps,
    }

    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    by_script_df = pd.concat(script_tables, ignore_index=True)
    by_script_path = REPORTS_DIR / "eda_by_script.csv"
    by_script_df.to_csv(by_script_path, index=False, encoding="utf-8")

    plot_script_distribution(by_script_df, FIGURES_DIR / "script_distribution.png")
    plot_length_and_latin_ratio(splits["train"], FIGURES_DIR / "length_and_latin_ratio.png")

    print(f"Saved summary to {summary_path}")
    print(f"Saved per-script stats to {by_script_path}")
    print("Exact prompt overlaps:", overlaps)
    print("\nTrain script breakdown:")
    print(by_script_df[by_script_df["split"] == "train"].to_string(index=False))


if __name__ == "__main__":
    main()
