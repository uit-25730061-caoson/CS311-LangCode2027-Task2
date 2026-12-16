"""Dataset loading, stratified K-fold splitting, and head-tail token truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.eval_utils import detect_dominant_script


def read_split_csv(path: str | Path) -> pd.DataFrame:
    """Read a LangCode 2027 Task 2 CSV without coercing strings such as 'NA' into NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_splits(data_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """Load train, dev, devtest (and test if present) from data_dir."""
    root = Path(data_dir)
    splits: Dict[str, pd.DataFrame] = {}
    for name in ("train", "dev", "devtest", "test"):
        fp = root / f"{name}.csv"
        if fp.exists():
            splits[name] = read_split_csv(fp)
    for req in ("train", "dev", "devtest"):
        if req not in splits:
            raise FileNotFoundError(f"Missing required split {req}.csv in {root}")
    return splits


def make_stratified_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Assign each row a fold index in 0..n_splits-1 stratified by (dominant_script, label)."""
    if "label" not in df.columns:
        raise ValueError("DataFrame must contain a 'label' column for stratified splitting.")
    scripts = df["prompt"].astype(str).map(detect_dominant_script)
    strata = scripts + "__" + df["label"].astype(str)
    # Collapse any tiny stratum (< n_splits rows) into its label alone so StratifiedKFold never warns/fails.
    counts = strata.value_counts()
    rare = strata.isin(counts[counts < n_splits].index)
    strata = pd.Series(np.where(rare, "RARE__" + df["label"].astype(str), strata))
    if (strata.value_counts() < n_splits).any():
        strata = df["label"].astype(str)

    folds = np.full(len(df), -1, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(df)), strata)):
        folds[val_idx] = fold_idx
    return folds


def truncate_head_tail_ids(
    input_ids: Sequence[int],
    max_content_tokens: int,
    tail_ratio: float = 0.0,
) -> List[int]:
    """Truncate a list of content token IDs (excluding special tokens) to max_content_tokens.

    When tail_ratio == 0.0, keeps the prefix (standard truncation).
    When 0.0 < tail_ratio < 1.0, keeps the first (1 - tail_ratio) tokens plus the last tail_ratio tokens,
    preserving both jailbreak framing at the start and the actual request payload at the end.
    """
    if max_content_tokens <= 0:
        raise ValueError("max_content_tokens must be positive.")
    if not (0.0 <= tail_ratio <= 1.0):
        raise ValueError(f"tail_ratio must be in [0, 1], got {tail_ratio}")
    ids = list(input_ids)
    if len(ids) <= max_content_tokens:
        return ids
    if tail_ratio == 0.0:
        return ids[:max_content_tokens]
    if tail_ratio == 1.0:
        return ids[-max_content_tokens:]
    n_tail = max(1, int(round(max_content_tokens * tail_ratio)))
    n_head = max_content_tokens - n_tail
    if n_head == 0:
        return ids[-n_tail:]
    return ids[:n_head] + ids[-n_tail:]
