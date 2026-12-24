"""Predict an unlabeled CSV (id,prompt) with saved models and write a CodaBench submission.

usage:
    # one saved model -> outputs/<out>/probs.csv + submission.zip
    python scripts/predict.py --input data/raw/test.csv --model-dir <dir> --out outputs/test_1p7b
    # blend: plain mean of P(U) over every --model-dir and every --probs file (joined by id)
    python scripts/predict.py --input data/raw/test.csv --model-dir <dir> --probs outputs/test_4b/probs.csv --out outputs/test_blend

<dir> is a folder written by train_encoder.py with save_best_model (it contains train_config.yaml).
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_split_csv  # noqa: E402
from src.eval_utils import write_submission_csv  # noqa: E402
from src.train_encoder import predict_with_saved_model  # noqa: E402


def read_probs_for_ids(path: Path, ids: pd.Series) -> np.ndarray:
    """Read a probs.csv (id,p_unsafe) and return the probabilities in the order of ids."""
    table = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    if table["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    aligned = table.set_index("id")["p_unsafe"].reindex(ids)
    if aligned.isna().any():
        raise ValueError(f"{path}: {int(aligned.isna().sum())} input ids have no probability")
    return aligned.to_numpy(dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model-dir", nargs="*", default=[], type=Path)
    ap.add_argument("--probs", nargs="*", default=[], type=Path, help="probs.csv files from earlier predict.py runs")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N rows (skips the format check)")
    args = ap.parse_args()
    if not args.model_dir and not args.probs:
        ap.error("give at least one --model-dir or --probs")

    df = read_split_csv(args.input)
    if df["id"].duplicated().any():
        raise ValueError(f"{args.input}: duplicate ids")
    if args.limit:
        df = df.iloc[: args.limit].copy()

    parts = [read_probs_for_ids(p, df["id"]) for p in args.probs]  # cheap checks first, before any GPU work
    for model_dir in args.model_dir:
        parts.append(predict_with_saved_model(model_dir, df).astype(np.float64))
        gc.collect()
    p_unsafe = np.mean(parts, axis=0)
    if not np.isfinite(p_unsafe).all():
        raise ValueError("non-finite probabilities (fp16 overflow?); no submission written")

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": df["id"].to_numpy(), "p_unsafe": p_unsafe}).to_csv(args.out / "probs.csv", index=False)
    labels = np.where(p_unsafe >= args.threshold, "U", "S")
    sub_csv = write_submission_csv(zip(df["id"], labels), args.out / "submission.csv")
    sub_zip = args.out / "submission.zip"
    with zipfile.ZipFile(sub_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_csv, arcname="submission.csv")
    print(f"{len(df)} prompts, {len(parts)} model(s), U={int((labels == 'U').sum())} S={int((labels == 'S').sum())}")
    if args.limit is None:
        chk = subprocess.run(
            [sys.executable, str(ROOT / "scorer" / "score.py"), "--check", str(sub_zip), str(args.input)],
            capture_output=True,
            text=True,
        )
        print((chk.stdout or chk.stderr).strip())
        if chk.returncode != 0:
            sys.exit(chk.returncode)


if __name__ == "__main__":
    main()
