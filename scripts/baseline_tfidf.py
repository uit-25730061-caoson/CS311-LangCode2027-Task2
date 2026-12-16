"""TF-IDF + Logistic Regression baseline for LangCode 2027 Task 2.

Trains on train.csv, evaluates on dev.csv (overall + per slice), predicts devtest.csv and
writes a CodaBench-ready submission.zip.

usage: python scripts/baseline_tfidf.py [--data-dir data/raw] [--out-dir outputs/tfidf]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_utils import write_submission_csv  # noqa: E402
from src.slices import add_slice_columns, safety_arrays, safety_by_slice  # noqa: E402
from src.threshold import youden_threshold  # noqa: E402


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_features(train_text, *others):
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                               max_features=400_000, sublinear_tf=True)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000,
                               sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    x_train = hstack([char_vec.fit_transform(train_text), word_vec.fit_transform(train_text)]).tocsr()
    rest = [hstack([char_vec.transform(t), word_vec.transform(t)]).tocsr() for t in others]
    return x_train, rest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tfidf"))
    ap.add_argument("--C", type=float, default=8.0)
    args = ap.parse_args()

    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, dev, devtest = read(data / "train.csv"), read(data / "dev.csv"), read(data / "devtest.csv")

    t0 = time.time()
    x_train, (x_dev, x_devtest) = build_features(train.prompt, dev.prompt, devtest.prompt)
    y_train = (train.label == "U").astype(int).to_numpy()
    clf = LogisticRegression(C=args.C, max_iter=3000).fit(x_train, y_train)
    p_dev = clf.predict_proba(x_dev)[:, 1]
    p_devtest = clf.predict_proba(x_devtest)[:, 1]
    np.save(out / "probs_dev.npy", p_dev)
    np.save(out / "probs_devtest.npy", p_devtest)

    # Fixed 0.5 cut-off is the honest number; the dev-tuned threshold is optimistic (reference only).
    pred_dev = np.where(p_dev >= 0.5, "U", "S")
    res_05 = safety_arrays(dev.label, pred_dev)
    thr, j_tuned = youden_threshold((dev.label == "U").to_numpy(), p_dev)

    slices = safety_by_slice(add_slice_columns(dev.assign(pred=pred_dev)))
    slices.to_csv(out / "dev_slices.csv", index=False)

    sub_csv = write_submission_csv(zip(devtest.id, np.where(p_devtest >= 0.5, "U", "S")), out / "submission.csv")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(sub_csv, arcname="submission.csv")
    check = subprocess.run([sys.executable, str(ROOT / "scorer" / "score.py"), "--check",
                            str(out / "submission.zip"), str(data / "devtest.csv")],
                           capture_output=True, text=True)

    summary = {"model": "tfidf_char2-5_word1-2_logreg", "C": args.C, "seconds": round(time.time() - t0, 1),
               "dev@0.5": res_05, "dev_tuned_threshold": round(thr, 4), "dev@tuned(optimistic)": j_tuned,
               "format_check": (check.stdout or check.stderr).strip()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(slices.to_string(index=False))


if __name__ == "__main__":
    main()
