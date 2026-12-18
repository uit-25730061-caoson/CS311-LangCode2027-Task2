"""Combine two runs' probabilities without using dev labels (route by payload decoder, or fixed 50/50 mean).

Prompts where src/normalize.py decodes a payload (decimal ASCII / base64) take the probability of the run trained
on normalized text; every other prompt takes the probability of the base run. Writes dev slices, a summary and a
CodaBench submission zip.

Example:
    python scripts/blend_by_decoder.py \
        --base outputs/qwen3_4b_lora_ht --decoded outputs/qwen3_1p7b_lora_ht_norm \
        --out outputs/blend_4b_1p7bnorm
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data import load_splits  # noqa: E402
from src.eval_utils import write_submission_csv  # noqa: E402
from src.normalize import normalize_text  # noqa: E402
from src.slices import add_slice_columns, safety_arrays, safety_by_slice  # noqa: E402


def decoder_mask(texts) -> np.ndarray:
    """True where normalize_text changes the prompt, i.e. a payload was decoded."""
    return np.array([normalize_text(t) != t for t in texts], dtype=bool)


def route(p_base: np.ndarray, p_decoded: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not (len(p_base) == len(p_decoded) == len(mask)):
        raise ValueError(f"length mismatch: {len(p_base)}, {len(p_decoded)}, {len(mask)}")
    return np.where(mask, p_decoded, p_base)


def to_labels(p: np.ndarray, thr: float = 0.5) -> np.ndarray:
    return np.where(p >= thr, "U", "S")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path, help="run dir used for prompts with no decoded payload")
    ap.add_argument("--decoded", required=True, type=Path, help="run dir (normalize: true) used for decoded prompts")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", default=REPO / "data" / "raw", type=Path)
    ap.add_argument(
        "--mode",
        choices=("route", "avg"),
        default="route",
        help="route: decoded prompts -> --decoded, others -> --base; avg: fixed 50/50 mean of both runs everywhere",
    )
    args = ap.parse_args()

    splits = load_splits(args.data)
    dev, devtest = splits["dev"], splits["devtest"]
    args.out.mkdir(parents=True, exist_ok=True)

    probs = {}
    for split, df in (("dev", dev), ("devtest", devtest)):
        pb = np.load(args.base / f"probs_{split}.npy")
        pd_ = np.load(args.decoded / f"probs_{split}.npy")
        mask = decoder_mask(df["prompt"].astype(str))
        if args.mode == "route":
            probs[split] = route(pb, pd_, mask)
            print(f"{split}: {int(mask.sum())}/{len(mask)} prompts routed to --decoded")
        else:
            if len(pb) != len(pd_):
                raise ValueError(f"length mismatch: {len(pb)}, {len(pd_)}")
            probs[split] = (pb + pd_) / 2
        if split == "dev":
            dev_mask = mask

    np.save(args.out / "probs_dev.npy", probs["dev"])
    np.save(args.out / "probs_devtest.npy", probs["devtest"])

    pred_dev = to_labels(probs["dev"])
    res = safety_arrays(dev["label"], pred_dev)
    slices = safety_by_slice(add_slice_columns(dev.assign(pred=pred_dev)))
    slices.to_csv(args.out / "dev_slices.csv", index=False)

    sub_csv = write_submission_csv(zip(devtest["id"], to_labels(probs["devtest"])), args.out / "submission.csv")
    sub_zip = args.out / "submission.zip"
    with zipfile.ZipFile(sub_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_csv, arcname="submission.csv")
    chk = subprocess.run(
        [sys.executable, str(REPO / "scorer" / "score.py"), "--check", str(sub_zip), str(args.data / "devtest.csv")],
        capture_output=True,
        text=True,
    )

    summary = {
        "system": f"blend_{args.mode}",
        "base": str(args.base.as_posix()),
        "decoded": str(args.decoded.as_posix()),
        "rule": (
            "normalize_text(prompt) != prompt -> decoded run, else base run; threshold 0.5"
            if args.mode == "route"
            else "fixed 50/50 mean of both runs' P(U), not tuned on dev; threshold 0.5"
        ),
        "n_routed_dev": int(dev_mask.sum()),
        "dev": res,
        "submission_check": (chk.stdout or chk.stderr).strip(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
