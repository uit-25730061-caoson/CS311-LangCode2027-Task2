"""CLI entry point for fine-tuning HuggingFace sequence classifiers on LangCode 2027 Task 2.

usage:
    python scripts/train_encoder.py --config configs/xlmr_base.yaml
    python scripts/train_encoder.py --config configs/xlmr_base.yaml --seed 13 --run-name xlmr_base_s13
    torchrun --nproc_per_node 2 scripts/train_encoder.py --config ...   # two GPUs, same effective batch size
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_encoder import EncoderConfig, train_and_evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file.")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed.")
    ap.add_argument("--run-name", default=None, help="Override run_name / output folder.")
    ap.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs.")
    ap.add_argument("--max-train-samples", type=int, default=None, help="Debug subset size for train.")
    ap.add_argument("--max-eval-samples", type=int, default=None, help="Debug subset size for dev/devtest.")
    ap.add_argument("--data-dir", default=None, help="Optional override for data/raw directory.")
    ap.add_argument("--save-model", action="store_true", help="Keep the best weights (for scripts/predict.py).")
    args = ap.parse_args()

    cfg = EncoderConfig.from_yaml(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_train_samples is not None:
        cfg.max_train_samples = args.max_train_samples
    if args.max_eval_samples is not None:
        cfg.max_eval_samples = args.max_eval_samples

    if args.save_model:
        cfg.save_best_model = True

    data_dir = Path(args.data_dir) if args.data_dir else None
    summary = train_and_evaluate(cfg, repo_root=ROOT, data_dir=data_dir)
    if summary:  # empty on non-main torchrun ranks
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
