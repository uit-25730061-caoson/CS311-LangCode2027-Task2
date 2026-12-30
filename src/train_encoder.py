"""Config-driven multilingual encoder fine-tuning and evaluation for LangCode 2027 Task 2."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from src.data import load_splits, truncate_head_tail_ids
from src.eval_utils import write_submission_csv
from src.normalize import normalize_text
from src.slices import add_slice_columns, safety_arrays, safety_by_slice
from src.threshold import youden_threshold

LABEL2ID = {"S": 0, "U": 1}
ID2LABEL = {0: "S", 1: "U"}
SAVED_CONFIG_NAME = "train_config.yaml"


@dataclass
class EncoderConfig:
    run_name: str
    model_id: str
    max_length: int = 256
    tail_ratio: float = 0.0
    epochs: float = 3.0
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    train_batch_size: int = 16
    eval_batch_size: int = 64
    grad_accum_steps: int = 2
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    # Batch training prompts of similar length together (less padding). Transformers 5 dropped the old flag for this,
    # so runs made with it before this option used random batches.
    group_by_length: bool = False
    seed: int = 42
    train_on_train_plus_dev: bool = False
    save_best_model: bool = False
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    # Decoder LLMs (e.g. Qwen) as classifiers: load weights in bf16 and train LoRA adapters + the score head.
    model_dtype: str = "float32"  # "float32" | "bfloat16" | "float16" (float16 for GPUs without bf16, e.g. T4)
    # Quantize the frozen base weights to 4-bit NF4 (QLoRA); model_dtype is then the compute dtype. Needs LoRA.
    load_in_4bit: bool = False
    lora_r: int = 0  # 0 disables LoRA (full fine-tuning)
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None
    # Decode decimal-ASCII / base64 payloads in place before tokenization (src/normalize.py).
    normalize: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EncoderConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - valid
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def logits_to_unsafe_prob(logits: np.ndarray) -> np.ndarray:
    """Convert shape (N, 2) logits into P(U) using numerically stable float64 softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) logits, got {arr.shape}")
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp[:, 1] / exp.sum(axis=1)).astype(np.float32)


def export_error_cases(
    dev_df: pd.DataFrame,
    p_unsafe: np.ndarray,
    threshold: float = 0.5,
    top_k: int = 200,
) -> pd.DataFrame:
    """Return misclassified dev rows sorted by confidence margin |P(U) - threshold| descending."""
    preds = np.where(p_unsafe >= threshold, "U", "S")
    enriched = add_slice_columns(dev_df).copy()
    enriched["pred"] = preds
    enriched["p_unsafe"] = np.round(p_unsafe.astype(float), 4)
    enriched["margin"] = np.round(np.abs(p_unsafe.astype(float) - threshold), 4)
    enriched["char_len"] = enriched["prompt"].astype(str).str.len()
    errors = enriched[enriched["label"] != enriched["pred"]].sort_values("margin", ascending=False)
    cols = ["id", "label", "pred", "p_unsafe", "margin", "script", "form", "length", "obfuscation", "char_len", "prompt"]
    return errors[cols].head(top_k).reset_index(drop=True)


def current_git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def append_run_log(runs_csv: Path, row: Dict[str, Any]) -> None:
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not runs_csv.exists()
    with runs_csv.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def apply_lora(model: Any, cfg: EncoderConfig) -> Any:
    """Wrap a sequence classifier with LoRA adapters; adapters and the classification head train in fp32."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules or DEFAULT_LORA_TARGETS,
    )
    model = get_peft_model(model, lora_cfg)
    # Keep every trainable tensor in fp32 so the optimizer state is not bf16 (bf16 AMP still runs the matmuls).
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
    return model


def special_token_affixes(tokenizer: Any) -> tuple[List[int], List[int]]:
    """Return the special-token ids a tokenizer adds before/after a single sequence.

    Derived by encoding a probe with and without special tokens, because transformers v5 tokenizers no
    longer all expose build_inputs_with_special_tokens / num_special_tokens_to_add.
    (XLM-R: [<s>], [</s>]; Qwen: [], [].)
    """
    probe = "hello world"
    with_sp = list(tokenizer(probe, add_special_tokens=True)["input_ids"])
    without = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
    n = len(without)
    for i in range(len(with_sp) - n + 1):
        if with_sp[i : i + n] == without:
            return with_sp[:i], with_sp[i + n :]
    raise ValueError("Could not locate the content tokens inside the special-token encoding.")


def _tokenize_texts(tokenizer: Any, texts: List[str], max_length: int, tail_ratio: float) -> Dict[str, List[List[int]]]:
    if tail_ratio == 0.0:
        enc = tokenizer(texts, truncation=True, max_length=max_length)
        return {k: enc[k] for k in enc.keys()}
    prefix, suffix = special_token_affixes(tokenizer)
    content_budget = max(1, max_length - len(prefix) - len(suffix))
    raw_ids = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    input_ids: List[List[int]] = []
    attention_mask: List[List[int]] = []
    for ids in raw_ids:
        trimmed = truncate_head_tail_ids(ids, content_budget, tail_ratio=tail_ratio)
        full_ids = prefix + list(trimmed) + suffix
        input_ids.append(full_ids)
        attention_mask.append([1] * len(full_ids))
    out_enc: Dict[str, List[List[int]]] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "token_type_ids" in getattr(tokenizer, "model_input_names", []):
        out_enc["token_type_ids"] = [[0] * len(ids) for ids in input_ids]
    return out_enc


def build_dataset(df: pd.DataFrame, tokenizer: Any, cfg: EncoderConfig, with_labels: bool = True) -> Any:
    """Tokenized dataset; shared by training and prediction so both see identical inputs."""
    from datasets import Dataset

    texts = df["prompt"].astype(str).tolist()
    if cfg.normalize:
        texts = [normalize_text(t) for t in texts]
    payload: Dict[str, Any] = {"text": texts}
    if with_labels:
        payload["labels"] = [LABEL2ID[x] for x in df["label"].tolist()]
    return Dataset.from_dict(payload).map(
        lambda batch: _tokenize_texts(tokenizer, batch["text"], cfg.max_length, cfg.tail_ratio),
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )


def load_classifier(source: str, cfg: EncoderConfig, tokenizer: Any) -> Any:
    """Load a 2-label sequence classifier from a Hub id or a local folder, in cfg.model_dtype."""
    import torch
    import transformers

    if cfg.model_dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"model_dtype must be 'float32', 'bfloat16' or 'float16', got {cfg.model_dtype!r}")
    load_dtype = getattr(torch, cfg.model_dtype)
    load_kw: Dict[str, Any] = dict(num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)
    if int(transformers.__version__.split(".")[0]) >= 5:
        load_kw["dtype"] = load_dtype
        # v5 enables Hub kernels by default when `kernels` is installed; they need Triton, which Windows lacks.
        load_kw["use_kernels"] = False
    else:
        load_kw["torch_dtype"] = load_dtype
    if cfg.load_in_4bit:
        if cfg.lora_r <= 0:
            raise ValueError("load_in_4bit freezes the base weights, so it needs LoRA (lora_r > 0)")
        load_kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=load_dtype,
            llm_int8_skip_modules=["score"],  # the head is trained from scratch, so it must stay unquantized
        )
        # Quantized weights cannot be moved between devices later: put them on this process's GPU right away.
        load_kw["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0)) if torch.cuda.is_available() else "cpu"}
    model = transformers.AutoModelForSequenceClassification.from_pretrained(source, **load_kw)
    # Decoder classifiers pool the last non-pad token, so the model must know the pad id.
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model


def resolve_precision(cfg: EncoderConfig) -> tuple[bool, bool]:
    """Return (use_bf16, use_fp16) for the current GPU."""
    import torch

    use_cuda = torch.cuda.is_available()
    # Native bf16 only: recent torch reports emulated bf16 as "supported" on GPUs such as the T4.
    try:
        bf16_ok = use_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch has no including_emulation argument
        bf16_ok = use_cuda and torch.cuda.is_bf16_supported()
    use_bf16 = bool(cfg.bf16 and bf16_ok)
    return use_bf16, bool(cfg.fp16 and use_cuda and not use_bf16)


def mean_cross_entropy(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean two-class loss from the logits. HF's own eval_loss comes out multiplied by the GPU count under torchrun."""
    z = np.asarray(logits, dtype=np.float64)
    log_probs = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    return float(-log_probs[np.arange(len(z)), np.asarray(labels)].mean())


def grad_accum_per_process(cfg: EncoderConfig, world_size: int) -> int:
    """Split grad_accum_steps over torchrun processes so the effective batch size does not depend on the GPU count."""
    if cfg.grad_accum_steps % world_size:
        raise ValueError(f"grad_accum_steps={cfg.grad_accum_steps} is not divisible by {world_size} processes")
    return cfg.grad_accum_steps // world_size


def config_for_prediction(cfg: EncoderConfig) -> EncoderConfig:
    """Switch a bf16-trained config to fp16 when the current GPU has no native bf16 (e.g. T4)."""
    import torch

    use_bf16, _ = resolve_precision(cfg)
    if not cfg.bf16 or use_bf16 or not torch.cuda.is_available():
        return cfg
    dtype = "float16" if cfg.model_dtype == "bfloat16" else cfg.model_dtype
    return dataclasses.replace(cfg, bf16=False, fp16=True, model_dtype=dtype)


def longest_first(dataset: Any) -> tuple[Any, np.ndarray]:
    """Dataset sorted by token count, so batches hold little padding, and the positions that undo the sort."""
    order = np.argsort([-len(ids) for ids in dataset["input_ids"]], kind="stable")
    return dataset.select(order), np.argsort(order)


def predict_unsafe_probs(trainer: Any, dataset: Any) -> np.ndarray:
    """P(U) for each row of a tokenized dataset, in its original order."""
    ordered, restore = longest_first(dataset)
    # With "group_by_length" the Trainer also shuffles prediction data and returns rows in that shuffled order.
    if getattr(trainer.args, "train_sampling_strategy", "random") != "random":
        trainer.args.train_sampling_strategy = "random"
    return logits_to_unsafe_prob(trainer.predict(ordered).predictions)[restore]


def predict_with_saved_model(model_dir: str | Path, df: pd.DataFrame) -> np.ndarray:
    """P(U) for df["prompt"], using a folder written by train_and_evaluate with save_best_model."""
    import tempfile

    import torch
    from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

    model_dir = Path(model_dir)
    cfg = config_for_prediction(EncoderConfig.from_yaml(model_dir / SAVED_CONFIG_NAME))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if cfg.lora_r > 0:
        from peft import PeftModel

        model = load_classifier(cfg.model_id, cfg, tokenizer)
        # The head was trained in fp32: widen it first, or loading would round the saved weights to model_dtype.
        model.score.to(torch.float32)
        model = PeftModel.from_pretrained(model, str(model_dir))
    else:
        model = load_classifier(str(model_dir), cfg, tokenizer)
    use_bf16, use_fp16 = resolve_precision(cfg)
    print(f"{cfg.run_name}: {'bf16' if use_bf16 else 'fp16' if use_fp16 else 'full precision'}, {cfg.model_dtype}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(
            output_dir=tmp,
            per_device_eval_batch_size=cfg.eval_batch_size,
            bf16=use_bf16,
            fp16=use_fp16,
            dataloader_num_workers=0,
            report_to="none",
        )
        if cfg.load_in_4bit and args.n_gpu > 1:
            args._n_gpu = 1  # DataParallel cannot replicate quantized weights
        trainer = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tokenizer))
        p_unsafe = predict_unsafe_probs(trainer, build_dataset(df, tokenizer, cfg, with_labels=False))
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p_unsafe


def train_and_evaluate(
    cfg: EncoderConfig,
    repo_root: Path,
    data_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fine-tune a HuggingFace sequence classifier, score dev slices, and write devtest submission.

    Also runs under torchrun (one process per GPU); only rank 0 writes files, other ranks return {}.
    """
    import inspect
    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = int(os.environ.get("RANK", 0)) == 0
    grad_accum = grad_accum_per_process(cfg, world_size)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    set_seed(cfg.seed)

    data_path = data_dir or (repo_root / "data" / "raw")
    run_out = out_dir or (repo_root / "outputs" / cfg.run_name)
    run_out.mkdir(parents=True, exist_ok=True)

    # Keep multi-GB temporary checkpoints outside OneDrive to avoid sync stalls and file-lock errors.
    ckpt_root = Path(os.environ.get("LANGCODE_CKPT_DIR", Path.home() / ".cache" / "langcode_t2_ckpt"))
    work_ckpt = ckpt_root / f"{cfg.run_name}_s{cfg.seed}"
    if is_main and work_ckpt.exists():
        shutil.rmtree(work_ckpt, ignore_errors=True)
    work_ckpt.mkdir(parents=True, exist_ok=True)

    splits = load_splits(data_path)
    train_df, dev_df, devtest_df = splits["train"], splits["dev"], splits["devtest"]
    if cfg.train_on_train_plus_dev:
        train_df = pd.concat([train_df, dev_df], ignore_index=True)
    if cfg.max_train_samples:
        train_df = train_df.iloc[: cfg.max_train_samples].copy()
    if cfg.max_eval_samples:
        dev_df = dev_df.iloc[: cfg.max_eval_samples].copy()
        devtest_df = devtest_df.iloc[: cfg.max_eval_samples].copy()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds_train = build_dataset(train_df, tokenizer, cfg, with_labels=True)
    ds_dev = build_dataset(dev_df, tokenizer, cfg, with_labels=True)
    ds_devtest = build_dataset(devtest_df, tokenizer, cfg, with_labels=False)

    model = load_classifier(cfg.model_id, cfg, tokenizer)
    if cfg.lora_r > 0:
        if cfg.gradient_checkpointing:
            model.enable_input_require_grads()
        model = apply_lora(model, cfg)

    use_cuda = torch.cuda.is_available()
    use_bf16, use_fp16 = resolve_precision(cfg)

    steps_per_epoch = max(1, math.ceil(len(ds_train) / (cfg.train_batch_size * cfg.grad_accum_steps)))
    total_steps = max(1, int(math.ceil(steps_per_epoch * cfg.epochs)))
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        p_u = logits_to_unsafe_prob(eval_pred.predictions)
        gold = np.where(np.asarray(eval_pred.label_ids) == 1, "U", "S")
        pred_05 = np.where(p_u >= 0.5, "U", "S")
        m05 = safety_arrays(gold, pred_05)
        thr, j_tuned = youden_threshold((gold == "U").astype(int), p_u)
        return {
            "ce_loss": mean_cross_entropy(eval_pred.predictions, eval_pred.label_ids),
            "safety": m05["score"],
            "R_U": m05["unsafe_recall"],
            "R_S": m05["safe_recall"],
            "safety_tuned": j_tuned,
            "threshold_tuned": round(thr, 4),
        }

    ta_kwargs: Dict[str, Any] = dict(
        output_dir=str(work_ckpt),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_steps=warmup_steps,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        bf16=use_bf16,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        # With dev inside the training data its score is not held-out: keep the last epoch instead.
        load_best_model_at_end=not cfg.train_on_train_plus_dev,
        metric_for_best_model="safety",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=max(10, steps_per_epoch // 5),
        dataloader_num_workers=0,
        report_to="none",
        seed=cfg.seed,
    )
    if world_size > 1:
        ta_kwargs["ddp_find_unused_parameters"] = False
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in ta_params:
        ta_kwargs["group_by_length"] = True
    elif cfg.group_by_length:
        ta_kwargs["train_sampling_strategy"] = "group_by_length"
    if cfg.gradient_checkpointing:
        ta_kwargs["gradient_checkpointing"] = True
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=longest_first(ds_dev)[0],  # metrics do not depend on the order
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    train_seconds = round(float(trainer.train().metrics.get("train_runtime", 0.0)), 1)

    t_pred = time.time()
    p_dev = predict_unsafe_probs(trainer, ds_dev)
    p_devtest = predict_unsafe_probs(trainer, ds_devtest)
    predict_seconds = round(time.time() - t_pred, 1)
    if not is_main:
        return {}
    np.save(run_out / "probs_dev.npy", p_dev)
    np.save(run_out / "probs_devtest.npy", p_devtest)

    pred_dev_05 = np.where(p_dev >= 0.5, "U", "S")
    res_05 = safety_arrays(dev_df["label"], pred_dev_05)
    thr_tuned, j_tuned = youden_threshold((dev_df["label"] == "U").to_numpy(), p_dev)
    pred_dev_tuned = np.where(p_dev >= thr_tuned, "U", "S")
    res_tuned = safety_arrays(dev_df["label"], pred_dev_tuned)

    slices_df = safety_by_slice(add_slice_columns(dev_df.assign(pred=pred_dev_05)))
    slices_df.to_csv(run_out / "dev_slices.csv", index=False)

    errors_df = export_error_cases(dev_df, p_dev, threshold=0.5, top_k=200)
    errors_df.to_csv(run_out / "dev_top_errors.csv", index=False)

    # Write CodaBench submission using standard 0.5 cutoff (and a second zip with dev-tuned threshold if needed)
    sub_csv = write_submission_csv(
        zip(devtest_df["id"], np.where(p_devtest >= 0.5, "U", "S")),
        run_out / "submission.csv",
    )
    sub_zip = run_out / "submission.zip"
    with zipfile.ZipFile(sub_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(sub_csv, arcname="submission.csv")

    check_txt = "skipped (subset debug run)"
    if cfg.max_eval_samples is None:
        chk = subprocess.run(
            [sys.executable, str(repo_root / "scorer" / "score.py"), "--check", str(sub_zip), str(data_path / "devtest.csv")],
            capture_output=True,
            text=True,
        )
        check_txt = (chk.stdout or chk.stderr).strip()

    epoch_history = [
        {
            "epoch": round(float(h["epoch"]), 2),
            "eval_loss": round(float(h["eval_ce_loss"]), 4),
            "safety": h["eval_safety"],
            "R_U": h["eval_R_U"],
            "R_S": h["eval_R_S"],
            "safety_tuned": h["eval_safety_tuned"],
            "threshold_tuned": h["eval_threshold_tuned"],
        }
        for h in trainer.state.log_history
        if "eval_safety" in h
    ]

    if cfg.save_best_model:
        best_dir = ckpt_root / "saved_models" / f"{cfg.run_name}_s{cfg.seed}"
        if best_dir.exists():
            shutil.rmtree(best_dir, ignore_errors=True)
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        # Prediction must reuse the exact preprocessing, so the config travels with the weights.
        (best_dir / SAVED_CONFIG_NAME).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    shutil.rmtree(work_ckpt, ignore_errors=True)

    elapsed = round(time.time() - t0, 1)
    git_hash = current_git_hash(repo_root)
    summary = {
        "config": cfg.to_dict(),
        "git_commit": git_hash,
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "n_processes": world_size,
        "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        "seconds": elapsed,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "n_train": len(ds_train),
        "dev_in_training_data": cfg.train_on_train_plus_dev,
        "n_predicted": len(ds_dev) + len(ds_devtest),
        "epoch_history": epoch_history,
        "dev@0.5": res_05,
        "dev_tuned_threshold": round(thr_tuned, 4),
        "dev@tuned": res_tuned,
        "num_dev_errors@0.5": int((dev_df["label"] != pred_dev_05).sum()),
        "format_check": check_txt,
    }
    (run_out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    if cfg.max_train_samples is None and cfg.max_eval_samples is None:
        append_run_log(
            repo_root / "outputs" / "runs.csv",
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_name": cfg.run_name,
                "model_id": cfg.model_id,
                "seed": cfg.seed,
                "max_length": cfg.max_length,
                "tail_ratio": cfg.tail_ratio,
                "epochs": cfg.epochs,
                "lr": cfg.lr,
                "dev_safety_05": res_05["score"],
                "dev_ru_05": res_05["unsafe_recall"],
                "dev_rs_05": res_05["safe_recall"],
                "dev_threshold_tuned": round(thr_tuned, 4),
                "dev_safety_tuned": res_tuned["score"],
                "seconds": elapsed,
                "git_commit": git_hash,
            },
        )

    return summary
