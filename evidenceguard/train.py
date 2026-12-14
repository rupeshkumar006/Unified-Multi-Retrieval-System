"""Fine-tune multilingual MiniLM as the 3-class EvidenceGuard verifier.

Input  : evidenceguard/datasets/splits/train.csv and val.csv (from build_splits.py)
Output : evidenceguard/models/evidenceguard/  (best model, tokenizer, label names)
         evidenceguard/results/training_log.csv, training_curves.png, training_summary.json

Usage:
    # pilot run (about 20k pairs) to check GPU memory and time on the RTX 3050
    python evidenceguard/train.py --max-train 20000 --epochs 1

    # full run
    python evidenceguard/train.py

Fits in 4 GB VRAM with the defaults (fp16, batch 16, gradient accumulation 2,
max length 256). If you get "CUDA out of memory", use --batch-size 8 --grad-accum 4.
Close Ollama while training so it does not hold GPU memory.
"""

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evidenceguard import config  # noqa: E402
from evidenceguard.metrics import accuracy, macro_f1, per_class_prf  # noqa: E402


def load_split(name: str, limit: int = None, seed: int = config.SEED) -> pd.DataFrame:
    path = config.SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run evidenceguard/data/build_splits.py first.")
    df = pd.read_csv(path).dropna(subset=["evidence", "claim", "label"])
    df = df[df["label"].isin(config.LABELS)]
    if limit and len(df) > limit:
        df = df.groupby("label").sample(frac=limit / len(df), random_state=seed)
    df = df.copy()
    df["labels"] = df["label"].map(config.LABEL2ID).astype(int)
    return df.reset_index(drop=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=config.BASE_MODEL)
    p.add_argument("--output", type=Path, default=config.MODEL_OUTPUT_DIR)
    p.add_argument("--epochs", type=float, default=config.NUM_EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    p.add_argument("--grad-accum", type=int, default=config.GRAD_ACCUM_STEPS)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--max-length", type=int, default=config.MAX_LENGTH)
    p.add_argument("--max-train", type=int, default=None, help="Use at most this many training pairs.")
    p.add_argument("--max-val", type=int, default=5000, help="Validation pairs used during training.")
    p.add_argument("--class-weights", action="store_true",
                   help="Weight the loss by inverse class frequency (helps if one label is rare).")
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    config.ensure_dirs()
    args.output.mkdir(parents=True, exist_ok=True)

    train_df = load_split("train", args.max_train, args.seed)
    val_df = load_split("val", args.max_val, args.seed)
    print(f"Train pairs: {len(train_df)}  Validation pairs: {len(val_df)}")
    print(train_df["label"].value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(config.LABELS),
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    def tokenize(batch):
        return tokenizer(batch["evidence"], batch["claim"], truncation="longest_first", max_length=args.max_length)

    cols = ["evidence", "claim", "labels"]
    train_ds = Dataset.from_pandas(train_df[cols]).map(tokenize, batched=True, remove_columns=["evidence", "claim"])
    val_ds = Dataset.from_pandas(val_df[cols]).map(tokenize, batched=True, remove_columns=["evidence", "claim"])

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy(labels, preds),
                "macro_f1": macro_f1(labels, preds, len(config.LABELS))}

    class_weights = None
    if args.class_weights:
        counts = train_df["labels"].value_counts().reindex(range(len(config.LABELS)), fill_value=1).to_numpy()
        class_weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float)
        print("Class weights:", class_weights.tolist())

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = class_weights.to(outputs.logits.device) if class_weights is not None else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
            return (loss, outputs) if return_outputs else loss

    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        print("WARNING: no CUDA GPU found, training on CPU will be very slow.")

    ta_kwargs = dict(
        output_dir=str(config.MODELS_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=config.WEIGHT_DECAY,
        warmup_ratio=config.WARMUP_RATIO,
        fp16=use_cuda,
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,   # safest on Windows
    )
    # Keep working across transformers versions:
    #  * evaluation_strategy was renamed eval_strategy (4.41)
    #  * warmup_ratio was removed in 5.x; warmup_steps accepts a ratio in [0, 1) instead
    params = inspect.signature(TrainingArguments).parameters
    ta_kwargs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    if "warmup_ratio" not in params:
        ta_kwargs["warmup_steps"] = ta_kwargs.pop("warmup_ratio")
    training_args = TrainingArguments(**ta_kwargs)

    # The custom loss is only used for class weights; otherwise the standard
    # Trainer loss is kept (it handles gradient accumulation scaling itself).
    trainer_cls = WeightedTrainer if class_weights is not None else Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))

    # Final validation report
    pred = trainer.predict(val_ds)
    preds = pred.predictions.argmax(axis=-1)
    prf = per_class_prf(pred.label_ids, preds, len(config.LABELS))
    summary = {
        "base_model": args.base_model,
        "train_pairs": len(train_df),
        "val_pairs": len(val_df),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "class_weights": args.class_weights,
        "training_time_min": round(elapsed / 60, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if use_cuda else None,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "val_accuracy": accuracy(pred.label_ids, preds),
        "val_macro_f1": macro_f1(pred.label_ids, preds, len(config.LABELS)),
        "val_per_class": {lab: {k: round(v[i], 4) for k, v in prf.items()} for i, lab in enumerate(config.LABELS)},
    }
    (config.RESULTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    save_training_log(trainer.state.log_history)

    print(json.dumps(summary, indent=2))
    print(f"\nModel saved to {args.output}")


def save_training_log(log_history) -> None:
    log = pd.DataFrame(log_history)
    log.to_csv(config.RESULTS_DIR / "training_log.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if "loss" in log:
        train_loss = log.dropna(subset=["loss"])
        axes[0].plot(train_loss["step"], train_loss["loss"], label="training loss")
    if "eval_loss" in log:
        eval_loss = log.dropna(subset=["eval_loss"])
        axes[0].plot(eval_loss["step"], eval_loss["eval_loss"], "o-", label="validation loss")
    axes[0].set_xlabel("step")
    axes[0].set_title("Loss")
    axes[0].legend()
    if "eval_macro_f1" in log:
        f1 = log.dropna(subset=["eval_macro_f1"])
        axes[1].plot(f1["epoch"], f1["eval_macro_f1"], "o-", label="macro-F1")
        axes[1].plot(f1["epoch"], f1["eval_accuracy"], "s--", label="accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_title("Validation")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
