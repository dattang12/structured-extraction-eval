"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct for job-posting extraction.

Two decisions in here matter more than the hyperparameters:

1. **Completion-only loss.**  Prompt tokens are masked to -100 so the loss is
   computed only over the JSON answer.  Without this the model spends most of
   its capacity learning to re-predict the job posting we already handed it,
   which is wasted gradient on a 0.5B model.

2. **The chat template is applied identically here and at eval time.**  Both
   call ``jobschema.build_messages``.  A train/inference prompt mismatch is the
   single most common reason a fine-tune scores worse than the base model.

Usage:
    python src/train_lora.py --epochs 3 --out runs/lora-qwen05b
    python src/train_lora.py --max-train-samples 64 --epochs 1   # smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jobschema import SYSTEM_PROMPT, build_messages, to_json  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ExtractionDataset(Dataset):
    """Tokenizes (posting -> json) pairs into prompt-masked training examples."""

    def __init__(self, path: str, tokenizer: Any, max_len: int = 1024,
                 limit: int | None = None) -> None:
        self.tok = tokenizer
        self.max_len = max_len
        self.rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.rows.append(json.loads(line))
        if limit is not None:
            self.rows = self.rows[:limit]
        self.n_truncated = 0
        self.examples = [self._encode(r) for r in self.rows]
        if self.n_truncated:
            print(f"  warning: {self.n_truncated} examples exceeded max_len={max_len} "
                  f"and had their posting truncated")

    def _encode(self, row: dict[str, Any]) -> dict[str, list[int]]:
        target = to_json(row["label"])
        # Reserve room for the answer, then trim the posting if we must. We
        # never truncate the target -- a clipped JSON string would teach the
        # model to emit unterminated objects.
        target_ids = self.tok(target, add_special_tokens=False)["input_ids"]
        target_ids = target_ids + [self.tok.eos_token_id]  # teaches it to STOP

        posting = row["posting"]
        for _ in range(6):
            # Render to a string and tokenize separately, rather than using
            # tokenize=True. This is the exact path constrained_decode.py takes
            # at inference, so the two can never drift; it also sidesteps
            # apply_chat_template returning a BatchEncoding in transformers v5.
            prompt_text = self.tok.apply_chat_template(
                build_messages(posting), tokenize=False, add_generation_prompt=True
            )
            prompt_ids = self.tok(prompt_text, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) + len(target_ids) <= self.max_len:
                break
            self.n_truncated += 1
            posting = posting[: int(len(posting) * 0.8)]
        else:
            prompt_ids = prompt_ids[: self.max_len - len(target_ids)]

        return {
            "input_ids": prompt_ids + target_ids,
            # -100 is the ignore_index of CrossEntropyLoss: these positions
            # contribute nothing to the gradient.
            "labels": [-100] * len(prompt_ids) + target_ids,
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.examples[i]


@dataclass
class PadCollator:
    """Right-pads a batch to its own longest sequence (not to max_len)."""

    pad_token_id: int

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_token_id] * pad)
            # Padding is masked out of the loss too, same -100 mechanism.
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="LoRA fine-tune for job extraction.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/lora-qwen05b")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="attn",
                    choices=["attn", "attn+mlp"],
                    help="'attn' = q,k,v,o only; 'attn+mlp' also adapts the feed-forward")
    ap.add_argument("--max-train-samples", type=int, default=None,
                    help="truncate the training set (use for CPU smoke tests)")
    ap.add_argument("--max-eval-samples", type=int, default=None,
                    help="truncate the val set. Mid-training eval is a full forward pass "
                         "over every val example and dominates wall-clock on CPU; 32-64 is "
                         "plenty to watch for overfitting.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)

    set_seed(args.seed)
    device = args.device or pick_device()
    print(f"device: {device}   torch: {torch.__version__}")
    if device == "cpu":
        print("  NOTE: training a 0.5B model on CPU is slow (hours for 3 epochs on 1200\n"
              "  examples). Use --max-train-samples for a smoke test, or run on a GPU.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # bf16 needs Ampere or newer. A Colab T4 (Turing) reports cuda but NOT
    # bf16 support, so asking for it there is a hard crash. Fall back to fp16
    # mixed precision, which keeps fp32 master weights via the grad scaler --
    # loading the model itself in fp16 would risk overflow during training.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    if device == "cuda":
        print(f"  gpu: {torch.cuda.get_device_name(0)}  "
              f"precision: {'bf16' if use_bf16 else 'fp16 (bf16 unsupported)'}")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:  # transformers < 5 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False  # incompatible with gradient computation

    # Qwen2 attention projection names. Adapting only attention is the standard
    # starting point: fewest parameters, and for a format-following task like
    # this one the attention layers are where the routing lives. Add the MLP
    # (--target-modules attn+mlp) if the model underfits.
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if args.target_modules == "attn+mlp":
        targets += ["gate_proj", "up_proj", "down_proj"]

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        # alpha/r is the effective scaling on the adapter output. Keeping
        # alpha = 2r is the usual convention; change r and alpha together.
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA r={args.lora_r} alpha={args.lora_alpha} targets={targets}")
    print(f"trainable: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    train_ds = ExtractionDataset(os.path.join(args.data, "train.jsonl"), tok,
                                 args.max_len, args.max_train_samples)
    val_ds = ExtractionDataset(os.path.join(args.data, "val.jsonl"), tok, args.max_len,
                               args.max_eval_samples)
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")

    lens = sorted(len(e["input_ids"]) for e in train_ds.examples)
    sup = sorted(sum(1 for x in e["labels"] if x != -100) for e in train_ds.examples)
    print(f"token lengths  p50={lens[len(lens) // 2]}  p95={lens[int(len(lens) * .95)]}  max={lens[-1]}")
    print(f"supervised tokens per example  p50={sup[len(sup) // 2]}  (the JSON answer only)")

    os.makedirs(args.out, exist_ok=True)
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        # LoRA tolerates a much higher LR than full fine-tuning (2e-4 vs ~2e-5)
        # because only the small adapter matrices move.
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        report_to=[],  # no wandb/tensorboard side effects
        seed=args.seed,
        remove_unused_columns=False,  # our dataset yields raw dicts, not columns
        dataloader_num_workers=0,     # Windows + spawn: workers cost more than they save
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tok.pad_token_id),
        processing_class=tok,  # transformers v5 name for the old `tokenizer=` arg
    )

    t0 = time.time()
    trainer.train()
    mins = (time.time() - t0) / 60
    print(f"\ntrained in {mins:.1f} min")

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    history = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_model": args.model,
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha,
                     "dropout": args.lora_dropout, "targets": targets},
            "train": {"epochs": args.epochs, "lr": args.lr,
                      "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                      "n_train": len(train_ds), "n_val": len(val_ds),
                      "minutes": round(mins, 2), "device": device},
            "trainable_params": trainable,
            "system_prompt_sha": abs(hash(SYSTEM_PROMPT)) % (10 ** 12),
            "log_history": history,
        }, f, indent=2)

    print(f"adapter -> {adapter_dir}")
    print(f"run log -> {os.path.join(args.out, 'run.json')}")
    print("\nnext: python src/evaluate.py --adapter " + adapter_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
