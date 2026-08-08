"""Schema-constrained decoding for the extraction task.

Constrained decoding turns the JSON schema into a finite-state machine over the
tokenizer's vocabulary.  At every step the logits of tokens that cannot extend
a schema-valid prefix are set to -inf, so an invalid document is not merely
unlikely, it is *unreachable*.  Schema validity becomes 100% by construction.

Two things worth understanding before you rely on it:

- It constrains **shape, not truth.**  It guarantees `salary_min` is an integer
  or null. It cannot make that integer correct.  This is exactly why the
  evaluation reports schema-validity and exact-match as separate numbers.
- The schema fixes **key order**, so the grammar and the training targets are
  the same language.  Verified: all 1500 generated gold strings match the
  regex outlines derives from `schema/job_posting.schema.json`.

Modes:
  constrained -- outlines FSM-guided decoding (validity 100% by construction)
  free        -- ordinary greedy generation, then best-effort JSON parsing

Both modes exist so evaluation can separate "the fine-tune taught the model the
format" from "the decoder enforced the format".

Usage:
    python src/constrained_decode.py --posting-file some_posting.txt
    python src/constrained_decode.py --demo --adapter runs/lora-qwen05b/adapter
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jobschema import (JOB_SCHEMA, build_messages, canonicalize, parse_json,  # noqa: E402
                       validate)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# The JSON answer is short; 320 tokens is generous headroom for 9 fields.
DEFAULT_MAX_NEW_TOKENS = 320


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Extractor:
    """Loads a model (optionally + LoRA adapter) and extracts JSON from postings."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        adapter: str | None = None,
        mode: str = "constrained",
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.mode = mode
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self.label = f"{'finetuned' if adapter else 'base'}/{mode}"

        self.tok = AutoTokenizer.from_pretrained(adapter or model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # Decoder-only models must be LEFT-padded for batched generation,
        # otherwise the generated continuation starts after the pad run and the
        # model conditions on garbage.
        self.tok.padding_side = "left"

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)

        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            # Folding the adapter into the base weights removes the per-layer
            # LoRA branch, which speeds generation up appreciably on CPU.
            model = model.merge_and_unload()

        model.eval()
        model.to(self.device)
        model.config.use_cache = True
        self.model = model

        self._generator = None
        if mode == "constrained":
            self._build_constrained_generator()

    # -- backends ---------------------------------------------------------

    def _build_constrained_generator(self) -> None:
        import outlines
        from outlines.types import JsonSchema

        # from_transformers wraps the HF model so outlines can install its
        # logits processor; the underlying weights are not copied.
        om = outlines.from_transformers(self.model, self.tok)
        self._generator = outlines.Generator(om, JsonSchema(JOB_SCHEMA))

    def _prompt(self, posting: str) -> str:
        """Render the chat template to a string -- identical to training."""
        return self.tok.apply_chat_template(
            build_messages(posting), tokenize=False, add_generation_prompt=True
        )

    def _generate_free(self, prompts: list[str]) -> list[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # greedy: evaluation must be reproducible
                pad_token_id=self.tok.pad_token_id,
            )
        # Slice off the prompt so we only decode the continuation.
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _generate_constrained(self, prompts: list[str]) -> list[str]:
        outs: list[str] = []
        for p in prompts:
            try:
                outs.append(self._generator(p, max_new_tokens=self.max_new_tokens))
            except Exception as e:  # noqa: BLE001 - never let one row kill a run
                outs.append(f"__ERROR__ {type(e).__name__}: {e}")
        return outs

    # -- public -----------------------------------------------------------

    def extract(self, postings: list[str], batch_size: int = 8) -> list[dict[str, Any]]:
        """Return one result dict per posting.

        Each result carries the raw text, the parsed object (or None), whether
        it was schema-valid, and the canonicalized object used for scoring.
        """
        results: list[dict[str, Any]] = []
        for i in range(0, len(postings), batch_size):
            chunk = postings[i : i + batch_size]
            prompts = [self._prompt(p) for p in chunk]
            raw = (self._generate_constrained(prompts) if self.mode == "constrained"
                   else self._generate_free(prompts))
            for text in raw:
                obj, perr = parse_json(text)
                if obj is None:
                    results.append({"raw": text, "obj": None, "valid": False,
                                    "error": perr, "canon": None})
                    continue
                ok, verr = validate(obj)
                results.append({"raw": text, "obj": obj, "valid": ok,
                                "error": "" if ok else verr, "canon": canonicalize(obj)})
        return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Schema-constrained JSON extraction.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="path to a trained LoRA adapter")
    ap.add_argument("--mode", default="constrained", choices=["constrained", "free"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--posting-file", default=None, help="a .txt file with one posting")
    ap.add_argument("--demo", action="store_true", help="run on 3 examples from data/test.jsonl")
    args = ap.parse_args()

    if args.posting_file:
        postings = [open(args.posting_file, encoding="utf-8").read()]
    elif args.demo:
        rows = [json.loads(l) for l in open("data/test.jsonl", encoding="utf-8")][:3]
        postings = [r["posting"] for r in rows]
    else:
        postings = [sys.stdin.read()]
        if not postings[0].strip():
            ap.error("provide --posting-file, --demo, or pipe a posting on stdin")

    ex = Extractor(args.model, args.adapter, args.mode, args.device, args.max_new_tokens)
    print(f"[{ex.label}] device={ex.device}  n={len(postings)}", file=sys.stderr)

    t0 = time.time()
    results = ex.extract(postings)
    dt = time.time() - t0
    print(f"[{ex.label}] {dt:.1f}s total, {dt / len(postings):.1f}s/posting", file=sys.stderr)

    for r in results:
        if r["obj"] is None:
            print(f"!! unparseable ({r['error']}): {r['raw'][:200]}")
        else:
            print(json.dumps(r["canon"], ensure_ascii=False, indent=2))
            if not r["valid"]:
                print(f"   (schema-invalid: {r['error']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
