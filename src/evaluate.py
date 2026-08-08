"""Evaluate base vs fine-tuned model on the held-out test split.

Reports two metrics that answer genuinely different questions:

  schema validity  -- did the output parse AND satisfy the JSON schema, without
                      regard to whether any value is correct?  This measures
                      *format compliance*.
  exact match      -- all 9 fields simultaneously equal to gold.  This measures
                      *extraction correctness*.  An unparseable output scores 0.

They are separated because constrained decoding drives validity to 100% while
doing nothing at all for correctness.  A single blended score would hide that
and let you conclude the fine-tune worked when only the decoder did.

The default 2x2 (base|finetuned) x (free|constrained) is what makes the result
interpretable: comparing along one axis at a time attributes the gain to the
right cause.

Usage:
    python src/evaluate.py --adapter runs/lora-qwen05b/adapter
    python src/evaluate.py --adapter ... --limit 40 --configs base/free,finetuned/free
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constrained_decode import DEFAULT_MODEL, Extractor  # noqa: E402
from jobschema import FIELD_ORDER, compare_fields  # noqa: E402


def score(results: list[dict[str, Any]], gold: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example results into the reported metrics."""
    n = len(gold)
    valid = 0
    exact = 0
    field_hits = {k: 0 for k in FIELD_ORDER}

    for res, g in zip(results, gold):
        if res["valid"]:
            valid += 1
        if res["canon"] is None:
            # Unparseable or non-object output: every field is wrong. Counting
            # it as "skipped" instead would silently reward a model for
            # refusing to answer.
            continue
        per_field = compare_fields(res["canon"], g)
        for k, ok in per_field.items():
            field_hits[k] += int(ok)
        if all(per_field.values()):
            exact += 1

    total_fields = n * len(FIELD_ORDER)
    return {
        "n": n,
        "schema_validity_rate": valid / n,
        "exact_match_rate": exact / n,
        # Micro-average over all 9*n field decisions. Far less brittle than
        # whole-record exact match, and it shows partial credit.
        "field_accuracy": sum(field_hits.values()) / total_fields,
        "per_field": {k: v / n for k, v in field_hits.items()},
    }


def fmt_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    hdr = f"| {'config':<22} | {'schema valid':>12} | {'exact match':>11} | {'field acc':>9} | {'sec/ex':>6} |"
    sep = "|" + "-" * 24 + "|" + "-" * 14 + "|" + "-" * 13 + "|" + "-" * 11 + "|" + "-" * 8 + "|"
    out = [hdr, sep]
    for name, m in rows:
        out.append(
            f"| {name:<22} | {m['schema_validity_rate']:>12.1%} | {m['exact_match_rate']:>11.1%} "
            f"| {m['field_accuracy']:>9.1%} | {m['seconds_per_example']:>6.2f} |"
        )
    return "\n".join(out)


def fmt_per_field(rows: list[tuple[str, dict[str, Any]]]) -> str:
    names = [n for n, _ in rows]
    width = max(len(f) for f in FIELD_ORDER) + 2
    out = ["| " + "field".ljust(width) + "| " + " | ".join(f"{n:>18}" for n in names) + " |"]
    out.append("|" + "-" * (width + 1) + "|" + "|".join("-" * 20 for _ in names) + "|")
    for f in FIELD_ORDER:
        cells = " | ".join(f"{m['per_field'][f]:>18.1%}" for _, m in rows)
        out.append("| " + f.ljust(width) + "| " + cells + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare base vs fine-tuned extraction quality.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default="runs/lora-qwen05b/adapter")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N examples")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument(
        "--configs",
        default="base/free,base/constrained,finetuned/free,finetuned/constrained",
        help="comma-separated {base|finetuned}/{free|constrained}",
    )
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.test, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    postings = [r["posting"] for r in rows]
    gold = [r["label"] for r in rows]
    print(f"test examples: {len(rows)}")

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        variant, _, mode = c.partition("/")
        if variant not in ("base", "finetuned") or mode not in ("free", "constrained"):
            ap.error(f"bad config '{c}'")
        if variant == "finetuned" and not os.path.isdir(args.adapter):
            ap.error(f"--adapter '{args.adapter}' does not exist; train first or drop "
                     f"finetuned/* from --configs")

    os.makedirs(args.out, exist_ok=True)
    table: list[tuple[str, dict[str, Any]]] = []
    predictions: dict[str, Any] = {}

    for cfg in configs:
        variant, _, mode = cfg.partition("/")
        adapter = args.adapter if variant == "finetuned" else None
        print(f"\n=== {cfg} ===")
        ex = Extractor(args.model, adapter, mode, args.device, args.max_new_tokens)
        t0 = time.time()
        results = ex.extract(postings, batch_size=args.batch_size)
        dt = time.time() - t0

        m = score(results, gold)
        m["seconds_per_example"] = dt / len(rows)
        m["total_seconds"] = round(dt, 1)
        table.append((cfg, m))
        print(f"  schema valid {m['schema_validity_rate']:.1%} | "
              f"exact {m['exact_match_rate']:.1%} | field acc {m['field_accuracy']:.1%} | "
              f"{dt:.0f}s")

        predictions[cfg] = [
            {"id": r["id"], "valid": res["valid"], "error": res["error"],
             "pred": res["canon"], "gold": r["label"],
             "fields": compare_fields(res["canon"], r["label"]) if res["canon"] else None,
             "raw": res["raw"][:600] if not res["valid"] else None}
            for r, res in zip(rows, results)
        ]
        del ex  # free the weights before loading the next variant

    print("\n" + "=" * 78)
    print("RESULTS  (test split, n=%d)" % len(rows))
    print("=" * 78)
    print(fmt_table(table))
    print("\nper-field accuracy")
    print(fmt_per_field(table))

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(rows), "model": args.model, "adapter": args.adapter,
                   "configs": dict(table)}, f, indent=2)
    with open(os.path.join(args.out, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(f"# Base vs fine-tuned (n={len(rows)})\n\n")
        f.write(fmt_table(table) + "\n\n## Per-field accuracy\n\n" + fmt_per_field(table) + "\n")

    print(f"\nwrote {args.out}/metrics.json, predictions.json, comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
