# Job Posting → JSON: LoRA fine-tuning + evaluation

Fine-tune **Qwen2.5-0.5B-Instruct** with LoRA to convert unstructured job posting
text into schema-conformant JSON, then measure whether it actually helped.

The point of the project is the *measurement*, not the model. It is easy to make
a small model emit valid JSON (constrained decoding does that for free) and easy
to fool yourself into thinking that means the fine-tune worked. So the pipeline
reports **schema validity** and **extraction correctness** as separate numbers,
across a 2×2 of `{base, fine-tuned} × {free, constrained}` decoding.

---

## Pipeline

```
schema/job_posting.schema.json     the contract
        │
        ├─► src/jobschema.py       schema + system prompt + scoring rules (single source of truth)
        │
        ├─► src/generate_data.py   1500 synthetic (posting, gold JSON) pairs → data/{train,val,test}.jsonl
        │
        ├─► src/train_lora.py      LoRA adapter → runs/lora-qwen05b/adapter
        │
        ├─► src/constrained_decode.py   outlines FSM-guided decoding
        │
        └─► src/evaluate.py        base vs fine-tuned → results/comparison.md
```

Everything imports the schema, prompt and comparison logic from
`src/jobschema.py`. If those lived in three files they would drift, and the
evaluation numbers would quietly stop meaning anything.

### Repo map

| Path | What it is |
|---|---|
| [`schema/`](schema/) | The JSON Schema contract — consumed by *both* the validator and the decoder |
| [`src/jobschema.py`](src/jobschema.py) | Schema, system prompt, canonicalization, scoring rules |
| [`src/generate_data.py`](src/generate_data.py) | Synthetic data generator (label-first) |
| [`src/train_lora.py`](src/train_lora.py) | LoRA fine-tuning |
| [`src/constrained_decode.py`](src/constrained_decode.py) | FSM-guided inference |
| [`src/evaluate.py`](src/evaluate.py) | Metrics + comparison tables |
| [`tests/`](tests/) | Pipeline invariants — schema conformance, leakage, scoring semantics |

---

## Setup

```bash
python -m venv .venv --system-site-packages
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux
```

Verified on Python 3.13.2 / torch 2.10 / transformers 5.2.0 / peft 0.20 /
outlines 1.3.3.

> **transformers v5 note.** The API changed from the v4 tutorials you'll find
> online: `Trainer(processing_class=...)` not `tokenizer=`, and
> `eval_strategy` not `evaluation_strategy`. The scripts here target v5.

---

## Reproduce

```bash
# 1. data (seeded, deterministic)
python src/generate_data.py --n 1500 --seed 42 --out data

# 2. train  (add --max-train-samples 64 for a fast smoke test)
python src/train_lora.py --epochs 3 --out runs/lora-qwen05b --max-eval-samples 48

# 3. try a single extraction
python src/constrained_decode.py --demo --adapter runs/lora-qwen05b/adapter

# 4. evaluate
python src/evaluate.py --adapter runs/lora-qwen05b/adapter
```

Step 4 writes `results/comparison.md`, `results/metrics.json`, and
`results/predictions.json` (per-example, for error analysis).

### Tests

```bash
pytest tests/ -v              # or: python tests/test_pipeline.py
```

The suite covers the pipeline's **invariants**, not just its functions:

| Group | Asserts |
|---|---|
| Canonicalization | `"120000"` and `120000.0` both become `120000`; `"full-time"` (hyphen) is rejected as an illegal enum; `True` never passes as an integer |
| Parsing | markdown fences and prose preambles are stripped; braces inside strings don't break brace-matching |
| Comparison | `required_skills` compares as a **set**; strings compare case- and whitespace-insensitively |
| Scoring | unparseable output scores **0/9, never skipped**; `field_accuracy` is exactly the micro-average; schema-invalid but parseable output still scores per-field |
| Prompt consistency | `SYSTEM_PROMPT` mentions every schema field and enum value, so the contract can't drift from the schema |
| Data integrity | every gold label is schema-valid; **no posting text appears in two splits** (leakage); every nullable field actually contains nulls |
| Grammar agreement | every gold string is accepted by the regex `outlines` derives from the schema — if this fails, the two decoding configs aren't comparable |

Tests requiring generated data or optional dependencies **skip** rather than
fail, so the suite runs on a fresh clone.

### Hardware notes

This machine has **CPU-only torch**. A 0.5B model trains, but slowly — expect
**several hours** for 3 epochs over 1200 examples, and evaluation generates
~150 × 4 configs of ~120 tokens each on CPU. On a GPU both are minutes.

To iterate on CPU, shrink everything:

```bash
python src/train_lora.py --max-train-samples 200 --max-eval-samples 32 --epochs 2
python src/evaluate.py --adapter runs/lora-qwen05b/adapter --limit 40 \
    --configs base/constrained,finetuned/constrained
```

---

## The schema

Nine fields, all required, `additionalProperties: false`, fixed key order.

| field | type | notes |
|---|---|---|
| `title` | string | only non-nullable field |
| `company` | string \| null | |
| `location` | string \| null | `"City, ST"` / `"City, Country"` |
| `salary_min` / `salary_max` | integer \| null | annual USD |
| `remote_type` | `remote`\|`hybrid`\|`onsite`\|null | |
| `employment_type` | `full_time`\|`part_time`\|`contract`\|`internship`\|`temporary`\|null | |
| `required_skills` | string[] | canonical names, order of first mention |
| `years_experience` | integer \| null | minimum of a range |

The ambiguous cases are resolved by an explicit **extraction contract** written
into `SYSTEM_PROMPT`, and the data generator obeys the same rules:

- hourly pay is annualized at **2080 h/yr** (`$60/hr` → `124800`)
- `"up to $150k"` sets only `salary_max`; `"starting at $120k"` only `salary_min`
- a single figure sets **both** bounds
- `"3-5 years"` → `3`; `"entry level"` → `0`
- skills are **canonicalized**: `k8s`→`Kubernetes`, `postgres`→`PostgreSQL`, `TS`→`TypeScript`
- skills under "nice to have" are **excluded**
- vague pay (`"competitive"`, `"DOE"`) → `null`, never guessed

---

## Design decisions worth understanding

**1. Labels are generated first, then text is rendered from them.**
`generate_data.py` samples a ground-truth record and *writes prose from it*. The
opposite direction — write text, then parse it into a label — would only measure
how good the parser is, and every parser bug becomes a permanently wrong gold
label the model is trained to reproduce.

**2. Loss is computed on the answer only.**
Prompt tokens are masked to `-100` (the `ignore_index` of `CrossEntropyLoss`).
Without this the model spends most of its capacity learning to re-predict the
job posting it was just handed. On a 0.5B model that is capacity you cannot
spare.

**3. Fixed key order is load-bearing.**
It removes a degree of freedom from a small model, and it means the regex that
`outlines` derives from the schema and the training targets are *the same
language*. Verified: all 1500 generated gold strings match that regex.

**4. Constrained decoding constrains shape, not truth.**
It guarantees `salary_min` is an integer or null. It cannot make that integer
correct. This is the entire reason validity and exact-match are reported
separately — a blended score would let you credit the fine-tune for work the
decoder did.

**5. Dedupe happens before the split.**
A duplicated posting straddling train/test is leakage and inflates test accuracy.
`generate_data.py` dedupes on a hash of the posting text, *then* splits 80/10/10.

**6. LoRA targets attention only by default.**
`q_proj, k_proj, v_proj, o_proj`, r=16, α=32 → **2.16M trainable params (0.44%)**.
Attention is where the routing lives for a format-following task. If the model
underfits, `--target-modules attn+mlp` adds the feed-forward layers.
Keep `α = 2r` when you change `r`.

**7. LoRA takes a much higher LR than full fine-tuning.**
Default `2e-4`, vs ~`2e-5` for full FT, because only the small adapter matrices
move.

**8. Left padding at inference, right padding at training.**
Decoder-only models must be left-padded for batched *generation* or the
continuation starts after the pad run. Training pads right and masks with the
attention mask.

**9. Greedy decoding (`do_sample=False`) in evaluation.**
Sampling would make the reported numbers irreproducible.

**10. The adapter is merged before generation.**
`merge_and_unload()` folds LoRA into the base weights, removing the per-layer
branch — a noticeable speedup on CPU.

---

## Metrics

| metric | question it answers |
|---|---|
| **schema validity rate** | Did the output parse *and* satisfy the schema, regardless of whether any value is right? |
| **exact match rate** | Are all 9 fields simultaneously equal to gold? Unparseable output scores 0. |
| **field accuracy** | Micro-average over all 9×N field decisions — partial credit, far less brittle than whole-record match. |
| **per-field accuracy** | Which fields the model actually fails at. |

Comparison is deliberately forgiving about *representation* and strict about
*content*: strings compare case- and whitespace-insensitively,
`required_skills` compares as a **set**, and `canonicalize()` repairs `120000.0`
→ `120000`. A model is never penalised for cosmetics.

Expected shape of the result (why the 2×2 matters):

- `base/free` — lowest validity; the base model chats, adds prose, wraps in fences
- `base/constrained` — validity jumps to ~100%, correctness barely moves
- `finetuned/free` — validity rises on its own; **this is the fine-tune's real evidence**
- `finetuned/constrained` — best of both

If `finetuned/free` validity is not much better than `base/free`, the fine-tune
did not teach the format and something is wrong with training.

---

## Status

**Pipeline complete and verified end-to-end.** Training run pending — follow
[Reproduce](#reproduce) to generate `results/comparison.md`.

Verified:

| Check | Result |
|---|---|
| All five modules compile and run | ✅ |
| Synthetic examples generated, deduped, split 1200/150/150 | ✅ 1500 |
| Gold labels validate against the JSON schema | ✅ 1500/1500 |
| Gold labels match the outlines-derived regex | ✅ 1500/1500 |
| Evaluation scoring unit-tested against hand-built cases | ✅ |
| Constrained decoding smoke-tested on the base model | ✅ |

The smoke test produced schema-valid JSON containing exactly the error classes
fine-tuning is meant to fix — `Typescript` left uncanonicalized,
`Dublin, Ireland (HQ)` un-normalized, and a `location` hallucinated from the
company name.

---

## Known simplifications

- **USD only.** No currency field; a `€120k` posting would be recorded as
  `120000` with the currency lost.
- **Synthetic data.** Generated from ~16 role archetypes and 6 layout templates.
  Real postings are messier and more varied; expect a drop on real data.
- **`salary_min == salary_max`** for single-figure postings is a convention, not
  a fact about the world.
- **Base salary only** — bonus and equity are ignored.
- The system prompt is long (~400 tokens) and repeated on every example. After
  fine-tuning the rules are in the weights, so you can shorten it and save
  compute — but you must then re-train and re-evaluate with the shortened
  prompt, since train/inference prompt mismatch is the most common cause of a
  fine-tune scoring *worse* than base.
