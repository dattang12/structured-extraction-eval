"""Single source of truth for the job-posting extraction task.

Everything downstream -- data generation, training, constrained decoding and
evaluation -- imports the schema, the prompt and the comparison rules from
here.  If these lived in three places they would silently drift apart and the
evaluation numbers would stop meaning anything.
"""

from __future__ import annotations

import json
import os
from typing import Any

SCHEMA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "schema",
    "job_posting.schema.json",
)

with open(SCHEMA_PATH, "r", encoding="utf-8") as _f:
    JOB_SCHEMA: dict[str, Any] = json.load(_f)

# Canonical key order.  The model is trained to emit keys in exactly this
# order; keeping it fixed removes a whole degree of freedom from a 0.5B model
# and makes generated JSON byte-comparable during debugging.
FIELD_ORDER: list[str] = list(JOB_SCHEMA["required"])

REMOTE_TYPES = ["remote", "hybrid", "onsite"]
EMPLOYMENT_TYPES = ["full_time", "part_time", "contract", "internship", "temporary"]

# Fields compared as unordered sets rather than by equality.
SET_FIELDS = {"required_skills"}

# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

# The rules below are the *extraction contract*.  Every ambiguous decision the
# generator makes when producing gold labels is written down here, so the model
# is being asked to learn a consistent function rather than guess at one.
SYSTEM_PROMPT = """You extract structured data from job postings.

Return ONE JSON object and nothing else. No prose, no markdown fences.

Keys, in this exact order:
title, company, location, salary_min, salary_max, remote_type, employment_type, required_skills, years_experience

Rules:
- title: the job title as written.
- company: hiring company name, or null if never named.
- location: "City, ST" for US or "City, Country" otherwise. null if fully remote with no city, or unstated.
- salary_min / salary_max: annual base pay in whole USD. "120k" -> 120000. Hourly rates are annualized at 2080 hours ("$60/hr" -> 124800). A single figure sets both bounds. "up to X" sets only salary_max. "starting at X" sets only salary_min. Vague phrases like "competitive" are null.
- remote_type: one of "remote", "hybrid", "onsite", or null if no signal.
- employment_type: one of "full_time", "part_time", "contract", "internship", "temporary", or null if unstated.
- required_skills: canonical names of required hard skills/technologies, in order of first mention. Use canonical spelling (postgres -> "PostgreSQL", js -> "JavaScript", k8s -> "Kubernetes"). Skills listed only as "nice to have" are excluded. [] if none.
- years_experience: minimum years required as an integer. "3-5 years" -> 3. "entry level" -> 0. null if unstated.

Unstated fields are null, never guessed and never omitted."""

USER_TEMPLATE = "Extract the job posting fields as JSON.\n\n---\n{posting}\n---"


def build_messages(posting: str) -> list[dict[str, str]]:
    """Chat messages for one example. Used identically at train and eval time."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(posting=posting.strip())},
    ]


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


def canonicalize(obj: dict[str, Any]) -> dict[str, Any]:
    """Reorder keys and coerce obvious type slop into schema-legal values.

    This runs on *both* gold and predicted objects before comparison, so a
    model is never penalised for emitting 120000.0 instead of 120000 or " " for
    an absent string. It is deliberately conservative: it repairs
    representation, never content.
    """
    out: dict[str, Any] = {}
    for key in FIELD_ORDER:
        val = obj.get(key)
        if key in ("salary_min", "salary_max", "years_experience"):
            if isinstance(val, bool):
                val = None
            elif isinstance(val, float) and val.is_integer():
                val = int(val)
            elif isinstance(val, str):
                stripped = val.replace(",", "").replace("$", "").strip()
                val = int(stripped) if stripped.lstrip("-").isdigit() else None
            elif not isinstance(val, int):
                val = None
        elif key == "required_skills":
            if not isinstance(val, list):
                val = []
            val = [str(s).strip() for s in val if str(s).strip()]
        elif key in ("remote_type", "employment_type"):
            allowed = REMOTE_TYPES if key == "remote_type" else EMPLOYMENT_TYPES
            val = val if val in allowed else None
        else:  # title, company, location
            if isinstance(val, str):
                val = val.strip() or None
            elif val is not None:
                val = str(val)
        out[key] = val
    # title is the one non-nullable field; keep it a string so the object stays
    # schema-valid even when a model returns nothing useful.
    if out["title"] is None:
        out["title"] = ""
    return out


def to_json(obj: dict[str, Any]) -> str:
    """Serialize in canonical key order -- the exact target string for training."""
    return json.dumps(canonicalize(obj), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

try:
    import jsonschema

    _VALIDATOR = jsonschema.Draft202012Validator(JOB_SCHEMA)

    def validate(obj: Any) -> tuple[bool, str]:
        """Return (is_valid, first_error_message)."""
        errors = sorted(_VALIDATOR.iter_errors(obj), key=lambda e: list(e.path))
        if errors:
            return False, f"{list(errors[0].path)}: {errors[0].message}"[:200]
        return True, ""

except ImportError:  # pragma: no cover - fallback so the repo runs bare

    def validate(obj: Any) -> tuple[bool, str]:
        if not isinstance(obj, dict):
            return False, "not an object"
        if set(obj) != set(FIELD_ORDER):
            return False, f"key mismatch: {sorted(set(obj) ^ set(FIELD_ORDER))}"
        if not isinstance(obj["title"], str) or not obj["title"]:
            return False, "title must be a non-empty string"
        for k in ("company", "location"):
            if obj[k] is not None and not isinstance(obj[k], str):
                return False, f"{k} must be string or null"
        for k in ("salary_min", "salary_max", "years_experience"):
            v = obj[k]
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                return False, f"{k} must be a non-negative integer or null"
        if obj["remote_type"] not in REMOTE_TYPES + [None]:
            return False, "bad remote_type"
        if obj["employment_type"] not in EMPLOYMENT_TYPES + [None]:
            return False, "bad employment_type"
        if not isinstance(obj["required_skills"], list) or not all(
            isinstance(s, str) and s for s in obj["required_skills"]
        ):
            return False, "required_skills must be a list of non-empty strings"
        return True, ""


def parse_json(text: str) -> tuple[dict[str, Any] | None, str]:
    """Best-effort extraction of one JSON object from raw model output.

    Deliberately forgiving -- it strips markdown fences and scans for the first
    balanced ``{...}``.  We want the *schema validity* metric to measure whether
    the model understood the schema, not whether it wrapped the answer in
    backticks.  Constrained decoding makes this path a no-op.
    """
    if not text:
        return None, "empty output"
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if len(text.split("```")) > 1 else text
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    start = text.find("{")
    if start == -1:
        return None, "no '{' in output"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                except json.JSONDecodeError as e:
                    return None, f"json decode error: {e}"[:200]
                return (obj, "") if isinstance(obj, dict) else (None, "not an object")
    return None, "unbalanced braces"


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _norm_scalar(v: Any) -> Any:
    """Case/whitespace-insensitive comparison for free-text string fields."""
    return v.strip().lower() if isinstance(v, str) else v


def compare_fields(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, bool]:
    """Field-by-field correctness. Returns {field_name: bool} for all 9 fields."""
    pred, gold = canonicalize(pred), canonicalize(gold)
    result: dict[str, bool] = {}
    for key in FIELD_ORDER:
        if key in SET_FIELDS:
            result[key] = {_norm_scalar(s) for s in pred[key]} == {
                _norm_scalar(s) for s in gold[key]
            }
        else:
            result[key] = _norm_scalar(pred[key]) == _norm_scalar(gold[key])
    return result
