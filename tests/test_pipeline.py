"""Tests for the extraction pipeline's invariants.

Runs with pytest, or standalone:

    pytest tests/ -v
    python tests/test_pipeline.py

Tests that need generated data or optional dependencies skip cleanly rather
than fail, so a fresh clone can run the suite before `generate_data.py`.
"""

from __future__ import annotations

import glob
import json
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
DATA = os.path.join(os.path.dirname(SRC), "data")

from jobschema import (  # noqa: E402
    EMPLOYMENT_TYPES,
    FIELD_ORDER,
    build_messages,
    canonicalize,
    compare_fields,
    parse_json,
    to_json,
    validate,
)


class Skip(Exception):
    """Raised to skip a test when its prerequisites are absent."""


def _load_split(name: str) -> list[dict]:
    path = os.path.join(DATA, f"{name}.jsonl")
    if not os.path.exists(path):
        raise Skip(f"{path} not found -- run src/generate_data.py first")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _score_fn():
    """Import evaluate.score lazily.

    evaluate.py imports constrained_decode, which imports torch at module
    level -- so on a clone without torch installed these tests should skip
    rather than error.
    """
    try:
        from evaluate import score
    except ImportError as e:  # pragma: no cover
        raise Skip(f"evaluate.py dependencies unavailable ({e})")
    return score


def _gold(label_overrides: dict | None = None) -> dict:
    """A minimal schema-valid record, optionally patched."""
    base = {
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Austin, TX",
        "salary_min": 100000,
        "salary_max": 150000,
        "remote_type": "remote",
        "employment_type": "full_time",
        "required_skills": ["Python", "AWS"],
        "years_experience": 5,
    }
    base.update(label_overrides or {})
    return base


# ---------------------------------------------------------------------------
# canonicalize
# ---------------------------------------------------------------------------


def test_canonicalize_coerces_numeric_strings_and_floats():
    """A model emitting 120000.0 or "120000" should not be marked wrong."""
    out = canonicalize(_gold({"salary_min": "120000", "salary_max": 150000.0}))
    assert out["salary_min"] == 120000, out["salary_min"]
    assert out["salary_max"] == 150000, out["salary_max"]
    assert isinstance(out["salary_max"], int)


def test_canonicalize_rejects_illegal_enum_values():
    """'full-time' (hyphen) is not in the enum and must become null."""
    out = canonicalize(_gold({"employment_type": "full-time", "remote_type": "WFH"}))
    assert out["employment_type"] is None
    assert out["remote_type"] is None


def test_canonicalize_enforces_key_order():
    shuffled = dict(reversed(list(_gold().items())))
    assert list(canonicalize(shuffled)) == FIELD_ORDER


def test_canonicalize_booleans_are_not_integers():
    """bool is an int subclass in Python -- guard against True becoming 1."""
    assert canonicalize(_gold({"years_experience": True}))["years_experience"] is None


# ---------------------------------------------------------------------------
# parse_json
# ---------------------------------------------------------------------------


def test_parse_json_strips_markdown_fences():
    obj, err = parse_json('```json\n{"title": "X"}\n```')
    assert obj == {"title": "X"}, (obj, err)


def test_parse_json_ignores_prose_preamble():
    obj, _ = parse_json('Sure! Here is the JSON:\n{"title": "X"}')
    assert obj == {"title": "X"}


def test_parse_json_handles_braces_inside_strings():
    obj, _ = parse_json('{"title": "Dev {not a brace}", "company": "A"}')
    assert obj["title"] == "Dev {not a brace}"


def test_parse_json_reports_failure_instead_of_raising():
    obj, err = parse_json("I cannot help with that.")
    assert obj is None and err


# ---------------------------------------------------------------------------
# compare_fields
# ---------------------------------------------------------------------------


def test_required_skills_compare_as_a_set():
    a = _gold({"required_skills": ["Python", "AWS"]})
    b = _gold({"required_skills": ["AWS", "Python"]})
    assert compare_fields(a, b)["required_skills"] is True


def test_string_comparison_ignores_case_and_whitespace():
    a = _gold({"company": "  acme  "})
    assert compare_fields(a, _gold())["company"] is True


def test_missing_skill_fails_the_whole_field():
    a = _gold({"required_skills": ["Python"]})
    assert compare_fields(a, _gold())["required_skills"] is False


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def test_unparseable_output_scores_zero_not_skipped():
    """A refusal must not be rewarded by being excluded from the denominator."""
    score = _score_fn()

    gold = [_gold(), _gold()]
    results = [
        {"valid": True, "canon": _gold(), "error": "", "raw": ""},
        {"valid": False, "canon": None, "error": "no '{'", "raw": "sorry"},
    ]
    m = score(results, gold)
    assert m["exact_match_rate"] == 0.5
    assert m["field_accuracy"] == 0.5  # 9 of 18 field decisions correct
    assert m["schema_validity_rate"] == 0.5


def test_field_accuracy_is_the_micro_average_of_per_field():
    score = _score_fn()

    gold = [_gold(), _gold()]
    results = [
        {"valid": True, "canon": _gold(), "error": "", "raw": ""},
        {"valid": True, "canon": _gold({"years_experience": 99}), "error": "", "raw": ""},
    ]
    m = score(results, gold)
    mean_per_field = sum(m["per_field"].values()) / len(FIELD_ORDER)
    assert abs(m["field_accuracy"] - mean_per_field) < 1e-9


def test_schema_invalid_but_parseable_still_scores_fields():
    """Invalid != unscorable. A bad enum costs one field, not all nine."""
    score = _score_fn()

    bad = _gold({"remote_type": "WFH"})  # canonicalizes to None -> 1 field wrong
    m = score([{"valid": False, "canon": canonicalize(bad), "error": "e", "raw": ""}], [_gold()])
    assert m["schema_validity_rate"] == 0.0
    assert abs(m["field_accuracy"] - 8 / 9) < 1e-9


# ---------------------------------------------------------------------------
# prompt consistency  (the most common cause of a fine-tune scoring worse)
# ---------------------------------------------------------------------------


def test_prompt_is_deterministic_for_the_same_posting():
    posting = "Backend Engineer at Acme. Python, AWS. $100k-$150k."
    assert build_messages(posting) == build_messages(posting)


def test_prompt_has_system_then_user_and_embeds_the_posting():
    msgs = build_messages("MARKER-TEXT-123")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "MARKER-TEXT-123" in msgs[1]["content"]


def test_system_prompt_lists_every_schema_field_and_enum():
    """The contract must not drift from the schema."""
    sys_prompt = build_messages("x")[0]["content"]
    for field in FIELD_ORDER:
        assert field in sys_prompt, f"{field} missing from SYSTEM_PROMPT"
    for value in EMPLOYMENT_TYPES:
        assert value in sys_prompt, f"{value} missing from SYSTEM_PROMPT"


# ---------------------------------------------------------------------------
# generated data invariants
# ---------------------------------------------------------------------------


def test_every_gold_label_is_schema_valid():
    total = bad = 0
    for split in ("train", "val", "test"):
        for row in _load_split(split):
            total += 1
            ok, err = validate(row["label"])
            if not ok:
                bad += 1
                print(f"  invalid label id={row['id']}: {err}")
    assert total > 0
    assert bad == 0, f"{bad}/{total} gold labels are schema-invalid"


def test_no_posting_text_appears_in_two_splits():
    """Duplicate postings across splits are train/test leakage."""
    seen: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for row in _load_split(split):
            prior = seen.get(row["posting"])
            assert prior is None, f"posting in both {prior} and {split} (id={row['id']})"
            seen[row["posting"]] = split


def test_ids_are_unique_across_splits():
    ids: set[int] = set()
    for split in ("train", "val", "test"):
        for row in _load_split(split):
            assert row["id"] not in ids, f"duplicate id {row['id']}"
            ids.add(row["id"])


def test_dataset_has_null_coverage_in_every_nullable_field():
    """If a field is never null, the model never learns to emit null."""
    rows = [r for s in ("train", "val", "test") for r in _load_split(s)]
    for field in FIELD_ORDER:
        if field in ("title", "required_skills"):
            continue  # non-nullable / list
        nulls = sum(1 for r in rows if r["label"][field] is None)
        assert nulls > 0, f"{field} is never null -- model cannot learn to omit it"


def test_gold_labels_match_the_constrained_decoding_grammar():
    """The training targets and the decoder's FSM must accept the same language.

    If this fails, constrained decoding cannot reproduce what the model was
    trained to emit, and the two configs are not comparable.
    """
    try:
        import re

        from outlines_core import json_schema as jsc

        from jobschema import JOB_SCHEMA
    except ImportError as e:  # pragma: no cover
        raise Skip(f"outlines_core not installed ({e})")

    rx = re.compile("^" + jsc.build_regex_from_schema(json.dumps(JOB_SCHEMA)) + r"$")
    total = bad = 0
    for split in ("train", "val", "test"):
        for row in _load_split(split):
            total += 1
            if not rx.match(to_json(row["label"])):
                bad += 1
    assert total > 0
    assert bad == 0, f"{bad}/{total} gold strings rejected by the decoder grammar"


# ---------------------------------------------------------------------------
# standalone runner (so the suite works without pytest installed)
# ---------------------------------------------------------------------------


def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = skipped = failed = 0
    for name, fn in tests:
        try:
            fn()
        except Skip as e:
            print(f"SKIP  {name}\n        {e}")
            skipped += 1
        except AssertionError as e:
            print(f"FAIL  {name}\n        {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name}\n        {type(e).__name__}: {e}")
            failed += 1
        else:
            print(f"ok    {name}")
            passed += 1
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed "
          f"({len(tests)} total)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
