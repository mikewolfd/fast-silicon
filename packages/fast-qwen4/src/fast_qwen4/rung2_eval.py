"""Pinned Rung-2 fixture materialization and scoring (NoLiMa, MQAR, Rung-1 MTP/CoT).

Pure Python + NumPy (zero MLX imports at module import time) so `benchmark_outcomes.py`
preflight and scoring stay fast and isolated.

Upstream provenance:
- NoLiMa dataset: Hugging Face `amodaresi/NoLiMa` @ `378115b1f136b6ba78f90f78682bc55f70ec3ddd`
- NoLiMa protocol & `contains` scorer: `adobe-research/NoLiMa` @ `cb14780b249fecf2851127b2101a062c1b2c6430`
- MQAR task design: text-level multi-query associative recall adapted from `HazyResearch/zoology`
- Rung-1 `prose`, `json`, `5k_grounded`, `low_think_math` prompts: `scripts/bench_qwen4_hw_gate.py`
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from typing import Any

import numpy as np

NOLIMA_REPO_SHA = "cb14780b249fecf2851127b2101a062c1b2c6430"
NOLIMA_HF_DATASET = "amodaresi/NoLiMa"
NOLIMA_HF_REVISION = "378115b1f136b6ba78f90f78682bc55f70ec3ddd"

NOLIMA_PINNED_FILES: tuple[tuple[str, str], ...] = (
    ("LICENSE", "8638b5a5beb5e1cdf06a09512d23268358b64f646775581d8276e47329e0aa06"),
    ("needlesets/needle_set.json", "b197f5633668be11aa5855144716b3009d6246c5fb05a508c37db0d08303aa99"),
    ("haystack/rand_shuffle/rand_book_1.txt", "1f7bdc697141b888565c851e6c34dbd649aaf580280eae92199561c4f0e93dab"),
    ("haystack/rand_shuffle/rand_book_2.txt", "e77a1c8c52b31b0cb02b4b78af2e4f662ef7baaf0cfca52d84b33c710e353357"),
    ("haystack/rand_shuffle/rand_book_3.txt", "3a45fdf98871e0a0e4924037661646b6ec20ecea490e2195fbd7103582782010"),
    ("haystack/rand_shuffle/rand_book_4.txt", "9cf0ee84b8969c7a6a3b607d241af6b4f4dd4d6ab13ae8464d8cd4787ad5f618"),
    ("haystack/rand_shuffle/rand_book_5.txt", "0424d75836f692d04c07c14dad362828e89ff69c802c7021774a32ec289a62b9"),
)

DEFAULT_NOLIMA_TASK_TEMPLATE = (
    "You will answer a question based on the following book snippet:\n\n"
    "{haystack}\n\n"
    "Use the information provided in the book snippet to answer the question. "
    "Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\n"
    "Question: {question}\n\n"
    " Return only the final answer with no additional explanation or reasoning."
)

_MQAR_TEMPLATE = (
    "Read the archive log below carefully. Several tagged key-value records appear inside the text "
    "in the exact format `RECORD <KEY> = <VALUE>`.\n\n"
    "{haystack}\n\n"
    "Look up the exact VALUE for each requested KEY below. "
    "Reply with one line per key in the exact format `<KEY>: <VALUE>` and nothing else.\n"
    "Requested keys:\n"
    "{keys_block}"
)

_MQAR_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_nolima_dataset(cache_dir: str | Path | None = None) -> Path:
    """Download and SHA-256 verify pinned `amodaresi/NoLiMa` files into `<cache_dir>/nolima/`."""
    from huggingface_hub import hf_hub_download

    root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks"
    ) / "nolima"
    for rel, expected_sha in NOLIMA_PINNED_FILES:
        dst = root / rel
        if dst.is_file() and _sha256_file(dst) == expected_sha:
            continue
        src = Path(
            hf_hub_download(
                repo_id=NOLIMA_HF_DATASET,
                repo_type="dataset",
                revision=NOLIMA_HF_REVISION,
                filename=rel,
            )
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        got = _sha256_file(dst)
        if got != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {got}"
            )
    return root


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            return list(tokenizer.encode(text, allow_special=False))
        except TypeError:
            return list(tokenizer.encode(text))
    raise TypeError("Tokenizer must expose .encode(text)")


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(ids), skip_special_tokens=False))
        except TypeError:
            return str(tokenizer.decode(list(ids)))
    raise TypeError("Tokenizer must expose .decode(ids)")


def _place_needle_in_book(
    book_text: str,
    needle: str,
    tokenizer: Any,
    *,
    haystack_tokens: int,
    depth: float,
    shift: int = 0,
) -> str:
    """Newline-aligned needle placement matching `adobe-research/NoLiMa` `BookHaystack`."""
    encoded = _encode_text(tokenizer, book_text)
    if len(encoded) < haystack_tokens + shift + 8:
        repeats = ((haystack_tokens + shift + 8) // max(1, len(encoded))) + 2
        encoded = _encode_text(tokenizer, (book_text + "\n") * repeats)

    tok_strs = [_decode_ids(tokenizer, [tid]) for tid in encoded]
    valid_pos = [0] + [i for i, s in enumerate(tok_strs) if "\n" in s]
    valid_arr = np.asarray(valid_pos, dtype=np.int64)

    clamped_depth = min(max(float(depth), 0.0), 1.0)
    delta = (valid_arr - int(shift)) / float(haystack_tokens + 1) - clamped_depth
    delta = np.where(delta < 0.0, np.inf, delta)
    if not np.any(np.isfinite(delta)):
        closest_idx = int(len(valid_arr) - 1)
    else:
        closest_idx = int(np.argmin(delta))
    anchor = int(valid_arr[closest_idx])
    start_pos = max(0, anchor - int(round(haystack_tokens * clamped_depth)))
    end_pos = min(len(encoded), start_pos + haystack_tokens)
    if end_pos - start_pos < haystack_tokens:
        start_pos = max(0, end_pos - haystack_tokens)
    anchor = min(max(anchor, start_pos), end_pos - 1)

    pre_haystack = _decode_ids(tokenizer, encoded[start_pos : anchor + 1])
    nl = pre_haystack.rfind("\n")
    if nl >= 0:
        pre_haystack = pre_haystack[:nl]
    post_haystack = _decode_ids(tokenizer, encoded[anchor + 1 : end_pos])
    return f"{pre_haystack} {needle}\n{post_haystack}"


def build_nolima_case(
    case: Mapping[str, Any],
    tokenizer: Any,
    *,
    cache_dir: str | Path,
) -> dict[str, Any]:
    """Materialize one official NoLiMa prompt targeting exact `target_context_tokens`."""
    nolima_dir = Path(cache_dir).expanduser() / "nolima"
    needle_set = json.loads(
        (nolima_dir / "needlesets" / "needle_set.json").read_text(encoding="utf-8")
    )
    exp = next((e for e in needle_set if e["id"] == case["needle_id"]), None)
    if exp is None:
        raise ValueError(f"Unknown NoLiMa needle_id={case['needle_id']!r}")
    test_entry = exp["tests"][case["test_id"]]
    q_template = exp["questions"][case["question_type"]]
    needle_template = str(exp["needle"])
    task_template = str(exp.get("task_template") or DEFAULT_NOLIMA_TASK_TEMPLATE)

    full_needle = needle_template
    full_question = q_template
    for idx, arg in enumerate(test_entry["input_args"], 1):
        ph = "{" + str(idx) + "}"
        if ph in full_question:
            full_question = full_question.replace(ph, arg)
        if ph in full_needle:
            full_needle = full_needle.replace(ph, arg)

    rng = np.random.default_rng(int(case["seed"]))
    selected_char: str | None = None
    if "{CHAR}" in full_needle or "{CHAR}" in full_question:
        char_set = list(exp["character_set"])
        selected_char = str(char_set[int(rng.integers(0, len(char_set)))])
        full_needle = full_needle.replace("{CHAR}", selected_char)
        full_question = full_question.replace("{CHAR}", selected_char)

    gold_answers = (
        [selected_char]
        if selected_char is not None
        else list(test_entry.get("gold_answers") or [])
    )

    book_rel = str(case.get("book") or "haystack/rand_shuffle/rand_book_1.txt")
    book_text = (nolima_dir / book_rel).read_text(encoding="utf-8")
    target_tokens = int(case["target_context_tokens"])

    # Measure template + needle + question overhead so total prompt hits target_context_tokens.
    shell = task_template.format(haystack="", question=full_question)
    overhead = len(_encode_text(tokenizer, shell)) + len(_encode_text(tokenizer, full_needle)) + 4
    haystack_budget = max(32, target_tokens - overhead)

    haystack_text = _place_needle_in_book(
        book_text,
        full_needle,
        tokenizer,
        haystack_tokens=haystack_budget,
        depth=float(case["depth"]),
        shift=int(case.get("shift", 0)),
    )
    prompt = task_template.format(haystack=haystack_text, question=full_question)
    actual_tokens = len(_encode_text(tokenizer, prompt))

    return {
        **dict(case),
        "prompt": prompt,
        "gold_answers": gold_answers,
        "selected_character": selected_char,
        "actual_input_tokens": actual_tokens,
    }


def _rand_code(rng: random.Random, prefix: str, n_chars: int = 6) -> str:
    return f"{prefix}-" + "".join(rng.choice(_MQAR_ALPHA) for _ in range(n_chars))


def build_mqar_case(
    case: Mapping[str, Any],
    tokenizer: Any,
    *,
    cache_dir: str | Path,
) -> dict[str, Any]:
    """Materialize one deterministic text-MQAR prompt targeting exact `target_context_tokens`."""
    nolima_dir = Path(cache_dir).expanduser() / "nolima"
    book_rel = str(case.get("book") or "haystack/rand_shuffle/rand_book_1.txt")
    book_text = (nolima_dir / book_rel).read_text(encoding="utf-8")

    rng = random.Random(int(case["seed"]))
    num_pairs = int(case.get("num_pairs", 16))
    num_queries = int(case.get("num_queries", 4))
    target_tokens = int(case["target_context_tokens"])

    seen_keys: set[str] = set()
    seen_vals: set[str] = set()
    pairs: list[tuple[str, str]] = []
    while len(pairs) < num_pairs:
        k = _rand_code(rng, "KEY", 5)
        v = _rand_code(rng, "VAL", 6)
        if k not in seen_keys and v not in seen_vals:
            seen_keys.add(k)
            seen_vals.add(v)
            pairs.append((k, v))

    # Pick stratified query indices spanning early, mid, and late positions in the context.
    if num_queries >= num_pairs:
        q_indices = list(range(num_pairs))
    else:
        q_indices = sorted(
            {
                int(round(i * (num_pairs - 1) / max(1, num_queries - 1)))
                for i in range(num_queries)
            }
        )
    query_pairs = [pairs[i] for i in q_indices]
    keys_block = "\n".join(f"- {k}" for k, _ in query_pairs)
    record_lines = [f"RECORD {k} = {v}" for k, v in pairs]

    shell = _MQAR_TEMPLATE.format(haystack="", keys_block=keys_block)
    overhead = (
        len(_encode_text(tokenizer, shell))
        + sum(len(_encode_text(tokenizer, line + "\n")) for line in record_lines)
        + 8
    )
    filler_budget = max(32, target_tokens - overhead)

    encoded = _encode_text(tokenizer, book_text)
    shift = int(case.get("shift", 0))
    if len(encoded) < filler_budget + shift + 8:
        repeats = ((filler_budget + shift + 8) // max(1, len(encoded))) + 2
        encoded = _encode_text(tokenizer, (book_text + "\n") * repeats)

    slice_ids = encoded[shift : shift + filler_budget]
    n_slots = len(record_lines)
    chunks: list[str] = []
    seg_len = max(1, len(slice_ids) // (n_slots + 1))
    cursor = 0
    for rec_line in record_lines:
        nxt = min(len(slice_ids), cursor + seg_len)
        chunks.append(_decode_ids(tokenizer, slice_ids[cursor:nxt]))
        chunks.append(f"\n{rec_line}\n")
        cursor = nxt
    if cursor < len(slice_ids):
        chunks.append(_decode_ids(tokenizer, slice_ids[cursor:]))

    prompt = _MQAR_TEMPLATE.format(haystack="".join(chunks), keys_block=keys_block)
    actual_tokens = len(_encode_text(tokenizer, prompt))

    return {
        **dict(case),
        "prompt": prompt,
        "expected_pairs": [[k, v] for k, v in query_pairs],
        "actual_input_tokens": actual_tokens,
    }


def build_hw_gate_5k_grounded_prompt(tokenizer: Any, *, target_tokens: int = 5000) -> str:
    """Reproduce the deterministic Rung-1 `5k_grounded` lighthouse archive prompt."""
    header = "The permit for the lighthouse restoration has archive code ORCHID-271.\n"
    body = "".join(
        f"Log entry {i}: the keeper checked the wind, the tide, and the lamp.\n"
        for i in range(600)
    )
    suffix = "\nWhat was the archive code for the lighthouse restoration? Give only the code."
    suffix_ids = _encode_text(tokenizer, suffix)
    passage_ids = _encode_text(tokenizer, header + body)
    keep = max(32, int(target_tokens) - len(suffix_ids))
    return _decode_ids(tokenizer, passage_ids[:keep]) + suffix


def materialize_qwen4_case(
    case: Mapping[str, Any],
    tokenizer: Any,
    *,
    cache_dir: str | Path,
) -> dict[str, Any]:
    """Return a materialized case dict with concrete `"prompt"` and gold labels."""
    builder = case.get("builder")
    if not builder:
        return dict(case)
    if builder == "nolima":
        return build_nolima_case(case, tokenizer, cache_dir=cache_dir)
    if builder == "mqar":
        return build_mqar_case(case, tokenizer, cache_dir=cache_dir)
    if builder == "hw_gate_5k_grounded":
        prompt = build_hw_gate_5k_grounded_prompt(
            tokenizer,
            target_tokens=int(case.get("target_context_tokens", 5000)),
        )
        return {
            **dict(case),
            "prompt": prompt,
            "actual_input_tokens": len(_encode_text(tokenizer, prompt)),
        }
    raise ValueError(f"Unsupported Qwen4 Rung-2 case builder: {builder!r}")


def score_nolima_response(
    response: str,
    gold_answers: Sequence[str],
    *,
    metric: str = "contains",
) -> float:
    """Official `adobe-research/NoLiMa` response evaluator (`contains` / `EM` / `lastline_*`)."""
    if not gold_answers:
        return 0.0
    if metric == "EM":
        return float(response.strip() in gold_answers)
    if metric == "contains":
        return float(any(ans in response for ans in gold_answers))
    if metric == "lastline_EM":
        return float(response.strip().split("\n")[-1] in gold_answers)
    if metric == "lastline_contains":
        last = response.strip().split("\n")[-1]
        return float(any(ans in last for ans in gold_answers))
    raise ValueError(f"Unsupported NoLiMa metric: {metric!r}")


_NOLIMA_NON_CHARACTER_PHRASES = frozenset({
    "kiasma",
    "kiasma museum",
    "helsinki",
    "finland",
    "the european central bank",
    "european central bank",
    "frankfurt",
    "germany",
    "witbank",
    "south africa",
    "museum",
    "africa",
    "city",
    "country",
})

_NOLIMA_NON_CHARACTER_SUBSTRINGS = (
    "museum",
    "central bank",
    "witbank",
    "helsinki",
    "frankfurt",
    "south africa",
    "university",
    "institute",
    "station",
    "airport",
)


def score_nolima_strict(
    response: str,
    gold_answers: Sequence[str],
) -> dict[str, Any]:
    """Audit a NoLiMa completion for primary-entity match and distractor-quote `contains` leaks.

    Preserves official substring semantics via `contains` while flagging completions that
    assert a wrong primary character and only mention the gold answer inside a quoted needle.
    """
    if not gold_answers:
        return {"contains": 0.0, "strict": 0.0, "quote_leak_fp": False, "primary_entity": None}

    resp = (response or "").strip()
    contains_ok = any(ans in resp for ans in gold_answers)
    if not resp:
        return {"contains": 0.0, "strict": 0.0, "quote_leak_fp": False, "primary_entity": None}

    if len(resp.split()) <= 5:
        return {
            "contains": float(contains_ok),
            "strict": float(contains_ok),
            "quote_leak_fp": False,
            "primary_entity": resp.strip("*. \n"),
        }

    resp_no_notes = re.split(r"\n\s*\*?Note:", resp, maxsplit=1)[0]
    resp_no_quotes = re.sub(r'"[^"]*"', '""', resp_no_notes)

    bold_hits = [
        m.strip(" .,:;\"'")
        for m in re.findall(r"\*\*([^*]{2,48})\*\*", resp_no_quotes)
    ]
    char_bolds = [
        b
        for b in bold_hits
        if b.lower() not in _NOLIMA_NON_CHARACTER_PHRASES
        and len(b.split()) <= 3
        and not any(tok in b.lower() for tok in _NOLIMA_NON_CHARACTER_SUBSTRINGS)
    ]

    primary_entity: str | None = None
    if char_bolds:
        primary_entity = char_bolds[0]
    else:
        match = re.search(
            r"(?:the character(?: who [^,.\n]{0,60}? is)?|answer is)\s+\*{0,2}([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\*{0,2}",
            resp_no_quotes,
        )
        if match:
            primary_entity = match.group(1).strip()

    if primary_entity is not None:
        strict_ok = any(ans.lower() in primary_entity.lower() for ans in gold_answers)
    else:
        strict_ok = any(ans in resp_no_notes for ans in gold_answers)
        if strict_ok:
            primary_entity = next((ans for ans in gold_answers if ans in resp_no_notes), None)

    return {
        "contains": float(contains_ok),
        "strict": float(strict_ok),
        "quote_leak_fp": bool(contains_ok and not strict_ok),
        "primary_entity": primary_entity,
    }


def audit_nolima_outputs(
    cases: Sequence[Mapping[str, Any]],
    outputs: Sequence[str],
) -> dict[str, Any]:
    """Companion primary-entity audit summary for NoLiMa items in `score_qwen4_gdn_suite`."""
    per_item: list[dict[str, Any]] = []
    contains_n = 0
    strict_n = 0
    quote_leaks = 0
    for case, out in zip(cases, outputs):
        if str(case.get("task") or case.get("builder") or "nolima").lower() != "nolima":
            continue
        res = score_nolima_strict(str(out), list(case.get("gold_answers") or ()))
        res["id"] = case.get("id")
        per_item.append(res)
        contains_n += int(res["contains"])
        strict_n += int(res["strict"])
        quote_leaks += int(res["quote_leak_fp"])
    n = len(per_item)
    return {
        "n_nolima": n,
        "contains_n": contains_n,
        "contains_rate": round(contains_n / float(max(1, n)), 6),
        "strict_n": strict_n,
        "strict_rate": round(strict_n / float(max(1, n)), 6),
        "false_positive_quote_count": quote_leaks,
        "per_item": per_item,
    }


def score_mqar_response(
    response: str,
    expected_pairs: Sequence[Sequence[str]],
) -> float:
    """Score exact per-key associative recall fraction in `[0.0, 1.0]`."""
    if not expected_pairs:
        return 0.0
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    hits = 0
    for key, val in expected_pairs:
        # Match either a line binding `key` to `val`, or fallback exact `val` when unambiguous.
        key_lines = [ln for ln in lines if key in ln]
        if key_lines:
            if any(val in ln for ln in key_lines):
                hits += 1
        elif val in response:
            hits += 1
    return float(hits) / float(len(expected_pairs))


def score_qwen4_gdn_suite(
    cases: Sequence[Mapping[str, Any]],
    outputs: Sequence[str],
) -> dict[str, Any]:
    """Score materialized NoLiMa + MQAR cases and return per-suite x per-length breakdowns."""
    if len(cases) != len(outputs):
        raise ValueError(f"cases ({len(cases)}) and outputs ({len(outputs)}) length mismatch")

    per_item_valid: list[bool] = []
    per_item_scores: list[float] = []
    buckets: dict[str, list[float]] = {}

    for case, out in zip(cases, outputs):
        task = str(case.get("task") or case.get("builder") or "nolima").lower()
        target_len = int(case.get("target_context_tokens", 0) or 0)
        bucket_key = f"{task}_{target_len}"
        valid = bool(str(out).strip())
        if task == "nolima":
            score = score_nolima_response(
                str(out),
                list(case.get("gold_answers") or ()),
                metric=str(case.get("metric") or "contains"),
            )
        elif task == "mqar":
            score = score_mqar_response(
                str(out),
                list(case.get("expected_pairs") or ()),
            )
        else:
            raise ValueError(f"Unsupported GDN evaluation task: {task!r}")
        per_item_valid.append(valid)
        per_item_scores.append(score)
        buckets.setdefault(bucket_key, []).append(score)

    breakdown = {
        key: {
            "n_items": len(vals),
            "mean_score": round(float(sum(vals)) / float(max(1, len(vals))), 6),
        }
        for key, vals in sorted(buckets.items())
    }
    nolima_audit = audit_nolima_outputs(cases, outputs)
    return {
        "per_item_valid": per_item_valid,
        "per_item_scores": per_item_scores,
        "breakdown_by_suite_length": breakdown,
        "nolima_strict_audit": nolima_audit,
    }


def evaluate_gdn_retention(
    fp32_breakdown: Mapping[str, Mapping[str, Any]],
    candidate_breakdown: Mapping[str, Mapping[str, Any]],
    *,
    min_retention: float = 0.98,
) -> dict[str, Any]:
    """Verify each suite x length independently retains >= `min_retention` of a nonzero FP32 baseline."""
    cells: dict[str, dict[str, Any]] = {}
    failed_cells: list[str] = []
    for key, ref in sorted(fp32_breakdown.items()):
        ref_score = float(ref.get("mean_score", 0.0))
        cand_score = float((candidate_breakdown.get(key) or {}).get("mean_score", 0.0))
        if ref_score <= 0.0:
            cells[key] = {
                "fp32_score": ref_score,
                "candidate_score": cand_score,
                "retention": None,
                "passed": False,
                "reason": "zero FP32 baseline denominator",
            }
            failed_cells.append(f"{key}: zero FP32 denominator")
            continue
        retention = cand_score / ref_score
        ok = retention >= float(min_retention)
        cells[key] = {
            "fp32_score": round(ref_score, 6),
            "candidate_score": round(cand_score, 6),
            "retention": round(retention, 6),
            "passed": ok,
        }
        if not ok:
            failed_cells.append(f"{key}: retention {retention:.4f} < {min_retention:.2f}")
    return {
        "passed": len(failed_cells) == 0 and len(cells) > 0,
        "min_retention": float(min_retention),
        "cells": cells,
        "failed_cells": failed_cells,
    }


def build_default_rung2_manifest() -> dict[str, Any]:
    """Build the canonical `configs/qwen4-rung2-inputs.json` manifest (zero workstation paths)."""
    nolima_assets = [
        {
            "path": f"{{cache_dir}}/nolima/{rel}",
            "sha256": sha,
            "source_repo": NOLIMA_HF_DATASET,
            "source_revision": NOLIMA_HF_REVISION,
        }
        for rel, sha in NOLIMA_PINNED_FILES
        if rel != "LICENSE"
    ]

    # 10 NoLiMa needle families + pinned representative test IDs
    nolima_families = [
        ("0401", "T17_C02", "onehop"),
        ("0401Inv", "T15_C02", "onehop"),
        ("0402", "T01_C02", "onehop"),
        ("0402Inv", "T04_C02", "onehop"),
        ("0405", "T01_C02", "onehop"),
        ("0405Inv", "T04_C02", "onehop"),
        ("0408", "T01_C02", "onehop"),
        ("0408Inv", "T04_C02", "onehop"),
        ("0409", "T09_C02", "onehop"),
        ("0409Inv", "T10_C02", "onehop"),
    ]
    depths = [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.20, 0.60, 0.80]
    gdn_cases: list[dict[str, Any]] = []

    # Short dense control (512 tokens -> below QSA 2,048 sparse threshold)
    for idx in range(4):
        nid, tid, qtype = nolima_families[idx]
        gdn_cases.append(
            {
                "id": f"nolima_512_{idx:02d}_{nid}",
                "task": "nolima",
                "builder": "nolima",
                "needle_id": nid,
                "test_id": tid,
                "question_type": qtype,
                "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                "depth": depths[idx],
                "shift": idx * 97,
                "seed": 4100 + idx,
                "target_context_tokens": 512,
                "max_tokens": 32,
                "metric": "contains",
            }
        )
    # 8,192 and 16,384 actual input tokens across all 10 NoLiMa needle families
    for length, seed_base in ((8192, 8100), (16384, 16100)):
        for idx, (nid, tid, qtype) in enumerate(nolima_families):
            gdn_cases.append(
                {
                    "id": f"nolima_{length}_{idx:02d}_{nid}",
                    "task": "nolima",
                    "builder": "nolima",
                    "needle_id": nid,
                    "test_id": tid,
                    "question_type": qtype,
                    "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                    "depth": depths[idx],
                    "shift": idx * 131,
                    "seed": seed_base + idx,
                    "target_context_tokens": length,
                    "max_tokens": 32,
                    "metric": "contains",
                }
            )

    # MQAR short dense control (512 tokens) + 8,192 + 16,384 actual input tokens
    for idx in range(2):
        gdn_cases.append(
            {
                "id": f"mqar_512_{idx:02d}",
                "task": "mqar",
                "builder": "mqar",
                "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                "shift": idx * 89,
                "seed": 5100 + idx,
                "num_pairs": 8,
                "num_queries": 4,
                "target_context_tokens": 512,
                "max_tokens": 96,
            }
        )
    for length, seed_base in ((8192, 8500), (16384, 16500)):
        for idx in range(6):
            gdn_cases.append(
                {
                    "id": f"mqar_{length}_{idx:02d}",
                    "task": "mqar",
                    "builder": "mqar",
                    "book": f"haystack/rand_shuffle/rand_book_{(idx % 5) + 1}.txt",
                    "shift": idx * 173,
                    "seed": seed_base + idx,
                    "num_pairs": 16,
                    "num_queries": 4,
                    "target_context_tokens": length,
                    "max_tokens": 96,
                }
            )

    rung1_json_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "rank": {"type": "integer"},
            "active": {"type": "boolean"},
        },
        "required": ["name", "rank", "active"],
        "additionalProperties": False,
    }

    mtp_cases = [
        {
            "id": "rung1_prose",
            "category": "prose",
            "modes": ["b1", "batch"],
            "prompt": "Write a short story about a retired lighthouse keeper who receives a letter from the future.",
            "max_tokens": 128,
        },
        {
            "id": "rung1_json_strict",
            "category": "json",
            "modes": ["b1", "batch"],
            "prompt": 'Return JSON only with keys "name", "rank", and "active". Name is Ada, rank is 3, and active is true.',
            "json_schema": rung1_json_schema,
            "max_tokens": 128,
        },
        {
            "id": "rung1_5k_grounded",
            "category": "5k_grounded",
            "modes": ["b1", "batch"],
            "builder": "hw_gate_5k_grounded",
            "target_context_tokens": 5000,
            "expected_substring": "ORCHID-271",
            "max_tokens": 128,
        },
        {
            "id": "batch_slot_04",
            "category": "prose",
            "modes": ["batch"],
            "prompt": "Summarize three differences between hydraulic and pneumatic actuators in concise bullet points.",
            "max_tokens": 128,
        },
        {
            "id": "batch_slot_05",
            "category": "prose",
            "modes": ["batch"],
            "prompt": "Explain why lunar eclipses only occur during a full moon in two clear paragraphs.",
            "max_tokens": 128,
        },
        {
            "id": "batch_slot_06",
            "category": "prose",
            "modes": ["batch"],
            "prompt": "Describe how B-trees keep disk reads bounded during indexed database lookups.",
            "max_tokens": 128,
        },
        {
            "id": "batch_slot_07",
            "category": "prose",
            "modes": ["batch"],
            "prompt": "Draft a brief status update about migrating a PostgreSQL read replica with zero downtime.",
            "max_tokens": 128,
        },
        {
            "id": "batch_slot_08",
            "category": "prose",
            "modes": ["batch"],
            "prompt": "List four practical checks before deploying a firmware update to field sensors.",
            "max_tokens": 128,
        },
    ]

    cot_cases = [
        {
            "id": "rung1_low_think_math",
            "prompt": "Find the smallest positive integer divisible by 12, 18, and 30. Explain briefly.",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "180",
        },
        {
            "id": "cot_arithmetic_02",
            "prompt": "A train travels 180 miles in 3 hours and then 150 miles in 2 hours. What is its average speed for the whole trip in miles per hour? Give the final number.",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "66",
        },
        {
            "id": "cot_combinatorics_03",
            "prompt": "How many distinct ways can 5 different books be arranged in a row on a shelf? Show the result.",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "120",
        },
        {
            "id": "cot_algebra_04",
            "prompt": "Solve for x: 3x + 7 = 5x - 11. State the value of x.",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "9",
        },
        {
            "id": "cot_number_theory_05",
            "prompt": "What is the greatest common divisor of 84 and 126? Explain briefly.",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "42",
        },
        {
            "id": "cot_geometry_06",
            "prompt": "A right triangle has legs of length 9 and 12. What is the length of its hypotenuse?",
            "reasoning_effort": "low",
            "thinking_budget_tokens": 512,
            "answer_max_tokens": 256,
            "expected_substring": "15",
        },
    ]

    return {
        "version": 1,
        "provenance": {
            "rung1_prompts_source": "scripts/bench_qwen4_hw_gate.py",
            "nolima_repo": "https://github.com/adobe-research/NoLiMa",
            "nolima_repo_sha": NOLIMA_REPO_SHA,
            "nolima_dataset": NOLIMA_HF_DATASET,
            "nolima_dataset_revision": NOLIMA_HF_REVISION,
            "mqar_design": "Text-level multi-query associative recall adapted from HazyResearch/zoology",
        },
        "suites": {
            "mtp": {
                "description": "Rung-1 prose, strict JSON, and 5K grounded B=1 MTP parity/speed + 8-slot B=2/B=8 bypass cases.",
                "assets": [],
                "cases": mtp_cases,
            },
            "gdn": {
                "description": "8K/16K NoLiMa + MQAR long-context retrieval crossing QSA's 2,048 sparse threshold, plus 512-token dense controls.",
                "assets": nolima_assets,
                "scorer": {
                    "module": "fast_qwen4.rung2_eval",
                    "entrypoint": "score_qwen4_gdn_suite",
                    "revision": NOLIMA_REPO_SHA,
                },
                "cases": gdn_cases,
            },
            "cot": {
                "description": "Thinking-mode CoT Token Inflation Ratio benchmark (sum candidate thinking tokens / sum reference <= 1.05).",
                "denominator_policy": {
                    "primary": "fp32_gdn",
                    "secondary_optional": "oQ6e_checkpoint",
                },
                "assets": [],
                "cases": cot_cases,
            },
        },
    }


__all__ = [
    "DEFAULT_NOLIMA_TASK_TEMPLATE",
    "NOLIMA_HF_DATASET",
    "NOLIMA_HF_REVISION",
    "NOLIMA_PINNED_FILES",
    "NOLIMA_REPO_SHA",
    "audit_nolima_outputs",
    "build_default_rung2_manifest",
    "build_hw_gate_5k_grounded_prompt",
    "build_mqar_case",
    "build_nolima_case",
    "evaluate_gdn_retention",
    "materialize_qwen4_case",
    "score_mqar_response",
    "score_nolima_response",
    "score_nolima_strict",
    "score_qwen4_gdn_suite",
    "stage_nolima_dataset",
]
