"""Synthetic score comparisons and profile identity checks."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
from random import Random
from struct import pack
from typing import Any

from .calibration import CalibrationProfile


def behaviour_digest(vectors: Sequence[Sequence[float]]) -> str:
    """Hash fixed-order IEEE-754 scores, including exact changes such as signed zero."""
    digest = sha256()
    for vector in vectors:
        for score in vector:
            digest.update(pack(">d", score))
    return digest.hexdigest()


@dataclass(frozen=True)
class ScoreObservation:
    scores: tuple[float, ...]
    fingerprint: dict[str, Any] | None
    token_counts: tuple[int, ...]


def judge_observations(scorer, cases, profile, *, single=False) -> list[ScoreObservation]:
    if single:
        rows = [scorer.decide_ragtruth_faithfulness([case], profile=profile)[0] for case in cases]
    else:
        rows = scorer.decide_ragtruth_faithfulness(cases, profile=profile)
    return [ScoreObservation((row.score,), row.fingerprint, (row.token_count or 0,)) for row in rows]


def reward_observations(scorer, cases, *, single=False) -> list[ScoreObservation]:
    if single:
        rows = [scorer.score_best_of_k([(case["prompt"], list(reversed(case["candidates"])))])[0]
                for case in cases]
        return [ScoreObservation(row.scores[::-1], row.fingerprint, row.token_counts[::-1]) for row in rows]
    return [ScoreObservation(row.scores, row.fingerprint, row.token_counts) for row in scorer.score_best_of_k(cases)]


def shuffled_observations(cases, observe) -> list[ScoreObservation]:
    order = list(range(len(cases)))
    Random(2411).shuffle(order)
    rows = observe([cases[i] for i in order], single=True)
    return [row for _, row in sorted(zip(order, rows, strict=True))]


def compare_observations(
    profile: CalibrationProfile, ids: Sequence[str], grouped: Sequence[ScoreObservation],
    shuffled: Sequence[ScoreObservation], reference: Sequence[Sequence[float]], *, preference: bool,
) -> dict[str, Any]:
    if len(ids) < 32 or len(set(ids)) != len(ids) or len(ids) != len(reference):
        raise ValueError("The behavior check requires at least 32 distinct synthetic decisions matching reference.")
    actual = [row.scores for row in grouped]
    repeat = [row.scores for row in shuffled]
    observed_digest = behaviour_digest(actual)
    reference_digest = behaviour_digest(reference)
    same_run = observed_digest == behaviour_digest(repeat)
    valid_reference = profile.behaviour_digest in (None, reference_digest)
    band = profile.lead_noise_band if preference else profile.noise_band
    numeric_profile = replace(profile, fingerprint=None, verified_on=None, behaviour_digest=None)
    max_difference = 0.0
    max_raw_difference = 0.0
    changed_answers = 0
    changed_decisions = 0
    setup_reasons: set[str] = set()
    setup_notes: set[str] = set()
    verdict_counts: Counter[str] = Counter()
    items = []
    for item_id, baseline, batch, alone in zip(ids, reference, grouped, shuffled, strict=True):
        for seen in (batch, alone):
            mismatch, note = profile._setup_evidence(seen.fingerprint, None)
            if mismatch:
                setup_reasons.add(mismatch)
            if note:
                setup_notes.add(note)
        raw_delta = max(abs(a - b) for a, b in zip(baseline, batch.scores, strict=True))
        max_raw_difference = max(max_raw_difference, raw_delta)
        if preference and len(baseline) >= 2:
            lead_delta = max(
                abs((baseline[i] - baseline[j]) - (batch.scores[i] - batch.scores[j]))
                for i, j in combinations(range(len(baseline)), 2)
            )
        else:
            lead_delta = raw_delta
        max_difference = max(max_difference, lead_delta)
        if preference:
            before, after = [numeric_profile.decide_pick(row).verdict for row in (baseline, batch.scores)]
            emitted = profile.decide_pick(batch.scores, fingerprint=batch.fingerprint)
        else:
            before, after = [numeric_profile.decide(row[0]).verdict for row in (baseline, batch.scores)]
            emitted = profile.decide(batch.scores[0], fingerprint=batch.fingerprint)
        verdict_counts[str(before)] += 1
        changed_decisions += before != after
        changed_answers += before != after and "uncertain" not in (before, after)
        items.append({
            "id": item_id, "scores": batch.scores, "shuffled_scores": alone.scores,
            "scores_reference": baseline, "token_counts": batch.token_counts,
            "verdict": emitted.verdict, "numeric_verdict": after, "reference_verdict": before,
            "reason": emitted.reason, "fingerprint": batch.fingerprint,
        })

    if not preference:
        missing_classes = [cls_name for cls_name in ("yes", "no") if verdict_counts.get(cls_name, 0) == 0]
        if missing_classes:
            joined = ", ".join(missing_classes)
            setup_notes.add(
                f"Reference fixture covers 0 '{joined}' verdicts; negative/positive parity outside covered classes is untested."
            )
    exact = observed_digest == profile.behaviour_digest
    if exact and setup_reasons:
        setup_notes.add("Fixture score digest matches. Scoring still requires a recorded runtime setup.")
    setup = "setup not verified" if setup_reasons else (
        "behavior digest matches" if exact else "verified setup fields match"
    )
    failures = sorted(setup_reasons)
    if not valid_reference:
        failures.append("stored profile digest differs from its reference fixture")
    if not same_run:
        failures.append("grouped and shuffled singleton score bits differ")
    if max_difference > 2 * (band or 0.0):
        failures.append(
            "maximum lead difference exceeds twice the lead noise band"
            if preference
            else "maximum score difference exceeds twice the noise band"
        )
    if changed_answers:
        failures.append("an answered verdict changed")
    return {
        "passed": not failures, "item_count": len(items), "profile": profile.task_key, "setup_evidence": setup,
        "setup_notes": sorted(setup_notes), "failures": failures, "digest_matches": exact,
        "behaviour_digest": observed_digest, "stored_behaviour_digest": profile.behaviour_digest,
        "reference_digest": reference_digest, "score_bits_identical": same_run,
        "largest_score_difference": max_difference, "largest_raw_score_difference": max_raw_difference,
        "verdict_coverage": dict(sorted(verdict_counts.items())),
        "changed_verdicts": changed_decisions,
        "changed_answered_verdicts": changed_answers, "fingerprint": grouped[0].fingerprint,
        "refit_command": profile.refit_command, "items": items,
    }
