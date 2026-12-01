"""CPU unit tests for deterministic Precise IF constraint extraction and ranking."""

from __future__ import annotations

import time

import pytest

from fast_decision_models.constraints import (
    ConstraintCheckResult,
    ConstraintSpec,
    check_candidate_constraints,
    extract_constraints,
    filter_or_rank_candidates,
)


def test_word_count_bounds_cover_all_operators() -> None:
    p_at_least = "Summarize the outage in at least 5 words."
    assert check_candidate_constraints(p_at_least, "one two three four").all_passed is False
    assert check_candidate_constraints(p_at_least, "one two three four five").all_passed is True

    p_at_most = "Reply in at most 4 words."
    assert check_candidate_constraints(p_at_most, "one two three four").all_passed is True
    assert check_candidate_constraints(p_at_most, "one two three four five").all_passed is False

    p_no_more = "Keep the note to no more than 3 words."
    specs_nm = extract_constraints(p_no_more)
    assert len(specs_nm) == 1 and specs_nm[0].params == {"op": "le", "value": 3}
    assert check_candidate_constraints(p_no_more, "one two three").all_passed is True
    assert check_candidate_constraints(p_no_more, "one two three four").all_passed is False

    p_fewer = "Use fewer than 4 words."
    assert check_candidate_constraints(p_fewer, "one two three").all_passed is True
    assert check_candidate_constraints(p_fewer, "one two three four").all_passed is False

    p_between = "The response must contain between 3 and 5 words."
    assert check_candidate_constraints(p_between, "one two").all_passed is False
    assert check_candidate_constraints(p_between, "one two three").all_passed is True
    assert check_candidate_constraints(p_between, "one two three four five").all_passed is True
    assert check_candidate_constraints(p_between, "one two three four five six").all_passed is False

    p_exact = "Write exactly 3 words."
    assert check_candidate_constraints(p_exact, "alpha beta gamma").all_passed is True
    assert check_candidate_constraints(p_exact, "alpha beta").all_passed is False

    p_plus = "Write a 5+ word summary."
    assert check_candidate_constraints(p_plus, "a b c d").all_passed is False
    assert check_candidate_constraints(p_plus, "a b c d e").all_passed is True


def test_sentence_paragraph_and_bullet_constraints() -> None:
    # Sentence count handles abbreviations and decimals without over-splitting.
    p_sent = "Answer in exactly 2 sentences."
    good_sent = "Dr. Smith checked v1.2 at 3.5 ms. Everything passed cleanly."
    bad_sent = "One. Two. Three."
    assert check_candidate_constraints(p_sent, good_sent).all_passed is True
    assert check_candidate_constraints(p_sent, bad_sent).all_passed is False

    # Paragraph count with *** separator vs blank-line separator
    p_para_star = "Write a story of exactly 2 paragraphs. Separate the paragraphs with the markdown divider: ***"
    assert check_candidate_constraints(p_para_star, "First part here.\n***\nSecond part here.").all_passed is True
    assert check_candidate_constraints(p_para_star, "First part here.\n\nSecond part here.").all_passed is False
    assert check_candidate_constraints(p_para_star, "First.\n***\nSecond.\n***\n").all_passed is False

    p_para_blank = "Respond in exactly 3 paragraphs."
    assert check_candidate_constraints(p_para_blank, "Para 1.\n\nPara 2.\n\nPara 3.").all_passed is True
    assert check_candidate_constraints(p_para_blank, "Para 1.\n\nPara 2.").all_passed is False

    # Bullet points: * vs - vs numbered, ignoring **bold** and --- rules.
    p_bul_star = "List exactly 3 bullet points denoted by *."
    good_bul = "Intro line:\n* First **bold** item\n* Second item\n* Third item\n---"
    bad_bul_dash = "- First item\n- Second item\n- Third item"
    assert check_candidate_constraints(p_bul_star, good_bul).all_passed is True
    assert check_candidate_constraints(p_bul_star, bad_bul_dash).all_passed is False

    p_bul_num = "Provide at least 2 numbered bullet points."
    assert check_candidate_constraints(p_bul_num, "1. Alpha\n2. Beta").all_passed is True
    assert check_candidate_constraints(p_bul_num, "1. Alpha").all_passed is False


def test_json_format_with_and_without_fences() -> None:
    p_json = "Return the summary in valid JSON format."
    assert check_candidate_constraints(p_json, '{"ok": true, "count": 2}').all_passed is True
    assert check_candidate_constraints(p_json, '```json\n{"ok": true}\n```').all_passed is True
    assert check_candidate_constraints(p_json, 'Here is JSON:\n```json\n{"ok": true}\n```').all_passed is False
    assert check_candidate_constraints(p_json, "{bad json}").all_passed is False

    p_json_only = "Output JSON only with no markdown fences as a JSON object."
    assert check_candidate_constraints(p_json_only, '{"status": "ready"}').all_passed is True
    assert check_candidate_constraints(p_json_only, '```json\n{"status": "ready"}\n```').all_passed is False
    assert check_candidate_constraints(p_json_only, "[1, 2, 3]").all_passed is False


def test_required_and_forbidden_keywords_chars_and_frequency() -> None:
    p_req = 'The email must include the keywords "correlated" and "experiencing".'
    assert check_candidate_constraints(p_req, "We are experiencing correlated latency.").all_passed is True
    res_miss = check_candidate_constraints(p_req, "We are experiencing latency.")
    assert res_miss.all_passed is False
    assert res_miss.failed_count == 1

    p_forb = 'Describe a rocky mountain trail. The word "rock" should not appear in your response.'
    assert check_candidate_constraints(p_forb, "The rocky ridge has steep granite.").all_passed is True
    assert check_candidate_constraints(p_forb, "A large rock blocked the path.").all_passed is False

    p_char = 'Write a short greeting. Avoid the letter "e" and do not use any commas.'
    assert check_candidate_constraints(p_char, "Hi pal!").all_passed is True
    res_bad = check_candidate_constraints(p_char, "Hello, pal!")
    assert res_bad.all_passed is False
    assert res_bad.failed_count == 2

    p_freq = 'Include the keyword "echo" at least twice.'
    assert check_candidate_constraints(p_freq, "Echo once, echo again.").all_passed is True
    assert check_candidate_constraints(p_freq, "Only one echo.").all_passed is False


def test_start_end_quotation_and_case_constraints() -> None:
    p_se = 'Start your response with "STATUS:" and end with "DONE".'
    assert check_candidate_constraints(p_se, "STATUS: all checks green. DONE").all_passed is True
    assert check_candidate_constraints(p_se, "Hello STATUS: all green. DONE").all_passed is False
    assert check_candidate_constraints(p_se, "STATUS: all green.").all_passed is False

    p_qw = 'Wrap your entire response with double quotation marks. End with "Thank you."'
    assert check_candidate_constraints(p_qw, '"Here is the note. Thank you."').all_passed is True
    assert check_candidate_constraints(p_qw, "Here is the note. Thank you.").all_passed is False

    p_upper = "Write your entire response in all uppercase letters."
    assert check_candidate_constraints(p_upper, "ALL SYSTEMS GO 42!").all_passed is True
    assert check_candidate_constraints(p_upper, "ALL SYSTEMS go!").all_passed is False
    assert check_candidate_constraints(p_upper, "12345").all_passed is False

    p_lower = "Respond in all lowercase letters with no capital letters."
    assert check_candidate_constraints(p_lower, "all systems go.").all_passed is True
    assert check_candidate_constraints(p_lower, "All systems go.").all_passed is False

    # Partial-word uppercase mention must NOT falsely enforce all_uppercase.
    p_partial_upper = "Highlight key terms with all capital letters, but make sure words with all capital letters appear less than 5 times."
    assert not any(s.kind == "all_uppercase" for s in extract_constraints(p_partial_upper))


def test_multi_constraint_prompt_and_ranking_reranks_failing_candidates() -> None:
    prompt = (
        "Reply in JSON only with no markdown fences, include at least 4 words, "
        'must include the keyword "verified", and do not use the word "draft".'
    )
    bad_fence = '```json\n{"status": "verified", "note": "all checks passed"}\n```'
    bad_draft = '{"status": "draft", "note": "verified ok"}'
    good = '{"status": "verified", "note": "all checks passed cleanly"}'

    ranked = filter_or_rank_candidates(
        prompt,
        [bad_fence, bad_draft, good],
        base_scores=[9.5, 8.0, 2.0],
        penalty=1e6,
    )
    assert ranked["constraints_detected"] == 4
    assert ranked["passthrough"] is False
    assert ranked["all_passed"] is False
    assert ranked["winner_passed"] is True
    assert ranked["best_idx"] == 2
    assert ranked["ranked_indices"][0] == 2
    assert ranked["passing_indices"] == (2,)
    assert ranked["failing_indices"] == (0, 1)
    assert ranked["adjusted_scores"][2] == pytest.approx(2.0)
    assert ranked["adjusted_scores"][0] < 0.0
    assert ranked["adjusted_scores"][1] < 0.0


def test_non_constraint_identity_passthrough_preserves_scores_and_order() -> None:
    prompt = "Explain why TLS certificate expiration causes HTTP 502 errors on reverse proxies."
    candidates = ["Candidate A", "Candidate B", "Candidate C"]
    scores = [1.25, 3.75, 1.25]

    out = filter_or_rank_candidates(prompt, candidates, base_scores=scores)
    assert out["constraints_detected"] == 0
    assert out["constraints"] == ()
    assert out["all_passed"] is True
    assert out["winner_passed"] is True
    assert out["passthrough"] is True
    assert out["base_scores"] == (1.25, 3.75, 1.25)
    assert out["adjusted_scores"] == (1.25, 3.75, 1.25)
    assert out["ranked_indices"] == (1, 0, 2)
    assert out["best_idx"] == 1
    assert out["passing_indices"] == (0, 1, 2)
    assert out["failing_indices"] == ()
    assert all(isinstance(r, ConstraintCheckResult) and r.all_passed for r in out["results"])

    # Without base_scores, order stays 0..N-1 untouched.
    out_raw = filter_or_rank_candidates(prompt, candidates)
    assert out_raw["ranked_indices"] == (0, 1, 2)
    assert out_raw["best_idx"] == 0

    # Empty candidates list stays clean.
    out_empty = filter_or_rank_candidates(prompt, [], base_scores=[])
    assert out_empty["best_idx"] is None
    assert out_empty["all_passed"] is True


def test_adversarial_false_triggers_in_code_quotes_and_questions() -> None:
    adversarial_prompts = [
        # Fenced code blocks containing apparent constraint text
        'Fix this bug:\n```python\n# Output must be valid JSON only, at least 50 words, all uppercase\ndef run():\n    return "at most 5 words"\n```',
        # Inline code snippets
        "Explain what `at_least_5_words` and `valid JSON only` and `no commas` mean in the config.",
        # Quoted customer text
        'Summarize this ticket: "Please respond in valid JSON only with at least 100 words, no commas, and start with HELLO."',
        # Single-quoted example
        "Translate to French: 'Write exactly 3 paragraphs and avoid the letter e.'",
        # Meta-question about validation
        "How do I validate valid JSON in Python without raising an uncaught exception?",
        # Per-category count (not global count)
        "Write two sentences about latency for each of the four regions below.",
        # POS directive (not literal prefix string)
        "How does photosynthesis work? The response must start with a verb.",
    ]
    for prompt in adversarial_prompts:
        specs = extract_constraints(prompt)
        assert specs == (), f"False trigger on {prompt!r}: {specs}"
        ranked = filter_or_rank_candidates(prompt, ["ans a", "ans b"], base_scores=[0.2, 0.9])
        assert ranked["all_passed"] is True
        assert ranked["passthrough"] is True
        assert ranked["best_idx"] == 1


def test_validation_error_paths() -> None:
    with pytest.raises(TypeError):
        filter_or_rank_candidates("prompt", "not-a-sequence")
    with pytest.raises(ValueError, match="length"):
        filter_or_rank_candidates("prompt", ["a", "b"], base_scores=[1.0])
    with pytest.raises(ValueError, match="penalty"):
        filter_or_rank_candidates("prompt", ["a", "b"], penalty=-1.0)
    with pytest.raises(ValueError, match="finite"):
        filter_or_rank_candidates("prompt", ["a", "b"], base_scores=[1.0, float("nan")])
    assert isinstance(ConstraintSpec("word_count", "desc", {"op": "ge", "value": 1}).to_dict(), dict)


def test_unique_repeat_options_line_and_letter_frequency_constraints() -> None:
    p_uniq = "Use at least 5 unique words in the response."
    assert check_candidate_constraints(p_uniq, "alpha beta gamma delta epsilon").all_passed is True
    assert check_candidate_constraints(p_uniq, "alpha alpha beta beta gamma").all_passed is False

    p_rep = "The response should not repeat any word more than 2 times."
    assert check_candidate_constraints(p_rep, "alpha beta alpha gamma beta").all_passed is True
    assert check_candidate_constraints(p_rep, "alpha alpha alpha beta").all_passed is False

    p_opt = "Answer with one of the following options: a), b), c), d). Do not give any explanation or produce any other text."
    assert check_candidate_constraints(p_opt, "b)").all_passed is True
    assert check_candidate_constraints(p_opt, "b").all_passed is False
    assert check_candidate_constraints(p_opt, "b) because it works").all_passed is False

    p_wpl = "Write each word on a new line."
    assert check_candidate_constraints(p_wpl, "one\ntwo\nthree").all_passed is True
    assert check_candidate_constraints(p_wpl, "one two\nthree").all_passed is False

    p_nows = "The output should not contain any whitespace."
    assert check_candidate_constraints(p_nows, "compact_token_123").all_passed is True
    assert check_candidate_constraints(p_nows, "compact token").all_passed is False

    p_ps = "Explain the fix and add a postscript starting with P.S."
    assert check_candidate_constraints(p_ps, "Restarted the daemon.\nP.S. Logs rotated.").all_passed is True
    assert check_candidate_constraints(p_ps, "Restarted the daemon.").all_passed is False

    p_let = "In your response, the letter z should appear at least 2 times."
    assert check_candidate_constraints(p_let, "zero buzz").all_passed is True
    assert check_candidate_constraints(p_let, "zero").all_passed is False


def test_stdlib_only_import_and_latency_under_one_millisecond_cpu() -> None:
    import subprocess
    import sys
    from pathlib import Path

    src_dir = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(src_dir)!r}); "
        "import fast_decision_models.constraints; "
        "banned = {'numpy', 'mlx', 'tokenizers', 'fast_shared', 'huggingface_hub', 'torch'}; "
        "assert not banned.intersection(sys.modules); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-B", "-I", "-S", "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"

    prompt = (
        "Respond in JSON only with no markdown fences, between 8 and 30 words, "
        'must include the keywords "latency" and "cpu", and do not include "gpu".'
    )
    candidates = [
        '{"status": "ok", "msg": "deterministic cpu latency verifier passed cleanly"}',
        '{"status": "bad", "msg": "gpu path"}',
        "not json at all",
        '```json\n{"status": "fenced"}\n```',
    ]
    # Warm regex/cache paths
    for c in candidates:
        check_candidate_constraints(prompt, c)

    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        check_candidate_constraints(prompt, candidates[0])
    per_item_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters
    assert per_item_ms < 1.0, f"Single check too slow: {per_item_ms:.4f} ms/item"

    t1 = time.perf_counter()
    for _ in range(n_iters):
        filter_or_rank_candidates(prompt, candidates, base_scores=[1.0, 2.0, 3.0, 4.0])
    per_decision_ms = ((time.perf_counter() - t1) * 1000.0) / n_iters
    assert per_decision_ms < 1.0, f"Full ranking too slow: {per_decision_ms:.4f} ms/decision"
