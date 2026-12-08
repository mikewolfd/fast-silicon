"""Pure-CPU unit & real-cache recall/throughput tests for `fast_shared.decontaminate`."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from fast_shared.decontaminate import (
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_MIN_EXACT_CHARS,
    DEFAULT_NGRAM_SIZE,
    SUPPORTED_BENCHMARKS,
    DecontaminationIndex,
    decontaminate_jsonl,
    decontaminate_records,
    decontaminate_tokenized_pairs,
    normalize_alnum,
    normalize_text,
    word_tokens,
)


def _has_full_local_cache() -> bool:
    return all((DEFAULT_BENCHMARK_ROOT / bm).is_dir() for bm in SUPPORTED_BENCHMARKS)


def test_missing_and_partial_cache_dirs_graceful_cpu(tmp_path: Path) -> None:
    """Missing cache dirs degrade gracefully by default and fail closed under `strict_missing=True`."""
    empty_root = tmp_path / "does_not_exist"
    idx_empty = DecontaminationIndex.from_cached_benchmarks(empty_root)
    assert idx_empty.loaded_benchmarks == []
    assert idx_empty.missing_benchmarks == list(SUPPORTED_BENCHMARKS)
    assert idx_empty.total_items == 0
    assert idx_empty.check_record({"prompt": "Completely clean text."}) is None

    with pytest.raises(FileNotFoundError, match="Missing cached benchmark"):
        DecontaminationIndex.from_cached_benchmarks(empty_root, strict_missing=True)

    with pytest.raises(ValueError, match="Unsupported benchmark"):
        DecontaminationIndex.from_cached_benchmarks(empty_root, benchmarks=["not_a_real_suite"])

    # Partial cache: empty math_500 must NOT count as loaded; populated math_500 & bfcl_v3 load cleanly
    empty_math_root = tmp_path / "empty_math"
    (empty_math_root / "math_500").mkdir(parents=True)
    (empty_math_root / "math_500" / "test.jsonl").write_text("\n", encoding="utf-8")
    idx_empty_math = DecontaminationIndex.from_cached_benchmarks(empty_math_root, benchmarks=["math_500"])
    assert idx_empty_math.loaded_benchmarks == []
    assert idx_empty_math.missing_benchmarks == ["math_500"]

    # Partial cache: only math_500 and bfcl_v3 exist on disk
    partial_root = tmp_path / "partial_cache"
    (partial_root / "math_500").mkdir(parents=True)
    (partial_root / "math_500" / "test.jsonl").write_text(
        json.dumps(
            {
                "unique_id": "m0",
                "problem": "Find the unique positive integer k such that k squared plus nineteen equals two hundred forty four.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (partial_root / "bfcl_v3").mkdir(parents=True)
    (partial_root / "bfcl_v3" / "BFCL_v3_simple.json").write_text(
        json.dumps(
            {
                "id": "simple_0",
                "question": [
                    [
                        {
                            "role": "user",
                            "content": "Schedule a weekly standup meeting for the telemetry engineering group every Wednesday at nine.",
                        }
                    ]
                ],
                "function": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    idx_partial = DecontaminationIndex.from_cached_benchmarks(partial_root)
    assert idx_partial.loaded_benchmarks == ["math_500", "bfcl_v3"]
    assert idx_partial.missing_benchmarks == [
        "mmlu_redux_2",
        "liquidai_extraction",
        "jsonschemabench",
        "ifbench_test",
    ]
    assert idx_partial.item_counts == {"math_500": 1, "bfcl_v3": 1}

    m_math = idx_partial.check_record(
        {
            "prompt": "Find the unique positive integer k such that k squared plus nineteen equals two hundred forty four."
        }
    )
    assert m_math is not None and m_math.benchmark == "math_500" and m_math.rule == "exact_normalized"

    m_bfcl = idx_partial.check_record(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Wrapper prefix: Schedule a weekly standup meeting for the telemetry engineering group every Wednesday at nine. Thanks!",
                }
            ]
        }
    )
    assert m_bfcl is not None and m_bfcl.benchmark == "bfcl_v3" and m_bfcl.rule == "ngram_13"


def test_cross_benchmark_item_id_collision_and_tokenized_pairs_cpu() -> None:
    """Short-substring dedup keys on `(benchmark, item_id)` and `decontaminate_tokenized_pairs` strips Gemma turns."""
    idx = DecontaminationIndex()
    # Two different benchmarks sharing item_id="0" AND the same high-signal anchor trigram
    idx.add_item("math_500", "0", "Compute determinant alpha_beta_gamma_one matrix.")
    idx.add_item("mmlu_redux_2", "0", "Explain determinant alpha_beta_gamma_one theorem.")

    # Candidate contains ONLY the second item (same anchor trigram + same item_id="0"!)
    m = idx.check_texts(
        ["Prefix prompt text: Explain determinant alpha_beta_gamma_one theorem. Show steps."]
    )
    assert m is not None
    assert m.benchmark == "mmlu_redux_2"
    assert m.item_id == "0"
    assert m.rule == "exact_substring"

    # Tokenized pair filtering with Gemma-4 chat turn markers
    vocab = [
        "<|turn>user\nCompute determinant alpha_beta_gamma_one matrix.<turn|>\n<|turn>model\n",
        "The determinant is 42.<turn|>",
        "<|turn>user\nSummarize warehouse pallet weights across dock seven.<turn|>\n<|turn>model\n",
        "Total weight is 840 kg.<turn|>",
    ]
    pairs = [([0, 1], 1), ([2, 3], 1)]
    clean, flagged, summary = decontaminate_tokenized_pairs(
        pairs,
        idx,
        decode_fn=lambda ids: "".join(vocab[i] for i in ids),
    )
    assert len(clean) == 1 and clean[0] == ([2, 3], 1)
    assert len(flagged) == 1 and flagged[0]["index"] == 0
    assert flagged[0]["match"]["benchmark"] == "math_500"
    assert summary["dropped_records"] == 1
    assert summary["clean_records"] == 1

    # Gemma-4 special tokens (<turn|>, <|turn>, <|thought>, <thought|>) strip cleanly without leaving "turn"
    idx_tok = DecontaminationIndex()
    idx_tok.add_item("math_500", "t1", "The answer is forty two.")
    clean_t, flagged_t, _ = decontaminate_tokenized_pairs(
        [([0, 1], 1)],
        idx_tok,
        decode_fn=lambda ids: ["<|turn>user\nHello<turn|>\n<|turn>model\n", "<|thought>step<thought|>The answer is forty two.<turn|>"][ids[0]],
    )
    assert len(clean_t) == 0 and len(flagged_t) == 1
    assert flagged_t[0]["match"]["benchmark"] == "math_500"

    # Custom min_exact_chars is honored in both short-substring indexing and matching
    idx_small = DecontaminationIndex(min_exact_chars=12)
    idx_small.add_item("math_500", "s1", "find zeta value")
    assert idx_small.check_texts(["Please help: find zeta value right now."]) is not None

    idx_large = DecontaminationIndex(min_exact_chars=40)
    idx_large.add_item("math_500", "s2", "compute alpha beta gamma!")
    assert idx_large.check_texts(["Wrapper text: compute alpha beta gamma! Explain."]) is None


def test_decontaminate_jsonl_creates_parent_dirs_and_multilingual_unit_cpu(tmp_path: Path) -> None:
    """`decontaminate_jsonl` creates missing output parent dirs and catches non-ASCII leaks without digit FP."""
    idx = DecontaminationIndex()
    idx.add_item(
        "bfcl_v3",
        "ko_0",
        "최근 임진왜란에 대한 정보를 찾고 싶어요. 인터넷에서 '임진왜란'이라는 키워드로 검색해 주세요. 결과는 텍스트 형식으로, 최대 10개까지만 보여주세요.",
    )
    idx.add_item("bfcl_v3", "zh_0", "获取阿迪达斯的p4工单")
    idx.add_item("bfcl_v3", "ko_1", "perform 다용도실 통돌이 중지")
    idx.add_item("bfcl_v3", "ko_2", "hey do 거실 에어컨 실행")

    # Zero false positives on bare digits, short ASCII tokens, or unrelated CJK containing "10"
    for benign in ("10", "10.", "$10$", "P4", "perform", "hey do", "请给我写一首关于春天的诗，共10行。"):
        assert idx.check_record({"prompt": benign}) is None, f"Unexpected FP on {benign!r}"

    # Verbatim CJK/Korean items ARE caught
    assert idx.check_record({"prompt": "获取阿迪达斯的p4工单"}) is not None
    assert idx.check_record({"prompt": "perform 다용도실 통돌이 중지"}) is not None

    # decontaminate_jsonl creates nested parent directories cleanly
    in_p = tmp_path / "in.jsonl"
    in_p.write_text(
        json.dumps({"prompt": "10"}) + "\n" + json.dumps({"prompt": "获取阿迪达斯的p4工单"}) + "\n",
        encoding="utf-8",
    )
    nested_clean = tmp_path / "nested" / "a" / "clean.jsonl"
    nested_flag = tmp_path / "nested" / "b" / "flagged.jsonl"
    rep = decontaminate_jsonl(in_p, idx, out_clean=nested_clean, out_flagged=nested_flag)
    assert rep["clean_records"] == 1 and rep["flagged_records"] == 1
    assert nested_clean.is_file() and nested_flag.is_file()


@pytest.mark.skipif(
    not _has_full_local_cache(),
    reason="Local 6-benchmark outcome cache not populated under ~/.cache/fast-silicon/outcome-benchmarks",
)
def test_all_6_cached_benchmarks_recall_throughput_and_zero_fp_cpu(tmp_path: Path) -> None:
    """Verify all 6 cached benchmarks: 6200/6200 verbatim, 1835/1835 short embedded, <0.5s/1k clean, 0 FP."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq

    index = DecontaminationIndex.from_cached_benchmarks(
        DEFAULT_BENCHMARK_ROOT, strict_missing=True
    )
    assert index.loaded_benchmarks == list(SUPPORTED_BENCHMARKS)
    assert index.missing_benchmarks == []
    assert index.item_counts["math_500"] == 500
    assert index.item_counts["mmlu_redux_2"] == 5700
    assert index.item_counts["liquidai_extraction"] >= 300
    assert index.item_counts["jsonschemabench"] >= 600
    assert index.item_counts["bfcl_v3"] >= 2000
    assert index.item_counts["ifbench_test"] >= 300

    # 1. Exact 6,200/6,200 verbatim self-recall on MATH-500 (500) + MMLU-Redux-2 (5,700)
    #    AND 1,835/1,835 short-question embedded recall!
    math_mmlu_items: list[tuple[str, str]] = []
    with (DEFAULT_BENCHMARK_ROOT / "math_500" / "test.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                math_mmlu_items.append(("math_500", str(json.loads(line)["problem"]).strip()))
    for af in sorted((DEFAULT_BENCHMARK_ROOT / "mmlu_redux_2").glob("*/data-*.arrow")):
        with pa.memory_map(str(af), "r") as src:
            tbl = ipc.open_stream(src).read_all()
        for q in tbl["question"].to_pylist():
            q_s = str(q or "").strip()
            if q_s:
                math_mmlu_items.append(("mmlu_redux_2", q_s))

    assert len(math_mmlu_items) == 6200

    verbatim_hits = 0
    short_embedded_total = 0
    short_embedded_hits = 0
    for _bm, text in math_mmlu_items:
        if index.check_record({"prompt": text}) is not None:
            verbatim_hits += 1
        norm = normalize_text(text)
        alnum = normalize_alnum(text)
        toks = word_tokens(text)
        is_indexed_short = (
            len(toks) < DEFAULT_NGRAM_SIZE
            and len(norm) >= DEFAULT_MIN_EXACT_CHARS
            and bool(toks)
            and ((len(toks) >= 3 and len(alnum) >= 16) or len(alnum) >= DEFAULT_MIN_EXACT_CHARS)
        )
        if is_indexed_short:
            short_embedded_total += 1
            wrapped = f"System instruction wrapper alpha: {text} Please explain your reasoning."
            if index.check_record({"messages": [{"role": "user", "content": wrapped}]}) is not None:
                short_embedded_hits += 1

    assert verbatim_hits == 6200, f"Expected 6200/6200 verbatim self-recall, got {verbatim_hits}/6200"
    assert short_embedded_total == 1835, f"Expected 1835 short-embedded items, got {short_embedded_total}"
    assert short_embedded_hits == 1835, (
        f"Expected 1835/1835 short-question embedded recall, got {short_embedded_hits}/1835"
    )

    # 2. Verify positive leak detection on ALL 6 benchmarks (including the 4 newly added suites)
    lq_tbl = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "liquidai_extraction" / "test_unseen.parquet", columns=["document"]
    )
    lq_doc0 = str(lq_tbl["document"][0].as_py())
    lq_slice = " ".join(lq_doc0.split()[:20])

    jsb_p = sorted((DEFAULT_BENCHMARK_ROOT / "jsonschemabench").glob("*/*.parquet"))[0]
    jsb_tbl = pq.read_table(jsb_p, columns=["json_schema"])
    jsb_s0 = str(jsb_tbl["json_schema"][0].as_py())

    bfcl_p = DEFAULT_BENCHMARK_ROOT / "bfcl_v3" / "BFCL_v3_simple.json"
    bfcl_r0 = json.loads(bfcl_p.read_text(encoding="utf-8").splitlines()[0])
    bfcl_q0 = bfcl_r0["question"][0][0]["content"]

    ifb_tbl = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "ifbench_test" / "data" / "train-00000-of-00001.parquet",
        columns=["prompt"],
    )
    ifb_p0 = str(ifb_tbl["prompt"][0].as_py())
    ifb_slice = " ".join(ifb_p0.split()[:20])

    probe_records = [
        {"prompt": math_mmlu_items[0][1]},
        {"prompt": math_mmlu_items[500][1]},
        {"prompt": f"Extract fields from this invoice:\n{lq_slice}\nReturn JSON."},
        {"json_schema": jsb_s0},
        {"messages": [{"role": "user", "content": bfcl_q0}]},
        {"instruction": f"User task: {ifb_slice} Be concise."},
        # Clean synthetic record
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Compute the product of seventeen apples and twenty-three baskets in a fresh orchard inventory table.",
                },
                {"role": "assistant", "content": "17 * 23 = 391."},
            ]
        },
    ]

    in_jsonl = tmp_path / "cand_6bm.jsonl"
    clean_jsonl = tmp_path / "clean.jsonl"
    flagged_jsonl = tmp_path / "flagged.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in probe_records) + "\n", encoding="utf-8")

    rep = decontaminate_jsonl(in_jsonl, index, out_clean=clean_jsonl, out_flagged=flagged_jsonl)
    assert rep["total_records"] == 7
    assert rep["flagged_records"] == 6
    assert rep["clean_records"] == 1
    assert set(rep["flagged_by_benchmark"].keys()) == set(SUPPORTED_BENCHMARKS)

    clean_mem, flagged_mem, mem_rep = decontaminate_records(probe_records, index)
    assert len(clean_mem) == 1 and len(flagged_mem) == 6
    assert mem_rep["flagged_by_benchmark"] == rep["flagged_by_benchmark"]

    # 3. Regression test (P1 #1): zero false positives on bare digits / short ASCII / unrelated CJK
    for benign in (
        "10",
        "10.",
        "$10$",
        "P4",
        "perform",
        "hey do",
        "version",
        "请给我写一首关于春天的诗，共10行。",
    ):
        hit = index.check_record({"prompt": benign})
        assert hit is None, f"False positive on benign record {benign!r}: {hit}"
        hit_ans = index.check_record(
            {"messages": [{"role": "user", "content": "What is five plus five?"}, {"role": "assistant", "content": benign}]}
        )
        assert hit_ans is None, f"False positive on benign assistant answer {benign!r}: {hit_ans}"

    # 4. Regression test (P1 #1): ALL 300/300 multilingual liquidai_extraction 20-word excerpts detected
    #    (explicitly covering ext-06508 Arabic, ext-06509 Korean, ext-06511 Hindi, ext-06515 Chinese, ext-06517 Japanese)
    lq_full = pq.read_table(
        DEFAULT_BENCHMARK_ROOT / "liquidai_extraction" / "test_unseen.parquet",
        columns=["id", "language", "document"],
    )
    lq_ids = lq_full["id"].to_pylist()
    lq_langs = lq_full["language"].to_pylist()
    lq_docs = lq_full["document"].to_pylist()
    must_see_ids = {"ext-06508", "ext-06509", "ext-06511", "ext-06515", "ext-06517"}
    seen_must_ids: set[str] = set()
    missed_lq: list[tuple[str, str]] = []
    for iid, lang, doc in zip(lq_ids, lq_langs, lq_docs):
        excerpt = " ".join(str(doc).split()[:20])
        m = index.check_record({"prompt": f"Extract fields from document:\n{excerpt}\nReturn JSON."})
        if m is None:
            missed_lq.append((str(iid), str(lang)))
        elif str(iid) in must_see_ids:
            seen_must_ids.add(str(iid))
    assert seen_must_ids == must_see_ids, f"Missing required multilingual LiquidAI IDs: {must_see_ids - seen_must_ids}"
    assert len(missed_lq) == 0, f"Missed {len(missed_lq)}/300 multilingual liquidai_extraction excerpts: {missed_lq[:10]}"

    # 5. Clean 1,000-record throughput benchmark across ALL 6 benchmarks (< 0.5s, 0 false positives)
    clean_batch = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Inventory audit batch #{i}: count the wooden crates loaded onto "
                        f"cargo barge delta-{i % 37} across harbor pier {i % 19} before noon "
                        f"and summarize total pallet weight in kilograms."
                    ),
                },
                {
                    "role": "assistant",
                    "content": f"Total pallet weight for batch #{i} equals {120 + i * 7} kilograms.",
                },
            ]
        }
        for i in range(1000)
    ]
    t0 = time.perf_counter()
    clean_fp = sum(1 for rec in clean_batch if index.check_record(rec) is not None)
    elapsed_s = time.perf_counter() - t0
    assert clean_fp == 0, f"Unexpected false positives on 1,000 clean records: {clean_fp}"
    assert elapsed_s < 0.5, f"Too slow on 1,000 clean records: {elapsed_s:.3f}s >= 0.5s"
