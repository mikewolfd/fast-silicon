#!/usr/bin/env python3
"""Comprehensive CPU Self-Test & Adversarial Suite for Paper #8 Wave 2B Pipeline.

Verifies end-to-end (including all Blind Reviewer 1B P0/P1/P2 adversarial checks):
  1. P0-3 `build_wave2b_manifest.py`: exact 120/120/120 (40:40:20:20) splits, 20 Fit + 0 Cal +
     40 Blind clean siblings, 30 cord_v2, determinism, AND zero `doc_group_id` leakage across
     multi-page OmniDocBench docs, multi-table FinTabNet annual reports, multi-category olmOCR
     PDFs, and excluded O1/Wave 1B doc groups.
  2. P1-5 Exact Sun & Xu (2014) DeLong AUROC/variance/paired covariance vs brute-force O(mn)
     (including heavy ties), vectorized 10k bootstrap parity, AND `se == 0` exact minimum
     Mann-Whitney two-sided p-value `2 / comb(m + n, m) > 0` under perfect separation.
  3. P0-1 & P0-2 Lossless float64 threshold tie counterexample (`cal_s=[0.123456786]*20`), AND
     2,000-trial adversarial selective risk counterexample (`S ~ N(0,1), L ~ Bern(0.155),
     alpha=0.15, xi=0.60, delta=0.10`) at BOTH n=120 and n=500 across SCRC-I-DKW, SCRC-PAC-RCPS,
     and SCRC-PAC-DKW, plus continuous-loss & non-trivial acceptance checks.
  4. P1-2 & P2 Canonical valid-aware error labels, BH-FDR monotonicity & sign-consistent
     replication, unrounded Simpson inflation math, 4-way taxonomy mutual exclusivity, AURC/AUARC.
  5. Strict unconditional firewall assertions (Blind, blind_clean, cord_v2 even when strict_n=False,
     tampered SHA-256) + end-to-end freeze -> blind audit on real scored Wave 1B JSONLs.
  6. 32 frozen models x 10,000 stratified bootstrap resamples on N=120 speed benchmark.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ARTIFACT_DIR = Path(__file__).resolve().parent
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))

from analyze_wave1b import analyze_model
from build_wave2b_manifest import (
    OLMOCR_ALL_CATEGORIES,
    build_wave2b_manifest,
    canonical_fintabnet_doc_group,
    canonical_omnidoc_doc_group,
)
from evaluate_wave2b_blind import (
    TAXONOMY_BUCKETS,
    benjamini_hochberg_qvalues,
    build_stratified_bootstrap_counts,
    classify_confident_error_4way,
    compute_auprc_exact,
    compute_aurc_auarc,
    delong_auroc_ci,
    delong_paired_test,
    delong_structural_components,
    evaluate_wave2b_blind,
    vectorized_bootstrap_auprc,
    vectorized_bootstrap_auroc,
)
from freeze_preregistration import (
    PREREG_MODEL_SPECS,
    apply_threshold_escalate,
    build_fit_candidate_thresholds,
    calibrate_scrc_i_dkw,
    calibrate_scrc_pac,
    calibrate_split_crc,
    clopper_pearson_ucb,
    dkw_epsilon,
    extract_label_diagnostics,
    extract_labels,
    freeze_preregistration,
    hoeffding_kl_ucb,
)


def _create_synthetic_bench_root(root: Path) -> tuple[Path, Path]:
    """Create a 5-dataset synthetic cache WITH deliberate multi-page/multi-table/multi-cat duplicates."""
    # 1. puredocbench_en: 180 paired pages across 6 categories
    pdb = root / "puredocbench_en"
    (pdb / "gt").mkdir(parents=True)
    (pdb / "images" / "clean").mkdir(parents=True)
    (pdb / "images" / "real_degraded").mkdir(parents=True)
    pdb_rows = []
    for i in range(180):
        cat = f"0{(i % 6) + 1}_cat"
        pid = f"{cat}/page_{i:04d}"
        gt_rel = f"page_{i:04d}.json"
        c_rel = f"page_{i:04d}.png"
        r_rel = f"page_{i:04d}.jpg"
        (pdb / "gt" / gt_rel).write_text("{}", encoding="utf-8")
        (pdb / "images" / "clean" / c_rel).write_bytes(b"PNG")
        (pdb / "images" / "real_degraded" / r_rel).write_bytes(b"JPG")
        pdb_rows.append(
            {
                "page_id": pid,
                "category": cat,
                "subcategory": "sub",
                "gt_rel": gt_rel,
                "clean_rel": c_rel,
                "real_rel": r_rel,
            }
        )
    with (pdb / "release_manifest_en.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["page_id", "category", "subcategory", "gt_rel", "clean_rel", "real_rel"])
        w.writeheader()
        w.writerows(pdb_rows)

    # 2. olmocr_bench: 30 pdfs x 7 categories = 210 + deliberate cross-category shared PDFs!
    olm = root / "olmocr_bench" / "bench_data"
    pdfs = olm / "pdfs"
    pdfs.mkdir(parents=True)
    shared_pdf = "shared_cross_cat.pdf"
    shared_excl_pdf = "arxiv_math_000.pdf"  # Excluded in arxiv_math -> must ALSO be excluded if listed in table_tests!
    (pdfs / shared_pdf).write_bytes(b"%PDF")
    for cat in OLMOCR_ALL_CATEGORIES:
        lines = []
        for i in range(30):
            rel = f"{cat}_{i:03d}.pdf"
            (pdfs / rel).write_bytes(b"%PDF")
            lines.append(json.dumps({"pdf": rel, "type": "present", "text": "x"}))
        if cat in ("arxiv_math", "table_tests"):
            lines.append(json.dumps({"pdf": shared_pdf, "type": "present", "text": "dup"}))
        if cat == "table_tests":
            lines.append(json.dumps({"pdf": shared_excl_pdf, "type": "present", "text": "excl_dup"}))
        (olm / f"{cat}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. omnidocbench_en: 100 unique English docs x 2 pages each = 200 images (+ 15 Chinese distractors)
    od = root / "omnidocbench_en"
    (od / "images").mkdir(parents=True)
    od_pages = []
    for i in range(100):
        # Mix _page_001/_page_002 and .pdf_1/.pdf_2 styles
        p_names = (
            [f"PPT_Deck{i:03d}_page_001.png", f"PPT_Deck{i:03d}_page_002.png"]
            if i % 2 == 0
            else [f"book_en_Vol{i:03d}.pdf_10.jpg", f"book_en_Vol{i:03d}.pdf_11.jpg"]
        )
        for img_name in p_names:
            (od / "images" / img_name).write_bytes(b"PNG")
            od_pages.append(
                {
                    "page_info": {
                        "image_path": img_name,
                        "page_attribute": {"language": "english", "data_source": f"src_{i % 4}", "layout": "single"},
                    },
                    "layout_dets": [{"category_type": "text_block", "order": 0, "text": "hello world"}],
                }
            )
    for i in range(15):
        img_name = f"zh_doc_{i:03d}_page_001.png"
        (od / "images" / img_name).write_bytes(b"PNG")
        od_pages.append(
            {
                "page_info": {
                    "image_path": img_name,
                    "page_attribute": {"language": "chinese", "data_source": "zh", "layout": "single"},
                },
                "layout_dets": [{"category_type": "text_block", "order": 0, "text": "zh"}],
            }
        )
    (od / "OmniDocBench.json").write_text(json.dumps(od_pages), encoding="utf-8")

    # 4. fintabnet_otsl shard 0: 90 unique company-years x 3 tables each = 270 tables
    ft_dir = root / "fintabnet_otsl" / "data"
    ft_dir.mkdir(parents=True)
    ft_fnames, ft_imgids, ft_cols, ft_rows, ft_otsl = [], [], [], [], []
    row_k = 0
    for c_i in range(90):
        ticker = f"CMP{c_i:03d}"
        year = 2010 + (c_i % 10)
        for t_j in range(3):
            ft_fnames.append(f"{ticker}.{year}.page_{10 + t_j}.pdf_{row_k}.png")
            ft_imgids.append(row_k)
            ft_cols.append(4 + ((c_i + t_j) % 6))
            ft_rows.append(5 + ((c_i + t_j) % 15))
            ft_otsl.append(["fcel", "lcel"] if (c_i % 2 == 0) else ["fcel"])
            row_k += 1
    ft_tbl = pa.table(
        {"filename": ft_fnames, "imgid": ft_imgids, "cols": ft_cols, "rows": ft_rows, "otsl": ft_otsl}
    )
    pq.write_table(ft_tbl, ft_dir / "test-00000-of-00002-synth.parquet")

    # 5. cord_v2: 60 receipts
    cord_dir = root / "cord_v2" / "data"
    cord_dir.mkdir(parents=True)
    cord_tbl = pa.table(
        {
            "ground_truth": [
                json.dumps({"gt_parse": {"menu": [{"nm": f"item_{k}"} for k in range((i % 6) + 1)]}})
                for i in range(60)
            ]
        }
    )
    pq.write_table(cord_tbl, cord_dir / "test-00000-of-00001-synth.parquet")

    # Exclusion files: include page_001 of 10 OmniDoc docs & table 0 of 10 FinTabNet reports!
    # Page_002 / tables 1-2 of those SAME docs must ALSO be excluded via doc_group_id!
    o1_ids = (
        [f"arxiv_math:arxiv_math_{i:03d}.pdf" for i in range(10)]
        + [f"PPT_Deck{i:03d}_page_001.png" if i % 2 == 0 else f"book_en_Vol{i:03d}.pdf_10.jpg" for i in range(10)]
        + [f"CMP{i:03d}.{2010 + (i % 10)}.page_10.pdf_{i * 3}.png" for i in range(10)]
        + [f"cord_test_{i:04d}" for i in range(8)]
    )
    o1_p = root / "o1_excl.json"
    o1_p.write_text(json.dumps(o1_ids), encoding="utf-8")

    w1b_manifest = {
        "wave1b0_smoke": [
            {"item_id": "puredocbench_en:real:01_cat/page_0000", "pair_id": "01_cat/page_0000"},
            {"item_id": "old_scans:old_scans_000.pdf", "pair_id": None, "suite": "olmocr_bench", "asset_rel": "old_scans_000.pdf"},
        ],
        "wave1b_canary": [
            {"item_id": f"puredocbench_en:real:0{(i % 6) + 1}_cat/page_{i:04d}", "pair_id": f"0{(i % 6) + 1}_cat/page_{i:04d}"}
            for i in range(1, 21)
        ]
        + [
            {"item_id": f"puredocbench_en:clean:0{(i % 6) + 1}_cat/page_{i:04d}", "pair_id": f"0{(i % 6) + 1}_cat/page_{i:04d}"}
            for i in range(1, 21)
        ]
        + [{"item_id": f"old_scans:old_scans_{i:03d}.pdf", "pair_id": None, "suite": "olmocr_bench", "asset_rel": f"old_scans_{i:03d}.pdf"} for i in range(1, 11)],
    }
    w1b_p = root / "w1b_manifest.json"
    w1b_p.write_text(json.dumps(w1b_manifest), encoding="utf-8")
    return o1_p, w1b_p


def test_1_manifest_builder_and_doc_group_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        o1_p, w1b_p = _create_synthetic_bench_root(root)
        m1 = build_wave2b_manifest(bench_root=root, o1_excluded_json=o1_p, wave1b_manifest=w1b_p)
        m2 = build_wave2b_manifest(bench_root=root, o1_excluded_json=o1_p, wave1b_manifest=w1b_p)

        assert m1["manifest_sha256"] == m2["manifest_sha256"], "Manifest build is non-deterministic!"
        assert m1["counts"] == {
            "fit": 120,
            "cal": 120,
            "blind": 120,
            "fit_clean": 20,
            "cal_clean": 0,
            "blind_clean": 40,
            "cord_v2": 30,
            "total_images": 450,
            "ctrl240_total_images": 240,
        }
        assert len(m1["ctrl240"]["fit"]) == 60 and len(m1["ctrl240"]["cal"]) == 60 and len(m1["ctrl240"]["blind"]) == 60
        assert len(m1["ctrl240"]["fit_clean"]) == 20 and len(m1["ctrl240"]["blind_clean"]) == 20 and len(m1["ctrl240"]["cord_v2"]) == 20
        expected_mix = {"fintabnet_otsl": 20, "olmocr_bench": 40, "omnidocbench_en": 20, "puredocbench_en": 40}
        for sp in ("fit", "cal", "blind"):
            assert m1["per_split_suite_counts"][sp] == expected_mix
        assert all(v == 0 for v in m1["overlap_assertions"].values()), f"Non-zero overlap: {m1['overlap_assertions']}"
        assert m1["raw_inventory"]["omnidocbench_en_ready"] == 200  # Chinese filtered
        assert m1["raw_inventory"]["omnidocbench_en_unique_doc_groups_post_excl"] == 90  # 100 - 10 excluded docs!
        assert m1["raw_inventory"]["fintabnet_otsl_shard0_unique_doc_groups_post_excl"] == 80  # 90 - 10 excluded company-years!

        # Verify siblings of excluded O1 multi-page/multi-table/cross-cat docs NEVER appeared!
        all_main = m1["fit"] + m1["cal"] + m1["blind"]
        all_ids = {r["item_id"] for r in all_main}
        all_groups = [r["doc_group_id"] for r in all_main]
        assert len(all_groups) == len(set(all_groups)) == 360, "Duplicate doc_group_id across Fit/Cal/Blind!"
        assert "table_tests:arxiv_math_000.pdf" not in all_ids, "Cross-category excluded olmOCR PDF leaked!"
        for i in range(10):
            assert f"PPT_Deck{i:03d}_page_002.png" not in all_ids, "Excluded OmniDoc sibling page leaked!"
            assert f"book_en_Vol{i:03d}.pdf_11.jpg" not in all_ids, "Excluded OmniDoc .pdf sibling page leaked!"
            assert f"CMP{i:03d}.{2010 + (i % 10)}.page_11.pdf_{i * 3 + 1}.png" not in all_ids, "Excluded FinTabNet sibling table leaked!"

    # Also spot-check canonical groupers on real filename formats
    assert canonical_omnidoc_doc_group("PPT_13 fallacies LALT2012_page_009.png") == canonical_omnidoc_doc_group("PPT_13 fallacies LALT2012_page_010.png")
    assert canonical_omnidoc_doc_group("newspaper_2a6b4fa0_2.jpg") == canonical_omnidoc_doc_group("newspaper_2a6b4fa0_18.jpg")
    assert canonical_omnidoc_doc_group("docstructbench_17342542.pdf_3.jpg") == canonical_omnidoc_doc_group("docstructbench_17342542.pdf_25.jpg")
    assert canonical_omnidoc_doc_group("page-035cb436-c01e-41db-b40e-8977678777eb.png") != canonical_omnidoc_doc_group("page-05746fc5-2045-4dea-94e7-4bbab648d702.png")
    assert canonical_fintabnet_doc_group("HAL.2015.page_43.pdf_125177.png") == canonical_fintabnet_doc_group("HAL.2015.page_42.pdf_125176.png")
    assert canonical_fintabnet_doc_group("HAL.2015.page_43.pdf_125177.png") != canonical_fintabnet_doc_group("HAL.2014.page_43.pdf_125088.png")
    print("[PASS] test_1_manifest_builder_and_doc_group_isolation: 360 unique doc_groups, 0 cross-split/excl leaks")


def _brute_force_delong(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> tuple[float, float, float]:
    pos = y == 1
    neg = y == 0
    xa, ya = s_a[pos], s_a[neg]
    xb, yb = s_b[pos], s_b[neg]
    m, n = xa.size, ya.size

    def _placements(x: np.ndarray, yv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        M = (x[:, None] > yv[None, :]).astype(np.float64) + 0.5 * (x[:, None] == yv[None, :]).astype(np.float64)
        v10 = np.mean(M, axis=1)
        v01 = np.mean(M, axis=0)
        return float(np.mean(v10)), v10, v01

    auc_a, v10_a, v01_a = _placements(xa, ya)
    auc_b, v10_b, v01_b = _placements(xb, yb)
    var_a = np.var(v10_a, ddof=1) / m + np.var(v01_a, ddof=1) / n
    d10 = (v10_a - auc_a) - (v10_b - auc_b)
    d01 = (v01_a - auc_a) - (v01_b - auc_b)
    var_diff = np.sum(d10**2) / ((m - 1) * m) + np.sum(d01**2) / ((n - 1) * n)
    return auc_a, math.sqrt(var_a), math.sqrt(var_diff)


def test_2_delong_vectorized_bootstrap_and_se0_guard() -> None:
    rng = np.random.default_rng(12345)
    for trial in range(10):
        n = 120
        y = (rng.random(n) < 0.45).astype(np.int64)
        if trial % 2 == 0:
            s_a = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0], size=n) + 0.5 * y
            s_b = rng.choice([0.0, 1.0, 2.0, 3.0], size=n)
        else:
            s_a = rng.normal(0.0, 1.0, size=n) + 1.1 * y
            s_b = 0.6 * s_a + rng.normal(0.0, 0.8, size=n)

        bf_auc, bf_se, bf_se_diff = _brute_force_delong(y, s_a, s_b)
        fast_auc, _, _, fast_var = delong_structural_components(y, s_a)
        paired = delong_paired_test(y, s_a, s_b)
        assert fast_auc is not None and fast_var is not None
        assert abs(fast_auc - bf_auc) < 1e-13
        assert abs(math.sqrt(fast_var) - bf_se) < 1e-13
        assert abs(paired["se_diff"] - bf_se_diff) < 1e-5

    # P1-5: Perfect separation (se == 0) must return exact minimum Mann-Whitney p-value 2/C(m+n, m) > 0, NEVER 0.0!
    y_sep = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)  # m=5, n=7 -> C(12,5)=792
    s_perf = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float64)
    s_anti = -s_perf
    s_tie = np.ones(12, dtype=np.float64)
    expected_p = 2.0 / float(math.comb(12, 5))
    d_perf = delong_auroc_ci(y_sep, s_perf)
    d_anti = delong_auroc_ci(y_sep, s_anti)
    d_tie = delong_auroc_ci(y_sep, s_tie)
    assert d_perf["auroc"] == 1.0 and d_perf["se"] == 0.0
    assert d_perf["p_vs_05"] > 0.0 and abs(d_perf["p_vs_05"] - expected_p) < 1e-15
    assert d_anti["auroc"] == 0.0 and d_anti["se"] == 0.0
    assert d_anti["p_vs_05"] > 0.0 and abs(d_anti["p_vs_05"] - expected_p) < 1e-15
    assert d_tie["auroc"] == 0.5 and d_tie["se"] == 0.0 and d_tie["p_vs_05"] == 1.0
    dp_sep = delong_paired_test(y_sep, s_perf, s_anti)
    assert dp_sep["p_value"] > 0.0 and abs(dp_sep["p_value"] - expected_p) < 1e-15

    # Vectorized bootstrap parity vs naive per-resample evaluation
    n = 90
    y = (rng.random(n) < 0.4).astype(np.int64)
    s = rng.choice([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], size=n) + 0.5 * y
    strata = [f"s{i % 3}" for i in range(n)]
    boot_c = build_stratified_bootstrap_counts(strata, n_boot=200, seed=99)
    vec_auc = vectorized_bootstrap_auroc(y, s, boot_c)
    vec_ap = vectorized_bootstrap_auprc(y, s, boot_c)
    for b in range(25):
        idx_exp = np.repeat(np.arange(n), boot_c[b])
        naive_auc, _, _, _ = delong_structural_components(y[idx_exp], s[idx_exp])
        naive_ap = compute_auprc_exact(y[idx_exp], s[idx_exp])
        if naive_auc is not None:
            assert abs(vec_auc[b] - naive_auc) < 1e-13
        if naive_ap is not None:
            assert abs(vec_ap[b] - naive_ap) < 1e-13

    n_big = 240
    y_big = (rng.random(n_big) < 0.5).astype(np.int64)
    s_big = rng.normal(0.0, 1.0, size=n_big) + 1.0 * y_big
    dl_se = delong_auroc_ci(y_big, s_big)["se"]
    bc_big = build_stratified_bootstrap_counts(["all"] * n_big, n_boot=5000, seed=7)
    boot_sd = float(np.nanstd(vectorized_bootstrap_auroc(y_big, s_big, bc_big)))
    assert abs(dl_se - boot_sd) / dl_se < 0.12
    print(
        f"[PASS] test_2_delong_vectorized_bootstrap_and_se0_guard: DeLong (<1e-13), "
        f"se==0 exact p={d_perf['p_vs_05']:.6f}==2/792, DeLong SE={dl_se:.4f} vs Boot SD={boot_sd:.4f}"
    )


def test_3_p01_lossless_ties_and_p02_adversarial_scrc() -> None:
    # ------------------------------------------------------------------
    # P0-1: Exact Blind Reviewer 1B float64 threshold tie counterexample
    # ------------------------------------------------------------------
    tie_val = 0.123456786
    cal_s = np.full(20, tie_val, dtype=np.float64)
    cal_l = np.ones(20, dtype=np.float64)
    thr_raw = calibrate_split_crc(cal_s, cal_l, alpha=0.10, bound_b=1.0)
    # Roundtrip through strict JSON to prove zero rounding corruption!
    thr = json.loads(json.dumps(thr_raw, allow_nan=False))
    assert thr["lam_kind"] == "finite" and thr["lam"] == tie_val, f"Threshold corrupted: {thr}"
    test_s = np.full(20, tie_val, dtype=np.float64)
    test_l = np.ones(20, dtype=np.float64)
    acc = ~apply_threshold_escalate(test_s, thr)
    test_risk = float(np.mean(test_l * acc.astype(np.float64)))
    assert int(np.sum(acc)) == 0 and test_risk == 0.0, f"P0-1 tie bug! acc={acc.sum()}, risk={test_risk}"

    # Verify Clopper-Pearson & Hoeffding-KL exact monotonicity/bounds
    assert clopper_pearson_ucb(0, 72, 0.01) < 0.07
    assert abs(clopper_pearson_ucb(0, 72, 0.01) - hoeffding_kl_ucb(0.0, 72, 0.01)) < 1e-12
    assert clopper_pearson_ucb(2, 72, 0.01) <= hoeffding_kl_ucb(2.0 / 72.0, 72, 0.01) + 1e-9

    # ------------------------------------------------------------------
    # P0-2: Blind Reviewer 1B's EXACT 2,000-trial adversarial counterexample
    #   S ~ N(0, 1), L ~ Bern(0.155) independent of S, alpha=0.15, xi=0.60, delta=0.10
    #   True conditional selective risk at EVERY threshold is 0.155 > 0.15!
    #   Tested at BOTH n=120 AND n=500 across ALL selective risk controllers!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261209)
    alpha, xi, delta, true_p = 0.15, 0.60, 0.10, 0.155
    n_adv_trials = 2000

    for n_cal in (120, 500):
        viol_i_dkw = 0
        viol_pac_rcps = 0
        viol_pac_dkw = 0
        for _ in range(n_adv_trials):
            s_fit = rng.normal(0.0, 1.0, size=n_cal)
            fit_grid = build_fit_candidate_thresholds(s_fit)
            s_cal = rng.normal(0.0, 1.0, size=n_cal)
            l_cal = (rng.random(n_cal) < true_p).astype(np.float64)

            t_idkw = calibrate_scrc_i_dkw(s_cal, l_cal, alpha=alpha, xi=xi, delta=delta, bound_b=1.0)
            t_rcps = calibrate_scrc_pac(
                s_cal, l_cal, alpha=alpha, xi=xi, delta=delta, bound_b=1.0, candidate_thresholds=fit_grid, is_binary=True
            )
            t_pdkw = calibrate_scrc_pac(
                s_cal, l_cal, alpha=alpha, xi=xi, delta=delta, bound_b=1.0, candidate_thresholds=None, is_binary=True
            )
            # Because true conditional risk is 0.155 > 0.15 at EVERY threshold, any non-abstain is a PAC violation!
            if t_idkw["lam_kind"] != "neg_inf":
                viol_i_dkw += 1
            if t_rcps["lam_kind"] != "neg_inf":
                viol_pac_rcps += 1
            if t_pdkw["lam_kind"] != "neg_inf":
                viol_pac_dkw += 1

        rate_idkw = viol_i_dkw / float(n_adv_trials)
        rate_rcps = viol_pac_rcps / float(n_adv_trials)
        rate_pdkw = viol_pac_dkw / float(n_adv_trials)

        # Unconditional abstain-0 expected selective risk = rate * true_p <= alpha
        assert rate_idkw * true_p <= alpha, f"SCRC-I-DKW expected sel risk violated at n={n_cal}: {rate_idkw * true_p}"
        # True (1 - delta)-PAC controllers MUST have violation rate <= delta (+ MC tolerance 0.015)
        assert rate_rcps <= delta + 0.015, f"SCRC-PAC-RCPS PAC violated at n={n_cal}: rate={rate_rcps:.4f} > {delta}"
        assert rate_pdkw <= delta + 0.015, f"SCRC-PAC-DKW PAC violated at n={n_cal}: rate={rate_pdkw:.4f} > {delta}"
        assert rate_rcps * true_p <= alpha
        assert rate_pdkw * true_p <= alpha
        print(
            f"  [adv n={n_cal}, 2000 trials, p=0.155 > alpha=0.15] "
            f"SCRC-I-DKW non-abstain={rate_idkw:.4f} (E[sel]={rate_idkw * true_p:.4f}), "
            f"SCRC-PAC-RCPS PAC-viol={rate_rcps:.4f}, SCRC-PAC-DKW PAC-viol={rate_pdkw:.4f}"
        )

    # ------------------------------------------------------------------
    # Non-trivial positive signal + continuous loss exchangeability check (400 trials)
    # Verifies controllers DO accept non-trivially when signal is strong AND stay valid!
    # ------------------------------------------------------------------
    n_cal, n_test, n_trials = 120, 120, 400
    split_risks = {a: [] for a in (0.05, 0.10, 0.15, 0.20)}
    idkw_sel_risks: list[float] = []
    rcps_bin_nonabstain = 0
    rcps_bin_sel_risks: list[float] = []
    rcps_cont_sel_risks: list[float] = []
    pdkw_cont_sel_risks: list[float] = []

    for t in range(n_trials):
        tot = 2 * n_cal + n_test
        scores = np.round(rng.normal(0.0, 2.0, size=tot), 2) if (t % 2 == 0) else rng.normal(0.0, 2.0, size=tot)
        # Strong separation: low scores (bottom 70%) have ~1.5% error, high scores have ~85% error
        prob_err = 1.0 / (1.0 + np.exp(-2.5 * (scores - 1.5)))
        l_bin = (rng.random(tot) < prob_err).astype(np.float64)
        l_cont = np.clip(prob_err * rng.uniform(0.6, 1.1, size=tot), 0.0, 1.0)

        sf, sc, st = scores[:n_cal], scores[n_cal : 2 * n_cal], scores[2 * n_cal :]
        lcb, ltb = l_bin[n_cal : 2 * n_cal], l_bin[2 * n_cal :]
        lcc, ltc = l_cont[n_cal : 2 * n_cal], l_cont[2 * n_cal :]
        fgrid = build_fit_candidate_thresholds(sf)

        for a in (0.05, 0.10, 0.15, 0.20):
            thr = calibrate_split_crc(sc, lcb, alpha=a, bound_b=1.0)
            acc = ~apply_threshold_escalate(st, thr)
            split_risks[a].append(float(np.mean(ltb * acc)))

        ti = calibrate_scrc_i_dkw(sc, lcb, alpha=0.15, xi=0.60, delta=0.10, bound_b=1.0)
        acc_i = ~apply_threshold_escalate(st, ti)
        idkw_sel_risks.append(float(np.mean(ltb[acc_i])) if np.any(acc_i) else 0.0)

        tr_b = calibrate_scrc_pac(sc, lcb, alpha=0.15, xi=0.60, delta=0.10, bound_b=1.0, candidate_thresholds=fgrid, is_binary=True)
        if tr_b["lam_kind"] != "neg_inf":
            rcps_bin_nonabstain += 1
        acc_rb = ~apply_threshold_escalate(st, tr_b)
        rcps_bin_sel_risks.append(float(np.mean(ltb[acc_rb])) if np.any(acc_rb) else 0.0)

        tr_c = calibrate_scrc_pac(sc, lcc, alpha=0.15, xi=0.60, delta=0.10, bound_b=1.0, candidate_thresholds=fgrid, is_binary=False)
        acc_rc = ~apply_threshold_escalate(st, tr_c)
        rcps_cont_sel_risks.append(float(np.mean(ltc[acc_rc])) if np.any(acc_rc) else 0.0)

        td_c = calibrate_scrc_pac(sc, lcc, alpha=0.20, xi=0.60, delta=0.10, bound_b=1.0, candidate_thresholds=None, is_binary=False)
        acc_dc = ~apply_threshold_escalate(st, td_c)
        pdkw_cont_sel_risks.append(float(np.mean(ltc[acc_dc])) if np.any(acc_dc) else 0.0)

    for a, vals in split_risks.items():
        assert float(np.mean(vals)) <= a + 0.005
    assert float(np.mean(idkw_sel_risks)) <= 0.15 + 0.005
    assert float(np.mean(rcps_bin_sel_risks)) <= 0.15 + 0.005
    assert float(np.mean(rcps_cont_sel_risks)) <= 0.15 + 0.005
    assert float(np.mean(pdkw_cont_sel_risks)) <= 0.20 + 0.005
    assert rcps_bin_nonabstain > 350, f"SCRC-PAC-RCPS unexpectedly abstained on strong signal: {rcps_bin_nonabstain}/400"
    print(
        f"[PASS] test_3_p01_lossless_ties_and_p02_adversarial_scrc: P0-1 tie risk==0.0, "
        f"P0-2 2000-trial adv PASS (n=120 & n=500), strong-signal RCPS accept={rcps_bin_nonabstain}/400"
    )


def test_4_bh_fdr_sign_consistency_taxonomy_and_canonical_labels() -> None:
    # Known BH-FDR reference check & monotonicity
    ps = [0.001, 0.004, 0.02, 0.04, 0.50]
    qs = benjamini_hochberg_qvalues(ps)
    expected = [0.005, 0.01, 0.0333333333, 0.05, 0.50]
    for q, e in zip(qs, expected):
        assert abs(q - e) < 1e-9
    rng = np.random.default_rng(42)
    rp = rng.uniform(0.0, 1.0, size=60).tolist()
    rq = benjamini_hochberg_qvalues(rp)
    order = np.argsort(rp)
    sq = [rq[i] for i in order]
    assert all(sq[i] <= sq[i + 1] + 1e-12 for i in range(len(sq) - 1))

    # P1-2: Canonical error-label consistency (`valid == False` -> y_bin=1.0, y_cont=1.0!)
    mock_rows = [
        {"gt_eval": {"primary_score": 0.95, "valid": True}},
        {"gt_eval": {"primary_score": 0.92, "valid": False}},  # High score, INVALID -> MUST be error & loss=1.0!
        {"gt_eval": {"primary_score": 0.70, "valid": True}},
    ]
    yb, yc = extract_labels(mock_rows, err_threshold=0.85)
    diag = extract_label_diagnostics(mock_rows, err_threshold=0.85)
    assert yb.tolist() == [0.0, 1.0, 1.0], f"Canonical y_bin wrong: {yb}"
    assert abs(yc[0] - 0.05) < 1e-12 and yc[1] == 1.0 and abs(yc[2] - 0.30) < 1e-12, f"Canonical y_cont wrong: {yc}"
    assert diag == {"n_err_lt_85_score_only": 1, "n_invalid": 1}

    # Verify Wave 1B analyzer agrees on invalid-page handling
    base_am = {
        "top4_vis_sink": 0.1, "top4_vis_sink_max_head": 0.2, "alpha_vis_raw_mean": 0.4,
        "alpha_vis_nosink_mean": 0.3, "a_pre_mean": 0.2, "lookback_mean": 0.5,
        "opera_col_sum_max": 1.0, "var_vis_to_sink_mean": 0.6, "h_vis_nosink_mean": 0.7,
        "vis_max_nosink_mean": 0.05,
    }
    w1b_rows = []
    for i in range(6):
        is_inv = (i == 1)
        sc = 0.95 if i < 3 else 0.70
        w1b_rows.append(
            {
                "model_key": "M", "group": "ungated", "family": "f", "item_id": f"r{i}",
                "suite": "puredocbench_en", "track": "real", "pair_id": f"p{i}",
                "token_pos": 100 + i, "wall_s": 1.0, "p_vis_overflow": False,
                "confidence": {"mwm": 3.0, "min_token_prob": 0.8, "min_window_logprob": -0.2},
                "attn_metrics": dict(base_am),
                "gt_eval": {"primary_score": sc, "valid": not is_inv},
            }
        )
        w1b_rows.append(
            {
                "model_key": "M", "group": "ungated", "family": "f", "item_id": f"c{i}",
                "suite": "puredocbench_en", "track": "clean", "pair_id": f"p{i}",
                "token_pos": 100 + i, "wall_s": 1.0, "p_vis_overflow": False,
                "confidence": {"mwm": 3.0, "min_token_prob": 0.8, "min_window_logprob": -0.2},
                "attn_metrics": dict(base_am),
                "gt_eval": {"primary_score": 0.98, "valid": True},
            }
        )
    w1b_res = analyze_model(w1b_rows, n_boot=100)
    assert w1b_res["n_err_lt_85_hard60"] == 4 and w1b_res["n_err_lt_85_score_only_hard60"] == 3 and w1b_res["n_invalid_hard60"] == 1

    # Deterministic 4-way taxonomy covers every bucket mutually exclusively
    samples = [
        {"suite": "puredocbench_en", "finish_reason": "length", "gt_eval": {"valid": True, "repeat_4gram": 0.0}},
        {"suite": "puredocbench_en", "finish_reason": "stop", "gt_eval": {"valid": True, "repeat_4gram": 0.20}},
        {"suite": "olmocr_bench", "category": "table_tests", "finish_reason": "stop", "gt_eval": {"valid": True, "repeat_4gram": 0.0}},
        {"suite": "puredocbench_en", "finish_reason": "stop", "gt_eval": {"valid": True, "repeat_4gram": 0.0, "text_ned": 0.08, "table_teds": 0.60, "reading_order_sim": 0.95}},
        {"suite": "puredocbench_en", "finish_reason": "stop", "gt_eval": {"valid": True, "repeat_4gram": 0.0, "text_ned": 0.45, "reading_order_sim": 0.70}},
        {"suite": "puredocbench_en", "finish_reason": "stop", "text_chars": 1500, "gen_tokens": 500, "n_vis": 1200, "gt_eval": {"valid": True, "repeat_4gram": 0.0, "text_ned": 0.18, "reading_order_sim": 0.96, "table_teds": 0.95}},
    ]
    assigned = [classify_confident_error_4way(s) for s in samples]
    assert set(assigned) == set(TAXONOMY_BUCKETS)

    # P2: Sign-consistent BH-FDR replication check (opposite sign between Fit & Blind must NOT replicate!)
    def _mk_sig_rows(prefix: str, sign: float) -> list[dict[str, Any]]:
        out = []
        for i in range(20):
            err = i >= 10
            val = sign * (5.0 if err else -5.0) + 0.01 * i
            out.append(
                {
                    "item_id": f"{prefix}_{i}", "suite": "puredocbench_en", "track": "real", "n_vis": 500,
                    "token_pos": 100, "confidence": {"mwm": 1.0 if err else 4.0, "min_token_prob": 0.5, "min_window_logprob": -0.5, "mean_margin": 2.0},
                    "attn_metrics": {"alpha_vis_raw_mean": val, "alpha_vis_nosink_mean": val},
                    "per_layer": {"0": {"alpha_vis_raw": val}},
                    "gt_eval": {"primary_score": 0.50 if err else 0.98, "valid": True},
                }
            )
        return out

    fit_pos = _mk_sig_rows("fit", +1.0)
    cal_pos = _mk_sig_rows("cal", +1.0)
    blind_flip = _mk_sig_rows("blind", -1.0)  # Opposite direction!
    man_flip = {
        "manifest_sha256": "flip_test",
        "fit": [{"item_id": r["item_id"]} for r in fit_pos],
        "cal": [{"item_id": r["item_id"]} for r in cal_pos],
        "blind": [{"item_id": r["item_id"]} for r in blind_flip],
    }
    fr_flip = freeze_preregistration(model_key="flip", manifest=man_flip, fit_rows=fit_pos, cal_rows=cal_pos)
    rep_flip = evaluate_wave2b_blind(prereg=fr_flip, blind_rows=blind_flip, fit_rows=fit_pos, n_boot=200)
    cs = rep_flip["bh_fdr_audit"]["cross_split_replication_all"]
    assert cs["n_both_q10_any_sign"] >= 1, "Expected significant hypotheses in both splits"
    assert cs["n_replicated_both_q10"] == 0, f"Opposite-sign hypotheses falsely counted as replicated: {cs}"

    # AURC/AUARC tie-invariance
    losses = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    perfect = compute_aurc_auarc(losses, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    anti = compute_aurc_auarc(losses, np.array([5.0, 4.0, 3.0, 2.0, 1.0]))
    assert perfect["aurc"] < anti["aurc"] and abs(perfect["aurc"] + perfect["auarc"] - 1.0) < 1e-9
    print("[PASS] test_4_bh_fdr_sign_consistency_taxonomy_and_canonical_labels: P1-2 & P2 verified")


def test_5_firewall_and_real_wave1b_end_to_end() -> None:
    receipts_dir = ARTIFACT_DIR / "receipts"
    real_models = ["G1_ovisocr3_x4v", "U2_glm_ocr", "U3_gemma4_e2b"]
    n_expected_models = len(PREREG_MODEL_SPECS)

    for mk in real_models:
        p = receipts_dir / f"wave1b_pages_{mk}.jsonl"
        assert p.is_file(), f"Missing real scored Wave 1B file: {p}"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        real_and_olm = [r for r in rows if r["track"] in ("real", "hard_pdf")]
        clean_rows = [r for r in rows if r["track"] == "clean"]
        clean_by_pair = {r["pair_id"]: r for r in clean_rows}
        assert len(real_and_olm) == 60 and len(clean_rows) == 30

        fit_r = [real_and_olm[i] for i in range(0, 60, 3)]
        cal_r = [real_and_olm[i] for i in range(1, 60, 3)]
        blind_r = [real_and_olm[i] for i in range(2, 60, 3)]

        blind_clean_r = []
        for r in blind_r:
            if r["suite"] == "puredocbench_en" and r["pair_id"] in clean_by_pair:
                c_copy = dict(clean_by_pair[r["pair_id"]])
                c_copy["track"] = "clean_counterfactual"
                blind_clean_r.append(c_copy)

        cord_r = []
        for idx, r in enumerate(clean_rows[:12]):
            cc = dict(r)
            cc["item_id"] = f"cord_test_{idx:04d}"
            cc["suite"] = "cord_v2"
            cc["track"] = "simpson_ablation"
            cc["pair_id"] = None
            cc["n_vis"] = 256
            cord_r.append(cc)

        manifest = {
            "manifest_sha256": "unit_test_manifest",
            "fit": [{"item_id": r["item_id"]} for r in fit_r],
            "cal": [{"item_id": r["item_id"]} for r in cal_r],
            "blind": [{"item_id": r["item_id"]} for r in blind_r],
            "blind_clean": [{"item_id": r["item_id"]} for r in blind_clean_r],
            "cord_v2": [{"item_id": r["item_id"]} for r in cord_r],
        }

        if mk == real_models[0]:
            # 1. Blind ID leaked into Fit must fail
            try:
                freeze_preregistration(model_key=mk, manifest=manifest, fit_rows=list(fit_r[:-1]) + [blind_r[0]], cal_rows=cal_r)
                raise RuntimeError("Firewall FAILED to catch Blind ID in Fit!")
            except AssertionError:
                pass
            # 2. P2: cord_v2 ID leaked into Fit must fail EVEN WHEN strict_n=False!
            bad_cord_fit = list(fit_r[:-1]) + [cord_r[0]]
            try:
                freeze_preregistration(model_key=mk, manifest=manifest, fit_rows=bad_cord_fit, cal_rows=cal_r, strict_n=False)
                raise RuntimeError("Firewall FAILED to catch cord_v2 in Fit when strict_n=False!")
            except AssertionError:
                pass
            # 3. P2: blind_clean ID leaked into Cal (even with track spoofed to 'real') must fail when strict_n=False!
            spoof_clean = dict(blind_clean_r[0])
            spoof_clean["track"] = "real"
            try:
                freeze_preregistration(model_key=mk, manifest=manifest, fit_rows=fit_r, cal_rows=list(cal_r[:-1]) + [spoof_clean], strict_n=False)
                raise RuntimeError("Firewall FAILED to catch blind_clean ID in Cal when strict_n=False!")
            except AssertionError:
                pass

        frozen = freeze_preregistration(model_key=mk, manifest=manifest, fit_rows=fit_r, cal_rows=cal_r)
        assert len(frozen["models"]) == n_expected_models
        assert "scrc_i_dkw_binary" in frozen["models"]["base_neg_mwm"]
        assert "scrc_pac_binary" in frozen["models"]["base_neg_mwm"]
        assert "scrc_t_binary" not in frozen["models"]["base_neg_mwm"]
        json.dumps(frozen, allow_nan=False)

        if mk == real_models[0]:
            tampered = json.loads(json.dumps(frozen))
            tampered["models"]["joint_mwm_plus_hvis"]["b"] += 0.123
            try:
                evaluate_wave2b_blind(prereg=tampered, blind_rows=blind_r, n_boot=200)
                raise RuntimeError("Firewall FAILED to catch tampered pre-registration SHA-256!")
            except AssertionError:
                pass

        report = evaluate_wave2b_blind(
            prereg=frozen,
            blind_rows=blind_r,
            blind_clean_rows=blind_clean_r,
            cord_v2_rows=cord_r,
            fit_rows=fit_r,
            n_boot=2000,
        )
        json.dumps(report, allow_nan=False)
        assert report["firewall_assertions"]["preregistration_hash_verified"]
        assert report["firewall_assertions"]["blind_ids_hash_verified"]
        assert "SCRC-I-DKW" in report["models"]["base_neg_mwm"]["conformal_binary"]["scrc"]
        assert "SCRC-PAC" in report["models"]["base_neg_mwm"]["conformal_binary"]["scrc"]
        assert "SCRC-T" not in report["models"]["base_neg_mwm"]["conformal_binary"]["scrc"]
        assert report["paired_clean_to_real_counterfactual"]["n_pairs"] == len(blind_clean_r)
        assert "vis_max" in report["paired_clean_to_real_counterfactual"]["all_pairs_shifts"]
        assert report["confident_error_taxonomy_4way"]["mutually_exclusive_exhaustive_verified"]
        pairs_all = report["bh_fdr_audit"]["cross_split_replication_all"]["fit_vs_blind_pairs"]
        assert len(pairs_all) >= 40 and {"hypothesis_id", "fit_auroc", "blind_auroc", "fit_q", "blind_q"} <= set(pairs_all[0].keys())
        assert report["cord_v2_simpson_ablation"]["n_cord_v2"] == 12
        print(
            f"[PASS] test_5_real_e2e ({mk}): {n_expected_models} frozen models, "
            f"mwm_AUROC={report['models']['base_neg_mwm']['all_blind']['auroc']}, "
            f"BH_hyps={report['bh_fdr_audit']['blind']['all']['n_hypotheses']}, "
            f"taxonomy_HC2_errs={report['confident_error_taxonomy_4way']['n_hc2_errors']}"
        )


def test_6_10k_bootstrap_speed_n120() -> None:
    receipts_dir = ARTIFACT_DIR / "receipts"
    base_rows = [
        json.loads(l)
        for l in (receipts_dir / "wave1b_pages_G1_ovisocr3_x4v.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    hard = [r for r in base_rows if r["track"] in ("real", "hard_pdf")]

    def _make_120(prefix: str) -> list[dict[str, Any]]:
        out = []
        for rep in range(2):
            for idx, r in enumerate(hard):
                c = dict(r)
                c["item_id"] = f"{prefix}_{rep}_{idx:03d}"
                out.append(c)
        return out

    fit120, cal120, blind120 = _make_120("fit"), _make_120("cal"), _make_120("blind")
    manifest = {
        "manifest_sha256": "speed_test",
        "fit": [{"item_id": r["item_id"]} for r in fit120],
        "cal": [{"item_id": r["item_id"]} for r in cal120],
        "blind": [{"item_id": r["item_id"]} for r in blind120],
    }
    frozen = freeze_preregistration(model_key="speed_N120", manifest=manifest, fit_rows=fit120, cal_rows=cal120)
    t0 = time.perf_counter()
    report = evaluate_wave2b_blind(prereg=frozen, blind_rows=blind120, fit_rows=fit120, n_boot=10000)
    elapsed = time.perf_counter() - t0
    assert report["n_blind"] == 120 and report["n_boot"] == 10000
    assert elapsed < 12.0, f"10k bootstrap on N=120 too slow: {elapsed:.2f}s"
    print(f"[PASS] test_6_10k_bootstrap_speed_n120: {len(PREREG_MODEL_SPECS)} models x 10,000 resamples on N=120 in {elapsed:.2f}s")


def test_7_committed_bundle_strict_hash_and_tamper_resistance() -> None:
    receipts_dir = ARTIFACT_DIR / "receipts"
    bundle_path = receipts_dir / "wave2b_preregistration_frozen.json"
    if not bundle_path.is_file():
        print("[SKIP] test_7_committed_bundle_strict_hash_and_tamper_resistance (no committed bundle yet)")
        return

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle.get("schema_version") == "paper08_wave2b_preregistration_bundle_v2"

    # 1. All 6 models pass direct strict_hash=True verification & evaluation from the untouched Commit A bundle
    for mk in (
        "U1_lightonocr2",
        "U2_glm_ocr",
        "U4_qwen3_vl_4b",
        "U3_gemma4_e2b",
        "G1_ovisocr3_x4v",
        "G2_lightonocr3_4b",
    ):
        pages = [
            json.loads(l)
            for l in (receipts_dir / f"wave2b_pages_{mk}.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        blind_r = [r for r in pages if r.get("split") == "blind"]
        blind_clean_r = [r for r in pages if r.get("split") == "blind_clean"]
        rep = evaluate_wave2b_blind(
            prereg=bundle,
            model_key=mk,
            blind_rows=blind_r,
            blind_clean_rows=blind_clean_r,
            n_boot=200,
            strict_hash=True,
        )
        assert rep["firewall_assertions"]["preregistration_hash_verified"]
        assert rep["firewall_assertions"]["blind_ids_hash_verified"]
        assert "SCRC-PAC-DKW" in rep["models"]["base_neg_mwm"]["conformal_binary"]["scrc"]
        cf_shifts = rep["paired_clean_to_real_counterfactual"]["all_pairs_shifts"]
        assert "score" in cf_shifts and "canonical_score" in cf_shifts

    # 2. Outer bundle tamper detection (even modifying manifest_view or any weight fails closed)
    g1_pages = [
        json.loads(l)
        for l in (receipts_dir / "wave2b_pages_G1_ovisocr3_x4v.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    g1_blind = [r for r in g1_pages if r.get("split") == "blind"]

    tampered_outer = json.loads(json.dumps(bundle))
    tampered_outer["models"]["G1_ovisocr3_x4v"]["manifest_view"] = "ctrl240"
    try:
        evaluate_wave2b_blind(prereg=tampered_outer, model_key="G1_ovisocr3_x4v", blind_rows=g1_blind, n_boot=50, strict_hash=True)
        raise RuntimeError("FAILED to catch outer bundle tampering!")
    except AssertionError:
        pass

    # 3. Inner model slice tamper detection (mutating any real parameter fails closed)
    tampered_inner = json.loads(json.dumps(bundle["models"]["G1_ovisocr3_x4v"]))
    tampered_inner["models"]["joint_mwm_plus_hvis"]["b"] += 1e-4
    try:
        evaluate_wave2b_blind(prereg=tampered_inner, blind_rows=g1_blind, n_boot=50, strict_hash=True)
        raise RuntimeError("FAILED to catch inner slice tampering!")
    except AssertionError:
        pass

    # 4. Inner model slice with invalid extra key fails closed
    tampered_extra = json.loads(json.dumps(bundle["models"]["G1_ovisocr3_x4v"]))
    tampered_extra["injected_field"] = 1
    try:
        evaluate_wave2b_blind(prereg=tampered_extra, blind_rows=g1_blind, n_boot=50, strict_hash=True)
        raise RuntimeError("FAILED to catch injected extra key on inner slice!")
    except AssertionError:
        pass

    print("[PASS] test_7_committed_bundle_strict_hash_and_tamper_resistance: 6/6 models strict_hash=True PASS + 3 tamper checks blocked")


def main() -> None:
    test_1_manifest_builder_and_doc_group_isolation()
    test_2_delong_vectorized_bootstrap_and_se0_guard()
    test_3_p01_lossless_ties_and_p02_adversarial_scrc()
    test_4_bh_fdr_sign_consistency_taxonomy_and_canonical_labels()
    test_5_firewall_and_real_wave1b_end_to_end()
    test_6_10k_bootstrap_speed_n120()
    test_7_committed_bundle_strict_hash_and_tamper_resistance()
    print("\nALL 7 WAVE 2B ADVERSARIAL, BUNDLE & E2E CPU SELF-TESTS PASSED!")


if __name__ == "__main__":
    main()
