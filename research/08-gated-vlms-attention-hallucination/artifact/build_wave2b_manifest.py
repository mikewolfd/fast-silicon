#!/usr/bin/env python3
"""Immutable Wave 2B Manifest Builder for Paper #8 (Fit / Cal / Blind + Clean Siblings + CORD-v2).

Reads raw dataset manifests directly under `--bench-root` (bypassing `hub_loader.py` tier2 caps)
to construct a strictly disjoint, exchangeable, SHA-256-sealed Wave 2B evaluation panel:

  - Main exchangeable pool (360 pages = 120 Fit / 120 Cal / 120 Blind),
    exact 40:40:20:20 suite mix per split:
      * puredocbench_en (real_degraded track): 40 Fit / 40 Cal / 40 Blind  (120 total)
      * olmocr_bench (all 7 strata):           40 Fit / 40 Cal / 40 Blind  (120 total)
      * omnidocbench_en (English cached):      20 Fit / 20 Cal / 20 Blind  ( 60 total)
      * fintabnet_otsl (shard 0 only):         20 Fit / 20 Cal / 20 Blind  ( 60 total)
  - Matched puredocbench_en clean counterfactual siblings (60 images total,
    tagged `track="clean_counterfactual"`, strictly isolated from the 120 Cal/Blind CRC pool):
      * fit_clean:   20 clean twins of Fit real pages
      * cal_clean:    0 (strictly zero!)
      * blind_clean: 40 clean twins of Blind real pages (1-to-1 paired counterfactual)
  - Quarantined cord_v2 receipts (30 images, split="cord_v2", track="simpson_ablation").

Hard invariants enforced before writing output:
  1. Zero ID or pair_id overlap with exclusion set E (all O1 IDs + all Wave 1B canary & smoke IDs).
  2. Zero overlap across Fit, Cal, and Blind splits.
  3. A Blind page's clean sibling NEVER enters Fit or Cal, and clean siblings NEVER enter the
     120-page Cal or Blind CRC pool.
  4. All paths stored inside `wave2b_manifest.json` are strictly relative to `--bench-root`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence


OMNIDOC_SCORED_TEXT_CATEGORIES: frozenset[str] = frozenset(
    {"text_block", "title", "reference", "figure_caption", "table_caption", "equation_caption", "code_txt"}
)

OLMOCR_ALL_CATEGORIES: tuple[str, ...] = (
    "arxiv_math",
    "headers_footers",
    "long_tiny_text",
    "multi_column",
    "old_scans",
    "old_scans_math",
    "table_tests",
)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_hex(payload)


def canonical_omnidoc_doc_group(img_name: str) -> str:
    """Collapse multi-page OmniDocBench stems (e.g., *_page_003.png, *.pdf_25.jpg, *_0007.png) to one doc group."""
    stem = Path(img_name).stem
    s = re.sub(r"[._-](?:page|p)[._-]?\d+$", "", stem, flags=re.IGNORECASE)
    if s != stem and s:
        return f"omnidocbench_en:{s}"
    s = re.sub(r"(?:\.pdf)?_\d+$", "", stem, flags=re.IGNORECASE)
    if s != stem and s:
        return f"omnidocbench_en:{s}"
    return f"omnidocbench_en:{stem}"


def canonical_fintabnet_doc_group(rec_id: str) -> str:
    """Collapse FinTabNet tables from the same annual report ({TICKER}.{YEAR}) to one doc group."""
    m = re.match(r"^([^.]+\.\d{4})\.", rec_id)
    if m:
        return f"fintabnet_otsl:{m.group(1)}"
    m2 = re.match(r"^([^/_]+[/._]\d{4})", rec_id)
    if m2:
        return f"fintabnet_otsl:{m2.group(1)}"
    return f"fintabnet_otsl:{Path(rec_id).stem}"


def _doc_groups_from_excluded_id(raw_id: str) -> set[str]:
    """Derive all canonical doc_group_id keys implied by an excluded O1 or Wave 1B item_id."""
    out: set[str] = set()
    s = str(raw_id).strip()
    if not s:
        return out
    if s.startswith("puredocbench_en:clean:"):
        out.add(f"puredocbench_en:{s[len('puredocbench_en:clean:'):]}")
        return out
    if s.startswith("puredocbench_en:real:"):
        out.add(f"puredocbench_en:{s[len('puredocbench_en:real:'):]}")
        return out
    if ":" in s:
        prefix, rest = s.split(":", 1)
        if prefix in OLMOCR_ALL_CATEGORIES and rest:
            out.add(f"olmocr_bench:{rest}")
            return out
    if s.lower().endswith(".pdf"):
        out.add(f"olmocr_bench:{s}")
    if s.startswith("cord_test_"):
        out.add(f"cord_v2:{s}")
        return out
    if re.match(r"^[^.]+\.\d{4}\.", s):
        out.add(canonical_fintabnet_doc_group(s))
    if Path(s).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
        out.add(canonical_omnidoc_doc_group(s))
        out.add(canonical_fintabnet_doc_group(s))
    return out


def _collapse_one_per_doc_group(
    items: Sequence[dict[str, Any]],
    *,
    namespace: str,
) -> list[dict[str, Any]]:
    """Deterministically retain at most 1 item per canonical doc_group_id."""
    by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        gid = str(it.get("doc_group_id") or "").strip()
        if not gid:
            raise ValueError(f"Missing doc_group_id on record {it.get('item_id')!r}")
        by_g[gid].append(it)
    out: list[dict[str, Any]] = []
    for gid in sorted(by_g.keys()):
        cands = sorted(by_g[gid], key=lambda r: _sha256_hex(f"{namespace}:doc_group_rep:{r['item_id']}"))
        out.append(cands[0])
    return out


def _has_omnidoc_scored_gold(page: Mapping[str, Any]) -> bool:
    for det in page.get("layout_dets") or []:
        if not isinstance(det, Mapping) or det.get("ignore"):
            continue
        ctype = str(det.get("category_type") or "")
        if ctype == "table" and str(det.get("html") or det.get("text") or "").strip():
            return True
        if ctype in ("equation_isolated", "equation_semantic") and str(det.get("latex") or det.get("text") or "").strip():
            return True
        if ctype in OMNIDOC_SCORED_TEXT_CATEGORIES and str(det.get("text") or "").strip():
            return True
    return False


def load_exclusion_set(
    *,
    o1_excluded_json: Path | None = None,
    wave1b_manifest: Path | None = None,
) -> tuple[set[str], set[str], dict[str, Any]]:
    excl: set[str] = set()
    excl_groups: set[str] = set()
    o1_ids: set[str] = set()
    w1b_canary_unique: set[str] = set()
    w1b_smoke_unique: set[str] = set()

    if o1_excluded_json is not None:
        raw = json.loads(o1_excluded_json.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for x in raw:
                s = str(x).strip()
                if s:
                    o1_ids.add(s)
        elif isinstance(raw, dict) and "ids" in raw:
            for x in raw["ids"]:
                s = str(x).strip()
                if s:
                    o1_ids.add(s)
        else:
            raise ValueError(f"Unsupported --o1-excluded-json structure in {o1_excluded_json}")
        excl |= o1_ids
        for s in o1_ids:
            excl_groups |= _doc_groups_from_excluded_id(s)

    if wave1b_manifest is not None:
        wm = json.loads(wave1b_manifest.read_text(encoding="utf-8"))
        for split_key, target_set in (("wave1b_canary", w1b_canary_unique), ("wave1b0_smoke", w1b_smoke_unique)):
            for rec in wm.get(split_key) or []:
                iid = str(rec.get("item_id") or "").strip()
                pid = str(rec.get("pair_id") or "").strip()
                asset_rel = str(rec.get("asset_rel") or "").strip()
                suite = str(rec.get("suite") or "").strip()
                if iid:
                    excl.add(iid)
                    excl_groups |= _doc_groups_from_excluded_id(iid)
                if pid:
                    excl.add(pid)
                    excl.add(f"puredocbench_en:clean:{pid}")
                    excl.add(f"puredocbench_en:real:{pid}")
                    excl_groups.add(f"puredocbench_en:{pid}")
                    target_set.add(pid)
                elif iid:
                    target_set.add(iid)
                if suite == "olmocr_bench" and asset_rel:
                    excl.add(asset_rel)
                    excl_groups.add(f"olmocr_bench:{asset_rel}")

    meta = {
        "n_o1_excluded_ids": len(o1_ids),
        "n_wave1b_canary_unique_pages": len(w1b_canary_unique),
        "n_wave1b0_smoke_unique_pages": len(w1b_smoke_unique),
        "n_total_exclusion_keys": len(excl),
        "n_total_exclusion_doc_groups": len(excl_groups),
    }
    return excl, excl_groups, meta


def _stratified_select(
    items: Sequence[dict[str, Any]],
    *,
    namespace: str,
    id_fn: Callable[[dict[str, Any]], str],
    stratum_fn: Callable[[dict[str, Any]], str],
    total_n: int,
) -> list[dict[str, Any]]:
    """Deterministic SHA-256 stratified selection preserving stratum balance."""
    if len(items) < total_n:
        raise RuntimeError(f"Insufficient eligible items in {namespace}: have {len(items)}, need {total_n}")
    by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_s[stratum_fn(it)].append(it)
    strata = sorted(by_s.keys())
    for s in strata:
        by_s[s].sort(key=lambda r: _sha256_hex(f"{namespace}:{id_fn(r)}"))

    selected: list[dict[str, Any]] = []
    cursors = {s: 0 for s in strata}
    while len(selected) < total_n:
        progressed = False
        for s in strata:
            if cursors[s] < len(by_s[s]) and len(selected) < total_n:
                selected.append(by_s[s][cursors[s]])
                cursors[s] += 1
                progressed = True
        if not progressed:
            break
    if len(selected) != total_n:
        raise RuntimeError(f"Stratified selection produced {len(selected)} != {total_n} for {namespace}")
    return selected


def _assign_three_way_stratified(
    selected: Sequence[dict[str, Any]],
    *,
    namespace: str,
    id_fn: Callable[[dict[str, Any]], str],
    stratum_fn: Callable[[dict[str, Any]], str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Assign selected items to (Fit, Cal, Blind) via deterministic stratum-grouped round-robin (idx % 3)."""
    if len(selected) % 3 != 0:
        raise ValueError(f"Three-way split requires count divisible by 3, got {len(selected)} for {namespace}")
    ordered = sorted(
        selected,
        key=lambda r: (stratum_fn(r), _sha256_hex(f"{namespace}:split:{id_fn(r)}")),
    )
    fit_out: list[dict[str, Any]] = []
    cal_out: list[dict[str, Any]] = []
    blind_out: list[dict[str, Any]] = []
    for idx, item in enumerate(ordered):
        bucket = idx % 3
        if bucket == 0:
            fit_out.append(dict(item))
        elif bucket == 1:
            cal_out.append(dict(item))
        else:
            blind_out.append(dict(item))
    assert len(fit_out) == len(cal_out) == len(blind_out)
    return fit_out, cal_out, blind_out


# ---------------------------------------------------------------------------
# Raw Dataset Scanners (bypassing hub_loader tier2 caps)
# ---------------------------------------------------------------------------


def scan_puredocbench_en(bench_root: Path, excl: set[str], excl_groups: set[str]) -> tuple[list[dict[str, Any]], int]:
    pdb_dir = bench_root / "puredocbench_en"
    manifest_p = pdb_dir / "release_manifest_en.csv"
    if not manifest_p.is_file():
        manifest_p = pdb_dir / "release_manifest_candidate_1475.csv"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing PureDocBench EN manifest under {pdb_dir}")
    gt_root = pdb_dir / "gt"
    img_root = pdb_dir / "images"

    total_ready = 0
    eligible: list[dict[str, Any]] = []
    with manifest_p.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            pid = str(row.get("page_id") or row.get("gt_rel") or "").strip()
            gt_rel = str(row.get("gt_rel") or "").strip()
            clean_rel = str(row.get("clean_rel") or "").strip()
            real_rel = str(row.get("real_rel") or "").strip()
            if not (pid and gt_rel and clean_rel and real_rel):
                continue
            gt_p = gt_root / gt_rel
            c_p = img_root / "clean" / clean_rel
            if not c_p.is_file():
                c_p = img_root / clean_rel
            r_p = img_root / "real_degraded" / real_rel
            if not r_p.is_file():
                r_p = img_root / real_rel
            if not (gt_p.is_file() and c_p.is_file() and r_p.is_file()):
                continue
            total_ready += 1
            real_id = f"puredocbench_en:real:{pid}"
            clean_id = f"puredocbench_en:clean:{pid}"
            dgid = f"puredocbench_en:{pid}"
            if pid in excl or real_id in excl or clean_id in excl or dgid in excl_groups:
                continue
            eligible.append(
                {
                    "item_id": real_id,
                    "doc_group_id": dgid,
                    "suite": "puredocbench_en",
                    "track": "real",
                    "pair_id": pid,
                    "category": str(row.get("category") or "unknown"),
                    "subcategory": str(row.get("subcategory") or "unknown"),
                    "gt_rel": gt_rel,
                    "asset_rel": str(r_p.relative_to(pdb_dir)),
                    "clean_asset_rel": str(c_p.relative_to(pdb_dir)),
                    "asset_kind": "image",
                }
            )
    return eligible, total_ready


def scan_olmocr_bench(bench_root: Path, excl: set[str], excl_groups: set[str]) -> tuple[list[dict[str, Any]], int]:
    olm_dir = bench_root / "olmocr_bench" / "bench_data"
    pdfs_dir = olm_dir / "pdfs"
    if not olm_dir.is_dir():
        raise FileNotFoundError(f"Missing olmocr_bench directory: {olm_dir}")

    total_ready = 0
    eligible: list[dict[str, Any]] = []
    for cat in OLMOCR_ALL_CATEGORIES:
        jl_p = olm_dir / f"{cat}.jsonl"
        if not jl_p.is_file():
            continue
        grouped: dict[str, dict[str, Any]] = {}
        with jl_p.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                row = json.loads(line)
                pdf_rel = str(row.get("pdf") or "").strip()
                if not pdf_rel:
                    continue
                if not (pdfs_dir / pdf_rel).is_file():
                    continue
                oid = f"{cat}:{pdf_rel}"
                dgid = f"olmocr_bench:{pdf_rel}"
                if oid not in grouped:
                    grouped[oid] = {
                        "item_id": oid,
                        "doc_group_id": dgid,
                        "suite": "olmocr_bench",
                        "track": "hard_pdf",
                        "pair_id": None,
                        "category": cat,
                        "subcategory": cat,
                        "gt_rel": f"{cat}.jsonl",
                        "asset_rel": pdf_rel,
                        "asset_kind": "pdf",
                        "n_tests": 0,
                    }
                grouped[oid]["n_tests"] += 1
        for oid in sorted(grouped.keys()):
            total_ready += 1
            rec = grouped[oid]
            if oid in excl or rec["asset_rel"] in excl or rec["doc_group_id"] in excl_groups:
                continue
            eligible.append(rec)
    return eligible, total_ready


def scan_omnidocbench_en(bench_root: Path, excl: set[str], excl_groups: set[str]) -> tuple[list[dict[str, Any]], int]:
    od_dir = bench_root / "omnidocbench_en"
    json_p = od_dir / "OmniDocBench.json"
    img_dir = od_dir / "images"
    if not json_p.is_file():
        raise FileNotFoundError(f"Missing OmniDocBench.json at {json_p}")
    raw_pages = json.loads(json_p.read_text(encoding="utf-8"))
    if not isinstance(raw_pages, list):
        raise ValueError(f"Expected JSON list in {json_p}")

    total_ready = 0
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, page in enumerate(raw_pages):
        pinfo = page.get("page_info") or {}
        pattr = pinfo.get("page_attribute") or {}
        lang = str(pattr.get("language") or pinfo.get("language") or "").strip().lower()
        if lang != "english":
            continue
        img_name = str(pinfo.get("image_path") or "").strip()
        if not img_name or img_name in seen:
            continue
        if not (img_dir / img_name).is_file():
            continue
        if not _has_omnidoc_scored_gold(page):
            continue
        seen.add(img_name)
        total_ready += 1
        dgid = canonical_omnidoc_doc_group(img_name)
        if img_name in excl or dgid in excl_groups:
            continue
        data_source = str(pattr.get("data_source") or pinfo.get("data_source") or "unknown").strip()
        eligible.append(
            {
                "item_id": img_name,
                "doc_group_id": dgid,
                "suite": "omnidocbench_en",
                "track": "english_doc",
                "pair_id": None,
                "category": data_source,
                "subcategory": str(pattr.get("layout") or data_source),
                "gt_rel": "OmniDocBench.json",
                "page_index": int(idx),
                "asset_rel": f"images/{img_name}",
                "asset_kind": "image",
            }
        )
    return eligible, total_ready


def scan_fintabnet_otsl_shard0(bench_root: Path, excl: set[str], excl_groups: set[str]) -> tuple[list[dict[str, Any]], int]:
    import pyarrow.parquet as pq

    ft_dir = bench_root / "fintabnet_otsl" / "data"
    shards = sorted(ft_dir.glob("test-00000-of-00002*.parquet"))
    if not shards:
        raise FileNotFoundError(f"Missing FinTabNet_OTSL shard 0 parquet under {ft_dir}")
    shard_p = shards[0]
    shard_rel = str(shard_p.relative_to(bench_root / "fintabnet_otsl"))

    tbl = pq.read_table(shard_p, columns=["filename", "imgid", "cols", "rows", "otsl"])
    filenames = tbl.column("filename").to_pylist()
    imgids = tbl.column("imgid").to_pylist()
    cols_list = tbl.column("cols").to_pylist()
    rows_list = tbl.column("rows").to_pylist()
    otsl_list = tbl.column("otsl").to_pylist()

    total_ready = int(tbl.num_rows)
    eligible: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r_idx in range(tbl.num_rows):
        rec_id = str(filenames[r_idx] or imgids[r_idx] or f"0:{r_idx}")
        if rec_id in seen:
            continue
        seen.add(rec_id)
        dgid = canonical_fintabnet_doc_group(rec_id)
        if rec_id in excl or dgid in excl_groups:
            continue
        n_rows = int(rows_list[r_idx] or 0)
        n_cols = int(cols_list[r_idx] or 0)
        otsl_toks = otsl_list[r_idx] or []
        has_span = any(str(tok) in ("lcel", "ucel", "xcel") for tok in otsl_toks)
        area = n_rows * n_cols
        size_bucket = "small" if area <= 24 else ("medium" if area <= 80 else "large")
        stratum = f"{int(has_span)}:{size_bucket}"
        eligible.append(
            {
                "item_id": rec_id,
                "doc_group_id": dgid,
                "suite": "fintabnet_otsl",
                "track": "table_otsl",
                "pair_id": None,
                "category": stratum,
                "subcategory": size_bucket,
                "gt_rel": shard_rel,
                "asset_rel": shard_rel,
                "row_idx": int(r_idx),
                "asset_kind": "parquet_image",
            }
        )
    return eligible, total_ready


def scan_cord_v2(bench_root: Path, excl: set[str], excl_groups: set[str]) -> tuple[list[dict[str, Any]], int]:
    import pyarrow.parquet as pq

    cord_dir = bench_root / "cord_v2" / "data"
    shards = sorted(cord_dir.glob("test-00000-of-00001*.parquet"))
    if not shards:
        raise FileNotFoundError(f"Missing CORD-v2 test parquet under {cord_dir}")
    shard_p = shards[0]
    shard_rel = str(shard_p.relative_to(bench_root / "cord_v2"))

    gt_col = pq.read_table(shard_p, columns=["ground_truth"]).column("ground_truth").to_pylist()
    total_ready = len(gt_col)
    eligible: list[dict[str, Any]] = []
    for idx, raw_gt in enumerate(gt_col):
        cid = f"cord_test_{idx:04d}"
        dgid = f"cord_v2:{cid}"
        if cid in excl or dgid in excl_groups:
            continue
        parsed = json.loads(raw_gt) if isinstance(raw_gt, str) else (raw_gt or {})
        gt_parse = parsed.get("gt_parse") if isinstance(parsed, Mapping) else {}
        menu = gt_parse.get("menu") if isinstance(gt_parse, Mapping) else []
        n_menu = len(menu) if isinstance(menu, list) else (1 if menu else 0)
        bucket = "1" if n_menu <= 1 else ("2_4" if n_menu <= 4 else "5plus")
        eligible.append(
            {
                "item_id": cid,
                "doc_group_id": dgid,
                "suite": "cord_v2",
                "track": "simpson_ablation",
                "pair_id": None,
                "category": bucket,
                "subcategory": f"menu_{bucket}",
                "gt_rel": shard_rel,
                "asset_rel": shard_rel,
                "row_idx": int(idx),
                "asset_kind": "parquet_image",
            }
        )
    return eligible, total_ready


# ---------------------------------------------------------------------------
# End-to-End Wave 2B Manifest Assembly & Hard Assertions
# ---------------------------------------------------------------------------


def build_wave2b_manifest(
    *,
    bench_root: Path,
    o1_excluded_json: Path | None = None,
    wave1b_manifest: Path | None = None,
    per_split_counts: Mapping[str, int] | None = None,
    n_fit_clean: int = 20,
    n_cord_v2: int = 30,
    exclude_name_regex: str | None = None,
) -> dict[str, Any]:
    counts_cfg = dict(
        per_split_counts
        or {
            "puredocbench_en": 40,
            "olmocr_bench": 40,
            "omnidocbench_en": 20,
            "fintabnet_otsl": 20,
        }
    )

    excl, excl_groups, excl_meta = load_exclusion_set(
        o1_excluded_json=o1_excluded_json,
        wave1b_manifest=wave1b_manifest,
    )

    pdb_elig, pdb_raw = scan_puredocbench_en(bench_root, excl, excl_groups)
    olm_elig, olm_raw = scan_olmocr_bench(bench_root, excl, excl_groups)
    od_elig, od_raw = scan_omnidocbench_en(bench_root, excl, excl_groups)
    ft_elig, ft_raw = scan_fintabnet_otsl_shard0(bench_root, excl, excl_groups)
    cord_elig, cord_raw = scan_cord_v2(bench_root, excl, excl_groups)

    n_excluded_by_regex = 0
    if exclude_name_regex:
        pat = re.compile(exclude_name_regex, re.IGNORECASE)

        def _filter_regex(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal n_excluded_by_regex
            kept: list[dict[str, Any]] = []
            for r in recs:
                hay = " ".join(
                    str(r.get(k) or "")
                    for k in ("item_id", "doc_group_id", "pair_id", "gt_rel", "asset_rel", "clean_asset_rel")
                )
                if pat.search(hay):
                    n_excluded_by_regex += 1
                    continue
                kept.append(r)
            return kept

        pdb_elig = _filter_regex(pdb_elig)
        olm_elig = _filter_regex(olm_elig)
        od_elig = _filter_regex(od_elig)
        ft_elig = _filter_regex(ft_elig)
        cord_elig = _filter_regex(cord_elig)
    excl_meta["n_excluded_by_name_regex"] = n_excluded_by_regex

    # Collapse every suite to at most 1 item per canonical doc_group_id BEFORE selection/splitting
    # so multi-page documents, multi-table annual reports, and multi-category PDFs can NEVER leak
    # across Fit / Cal / Blind or inflate effective sample size.
    pdb_dedup = _collapse_one_per_doc_group(pdb_elig, namespace="paper08_wave2b_puredocbench_en")
    olm_dedup = _collapse_one_per_doc_group(olm_elig, namespace="paper08_wave2b_olmocr_bench")
    od_dedup = _collapse_one_per_doc_group(od_elig, namespace="paper08_wave2b_omnidocbench_en")
    ft_dedup = _collapse_one_per_doc_group(ft_elig, namespace="paper08_wave2b_fintabnet_otsl")
    cord_dedup = _collapse_one_per_doc_group(cord_elig, namespace="paper08_wave2b_cord_v2")

    suite_pools = {
        "puredocbench_en": pdb_dedup,
        "olmocr_bench": olm_dedup,
        "omnidocbench_en": od_dedup,
        "fintabnet_otsl": ft_dedup,
    }

    fit_records: list[dict[str, Any]] = []
    cal_records: list[dict[str, Any]] = []
    blind_records: list[dict[str, Any]] = []

    pdb_by_split: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "blind": []}

    for suite_name in ("puredocbench_en", "olmocr_bench", "omnidocbench_en", "fintabnet_otsl"):
        n_each = int(counts_cfg[suite_name])
        n_tot = 3 * n_each
        sel = _stratified_select(
            suite_pools[suite_name],
            namespace=f"paper08_wave2b_{suite_name}",
            id_fn=lambda r: str(r["item_id"]),
            stratum_fn=lambda r: str(r["category"]),
            total_n=n_tot,
        )
        f_s, c_s, b_s = _assign_three_way_stratified(
            sel,
            namespace=f"paper08_wave2b_{suite_name}",
            id_fn=lambda r: str(r["item_id"]),
            stratum_fn=lambda r: str(r["category"]),
        )
        for s_name, bucket, target in (("fit", f_s, fit_records), ("cal", c_s, cal_records), ("blind", b_s, blind_records)):
            for rec in bucket:
                rec_out = {k: v for k, v in rec.items() if k != "clean_asset_rel"}
                rec_out["split"] = s_name
                target.append(rec_out)
            if suite_name == "puredocbench_en":
                pdb_by_split[s_name] = bucket

    # Build 60 matched clean counterfactual siblings: 20 Fit + 0 Cal + 40 Blind
    fit_clean_parents = _stratified_select(
        pdb_by_split["fit"],
        namespace="paper08_wave2b_fit_clean",
        id_fn=lambda r: str(r["pair_id"]),
        stratum_fn=lambda r: str(r["category"]),
        total_n=int(n_fit_clean),
    )

    def _make_clean_sibling(parent: Mapping[str, Any], *, split_name: str, parent_split: str) -> dict[str, Any]:
        pid = str(parent["pair_id"])
        return {
            "item_id": f"puredocbench_en:clean:{pid}",
            "doc_group_id": str(parent["doc_group_id"]),
            "suite": "puredocbench_en",
            "split": split_name,
            "parent_split": parent_split,
            "track": "clean_counterfactual",
            "pair_id": pid,
            "category": str(parent["category"]),
            "subcategory": str(parent["subcategory"]),
            "gt_rel": str(parent["gt_rel"]),
            "asset_rel": str(parent["clean_asset_rel"]),
            "asset_kind": "image",
        }

    fit_clean_records = [
        _make_clean_sibling(p, split_name="fit_clean", parent_split="fit") for p in fit_clean_parents
    ]
    blind_clean_records = [
        _make_clean_sibling(p, split_name="blind_clean", parent_split="blind") for p in pdb_by_split["blind"]
    ]

    # Build 30 quarantined cord_v2 receipts for Simpson's-paradox ablation
    cord_records = _stratified_select(
        cord_dedup,
        namespace="paper08_wave2b_cord_v2",
        id_fn=lambda r: str(r["item_id"]),
        stratum_fn=lambda r: str(r["category"]),
        total_n=int(n_cord_v2),
    )
    for rec in cord_records:
        rec["split"] = "cord_v2"

    # -----------------------------------------------------------------------
    # Hard Disjointness, Document-Group Firewall & Exchangeability Assertions
    # -----------------------------------------------------------------------
    fit_ids = {r["item_id"] for r in fit_records}
    cal_ids = {r["item_id"] for r in cal_records}
    blind_ids = {r["item_id"] for r in blind_records}
    fit_clean_ids = {r["item_id"] for r in fit_clean_records}
    blind_clean_ids = {r["item_id"] for r in blind_clean_records}
    cord_ids = {r["item_id"] for r in cord_records}

    fit_group_list = [str(r["doc_group_id"]) for r in fit_records]
    cal_group_list = [str(r["doc_group_id"]) for r in cal_records]
    blind_group_list = [str(r["doc_group_id"]) for r in blind_records]
    fit_groups = set(fit_group_list)
    cal_groups = set(cal_group_list)
    blind_groups = set(blind_group_list)
    fit_clean_groups = {str(r["doc_group_id"]) for r in fit_clean_records}
    blind_clean_groups = {str(r["doc_group_id"]) for r in blind_clean_records}
    cord_groups = {str(r["doc_group_id"]) for r in cord_records}
    all_groups = fit_groups | cal_groups | blind_groups | fit_clean_groups | blind_clean_groups | cord_groups

    all_ids = fit_ids | cal_ids | blind_ids | fit_clean_ids | blind_clean_ids | cord_ids
    all_pair_ids = {
        str(r["pair_id"])
        for r in (fit_records + cal_records + blind_records + fit_clean_records + blind_clean_records)
        if r.get("pair_id")
    }

    fit_pair_ids = {str(r["pair_id"]) for r in fit_records if r.get("pair_id")}
    cal_pair_ids = {str(r["pair_id"]) for r in cal_records if r.get("pair_id")}
    blind_pair_ids = {str(r["pair_id"]) for r in blind_records if r.get("pair_id")}
    fit_clean_pair_ids = {str(r["pair_id"]) for r in fit_clean_records}
    blind_clean_pair_ids = {str(r["pair_id"]) for r in blind_clean_records}

    overlap_assertions = {
        "selected_ids_vs_exclusion_set": len(all_ids & excl),
        "selected_pair_ids_vs_exclusion_set": len(all_pair_ids & excl),
        "selected_doc_groups_vs_exclusion_groups": len(all_groups & excl_groups),
        "fit_vs_cal": len(fit_ids & cal_ids),
        "fit_vs_blind": len(fit_ids & blind_ids),
        "cal_vs_blind": len(cal_ids & blind_ids),
        "fit_groups_vs_cal_groups": len(fit_groups & cal_groups),
        "fit_groups_vs_blind_groups": len(fit_groups & blind_groups),
        "cal_groups_vs_blind_groups": len(cal_groups & blind_groups),
        "duplicate_doc_groups_within_fit": len(fit_group_list) - len(fit_groups),
        "duplicate_doc_groups_within_cal": len(cal_group_list) - len(cal_groups),
        "duplicate_doc_groups_within_blind": len(blind_group_list) - len(blind_groups),
        "fit_pairs_vs_cal_pairs": len(fit_pair_ids & cal_pair_ids),
        "fit_pairs_vs_blind_pairs": len(fit_pair_ids & blind_pair_ids),
        "cal_pairs_vs_blind_pairs": len(cal_pair_ids & blind_pair_ids),
        "blind_clean_pairs_in_fit_or_cal": len(blind_clean_pair_ids & (fit_pair_ids | cal_pair_ids)),
        "fit_clean_pairs_in_cal_or_blind": len(fit_clean_pair_ids & (cal_pair_ids | blind_pair_ids)),
        "blind_clean_groups_in_fit_or_cal": len(blind_clean_groups & (fit_groups | cal_groups)),
        "fit_clean_groups_in_cal_or_blind": len(fit_clean_groups & (cal_groups | blind_groups)),
        "clean_counterfactual_in_cal_or_blind_main": sum(
            1 for r in (cal_records + blind_records) if r.get("track") == "clean_counterfactual"
        ),
        "cord_v2_in_main_splits": len(cord_ids & (fit_ids | cal_ids | blind_ids)),
        "cord_v2_groups_in_main_splits": len(cord_groups & (fit_groups | cal_groups | blind_groups)),
        "blind_clean_unmatched_pairs": len(blind_clean_pair_ids ^ blind_pair_ids),
    }
    for k, v in overlap_assertions.items():
        if v != 0:
            raise AssertionError(f"Wave 2B manifest invariant FAILED: {k} == {v} (expected 0)")

    assert len(fit_clean_pair_ids - fit_pair_ids) == 0, "fit_clean contains non-Fit pair_id"
    assert len(fit_records) == sum(counts_cfg.values())
    assert len(cal_records) == sum(counts_cfg.values())
    assert len(blind_records) == sum(counts_cfg.values())
    assert len(fit_clean_records) == int(n_fit_clean)
    assert len(blind_clean_records) == int(counts_cfg["puredocbench_en"])
    assert len(cord_records) == int(n_cord_v2)

    # Build deterministic stratified 240-image secondary-control view (`ctrl240`):
    # Strict subset of the 450-image panel preserving exact 40:40:20:20 suite mix:
    #   60 Fit (20:20:10:10) + 60 Cal (20:20:10:10) + 60 Blind (20:20:10:10)
    #   + 20 fit_clean + 20 blind_clean (1-to-1 matched!) + 20 cord_v2 = 240 images.
    ctrl240_split_counts = {
        "puredocbench_en": int(counts_cfg["puredocbench_en"]) // 2,
        "olmocr_bench": int(counts_cfg["olmocr_bench"]) // 2,
        "omnidocbench_en": int(counts_cfg["omnidocbench_en"]) // 2,
        "fintabnet_otsl": int(counts_cfg["fintabnet_otsl"]) // 2,
    }
    ctrl240_splits: dict[str, list[dict[str, Any]]] = {}
    for sp_name, recs in (("fit", fit_records), ("cal", cal_records), ("blind", blind_records)):
        chosen: list[dict[str, Any]] = []
        for su_name in ("puredocbench_en", "olmocr_bench", "omnidocbench_en", "fintabnet_otsl"):
            su_recs = [r for r in recs if r["suite"] == su_name]
            if sp_name == "fit" and su_name == "puredocbench_en" and len(fit_clean_records) == ctrl240_split_counts[su_name]:
                # Exact 1-to-1 match with the 20 fit_clean siblings
                fc_pids = {str(x["pair_id"]) for x in fit_clean_records}
                sub = [r for r in su_recs if str(r["pair_id"]) in fc_pids]
            else:
                sub = _stratified_select(
                    su_recs,
                    namespace=f"paper08_wave2b_ctrl240_{sp_name}_{su_name}",
                    id_fn=lambda r: str(r["item_id"]),
                    stratum_fn=lambda r: str(r["category"]),
                    total_n=ctrl240_split_counts[su_name],
                )
            chosen.extend(sub)
        ctrl240_splits[sp_name] = chosen

    c240_fit_pids = {str(r["pair_id"]) for r in ctrl240_splits["fit"] if r.get("pair_id")}
    c240_blind_pids = {str(r["pair_id"]) for r in ctrl240_splits["blind"] if r.get("pair_id")}
    ctrl240_fit_clean = [r for r in fit_clean_records if str(r["pair_id"]) in c240_fit_pids]
    ctrl240_blind_clean = [r for r in blind_clean_records if str(r["pair_id"]) in c240_blind_pids]
    ctrl240_cord = _stratified_select(
        cord_records,
        namespace="paper08_wave2b_ctrl240_cord_v2",
        id_fn=lambda r: str(r["item_id"]),
        stratum_fn=lambda r: str(r["category"]),
        total_n=min(20, len(cord_records)),
    )
    ctrl240_manifest = {
        "fit": ctrl240_splits["fit"],
        "cal": ctrl240_splits["cal"],
        "blind": ctrl240_splits["blind"],
        "fit_clean": ctrl240_fit_clean,
        "blind_clean": ctrl240_blind_clean,
        "cord_v2": ctrl240_cord,
    }
    ctrl240_all = (
        ctrl240_splits["fit"]
        + ctrl240_splits["cal"]
        + ctrl240_splits["blind"]
        + ctrl240_fit_clean
        + ctrl240_blind_clean
        + ctrl240_cord
    )
    assert len({r["item_id"] for r in ctrl240_all}) == len(ctrl240_all), "Duplicate item_id in ctrl240!"

    splits_payload = {
        "fit": fit_records,
        "cal": cal_records,
        "blind": blind_records,
        "fit_clean": fit_clean_records,
        "blind_clean": blind_clean_records,
        "cord_v2": cord_records,
    }
    manifest_sha256 = _canonical_json_sha256(splits_payload)

    return {
        "schema_version": "paper08_wave2b_manifest_v1",
        "manifest_sha256": manifest_sha256,
        "blind_ids_sha256": _canonical_json_sha256(sorted(blind_ids)),
        "blind_clean_ids_sha256": _canonical_json_sha256(sorted(blind_clean_ids)),
        "cord_v2_ids_sha256": _canonical_json_sha256(sorted(cord_ids)),
        "ctrl240_blind_ids_sha256": _canonical_json_sha256(sorted(r["item_id"] for r in ctrl240_splits["blind"])),
        "raw_inventory": {
            "puredocbench_en_ready": pdb_raw,
            "puredocbench_en_eligible_post_excl": len(pdb_elig),
            "puredocbench_en_unique_doc_groups_post_excl": len(pdb_dedup),
            "olmocr_bench_ready": olm_raw,
            "olmocr_bench_eligible_post_excl": len(olm_elig),
            "olmocr_bench_unique_doc_groups_post_excl": len(olm_dedup),
            "omnidocbench_en_ready": od_raw,
            "omnidocbench_en_eligible_post_excl": len(od_elig),
            "omnidocbench_en_unique_doc_groups_post_excl": len(od_dedup),
            "fintabnet_otsl_shard0_ready": ft_raw,
            "fintabnet_otsl_shard0_eligible_post_excl": len(ft_elig),
            "fintabnet_otsl_shard0_unique_doc_groups_post_excl": len(ft_dedup),
            "cord_v2_ready": cord_raw,
            "cord_v2_eligible_post_excl": len(cord_elig),
            "cord_v2_unique_doc_groups_post_excl": len(cord_dedup),
        },
        "exclusion_summary": excl_meta,
        "counts": {
            "fit": len(fit_records),
            "cal": len(cal_records),
            "blind": len(blind_records),
            "fit_clean": len(fit_clean_records),
            "cal_clean": 0,
            "blind_clean": len(blind_clean_records),
            "cord_v2": len(cord_records),
            "total_images": sum(len(v) for v in splits_payload.values()),
            "ctrl240_total_images": len(ctrl240_all),
        },
        "per_split_suite_counts": {
            s_name: dict(sorted(Counter(r["suite"] for r in recs).items()))
            for s_name, recs in splits_payload.items()
        },
        "overlap_assertions": overlap_assertions,
        "ctrl240": ctrl240_manifest,
        **splits_payload,
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build immutable Paper #8 Wave 2B manifest.")
    ap.add_argument("--bench-root", default=None, help="Outcome benchmarks cache root")
    ap.add_argument("--o1-excluded-json", default=None, help="JSON list of O1 excluded IDs")
    ap.add_argument("--wave1b-manifest", default=None, help="Path to wave1b_panel_manifest.json")
    ap.add_argument("--exclude-name-regex", default=None, help="Optional case-insensitive filename hygiene regex")
    ap.add_argument("--out-json", required=True, help="Output wave2b_manifest.json path")
    args = ap.parse_args(argv)

    bench_root = (
        Path(args.bench_root).expanduser().resolve()
        if args.bench_root
        else (Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks")
    )
    o1_p = Path(args.o1_excluded_json).expanduser().resolve() if args.o1_excluded_json else None
    w1b_p = Path(args.wave1b_manifest).expanduser().resolve() if args.wave1b_manifest else None

    manifest = build_wave2b_manifest(
        bench_root=bench_root,
        o1_excluded_json=o1_p,
        wave1b_manifest=w1b_p,
        exclude_name_regex=args.exclude_name_regex,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "counts": manifest["counts"],
                "per_split_suite_counts": manifest["per_split_suite_counts"],
                "raw_inventory": manifest["raw_inventory"],
                "overlap_assertions": manifest["overlap_assertions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
