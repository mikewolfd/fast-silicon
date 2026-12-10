"""Pinned hardest-slice selection & filtering for the ``fast-silicon`` gauntlet benchmarks.

Combines:
1. Empirical per-item difficulty and cross-run variance mined from saved
   ``benchmark_outcomes.py`` receipts (``docs/benchmarks/`` and ``artifacts/``),
   prioritizing active-frontier / high-flip items (strongest regression detectors)
   plus unsolved stress items (headroom for improvements) while dropping items
   saturated at ``1.0`` across every run.
2. Structural dataset metadata (e.g., MATH Level 5, BFCL ``parallel_multiple`` /
   ``live_multiple`` / ``irrelevance``, JSONSchemaBench ``Github_hard``,
   LongEmbed 16K/32K passkey, FinTabNet ``large`` + ``has_span``, OmniDoc
   ``table_hard`` / ``equation_hard``, CORD ``5plus``, olmOCR tiny-text/math/tables).

Pure CPU / zero MLX imports.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence
import warnings

from .hub_loader import (
    load_banking77,
    load_bfcl_v3,
    load_clinc_oos,
    load_cord_v2,
    load_doclaynet_gov,
    load_fintabnet_otsl,
    load_ifbench_test,
    load_ifeval,
    load_jsonschemabench,
    load_legalbench_rag,
    load_liquidai_extraction,
    load_livebench_reasoning,
    load_lockfile,
    load_longembed_subset,
    load_math_500,
    load_mmlu_redux,
    load_nanobeir_subset,
    load_olmocr_bench,
    load_omnidocbench_en,
    load_puredocbench_legal_gov,
    load_ragtruth,
    load_reward_bench_2,
    load_vrdu,
    resolve_cache_dir,
    resolve_lockfile_path,
)

DEFAULT_HARDEST_MANIFEST_FILENAME = "hardest_gauntlet.lock.json"
DEFAULT_OCR_HARD_SLICE_FILENAME = "ocr_hard_slice_v2.json"
DEFAULT_QWEN4_RUNG2_FILENAME = "qwen4-rung2-inputs.json"
HARDEST_MANIFEST_SCHEMA_VERSION = 1

# Profiles supported by configs/hardest_gauntlet.lock.json
GAUNTLET_PROFILES: tuple[str, ...] = (
    "standard",
    "text-2m",
    "medium-2m",
    "long-context",
    "long-context-fast",
    "ocr-hard-fast",
    "ocr-hard-full",
    "gov-ocr",
    "gov-ocr-fast",
)

# Package rosters per profile (ordered shortest-first for fastest feedback)
GAUNTLET_PROFILE_PACKAGES: dict[str, tuple[str, ...]] = {
    "text-2m": (
        "fast-bge-small",
        "fast-embeddinggemma-2",
        "fast-pplx",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    ),
    "medium-2m": (
        "fast-bge-small",
        "fast-embeddinggemma-2",
        "fast-pplx",
        "fast-decision-models",
        "fast-ocr",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    ),
    "long-context": (
        "fast-pplx",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    ),
    "long-context-fast": (
        "fast-pplx",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    ),
    "standard": (
        "fast-bge-small",
        "fast-embeddinggemma-2",
        "fast-pplx",
        "fast-decision-models",
        "fast-ocr",
        "fast-gemma4",
        "fast-qwen3",
        "fast-gpt-oss",
        "fast-qwen4",
    ),
    "ocr-hard-fast": ("fast-ocr",),
    "ocr-hard-full": ("fast-ocr",),
    "gov-ocr": ("fast-ocr",),
    "gov-ocr-fast": ("fast-ocr",),
}

# Proportional 25-page fast quota spanning all 10 strata of configs/ocr_hard_slice_v2.json
OCR_HARD_FAST_STRATUM_QUOTAS: dict[str, int] = {
    "gov_legal_photo": 6,
    "table_heavy": 4,
    "gov_digital": 3,
    "formula_heavy": 3,
    "cjk_in_en": 2,
    "multi_column": 2,
    "other_dense": 2,
    "gov_archival_scan": 1,
    "ppt_slide": 1,
    "academic_textbook": 1,
}

OCR_HARD_SLICE_SUITES: tuple[str, ...] = (
    "olmocr_bench",
    "fintabnet_otsl",
    "omnidocbench_en",
    "us_gov_ocr",
    "puredocbench_en",
)

HEAVY_PACKAGES: frozenset[str] = frozenset({"fast-gpt-oss", "fast-qwen4", "public-gpt-oss", "public-qwen4"})

# Canonical 1-to-1 mapping from each `fast-*` package to its fastest commonly available
# stock MLX-optimized non-harness HuggingFace baseline (excluding CoreAI/CoreML/CPU tools).
STOCK_MLX_FOR_FAST_PACKAGE: dict[str, tuple[str, ...]] = {
    "fast-bge-small": ("public-bge-small",),
    "fast-embeddinggemma-2": ("public-embeddinggemma-2",),
    "fast-pplx": ("public-pplx",),
    "fast-decision-models": ("public-laya", "public-kev-0.8b"),
    "fast-gemma4": ("public-gemma4",),
    "fast-qwen3": ("public-qwen3.5",),
    "fast-gpt-oss": ("public-gpt-oss",),
    "fast-qwen4": ("public-qwen4",),
    "fast-ocr": ("public-ovis-mlx-vlm",),
    "fast-gemma4-vision": ("public-ovis-mlx-vlm",),
}


def resolve_hardest_manifest_path(manifest_path: str | Path | None = None) -> Path:
    """Locate ``configs/hardest_gauntlet.lock.json``."""
    if manifest_path is not None:
        return Path(manifest_path).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "configs" / DEFAULT_HARDEST_MANIFEST_FILENAME
        if cand.exists():
            return cand
    return Path.cwd() / "configs" / DEFAULT_HARDEST_MANIFEST_FILENAME


def load_hardest_manifest(manifest_path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load and validate the pinned hardest-gauntlet JSON manifest."""
    path = resolve_hardest_manifest_path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Hardest-gauntlet manifest not found at {path}. "
            "Run `scripts/benchmark_hardest.py --rebuild-manifest` to generate it."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "profiles" not in data:
        raise ValueError(f"Malformed hardest-gauntlet manifest at {path}")
    return data, path


def get_profile_datasets(manifest: Mapping[str, Any], profile: str) -> dict[str, Any]:
    """Return the per-dataset selection dict for ``profile``."""
    profiles = manifest.get("profiles")
    if not isinstance(profiles, Mapping) or profile not in profiles:
        avail = sorted(profiles.keys()) if isinstance(profiles, Mapping) else []
        raise ValueError(f"Unknown gauntlet profile {profile!r}; available: {avail}")
    ds = profiles[profile].get("datasets")
    if not isinstance(ds, Mapping):
        raise ValueError(f"Gauntlet profile {profile!r} missing 'datasets' mapping")
    return dict(ds)


def gauntlet_item_key(dataset: str, item: Mapping[str, Any]) -> str:
    """Return the canonical unique key for ``item`` inside ``dataset``.

    Note: ``reward_bench_2`` reuses numeric IDs across subsets (e.g., ``id="8"``
    appears in both ``Factuality`` and ``Precise IF``), so its canonical key is
    ``"<subset>::<id>"``.
    """
    if dataset == "reward_bench_2":
        return f"{item.get('subset', '')}::{item.get('id', '')}"
    return str(item.get("id", ""))


def filter_list_by_gauntlet(
    items: Sequence[dict[str, Any]],
    dataset: str,
    profile_datasets: Mapping[str, Any],
    *,
    strict: bool = True,
) -> list[dict[str, Any]]:
    """Filter and deterministically order a list-shaped dataset by pinned manifest IDs."""
    spec = profile_datasets.get(dataset)
    if spec is None:
        return list(items)
    want_ids = [str(x) for x in spec.get("item_ids", [])]
    if not want_ids:
        return []
    by_key: dict[str, dict[str, Any]] = {}
    for it in items:
        k = gauntlet_item_key(dataset, it)
        if k not in by_key:
            by_key[k] = it
    out: list[dict[str, Any]] = []
    missing: list[str] = []
    for k in want_ids:
        if k in by_key:
            out.append(by_key[k])
        else:
            missing.append(k)
    if strict and missing:
        raise ValueError(
            f"Hardest-gauntlet manifest references {len(missing)} missing {dataset} item(s): {missing[:5]}"
        )
    return out


def filter_clinc_pack_by_gauntlet(
    pack: Mapping[str, Any],
    profile_datasets: Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Filter a ``load_clinc_oos`` pack while keeping ``intent_names`` and ``domains`` intact."""
    out = dict(pack)
    out["items"] = filter_list_by_gauntlet(
        pack["items"], "clinc_oos", profile_datasets, strict=strict
    )
    return out


def filter_nanobeir_pack_by_gauntlet(
    pack: Mapping[str, Any],
    subset: str,
    profile_datasets: Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Filter a NanoBEIR pack to the pinned hardest queries and compact hard-doc corpus."""
    spec = profile_datasets.get(subset)
    if spec is None:
        return dict(pack)
    want_qids = [str(x) for x in spec.get("query_ids", [])]
    want_cids = [str(x) for x in spec.get("corpus_ids", [])]
    queries = pack["queries"]
    qrels = pack["qrels"]
    corpus = pack["corpus"]

    missing_q = [qid for qid in want_qids if qid not in queries]
    if strict and missing_q:
        raise ValueError(f"Hardest-gauntlet missing {subset} query IDs: {missing_q[:5]}")
    filt_q = {qid: queries[qid] for qid in want_qids if qid in queries}
    filt_qr = {qid: qrels[qid] for qid in want_qids if qid in qrels}

    if want_cids:
        keep_cids = set(want_cids)
        # Always guarantee every gold doc for kept queries is present
        for rels in filt_qr.values():
            keep_cids.update(rels.keys())
        filt_corpus = {cid: corpus[cid] for cid in sorted(keep_cids) if cid in corpus}
    else:
        filt_corpus = dict(corpus)

    out = dict(pack)
    out["queries"] = filt_q
    out["qrels"] = filt_qr
    out["corpus"] = filt_corpus
    return out


def filter_legalbench_pack_by_gauntlet(
    pack: Mapping[str, Any],
    profile_datasets: Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Filter a ``load_legalbench_rag`` pack to pinned hardest contracts and queries."""
    spec = profile_datasets.get("legalbench_rag")
    if spec is None:
        return dict(pack)
    want_qids = [str(x) for x in spec.get("query_ids", [])]
    want_docs = [str(x) for x in spec.get("doc_ids", [])]

    by_qid = {str(q["id"]): q for q in pack["queries"]}
    missing_q = [qid for qid in want_qids if qid not in by_qid]
    if strict and missing_q:
        raise ValueError(f"Hardest-gauntlet missing legalbench_rag query IDs: {missing_q[:5]}")
    filt_queries = [by_qid[qid] for qid in want_qids if qid in by_qid]

    keep_docs = set(want_docs)
    for q in filt_queries:
        for span in q.get("gold_spans", ()):
            if isinstance(span, (list, tuple)) and span:
                keep_docs.add(str(span[0]))

    corpus_texts = pack["corpus_texts"]
    filt_corpus = {dk: corpus_texts[dk] for dk in sorted(keep_docs) if dk in corpus_texts}
    subsets = sorted({str(q["subset"]) for q in filt_queries})

    out = dict(pack)
    out["queries"] = filt_queries
    out["corpus_texts"] = filt_corpus
    out["subsets"] = subsets
    return out


def filter_longembed_pack_by_gauntlet(
    pack: Mapping[str, Any],
    subset: str,
    profile_datasets: Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Filter a LongEmbed pack (e.g. ``longembed_passkey``) to pinned 16K/32K queries & docs."""
    key = f"longembed_{subset}" if not subset.startswith("longembed_") else subset
    spec = profile_datasets.get(key)
    if spec is None:
        return dict(pack)
    want_qids = [str(x) for x in spec.get("query_ids", [])]
    want_cids = [str(x) for x in spec.get("corpus_ids", [])]

    queries = pack["queries"]
    qrels = pack["qrels"]
    corpus = pack["corpus"]
    qcl = pack.get("query_context_lengths", {})

    missing_q = [qid for qid in want_qids if qid not in queries]
    if strict and missing_q:
        raise ValueError(f"Hardest-gauntlet missing {key} query IDs: {missing_q[:5]}")
    filt_q = {qid: queries[qid] for qid in want_qids if qid in queries}
    filt_qr = {qid: qrels[qid] for qid in want_qids if qid in qrels}
    filt_qcl = {qid: qcl[qid] for qid in want_qids if qid in qcl}

    keep_cids = set(want_cids)
    for rels in filt_qr.values():
        keep_cids.update(rels.keys())
    filt_corpus = {cid: corpus[cid] for cid in sorted(keep_cids) if cid in corpus}

    out = dict(pack)
    out["queries"] = filt_q
    out["qrels"] = filt_qr
    out["corpus"] = filt_corpus
    if "query_context_lengths" in pack:
        out["query_context_lengths"] = filt_qcl
    return out


# ---------------------------------------------------------------------------
# Offline empirical receipt mining & deterministic manifest generation
# ---------------------------------------------------------------------------


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _json_schema_complexity(schema: Any) -> tuple[float, str]:
    """Compute structural complexity of a JSON schema (nesting depth, bytes, keywords)."""
    raw = json.dumps(schema, sort_keys=True) if not isinstance(schema, str) else schema
    obj = json.loads(raw) if isinstance(schema, str) else schema

    max_depth = 0
    hard_kw = 0
    prop_count = 0

    def _walk(node: Any, depth: int) -> None:
        nonlocal max_depth, hard_kw, prop_count
        if depth > max_depth:
            max_depth = depth
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("anyOf", "oneOf", "allOf", "$defs", "definitions", "patternProperties", "additionalProperties", "not", "if", "then", "else", "dependentRequired"):
                    hard_kw += 1
                if k == "properties" and isinstance(v, dict):
                    prop_count += len(v)
                _walk(v, depth + 1)
        elif isinstance(node, list):
            for x in node:
                _walk(x, depth + 1)

    _walk(obj, 0)
    score = min(1.0, (max_depth / 12.0) * 0.40 + (hard_kw / 10.0) * 0.35 + (len(raw) / 8000.0) * 0.25)
    reason = f"depth={max_depth},kw={hard_kw},props={prop_count},bytes={len(raw)}"
    return round(score, 4), reason


def _discriminative_rank_score(
    emp_by_pkg: Mapping[str, Sequence[float]],
    meta_score: float,
) -> tuple[float, dict[str, Any]]:
    """Combine per-model true hardness + within-model regression sensitivity with metadata complexity.

    Why per-package instead of pooled ``std``:
    - Pooling variance across 2B and 4B/20B models accidentally ranks items highest when a
      small 2B model fails (0.0) while stronger models always pass (1.0), causing stronger
      models to saturate at 1.0000 on the gauntlet.
    - Weighting ``strongest_headroom = 1 - max_pkg_mean`` alongside ``within_pkg_std``
      picks items that remain genuinely hard even for our strongest models while also
      capturing within-model config/quantization regressions.
    """
    pkg_means: dict[str, float] = {}
    pkg_stds: list[float] = []
    all_vals: list[float] = []
    for pkg, vals in emp_by_pkg.items():
        if not vals:
            continue
        m = float(sum(vals) / len(vals))
        pkg_means[pkg] = m
        all_vals.extend(vals)
        if len(vals) > 1:
            pkg_stds.append(float(statistics.pstdev(vals)))

    n_runs = len(all_vals)
    if n_runs == 0:
        return round(meta_score, 6), {
            "emp_runs": 0,
            "emp_mean": None,
            "emp_max_pkg_mean": None,
            "emp_within_std": None,
            "emp_std": None,
        }

    overall_mean = float(sum(all_vals) / n_runs)
    overall_std = float(statistics.pstdev(all_vals)) if n_runs > 1 else 0.0
    max_pkg_mean = max(pkg_means.values())
    min_pkg_mean = min(pkg_means.values())
    within_std = float(sum(pkg_stds) / len(pkg_stds)) if pkg_stds else 0.0

    # Saturated everywhere across every model with zero variance -> exclude
    if n_runs >= 3 and min_pkg_mean >= 0.999 and within_std == 0.0:
        total = -1.0 + 0.1 * meta_score
    else:
        strongest_headroom = 1.0 - max_pkg_mean
        overall_headroom = 1.0 - overall_mean
        # Frontier bonus rewards items that even our strongest model scores in (0..0.90),
        # plus unsolved stress items (0.0) and high within-model variance boundary items.
        if 0.0 < max_pkg_mean < 0.90:
            frontier_bonus = 0.30
        elif max_pkg_mean == 0.0:
            frontier_bonus = 0.15
        elif within_std >= 0.10:
            frontier_bonus = 0.10
        else:
            frontier_bonus = 0.0
        total = (
            1.35 * strongest_headroom
            + 1.80 * within_std
            + 0.45 * overall_headroom
            + frontier_bonus
            + 0.30 * meta_score
        )

    return round(total, 6), {
        "emp_runs": n_runs,
        "emp_mean": round(overall_mean, 4),
        "emp_max_pkg_mean": round(max_pkg_mean, 4),
        "emp_within_std": round(within_std, 4),
        "emp_std": round(overall_std, 4),
    }


def mine_empirical_receipts(
    repo_root: Path,
    *,
    lock: Mapping[str, Any],
    cache_dir: Path,
    local_files_only: bool = True,
) -> tuple[dict[str, dict[str, dict[str, list[float]]]], int]:
    """Mine saved ``per_item_effective_scores`` grouped by ``(dataset, item_id, package)``."""
    kw = dict(lock=lock, cache_dir=cache_dir, local_files_only=local_files_only)

    nb_subsets = list(lock["datasets"]["nanobeir_en"]["tier1_subsets"])
    nb_ids: dict[str, list[str]] = {}
    for sub in nb_subsets:
        p = load_nanobeir_subset(sub, **kw)
        nb_ids[sub] = [qid for qid in sorted(p["queries"].keys()) if p["qrels"].get(qid)]

    lb = load_legalbench_rag(tier="tier1", **kw)
    lb_q_ids = [str(q["id"]) for q in lb["queries"]]

    rt_ids = [gauntlet_item_key("ragtruth", x) for x in load_ragtruth(tier="tier1", **kw)]
    cl_ids = [gauntlet_item_key("clinc_oos", x) for x in load_clinc_oos(tier="tier1", **kw)["items"]]
    rb_ids = [gauntlet_item_key("reward_bench_2", x) for x in load_reward_bench_2(tier="tier1", **kw)]

    ifb_ids = [gauntlet_item_key("ifbench_test", x) for x in load_ifbench_test(tier="tier1", **kw)]
    mm_ids = [gauntlet_item_key("mmlu_redux_2", x) for x in load_mmlu_redux(tier="tier1", **kw)]
    math_ids = [gauntlet_item_key("math_500", x) for x in load_math_500(tier="tier1", **kw)]

    lq_ids = [gauntlet_item_key("liquidai_extraction", x) for x in load_liquidai_extraction(tier="tier1", **kw)]
    bf_ids = [gauntlet_item_key("bfcl_v3", x) for x in load_bfcl_v3(tier="tier1", **kw)]

    olm_ids = [gauntlet_item_key("olmocr_bench", x) for x in load_olmocr_bench(tier="tier1", **kw)]
    ftn_ids = [gauntlet_item_key("fintabnet_otsl", x) for x in load_fintabnet_otsl(tier="tier1", **kw)]
    omn_ids = [gauntlet_item_key("omnidocbench_en", x) for x in load_omnidocbench_en(tier="tier1", **kw)]

    cat1_core_len = sum(len(nb_ids[s]) for s in nb_subsets) + len(lb_q_ids)
    cat2_len = len(rt_ids) + len(cl_ids) + len(rb_ids)
    cat3_len = len(ifb_ids) + len(mm_ids) + len(math_ids)
    cat4_len = len(lq_ids) + len(bf_ids)

    # dataset -> item_id -> package -> list[float]
    item_obs: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    def _rec_slice(ds: str, ids: Sequence[str], vec: Sequence[Any], offset: int, pkg: str) -> None:
        for idx, iid in enumerate(ids):
            val = vec[offset + idx]
            if isinstance(val, (int, float)):
                item_obs[ds][iid][pkg].append(float(val))

    def _ingest_rec(rec: Mapping[str, Any]) -> None:
        vec = rec.get("per_item_effective_scores")
        if not isinstance(vec, list) or not vec:
            return
        cat = rec.get("category")
        pkg = str(rec.get("package", "unknown"))
        bench = str(rec.get("benchmark", ""))
        n = len(vec)
        if cat == 1 and n in (cat1_core_len, cat1_core_len + len(lb_q_ids)):
            off = 0
            for sub in nb_subsets:
                ids = nb_ids[sub]
                _rec_slice(sub, ids, vec, off, pkg)
                off += len(ids)
            _rec_slice("legalbench_rag", lb_q_ids, vec, off, pkg)
        elif cat == 2 and n == cat2_len:
            _rec_slice("ragtruth", rt_ids, vec, 0, pkg)
            _rec_slice("clinc_oos", cl_ids, vec, len(rt_ids), pkg)
            _rec_slice("reward_bench_2", rb_ids, vec, len(rt_ids) + len(cl_ids), pkg)
        elif cat == 3 and n == cat3_len:
            _rec_slice("ifbench_test", ifb_ids, vec, 0, pkg)
            _rec_slice("mmlu_redux_2", mm_ids, vec, len(ifb_ids), pkg)
            _rec_slice("math_500", math_ids, vec, len(ifb_ids) + len(mm_ids), pkg)
        elif cat == 4 and n == cat4_len:
            _rec_slice("liquidai_extraction", lq_ids, vec, 0, pkg)
            _rec_slice("bfcl_v3", bf_ids, vec, len(lq_ids), pkg)
        elif cat == 5:
            if "olmOCR" in bench and n == len(olm_ids):
                _rec_slice("olmocr_bench", olm_ids, vec, 0, pkg)
            elif "FinTabNet" in bench and n == len(ftn_ids):
                _rec_slice("fintabnet_otsl", ftn_ids, vec, 0, pkg)
            elif "OmniDoc" in bench and n == len(omn_ids):
                _rec_slice("omnidocbench_en", omn_ids, vec, 0, pkg)

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "per_item_effective_scores" in obj:
                _ingest_rec(obj)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                if isinstance(x, (dict, list)):
                    _walk(x)

    files_mined = 0
    for rel in ("docs/benchmarks", "artifacts"):
        rp = repo_root / rel
        if not rp.exists():
            continue
        for f in sorted(rp.rglob("*.json")):
            s = str(f)
            if any(skip in s for skip in ("-tree/", "tokenizer.json", "vocab.json", "config.json")):
                continue
            try:
                sz = f.stat().st_size
                if sz < 500 or sz > 20_000_000:
                    continue
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if "per_item_effective_scores" not in txt:
                    continue
                _walk(json.loads(txt))
                files_mined += 1
            except Exception:
                continue

    return {ds: {iid: dict(pm) for iid, pm in m.items()} for ds, m in item_obs.items()}, files_mined


def _select_stratified(
    scored_rows: Sequence[dict[str, Any]],
    total_k: int,
    *,
    stratum_key: str | None = None,
    stratum_quotas: Mapping[str, int] | None = None,
    max_per_stratum: int | None = None,
    max_floor_frac: float | None = 0.50,
) -> list[dict[str, Any]]:
    """Select top-``total_k`` rows with deterministic tie-breaking, stratification, and floor cap.

    Capping globally-zero floor items (``emp_max_pkg_mean == 0.0``) to at most
    ``max_floor_frac`` (default 50%) when informative non-zero frontier items exist
    prevents floor saturation (0.000) AND ceiling saturation (1.000), maximizing
    Fisher information ``p*(1-p)`` per wall-clock minute for both regression
    detection and improvement headroom.
    """
    ordered = sorted(scored_rows, key=lambda r: (-r["rank_score"], r["id"]))
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    stratum_counts: dict[str, int] = defaultdict(int)

    # Count non-floor, non-saturated informative items available so we only cap floor when alternatives exist.
    n_non_floor_informative = sum(
        1
        for r in ordered
        if r.get("emp_max_pkg_mean") is not None
        and float(r["emp_max_pkg_mean"]) > 0.0
        and r["rank_score"] > -0.5
    )
    floor_cap = (
        max(1, int((total_k + 1) // 2))
        if (max_floor_frac is not None and n_non_floor_informative >= max(1, total_k // 2))
        else total_k
    )
    floor_used = 0

    def _is_floor(row: Mapping[str, Any]) -> bool:
        v = row.get("emp_max_pkg_mean")
        return v is not None and float(v) == 0.0

    def _can_take(row: Mapping[str, Any], enforce_floor_cap: bool) -> bool:
        if row["id"] in picked_ids:
            return False
        if enforce_floor_cap and _is_floor(row) and floor_used >= floor_cap:
            return False
        return True

    def _take(row: dict[str, Any]) -> None:
        nonlocal floor_used
        picked.append(row)
        picked_ids.add(row["id"])
        if stratum_key:
            stratum_counts[str(row.get(stratum_key, ""))] += 1
        if _is_floor(row):
            floor_used += 1

    if stratum_key and stratum_quotas:
        for st_val, quota in stratum_quotas.items():
            # Split per-stratum quota evenly between floor & frontier when cap is active
            st_floor_cap = max(1, (quota + 1) // 2) if floor_cap < total_k else quota
            st_floor_used = 0
            for enforce_cap in (True, False):
                for row in ordered:
                    if stratum_counts[st_val] >= quota or len(picked) >= total_k:
                        break
                    if str(row.get(stratum_key, "")) != str(st_val):
                        continue
                    if not _can_take(row, enforce_cap):
                        continue
                    if enforce_cap and _is_floor(row) and st_floor_used >= st_floor_cap:
                        continue
                    _take(row)
                    if _is_floor(row):
                        st_floor_used += 1

    for enforce_cap in (True, False):
        for row in ordered:
            if len(picked) >= total_k:
                break
            if not _can_take(row, enforce_cap):
                continue
            st = str(row.get(stratum_key, "")) if stratum_key else ""
            if max_per_stratum is not None and stratum_key and stratum_counts[st] >= max_per_stratum:
                continue
            _take(row)

    # Re-sort picked in rank order (most informative first)
    picked.sort(key=lambda r: (-r["rank_score"], r["id"]))
    return picked


def _select_mixed_difficulty(
    scored_rows: Sequence[dict[str, Any]],
    total_k: int,
    *,
    stratum_key: str | None = None,
    max_per_stratum: int | None = None,
    easy_frac: float = 0.38,
    medium_frac: float = 0.37,
    easy_strata: Sequence[str] | None = None,
    medium_strata: Sequence[str] | None = None,
    hard_strata: Sequence[str] | None = None,
    prefer_hard_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select ``total_k`` items spanning Easy + Medium + Hard difficulty bands, interleaved.

    Designed for ``medium-2m``: pairs easy sanity checks (high empirical pass rate or low
    structural complexity) with realistic medium items and hard frontier items so both
    catastrophic regressions and frontier deltas show up clearly within a ~2-minute run.
    """
    rows = list(scored_rows)
    if not rows or total_k <= 0:
        return [], {"easy": 0, "medium": 0, "hard": 0}
    total_k = min(total_k, len(rows))

    if total_k == 1:
        n_easy, n_med, n_hard = 0, 1, 0
    elif total_k == 2:
        n_easy, n_med, n_hard = 1, 0, 1
    else:
        n_easy = max(1, int(round(total_k * easy_frac)))
        n_hard = max(1, int(round(total_k * max(0.0, 1.0 - easy_frac - medium_frac))))
        n_med = max(0, total_k - n_easy - n_hard)
        if n_med == 0 and total_k >= 3:
            n_med = 1
            if n_easy >= n_hard and n_easy > 1:
                n_easy -= 1
            elif n_hard > 1:
                n_hard -= 1

    has_emp = sum(1 for r in rows if r.get("emp_mean") is not None) >= max(3, len(rows) // 3)

    def _diff_proxy(r: Mapping[str, Any]) -> float:
        em = r.get("emp_mean")
        if em is not None:
            return 1.0 - float(em)
        return float(r.get("meta_score", 0.5))

    by_easy = sorted(rows, key=lambda r: (_diff_proxy(r), float(r.get("meta_score", 0.5)), r["id"]))
    n_all = len(by_easy)
    t1 = max(1, n_all // 3)
    t2 = max(t1 + 1, (2 * n_all) // 3)

    easy_st_set = {str(s) for s in easy_strata} if easy_strata else None
    med_st_set = {str(s) for s in medium_strata} if medium_strata else None
    hard_st_set = {str(s) for s in hard_strata} if hard_strata else None

    if easy_st_set is not None and stratum_key:
        easy_pool = [r for r in by_easy if str(r.get(stratum_key, "")) in easy_st_set]
    elif has_emp:
        easy_pool = [r for r in by_easy if r.get("emp_mean") is not None and float(r["emp_mean"]) >= 0.80]
        if len(easy_pool) < n_easy:
            easy_pool = by_easy[: max(t1, n_easy * 2)]
    else:
        easy_pool = by_easy[: max(t1, n_easy * 2)]

    # Hard pool: prioritize active-frontier hard items (or preferred hard IDs) before 0.0 floor
    def _hard_sort_key(r: Mapping[str, Any]) -> tuple[int, int, float, str]:
        in_pref = 0 if (prefer_hard_ids and r["id"] in prefer_hard_ids) else 1
        em_max = r.get("emp_max_pkg_mean")
        is_floor = 1 if (em_max is not None and float(em_max) == 0.0) else 0
        return (in_pref, is_floor, -float(r["rank_score"]), str(r["id"]))

    if hard_st_set is not None and stratum_key:
        hard_pool = sorted(
            [r for r in rows if str(r.get(stratum_key, "")) in hard_st_set],
            key=_hard_sort_key,
        )
    elif has_emp:
        hard_pool = sorted(
            [r for r in rows if r.get("emp_mean") is not None and float(r["emp_mean"]) < 0.45],
            key=_hard_sort_key,
        )
        if len(hard_pool) < n_hard:
            hard_pool = sorted(by_easy[min(t2, max(0, n_all - n_hard * 2)) :], key=_hard_sort_key)
    else:
        hard_pool = sorted(by_easy[min(t2, max(0, n_all - n_hard * 2)) :], key=_hard_sort_key)

    # Medium pool: centered around the dataset's empirical median (adapts cleanly to both
    # high-accuracy datasets like LiquidAI ~0.90 and hard datasets like MATH-500 ~0.28).
    emp_vals = sorted(float(r["emp_mean"]) for r in rows if r.get("emp_mean") is not None)
    med_target = float(statistics.median(emp_vals)) if emp_vals else 0.50

    def _med_sort_key(r: Mapping[str, Any]) -> tuple[float, float, str]:
        em = r.get("emp_mean")
        dist = abs(float(em) - med_target) if em is not None else abs(float(r.get("meta_score", 0.5)) - 0.50)
        wstd = float(r.get("emp_within_std") or 0.0)
        return (round(dist, 4), -wstd, str(r["id"]))

    if med_st_set is not None and stratum_key:
        med_pool = sorted(
            [r for r in rows if str(r.get(stratum_key, "")) in med_st_set],
            key=_med_sort_key,
        )
    elif has_emp:
        lo_m = max(0.30, med_target - 0.25)
        hi_m = min(0.95, med_target + 0.15)
        med_pool = sorted(
            [r for r in rows if r.get("emp_mean") is not None and lo_m <= float(r["emp_mean"]) <= hi_m],
            key=_med_sort_key,
        )
        if len(med_pool) < n_med:
            med_pool = sorted(by_easy[t1 : max(t2, t1 + n_med * 2)], key=_med_sort_key)
    else:
        med_pool = sorted(by_easy[t1 : max(t2, t1 + n_med * 2)], key=_med_sort_key)

    picked_ids: set[str] = set()
    stratum_counts: dict[str, int] = defaultdict(int)

    def _draw(pool: Sequence[dict[str, Any]], quota: int, tier_name: str) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        for enforce_stratum in (True, False):
            for row in pool:
                if len(chosen) >= quota:
                    break
                if row["id"] in picked_ids:
                    continue
                st = str(row.get(stratum_key, "")) if stratum_key else ""
                if enforce_stratum and max_per_stratum is not None and stratum_key and stratum_counts[st] >= max_per_stratum:
                    continue
                tagged = dict(row)
                tagged["difficulty_tier"] = tier_name
                chosen.append(tagged)
                picked_ids.add(row["id"])
                if stratum_key:
                    stratum_counts[st] += 1
        return chosen

    easy_picked = _draw(easy_pool, n_easy, "easy")
    hard_picked = _draw(hard_pool, n_hard, "hard")
    med_picked = _draw(med_pool, n_med, "medium")

    # Fill any remaining shortfall deterministically from the full pool
    shortfall = total_k - (len(easy_picked) + len(med_picked) + len(hard_picked))
    if shortfall > 0:
        extra = _draw(sorted(rows, key=_med_sort_key), shortfall, "medium")
        med_picked.extend(extra)

    # Round-robin interleave Easy -> Medium -> Hard so mixed difficulty is evenly spread
    interleaved: list[dict[str, Any]] = []
    buckets = (easy_picked, med_picked, hard_picked)
    max_len = max((len(b) for b in buckets), default=0)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])

    mix = {"easy": len(easy_picked), "medium": len(med_picked), "hard": len(hard_picked)}
    return interleaved, mix


def _summarize_selection(
    all_rows: Sequence[dict[str, Any]],
    picked_rows: Sequence[dict[str, Any]],
    *,
    difficulty_mix: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    full_means = [r["emp_mean"] for r in all_rows if r.get("emp_mean") is not None]
    sel_means = [r["emp_mean"] for r in picked_rows if r.get("emp_mean") is not None]
    full_max_pkg = [r["emp_max_pkg_mean"] for r in all_rows if r.get("emp_max_pkg_mean") is not None]
    sel_max_pkg = [r["emp_max_pkg_mean"] for r in picked_rows if r.get("emp_max_pkg_mean") is not None]
    sel_wstd = [r["emp_within_std"] for r in picked_rows if r.get("emp_within_std") is not None]
    out: dict[str, Any] = {
        "n_full": len(all_rows),
        "n_selected": len(picked_rows),
        "emp_mean_full": round(sum(full_means) / len(full_means), 4) if full_means else None,
        "emp_mean_selected": round(sum(sel_means) / len(sel_means), 4) if sel_means else None,
        "emp_strongest_full": round(sum(full_max_pkg) / len(full_max_pkg), 4) if full_max_pkg else None,
        "emp_strongest_selected": round(sum(sel_max_pkg) / len(sel_max_pkg), 4) if sel_max_pkg else None,
        "emp_within_std_selected": round(sum(sel_wstd) / len(sel_wstd), 4) if sel_wstd else None,
    }
    if difficulty_mix is not None:
        out["difficulty_mix"] = dict(difficulty_mix)
    return out


def _compact_corpus_ids(
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    corpus: Mapping[str, str],
    target_corpus_size: int,
) -> list[str]:
    """Keep all gold docs for ``query_ids`` plus deterministic distractors up to ``target_corpus_size``."""
    keep: set[str] = set()
    for qid in query_ids:
        keep.update(qrels.get(qid, {}).keys())
    if len(keep) < target_corpus_size:
        extras = [cid for cid in sorted(corpus.keys()) if cid not in keep]
        # Spread distractors evenly across sorted corpus IDs (deterministic)
        need = target_corpus_size - len(keep)
        if len(extras) <= need:
            keep.update(extras)
        else:
            step = len(extras) / float(need)
            for i in range(need):
                keep.add(extras[int(i * step)])
    return sorted(keep)


def build_hardest_manifest(
    repo_root: Path,
    *,
    lockfile_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Mine receipts + dataset metadata and construct the pinned two-profile gauntlet manifest."""
    lock, lock_sha = load_lockfile(lockfile_path)
    lock_path = resolve_lockfile_path(lockfile_path)
    cd = resolve_cache_dir(str(cache_dir) if cache_dir is not None else None)
    kw = dict(lock=lock, cache_dir=cd, local_files_only=local_files_only)

    emp_obs, files_mined = mine_empirical_receipts(
        repo_root, lock=lock, cache_dir=cd, local_files_only=local_files_only
    )

    std_ds: dict[str, Any] = {}
    t2m_ds: dict[str, Any] = {}
    med_ds: dict[str, Any] = {}
    lc_ds: dict[str, Any] = {}
    gov_ocr_ds: dict[str, Any] = {}
    skipped_missing_datasets: list[dict[str, str]] = []

    def _record_missing_dataset(ds_name: str, exc: Exception) -> None:
        reason = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"Skipping optional dataset {ds_name!r} while building hardest manifest: {reason}",
            UserWarning,
            stacklevel=2,
        )
        skipped_missing_datasets.append({"dataset": ds_name, "reason": reason})

    def _store_list(
        ds_name: str,
        all_rows: list[dict[str, Any]],
        std_k: int,
        t2m_k: int | None,
        *,
        med_k: int | None = None,
        stratum_key: str | None = None,
        std_quotas: Mapping[str, int] | None = None,
        t2m_quotas: Mapping[str, int] | None = None,
        std_max_per_stratum: int | None = None,
        t2m_max_per_stratum: int | None = None,
        med_max_per_stratum: int | None = None,
        med_easy_strata: Sequence[str] | None = None,
        med_medium_strata: Sequence[str] | None = None,
        med_hard_strata: Sequence[str] | None = None,
        med_prefer_hard_ids: set[str] | None = None,
    ) -> None:
        std_pick = _select_stratified(
            all_rows,
            std_k,
            stratum_key=stratum_key,
            stratum_quotas=std_quotas,
            max_per_stratum=std_max_per_stratum,
        )
        std_ds[ds_name] = {
            "item_ids": [r["id"] for r in std_pick],
            "stats": _summarize_selection(all_rows, std_pick),
            "top_reasons": [
                {
                    "id": r["id"],
                    "rank_score": r["rank_score"],
                    "emp_mean": r.get("emp_mean"),
                    "emp_std": r.get("emp_std"),
                    "meta": r.get("meta_reason", ""),
                }
                for r in std_pick[:5]
            ],
        }
        if t2m_k is not None:
            # Strict subset of std_pick so text-2m is always nested inside standard
            t2m_pick = _select_stratified(
                std_pick,
                t2m_k,
                stratum_key=stratum_key,
                stratum_quotas=t2m_quotas,
                max_per_stratum=t2m_max_per_stratum,
            )
            t2m_ds[ds_name] = {
                "item_ids": [r["id"] for r in t2m_pick],
                "stats": _summarize_selection(all_rows, t2m_pick),
            }
        if med_k is not None:
            med_pick, diff_mix = _select_mixed_difficulty(
                all_rows,
                med_k,
                stratum_key=stratum_key,
                max_per_stratum=med_max_per_stratum,
                easy_strata=med_easy_strata,
                medium_strata=med_medium_strata,
                hard_strata=med_hard_strata,
                prefer_hard_ids=med_prefer_hard_ids,
            )
            med_ds[ds_name] = {
                "item_ids": [r["id"] for r in med_pick],
                "stats": _summarize_selection(all_rows, med_pick, difficulty_mix=diff_mix),
            }

    # --- Cat 1A: NanoBEIR-en (3 Tier-1 subsets; batch-amortized for max accuracy/min) ---
    nb_targets = {
        "NanoArguAna": (20, 16, 6),   # Empirically hardest NanoBEIR subset (mean ~0.64)
        "NanoHotpotQA": (16, 12, 6),  # Multi-hop retrieval
        "NanoSciFact": (16, 12, 6),   # Scientific claim verification
    }
    for sub in lock["datasets"]["nanobeir_en"]["tier1_subsets"]:
        pack = load_nanobeir_subset(sub, **kw)
        obs = emp_obs.get(sub, {})
        rows: list[dict[str, Any]] = []
        for qid in sorted(pack["queries"].keys()):
            if not pack["qrels"].get(qid):
                continue
            qtxt = str(pack["queries"][qid])
            meta_s = min(1.0, len(qtxt) / 300.0)
            rs, estats = _discriminative_rank_score(obs.get(qid, {}), meta_s)
            rows.append({"id": qid, "rank_score": rs, "meta_score": round(meta_s, 4), "meta_reason": f"qchars={len(qtxt)}", **estats})
        std_k, t2m_k, med_k = nb_targets.get(sub, (16, 12, 6))
        std_pick = _select_stratified(rows, std_k)
        t2m_pick = std_pick[:t2m_k]
        med_pick, med_mix = _select_mixed_difficulty(rows, med_k)
        std_qids = [r["id"] for r in std_pick]
        t2m_qids = [r["id"] for r in t2m_pick]
        med_qids = [r["id"] for r in med_pick]
        std_ds[sub] = {
            "query_ids": std_qids,
            "corpus_ids": _compact_corpus_ids(std_qids, pack["qrels"], pack["corpus"], target_corpus_size=400),
            "stats": _summarize_selection(rows, std_pick),
        }
        t2m_ds[sub] = {
            "query_ids": t2m_qids,
            "corpus_ids": _compact_corpus_ids(t2m_qids, pack["qrels"], pack["corpus"], target_corpus_size=250),
            "stats": _summarize_selection(rows, t2m_pick),
        }
        med_ds[sub] = {
            "query_ids": med_qids,
            "corpus_ids": _compact_corpus_ids(med_qids, pack["qrels"], pack["corpus"], target_corpus_size=120),
            "stats": _summarize_selection(rows, med_pick, difficulty_mix=med_mix),
        }

    # --- Cat 1B: LegalBench-RAG (pick hardest contracts first so corpus stays compact & fast) ---
    lb = load_legalbench_rag(tier="tier1", **kw)
    lb_obs = emp_obs.get("legalbench_rag", {})
    doc_to_queries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in lb["queries"]:
        qid = str(q["id"])
        spans = q.get("gold_spans", ())
        doc_key = str(spans[0][0]) if spans else ""
        doc_len = len(lb["corpus_texts"].get(doc_key, ""))
        meta_s = min(1.0, doc_len / 60000.0)
        rs, estats = _discriminative_rank_score(lb_obs.get(qid, {}), meta_s)
        doc_to_queries[doc_key].append(
            {
                "id": qid,
                "doc_key": doc_key,
                "subset": str(q.get("subset", "")),
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"subset={q.get('subset')},doc_chars={doc_len}",
                **estats,
            }
        )
    all_lb_rows = [r for qlist in doc_to_queries.values() for r in qlist]
    doc_ranks: list[tuple[float, str, str]] = []
    for dk, qlist in doc_to_queries.items():
        if not dk:
            continue
        mean_rs = sum(r["rank_score"] for r in qlist) / len(qlist)
        doc_len_bonus = min(0.3, len(lb["corpus_texts"].get(dk, "")) / 80000.0)
        subset = qlist[0]["subset"]
        doc_ranks.append((mean_rs + doc_len_bonus, dk, subset))
    doc_ranks.sort(key=lambda x: (-x[0], x[1]))

    # Standard: top 5 hardest contracts (at least 1 contractnli + 4 cuad), up to 40 queries
    # text-2m: top 3 hardest contracts (1 contractnli + 2 cuad), up to 20 queries
    std_docs: list[str] = []
    for want_sub, want_n in (("contractnli", 1), ("cuad", 4)):
        cnt = 0
        for _, dk, sub in doc_ranks:
            if sub == want_sub and dk not in std_docs and cnt < want_n:
                std_docs.append(dk)
                cnt += 1
    std_lb_pool = [r for dk in std_docs for r in doc_to_queries[dk]]
    std_lb_pick = _select_stratified(std_lb_pool, min(40, len(std_lb_pool)), stratum_key="doc_key", max_per_stratum=10)
    t2m_docs = [dk for dk in std_docs[:3]]
    t2m_lb_pool = [r for r in std_lb_pick if r["doc_key"] in set(t2m_docs)]
    t2m_lb_pick = _select_stratified(t2m_lb_pool, min(20, len(t2m_lb_pool)), stratum_key="doc_key", max_per_stratum=8)
    # medium-2m: 2 compact contracts (1 shorter/easier + 1 harder), 6 mixed easy/medium/hard queries
    med_lb_docs: list[str] = []
    if doc_ranks:
        # 1 harder contract + 1 easier/shorter contract (from opposite ends of doc_ranks)
        med_lb_docs.append(doc_ranks[0][1])
        for _, dk, _ in reversed(doc_ranks):
            if dk not in med_lb_docs and len(doc_to_queries[dk]) >= 2:
                med_lb_docs.append(dk)
                break
    med_lb_pool = [r for dk in med_lb_docs for r in doc_to_queries[dk]]
    med_lb_pick, med_lb_mix = _select_mixed_difficulty(
        med_lb_pool, min(6, len(med_lb_pool)), stratum_key="doc_key", max_per_stratum=4
    )
    std_ds["legalbench_rag"] = {
        "doc_ids": sorted(set(std_docs)),
        "query_ids": [r["id"] for r in std_lb_pick],
        "stats": _summarize_selection(all_lb_rows, std_lb_pick),
    }
    t2m_ds["legalbench_rag"] = {
        "doc_ids": sorted(set(t2m_docs)),
        "query_ids": [r["id"] for r in t2m_lb_pick],
        "stats": _summarize_selection(all_lb_rows, t2m_lb_pick),
    }
    med_ds["legalbench_rag"] = {
        "doc_ids": sorted(set(med_lb_docs)),
        "query_ids": [r["id"] for r in med_lb_pick],
        "stats": _summarize_selection(all_lb_rows, med_lb_pick, difficulty_mix=med_lb_mix),
    }

    # --- Cat 1C: LongEmbed passkey (16K & 32K long-context stress for fast-pplx) ---
    try:
        le_pack = load_longembed_subset("passkey", max_queries=200, **kw)
        qcl = le_pack.get("query_context_lengths", {})
        q16 = sorted(qid for qid, cl in qcl.items() if int(cl) == 16384 and le_pack["qrels"].get(qid))
        q32 = sorted(qid for qid, cl in qcl.items() if int(cl) == 32768 and le_pack["qrels"].get(qid))
        std_le_q = q32[:4] + q16[:4]
        t2m_le_q = q32[:3] + q16[:3]
        med_le_q = q16[:1] + q32[:1]

        def _le_corpus(qids: Sequence[str], extra_per_len: int) -> list[str]:
            keep: set[str] = set()
            for qid in qids:
                keep.update(le_pack["qrels"].get(qid, {}).keys())
            for prefix in ("ctx32768_", "ctx16384_"):
                cands = [cid for cid in sorted(le_pack["corpus"].keys()) if cid.startswith(prefix) and cid not in keep]
                keep.update(cands[:extra_per_len])
            return sorted(keep)

        std_ds["longembed_passkey"] = {
            "query_ids": std_le_q,
            "corpus_ids": _le_corpus(std_le_q, extra_per_len=4),
            "stats": {"n_full": len(le_pack["queries"]), "n_selected": len(std_le_q), "context_lengths": [16384, 32768]},
        }
        t2m_ds["longembed_passkey"] = {
            "query_ids": t2m_le_q,
            "corpus_ids": _le_corpus(t2m_le_q, extra_per_len=2),
            "stats": {"n_full": len(le_pack["queries"]), "n_selected": len(t2m_le_q), "context_lengths": [16384, 32768]},
        }
        med_ds["longembed_passkey"] = {
            "query_ids": med_le_q,
            "corpus_ids": _le_corpus(med_le_q, extra_per_len=1),
            "stats": {
                "n_full": len(le_pack["queries"]),
                "n_selected": len(med_le_q),
                "context_lengths": [16384, 32768],
                "difficulty_mix": {"easy": 0, "medium": 1, "hard": 1},
            },
        }
        lc_ds["longembed_passkey"] = std_ds["longembed_passkey"]
    except Exception as exc:
        _record_missing_dataset("longembed_passkey", exc)

    # --- Cat 1D: LongEmbed 2wikimqa (real multi-hop 4K-32K long-document retrieval) ---
    try:
        le2_pack = load_longembed_subset("2wikimqa", max_queries=200, **kw)
        le2_rows: list[dict[str, Any]] = []
        for qid in sorted(le2_pack["queries"].keys()):
            rels = le2_pack["qrels"].get(qid) or {}
            if not rels:
                continue
            gold_chars = max((len(str(le2_pack["corpus"].get(cid, ""))) for cid in rels), default=0)
            meta_s = min(1.0, gold_chars / 60000.0)
            le2_rows.append(
                {
                    "id": qid,
                    "rank_score": round(meta_s, 6),
                    "meta_score": round(meta_s, 4),
                    "gold_chars": gold_chars,
                    "emp_mean": None,
                    "emp_max_pkg_mean": None,
                    "emp_within_std": None,
                    "emp_std": None,
                }
            )
        if le2_rows:
            std_2w = _select_stratified(le2_rows, min(8, len(le2_rows)))
            t2m_2w = std_2w[: min(6, len(std_2w))]
            med_2w, med_2w_mix = _select_mixed_difficulty(le2_rows, min(2, len(le2_rows)))
            std_2w_qids = [r["id"] for r in std_2w]
            t2m_2w_qids = [r["id"] for r in t2m_2w]
            med_2w_qids = [r["id"] for r in med_2w]
            std_ds["longembed_2wikimqa"] = {
                "query_ids": std_2w_qids,
                "corpus_ids": _compact_corpus_ids(std_2w_qids, le2_pack["qrels"], le2_pack["corpus"], target_corpus_size=24),
                "stats": {
                    "n_full": len(le2_rows),
                    "n_selected": len(std_2w_qids),
                    "max_gold_chars": max((r["gold_chars"] for r in std_2w), default=0),
                },
            }
            t2m_ds["longembed_2wikimqa"] = {
                "query_ids": t2m_2w_qids,
                "corpus_ids": _compact_corpus_ids(t2m_2w_qids, le2_pack["qrels"], le2_pack["corpus"], target_corpus_size=16),
                "stats": {
                    "n_full": len(le2_rows),
                    "n_selected": len(t2m_2w_qids),
                    "max_gold_chars": max((r["gold_chars"] for r in t2m_2w), default=0),
                },
            }
            med_ds["longembed_2wikimqa"] = {
                "query_ids": med_2w_qids,
                "corpus_ids": _compact_corpus_ids(med_2w_qids, le2_pack["qrels"], le2_pack["corpus"], target_corpus_size=8),
                "stats": {
                    "n_full": len(le2_rows),
                    "n_selected": len(med_2w_qids),
                    "difficulty_mix": med_2w_mix,
                },
            }
            lc_ds["longembed_2wikimqa"] = std_ds["longembed_2wikimqa"]
    except Exception as exc:
        _record_missing_dataset("longembed_2wikimqa", exc)

    # --- Cat 2: Decision Models (standard only; omitted from text-2m) ---
    rt_items = load_ragtruth(tier="tier1", **kw)
    rt_obs = emp_obs.get("ragtruth", {})
    rt_rows = []
    for it in rt_items:
        iid = gauntlet_item_key("ragtruth", it)
        ctx_len = len(str(it.get("context", ""))) + len(str(it.get("output", "")))
        meta_s = min(1.0, ctx_len / 12000.0) + (0.15 if not it.get("is_faithful", True) else 0.0)
        rs, estats = _discriminative_rank_score(rt_obs.get(iid, {}), min(1.0, meta_s))
        rt_rows.append(
            {
                "id": iid,
                "stratum": f"{it.get('task_type')}_{'faith' if it.get('is_faithful') else 'halluc'}",
                "rank_score": rs,
                "meta_score": round(min(1.0, meta_s), 4),
                "meta_reason": f"task={it.get('task_type')},faithful={it.get('is_faithful')},chars={ctx_len}",
                **estats,
            }
        )
    _store_list(
        "ragtruth",
        rt_rows,
        std_k=36,
        t2m_k=None,
        med_k=12,
        stratum_key="stratum",
        std_quotas={
            "Data2txt_halluc": 6, "Data2txt_faith": 6,
            "QA_halluc": 6, "QA_faith": 6,
            "Summary_halluc": 6, "Summary_faith": 6,
        },
        med_max_per_stratum=3,
    )

    cl_pack = load_clinc_oos(tier="tier1", **kw)
    cl_obs = emp_obs.get("clinc_oos", {})
    cl_rows = []
    for it in cl_pack["items"]:
        iid = gauntlet_item_key("clinc_oos", it)
        is_oos = bool(it.get("is_oos", False))
        meta_s = 0.7 if is_oos else 0.35
        rs, estats = _discriminative_rank_score(cl_obs.get(iid, {}), meta_s)
        cl_rows.append(
            {
                "id": iid,
                "domain": str(it.get("domain", "")),
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"domain={it.get('domain')},oos={is_oos}",
                **estats,
            }
        )
    _store_list(
        "clinc_oos",
        cl_rows,
        std_k=40,
        t2m_k=None,
        med_k=18,
        stratum_key="domain",
        std_quotas={"out_of_scope": 15},
        std_max_per_stratum=15,
        med_max_per_stratum=5,
    )

    rb_items = load_reward_bench_2(tier="tier1", **kw)
    rb_obs = emp_obs.get("reward_bench_2", {})
    rb_rows = []
    for it in rb_items:
        iid = gauntlet_item_key("reward_bench_2", it)
        tot_chars = len(str(it.get("prompt", ""))) + sum(len(str(c)) for c in it.get("candidates", ()))
        sub = str(it.get("subset", ""))
        sub_bonus = 0.25 if sub in ("Factuality", "Math", "Precise IF") else 0.05
        meta_s = min(1.0, tot_chars / 12000.0 + sub_bonus)
        rs, estats = _discriminative_rank_score(rb_obs.get(iid, {}), meta_s)
        rb_rows.append(
            {
                "id": iid,
                "subset": sub,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"subset={sub},chars={tot_chars}",
                **estats,
            }
        )
    _store_list(
        "reward_bench_2",
        rb_rows,
        std_k=25,
        t2m_k=None,
        med_k=10,
        stratum_key="subset",
        std_quotas={"Factuality": 5, "Focus": 5, "Math": 5, "Precise IF": 5, "Safety": 5},
        med_max_per_stratum=2,
    )

    # --- Cat 2D: Tier-2 Banking77 (77-way fine-grained intent routing) ---
    try:
        b77_pack = load_banking77(tier="tier2", **kw)
        b77_rows = []
        for it in b77_pack["items"]:
            iid = gauntlet_item_key("banking77", it)
            txt = str(it.get("text", ""))
            # Shorter or multi-clause ambiguous utterances are harder for 77-way disambiguation
            meta_s = min(1.0, 0.35 + 0.65 * (len(txt) / 220.0))
            rs, estats = _discriminative_rank_score({}, meta_s)
            b77_rows.append(
                {
                    "id": iid,
                    "label_name": str(it.get("label_name", "")),
                    "rank_score": rs,
                    "meta_score": round(meta_s, 4),
                    "meta_reason": f"label={it.get('label_name')},chars={len(txt)}",
                    **estats,
                }
            )
        if b77_rows:
            _store_list(
                "banking77",
                b77_rows,
                std_k=30,
                t2m_k=None,
                med_k=12,
                stratum_key="label_name",
                std_max_per_stratum=1,
                med_max_per_stratum=1,
            )
    except Exception as exc:
        _record_missing_dataset("banking77", exc)

    # --- Cat 3: General Chat, Instruction Following & Reasoning (batch-amortized waves for max accuracy/min) ---
    ifb_items = load_ifbench_test(tier="tier1", **kw)
    ifb_obs = emp_obs.get("ifbench_test", {})
    ifb_rows = []
    for it in ifb_items:
        iid = gauntlet_item_key("ifbench_test", it)
        n_inst = len(it.get("instruction_id_list", ()))
        fam = str(it.get("primary_family", ""))
        meta_s = min(1.0, (n_inst / 4.0) * 0.7 + (0.25 if fam in ("ratio", "repeat", "custom", "sentence", "count") else 0.1))
        rs, estats = _discriminative_rank_score(ifb_obs.get(iid, {}), meta_s)
        ifb_rows.append(
            {
                "id": iid,
                "primary_family": fam,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"family={fam},n_constraints={n_inst}",
                **estats,
            }
        )
    _store_list(
        "ifbench_test",
        ifb_rows,
        std_k=16,
        t2m_k=8,
        med_k=6,
        stratum_key="primary_family",
        std_max_per_stratum=4,
        t2m_max_per_stratum=2,
        med_max_per_stratum=2,
    )

    mm_items = load_mmlu_redux(tier="tier1", **kw)
    mm_obs = emp_obs.get("mmlu_redux_2", {})
    hard_mm_subjects = {
        "abstract_algebra", "college_mathematics", "college_physics", "college_chemistry",
        "college_computer_science", "formal_logic", "econometrics", "machine_learning",
        "professional_law", "professional_accounting", "virology", "electrical_engineering",
    }
    mm_rows = []
    for it in mm_items:
        iid = gauntlet_item_key("mmlu_redux_2", it)
        subj = str(it.get("subject", ""))
        meta_s = 0.8 if subj in hard_mm_subjects else 0.25
        rs, estats = _discriminative_rank_score(mm_obs.get(iid, {}), meta_s)
        mm_rows.append(
            {
                "id": iid,
                "subject": subj,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"subject={subj}",
                **estats,
            }
        )
    _store_list(
        "mmlu_redux_2",
        mm_rows,
        std_k=24,
        t2m_k=16,
        med_k=9,
        stratum_key="subject",
        std_max_per_stratum=2,
        t2m_max_per_stratum=2,
        med_max_per_stratum=1,
    )

    math_items = load_math_500(tier="tier1", **kw)
    math_obs = emp_obs.get("math_500", {})
    math_rows = []
    for it in math_items:
        iid = gauntlet_item_key("math_500", it)
        lvl = int(it.get("level", 1))
        meta_s = min(1.0, lvl / 5.0)
        rs, estats = _discriminative_rank_score(math_obs.get(iid, {}), meta_s)
        math_rows.append(
            {
                "id": iid,
                "level": str(lvl),
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"level={lvl},subject={it.get('subject')}",
                **estats,
            }
        )
    _store_list(
        "math_500",
        math_rows,
        std_k=10,
        t2m_k=4,
        med_k=3,
        stratum_key="level",
        std_quotas={"5": 5, "4": 3, "3": 2},
        t2m_quotas={"5": 2, "4": 2},
        med_easy_strata=("1", "2"),
        med_medium_strata=("3",),
        med_hard_strata=("4", "5"),
    )

    # --- Cat 4: Structured Extraction, Function Calling & JSON Schema Grammar (highest accuracy/min!) ---
    lq_items = load_liquidai_extraction(tier="tier1", **kw)
    lq_obs = emp_obs.get("liquidai_extraction", {})
    lq_rows = []
    for it in lq_items:
        iid = gauntlet_item_key("liquidai_extraction", it)
        sch_s, sch_reason = _json_schema_complexity(it.get("schema", {}))
        doc_len = len(str(it.get("document", "")))
        meta_s = min(1.0, 0.65 * sch_s + 0.35 * min(1.0, doc_len / 6000.0))
        rs, estats = _discriminative_rank_score(lq_obs.get(iid, {}), meta_s)
        lq_rows.append(
            {
                "id": iid,
                "doc_type": str(it.get("doc_type", "")),
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"doc_chars={doc_len},{sch_reason}",
                **estats,
            }
        )
    _store_list("liquidai_extraction", lq_rows, std_k=24, t2m_k=16, med_k=8)

    bf_items = load_bfcl_v3(tier="tier1", **kw)
    bf_obs = emp_obs.get("bfcl_v3", {})
    bf_split_meta = {
        "parallel_multiple": 1.0,
        "live_multiple": 0.90,
        "irrelevance": 0.85,
        "multiple": 0.65,
        "simple": 0.15,
    }
    bf_rows = []
    for it in bf_items:
        iid = gauntlet_item_key("bfcl_v3", it)
        sp = str(it.get("split", ""))
        n_fn = len(it.get("functions", ()))
        meta_s = min(1.0, 0.8 * bf_split_meta.get(sp, 0.3) + 0.2 * min(1.0, n_fn / 8.0))
        rs, estats = _discriminative_rank_score(bf_obs.get(iid, {}), meta_s)
        bf_rows.append(
            {
                "id": iid,
                "split": sp,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"split={sp},n_funcs={n_fn}",
                **estats,
            }
        )
    _store_list(
        "bfcl_v3",
        bf_rows,
        std_k=24,
        t2m_k=16,
        med_k=8,
        stratum_key="split",
        std_quotas={"parallel_multiple": 7, "live_multiple": 6, "irrelevance": 6, "multiple": 5},
        t2m_quotas={"parallel_multiple": 5, "live_multiple": 4, "irrelevance": 4, "multiple": 3},
        med_max_per_stratum=3,
        med_easy_strata=("simple",),
        med_medium_strata=("multiple",),
        med_hard_strata=("parallel_multiple", "live_multiple", "irrelevance"),
    )

    jsb_items = load_jsonschemabench(tier="tier1", **kw)
    jsb_rows = []
    for it in jsb_items:
        iid = gauntlet_item_key("jsonschemabench", it)
        sub = str(it.get("subset", ""))
        sch_s, sch_reason = _json_schema_complexity(it.get("json_schema", {}))
        meta_s = min(1.0, sch_s + (0.2 if sub == "Github_hard" else 0.0))
        rs, estats = _discriminative_rank_score({}, meta_s)
        jsb_rows.append(
            {
                "id": iid,
                "subset": sub,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"subset={sub},{sch_reason}",
                **estats,
            }
        )
    _store_list(
        "jsonschemabench",
        jsb_rows,
        std_k=16,
        t2m_k=12,
        med_k=6,
        stratum_key="subset",
        std_quotas={"Github_hard": 10, "Kubernetes": 6},
        t2m_quotas={"Github_hard": 8, "Kubernetes": 4},
        med_max_per_stratum=3,
    )

    # --- Cat 3D/3E (optional Tier-2): IFEval & LiveBench-Reasoning when cached locally ---
    try:
        ife_items = load_ifeval(tier="tier2", **kw)
        ife_rows = []
        for it in ife_items:
            iid = gauntlet_item_key("ifeval", it)
            n_inst = len(it.get("instruction_id_list", ()))
            meta_s = min(1.0, n_inst / 4.0)
            rs, estats = _discriminative_rank_score({}, meta_s)
            ife_rows.append({"id": iid, "rank_score": rs, "meta_score": round(meta_s, 4), **estats})
        if ife_rows:
            _store_list("ifeval", ife_rows, std_k=12, t2m_k=None, med_k=4)
    except Exception as exc:
        _record_missing_dataset("ifeval", exc)

    try:
        lbr_items = load_livebench_reasoning(tier="tier2", **kw)
        lbr_rows = []
        for it in lbr_items:
            iid = gauntlet_item_key("livebench_reasoning", it)
            task = str(it.get("task", ""))
            meta_s = min(1.0, len(str(it.get("prompt", ""))) / 2500.0)
            rs, estats = _discriminative_rank_score({}, meta_s)
            lbr_rows.append({"id": iid, "task": task, "rank_score": rs, "meta_score": round(meta_s, 4), **estats})
        if lbr_rows:
            _store_list("livebench_reasoning", lbr_rows, std_k=10, t2m_k=None, med_k=4, stratum_key="task", std_max_per_stratum=4, med_max_per_stratum=2)
    except Exception as exc:
        _record_missing_dataset("livebench_reasoning", exc)

    # --- Cat 6: Cross-LLM Long-Context (8K/16K NoLiMa + MQAR from configs/qwen4-rung2-inputs.json) ---
    q4_r2_path = repo_root / "configs" / DEFAULT_QWEN4_RUNG2_FILENAME
    if q4_r2_path.is_file():
        q4_r2 = json.loads(q4_r2_path.read_text(encoding="utf-8"))
        gdn_cases = list(((q4_r2.get("suites") or {}).get("gdn") or {}).get("cases") or [])
        n512 = [c["id"] for c in gdn_cases if c.get("task") == "nolima" and int(c.get("target_context_tokens") or 0) == 512]
        n8k = [c["id"] for c in gdn_cases if c.get("task") == "nolima" and int(c.get("target_context_tokens") or 0) == 8192]
        n16k = [c["id"] for c in gdn_cases if c.get("task") == "nolima" and int(c.get("target_context_tokens") or 0) == 16384]
        m8k = [c["id"] for c in gdn_cases if c.get("task") == "mqar" and int(c.get("target_context_tokens") or 0) == 8192]
        m16k = [c["id"] for c in gdn_cases if c.get("task") == "mqar" and int(c.get("target_context_tokens") or 0) == 16384]

        std_lc_ids = n8k[:4] + n16k[:4] + m8k[:2] + m16k[:2]
        t2m_lc_ids = n8k[:2] + n16k[:2] + m8k[:2] + m16k[:2]
        med_lc_ids = n512[:1] + n8k[:1] + m8k[:1] + n16k[:1]
        full_lc_ids = n8k[:4] + n16k[:6] + m8k[:3] + m16k[:3]

        if std_lc_ids:
            std_ds["llm_long_context"] = {
                "item_ids": std_lc_ids,
                "manifest_source": q4_r2_path.name,
                "stats": {"n_full": len(gdn_cases), "n_selected": len(std_lc_ids), "context_lengths": [8192, 16384]},
            }
            t2m_ds["llm_long_context"] = {
                "item_ids": t2m_lc_ids,
                "manifest_source": q4_r2_path.name,
                "stats": {"n_full": len(gdn_cases), "n_selected": len(t2m_lc_ids), "context_lengths": [8192, 16384]},
            }
            med_ds["llm_long_context"] = {
                "item_ids": med_lc_ids,
                "manifest_source": q4_r2_path.name,
                "stats": {
                    "n_full": len(gdn_cases),
                    "n_selected": len(med_lc_ids),
                    "context_lengths": [512, 8192, 16384],
                    "difficulty_mix": {"easy": 1, "medium": 2, "hard": 1},
                },
            }
            lc_ds["llm_long_context"] = {
                "item_ids": full_lc_ids,
                "manifest_source": q4_r2_path.name,
                "stats": {"n_full": len(gdn_cases), "n_selected": len(full_lc_ids), "context_lengths": [8192, 16384]},
            }

    # --- Cat 5: OCR & Visual KIE (backed by decontaminated configs/ocr_hard_slice_v2.json!) ---
    # Fast (25 pages stratified across all 10 strata & 5 suites) used by `standard` and `ocr-hard-fast`.
    # Full (all 100 pages) used by `ocr-hard-full` and `--profile full`.
    ocr_hard_fast_ds: dict[str, Any] = {}
    ocr_hard_full_ds: dict[str, Any] = {}
    ocr_slice_path = repo_root / "configs" / DEFAULT_OCR_HARD_SLICE_FILENAME
    ocr_slice_meta: dict[str, Any] = {}
    if ocr_slice_path.is_file():
        ocr_v2 = json.loads(ocr_slice_path.read_text(encoding="utf-8"))
        v2_pages = list(ocr_v2.get("pages", []))
        ocr_slice_meta = {
            "source": ocr_slice_path.name,
            "ticket": ocr_v2.get("ticket"),
            "n_pages_full": len(v2_pages),
            "puredocbench_track": "real",
            "baseline_mean": (ocr_v2.get("baseline") or {}).get("mean_score"),
            "baseline_hybrid_m5": ((ocr_v2.get("baseline_hybrid_m5") or {}).get("hybrid") or {}).get("mean_score"),
        }

        def _strip_suite_prefix(entry: Mapping[str, Any]) -> str:
            raw = str(entry.get("id", ""))
            return raw.split("::", 1)[1] if "::" in raw else raw

        # Full 100-page slice grouped by suite in canonical order
        full_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in v2_pages:
            full_by_suite[str(p["suite"])].append(p)
        for sname in OCR_HARD_SLICE_SUITES:
            plist = full_by_suite.get(sname, [])
            if plist:
                ocr_hard_full_ds[sname] = {
                    "item_ids": [_strip_suite_prefix(p) for p in plist],
                    "puredocbench_track": "real" if sname == "puredocbench_en" else None,
                    "stats": {
                        "n_full": len(plist),
                        "n_selected": len(plist),
                        "source": ocr_slice_path.name,
                        "strata": sorted({str(p.get("stratum", "")) for p in plist}),
                    },
                }

        # Stratified 25-page fast slice across all 10 strata (prioritizing zero coarse-doc overlap first)
        fast_picked: list[dict[str, Any]] = []
        fast_ids_seen: set[str] = set()
        for stratum, quota in OCR_HARD_FAST_STRATUM_QUOTAS.items():
            cands = [p for p in v2_pages if str(p.get("stratum")) == stratum]
            # Preserve within-stratum rank order from ocr_hard_slice_v2, preferring clean non-overlap pages first
            cands.sort(key=lambda p: (1 if p.get("shares_document_with_tkab_train") else 0))
            taken = 0
            for p in cands:
                if taken >= quota:
                    break
                pid = str(p["id"])
                if pid in fast_ids_seen:
                    continue
                fast_picked.append(p)
                fast_ids_seen.add(pid)
                taken += 1

        fast_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in fast_picked:
            fast_by_suite[str(p["suite"])].append(p)
        for sname in OCR_HARD_SLICE_SUITES:
            plist = fast_by_suite.get(sname, [])
            if plist:
                entry = {
                    "item_ids": [_strip_suite_prefix(p) for p in plist],
                    "puredocbench_track": "real" if sname == "puredocbench_en" else None,
                    "stats": {
                        "n_full": len(full_by_suite.get(sname, [])),
                        "n_selected": len(plist),
                        "source": ocr_slice_path.name,
                        "strata": sorted({str(p.get("stratum", "")) for p in plist}),
                    },
                }
                ocr_hard_fast_ds[sname] = entry
                std_ds[sname] = entry
    else:
        # Fallback if ocr_hard_slice_v2.json is absent
        olm_items = load_olmocr_bench(tier="tier1", **kw)
        olm_obs = emp_obs.get("olmocr_bench", {})
        olm_rows = [
            {
                "id": gauntlet_item_key("olmocr_bench", it),
                "category": str(it.get("category", "")),
                "rank_score": _discriminative_rank_score(olm_obs.get(gauntlet_item_key("olmocr_bench", it), {}), 0.8)[0],
                **_discriminative_rank_score(olm_obs.get(gauntlet_item_key("olmocr_bench", it), {}), 0.8)[1],
            }
            for it in olm_items
        ]
        _store_list("olmocr_bench", olm_rows, std_k=10, t2m_k=None, stratum_key="category")
        ftn_items = load_fintabnet_otsl(tier="tier1", **kw)
        ftn_obs = emp_obs.get("fintabnet_otsl", {})
        ftn_rows = [
            {
                "id": gauntlet_item_key("fintabnet_otsl", it),
                "size_bucket": str(it.get("size_bucket", "small")),
                "rank_score": _discriminative_rank_score(ftn_obs.get(gauntlet_item_key("fintabnet_otsl", it), {}), 0.7)[0],
                **_discriminative_rank_score(ftn_obs.get(gauntlet_item_key("fintabnet_otsl", it), {}), 0.7)[1],
            }
            for it in ftn_items
        ]
        _store_list("fintabnet_otsl", ftn_rows, std_k=8, t2m_k=None, stratum_key="size_bucket")
        omn_items = load_omnidocbench_en(tier="tier1", **kw)
        omn_obs = emp_obs.get("omnidocbench_en", {})
        omn_rows = [
            {
                "id": gauntlet_item_key("omnidocbench_en", it),
                "subset": str(it.get("subset", "v1.5")),
                "rank_score": _discriminative_rank_score(omn_obs.get(gauntlet_item_key("omnidocbench_en", it), {}), 0.7)[0],
                **_discriminative_rank_score(omn_obs.get(gauntlet_item_key("omnidocbench_en", it), {}), 0.7)[1],
            }
            for it in omn_items
        ]
        _store_list("omnidocbench_en", omn_rows, std_k=6, t2m_k=None, stratum_key="subset")
        for sname in ("olmocr_bench", "fintabnet_otsl", "omnidocbench_en"):
            ocr_hard_fast_ds[sname] = std_ds[sname]
            ocr_hard_full_ds[sname] = std_ds[sname]

    # --- Cat 5 (medium-2m): 6 mixed easy + hard OCR pages (2 each from olmOCR, FinTabNet, OmniDoc) ---
    v2_hard_by_suite: dict[str, set[str]] = {
        sname: set(spec.get("item_ids", ()))
        for sname, spec in ocr_hard_full_ds.items()
    }
    olm_items_med = load_olmocr_bench(tier="tier1", **kw)
    olm_obs_med = emp_obs.get("olmocr_bench", {})
    olm_hard_cats = {"tiny_text", "old_scans_math", "tables", "long_tiny_text", "multi_column"}
    olm_rows_med = []
    for it in olm_items_med:
        iid = gauntlet_item_key("olmocr_bench", it)
        cat_s = str(it.get("category", ""))
        meta_s = 0.85 if cat_s in olm_hard_cats else 0.25
        rs, estats = _discriminative_rank_score(olm_obs_med.get(iid, {}), meta_s)
        olm_rows_med.append({"id": iid, "category": cat_s, "rank_score": rs, "meta_score": round(meta_s, 4), **estats})
    olm_med_pick, olm_med_mix = _select_mixed_difficulty(
        olm_rows_med, 2, stratum_key="category", max_per_stratum=1, prefer_hard_ids=v2_hard_by_suite.get("olmocr_bench")
    )
    med_ds["olmocr_bench"] = {
        "item_ids": [r["id"] for r in olm_med_pick],
        "stats": _summarize_selection(olm_rows_med, olm_med_pick, difficulty_mix=olm_med_mix),
    }

    ftn_items_med = load_fintabnet_otsl(tier="tier1", **kw)
    ftn_obs_med = emp_obs.get("fintabnet_otsl", {})
    ftn_rows_med = []
    for it in ftn_items_med:
        iid = gauntlet_item_key("fintabnet_otsl", it)
        sb = str(it.get("size_bucket", "small"))
        has_span = bool(it.get("has_span", False))
        meta_s = (0.75 if sb == "large" else (0.45 if sb == "medium" else 0.15)) + (0.20 if has_span else 0.0)
        rs, estats = _discriminative_rank_score(ftn_obs_med.get(iid, {}), min(1.0, meta_s))
        ftn_rows_med.append({"id": iid, "size_bucket": sb, "rank_score": rs, "meta_score": round(min(1.0, meta_s), 4), **estats})
    ftn_med_pick, ftn_med_mix = _select_mixed_difficulty(
        ftn_rows_med,
        2,
        stratum_key="size_bucket",
        max_per_stratum=1,
        easy_strata=("small",),
        hard_strata=("large",),
        prefer_hard_ids=v2_hard_by_suite.get("fintabnet_otsl"),
    )
    med_ds["fintabnet_otsl"] = {
        "item_ids": [r["id"] for r in ftn_med_pick],
        "stats": _summarize_selection(ftn_rows_med, ftn_med_pick, difficulty_mix=ftn_med_mix),
    }

    omn_items_med = load_omnidocbench_en(tier="tier1", **kw)
    omn_obs_med = emp_obs.get("omnidocbench_en", {})
    omn_rows_med = []
    for it in omn_items_med:
        iid = gauntlet_item_key("omnidocbench_en", it)
        sub_s = str(it.get("subset", "v1.5"))
        meta_s = 0.85 if ("hard" in sub_s.lower() or "equation" in sub_s.lower()) else 0.25
        rs, estats = _discriminative_rank_score(omn_obs_med.get(iid, {}), meta_s)
        omn_rows_med.append({"id": iid, "subset": sub_s, "rank_score": rs, "meta_score": round(meta_s, 4), **estats})
    omn_med_pick, omn_med_mix = _select_mixed_difficulty(
        omn_rows_med, 2, stratum_key="subset", max_per_stratum=1, prefer_hard_ids=v2_hard_by_suite.get("omnidocbench_en")
    )
    med_ds["omnidocbench_en"] = {
        "item_ids": [r["id"] for r in omn_med_pick],
        "stats": _summarize_selection(omn_rows_med, omn_med_pick, difficulty_mix=omn_med_mix),
    }

    cord_items = load_cord_v2(tier="tier1", **kw)
    cord_rows = []
    for it in cord_items:
        iid = gauntlet_item_key("cord_v2", it)
        mb = str(it.get("menu_bucket", "1"))
        gt_bytes = len(json.dumps(it.get("gt_parse", {}), sort_keys=True))
        meta_s = min(1.0, (0.75 if mb == "5plus" else (0.35 if mb == "2_4" else 0.1)) + 0.25 * min(1.0, gt_bytes / 2000.0))
        rs, estats = _discriminative_rank_score({}, meta_s)
        cord_rows.append(
            {
                "id": iid,
                "menu_bucket": mb,
                "rank_score": rs,
                "meta_score": round(meta_s, 4),
                "meta_reason": f"menu_bucket={mb},gt_bytes={gt_bytes}",
                **estats,
            }
        )
    _store_list(
        "cord_v2",
        cord_rows,
        std_k=6,
        t2m_k=None,
        med_k=2,
        stratum_key="menu_bucket",
        std_quotas={"5plus": 4, "2_4": 2},
        med_easy_strata=("1", "2_4"),
        med_hard_strata=("5plus",),
    )

    for vrdu_name in ("vrdu_ad_buy", "vrdu_registration"):
        v_items = load_vrdu(vrdu_name, tier="tier1", **kw)
        v_rows = []
        for it in v_items:
            iid = gauntlet_item_key(vrdu_name, it)
            gt_bytes = len(json.dumps(it.get("gt_parse", {}), sort_keys=True))
            meta_s = min(1.0, gt_bytes / 3000.0)
            rs, estats = _discriminative_rank_score({}, meta_s)
            v_rows.append(
                {
                    "id": iid,
                    "rank_score": rs,
                    "meta_score": round(meta_s, 4),
                    "meta_reason": f"bucket={it.get('bucket')},gt_bytes={gt_bytes}",
                    **estats,
                }
            )
        _store_list(vrdu_name, v_rows, std_k=4, t2m_k=None, med_k=2)

    # --- Cat 5 Public Gov Layout & Legal-Gov OCR (DocLayNet-Gov + PureDocBench-Legal-Gov) ---
    try:
        dl_items = load_doclaynet_gov(tier="tier2", **kw)
        dl_rows = []
        for it in dl_items:
            iid = gauntlet_item_key("doclaynet_gov", it)
            n_tabs = len(it.get("table_texts") or ())
            n_blks = len(it.get("text_blocks") or ())
            meta_s = min(1.0, 0.55 * min(1.0, n_tabs / 3.0) + 0.45 * min(1.0, n_blks / 35.0))
            rs, estats = _discriminative_rank_score({}, meta_s)
            dl_rows.append(
                {
                    "id": iid,
                    "doc_category": str(it.get("doc_category", "")),
                    "rank_score": rs,
                    "meta_score": round(meta_s, 4),
                    "meta_reason": f"cat={it.get('doc_category')},tables={n_tabs},blocks={n_blks}",
                    **estats,
                }
            )
        if dl_rows:
            _store_list("doclaynet_gov", dl_rows, std_k=6, t2m_k=None, med_k=2, stratum_key="doc_category", std_max_per_stratum=3)
            gov_dl_pick = _select_stratified(dl_rows, min(12, len(dl_rows)), stratum_key="doc_category", max_per_stratum=6)
            gov_ocr_ds["doclaynet_gov"] = {
                "item_ids": [r["id"] for r in gov_dl_pick],
                "stats": _summarize_selection(dl_rows, gov_dl_pick),
            }
    except Exception as exc:
        _record_missing_dataset("doclaynet_gov", exc)

    try:
        pdb_lg_items = load_puredocbench_legal_gov(track="clean", **kw)
        pdb_lg_rows = []
        for it in pdb_lg_items:
            iid = gauntlet_item_key("puredocbench_legal_gov", it)
            n_tabs = len(it.get("tables") or ())
            n_eqs = len(it.get("equations") or ())
            n_blks = len(it.get("text_blocks") or ())
            meta_s = min(1.0, 0.45 * min(1.0, (n_tabs + n_eqs) / 4.0) + 0.55 * min(1.0, n_blks / 40.0))
            rs, estats = _discriminative_rank_score({}, meta_s)
            pdb_lg_rows.append(
                {
                    "id": iid,
                    "subcategory": str(it.get("subcategory", "")),
                    "rank_score": rs,
                    "meta_score": round(meta_s, 4),
                    "meta_reason": f"sub={it.get('subcategory')},tables={n_tabs},blocks={n_blks}",
                    **estats,
                }
            )
        if pdb_lg_rows:
            _store_list("puredocbench_legal_gov", pdb_lg_rows, std_k=6, t2m_k=None, med_k=2, stratum_key="subcategory", std_max_per_stratum=3)
            gov_pdb_pick = _select_stratified(pdb_lg_rows, min(12, len(pdb_lg_rows)), stratum_key="subcategory", max_per_stratum=4)
            gov_ocr_ds["puredocbench_legal_gov"] = {
                "item_ids": [r["id"] for r in gov_pdb_pick],
                "stats": _summarize_selection(pdb_lg_rows, gov_pdb_pick),
            }
    except Exception as exc:
        _record_missing_dataset("puredocbench_legal_gov", exc)

    # Assemble dedicated `gov-ocr` (68p) and `gov-ocr-fast` (18p) profiles across all public Gov OCR, Layout & KIE suites
    if "us_gov_ocr" in ocr_hard_full_ds:
        gov_ocr_ds["us_gov_ocr"] = ocr_hard_full_ds["us_gov_ocr"]
    if "puredocbench_en" in ocr_hard_full_ds:
        pdb_full = ocr_hard_full_ds["puredocbench_en"]
        gov_ocr_ds["puredocbench_en"] = {
            **pdb_full,
            "item_ids": list(pdb_full["item_ids"])[:15],
            "stats": {**pdb_full.get("stats", {}), "n_selected": min(15, len(pdb_full["item_ids"]))},
        }
    for kie_name in ("vrdu_ad_buy", "vrdu_registration", "cord_v2"):
        if kie_name in std_ds:
            gov_ocr_ds[kie_name] = std_ds[kie_name]

    gov_ocr_fast_ds: dict[str, Any] = {}
    gov_fast_caps = {
        "us_gov_ocr": 4,
        "puredocbench_en": 4,
        "puredocbench_legal_gov": 2,
        "doclaynet_gov": 2,
        "vrdu_ad_buy": 2,
        "vrdu_registration": 2,
        "cord_v2": 2,
    }
    for sname, cap in gov_fast_caps.items():
        src_entry = (
            ocr_hard_fast_ds[sname]
            if (sname in ("us_gov_ocr", "puredocbench_en") and sname in ocr_hard_fast_ds)
            else gov_ocr_ds.get(sname)
        )
        if src_entry:
            sub_ids = list(src_entry["item_ids"])[:cap]
            gov_ocr_fast_ds[sname] = {
                **src_entry,
                "item_ids": sub_ids,
                "stats": {**src_entry.get("stats", {}), "n_selected": len(sub_ids)},
            }

    lc_fast_ds: dict[str, Any] = {}
    for lc_key in ("longembed_passkey", "longembed_2wikimqa", "llm_long_context"):
        if lc_key in med_ds:
            lc_fast_ds[lc_key] = med_ds[lc_key]
        elif lc_key in lc_ds:
            lc_fast_ds[lc_key] = lc_ds[lc_key]

    manifest: dict[str, Any] = {
        "schema_version": HARDEST_MANIFEST_SCHEMA_VERSION,
        "source_lockfile": lock_path.name,
        "source_lockfile_sha256": str(lock_sha),
        "ocr_hard_slice_source": ocr_slice_meta,
        "empirical_receipt_files_mined": files_mined,
        "skipped_missing_datasets": skipped_missing_datasets,
        "selection_policy": (
            "Per-model empirical+metadata ranking maximizing accuracy-signal per minute: "
            "1.35*(1-max_pkg_mean) + 1.80*within_pkg_std + 0.45*(1-overall_mean) + frontier_bonus + 0.30*meta "
            "with 50% floor cap, batch-knee B=8..16 waves, decontaminated configs/ocr_hard_slice_v2.json for Cat 5 OCR, "
            "LongEmbed (passkey + 2wikimqa) & cross-LLM 8K/16K NoLiMa+MQAR long-context, public Gov OCR/KIE, "
            "and a ~2-minute mixed Easy/Medium/Hard interleaved profile (`medium-2m`)."
        ),
        "profiles": {
            "standard": {
                "description": "Full-stack hardest gauntlet across all 9 model packages (Cat 1-6 incl. LongEmbed passkey+2wikimqa, 8K/16K NoLiMa+MQAR, 25p ocr-hard-fast, Banking77, GenRM & full fast-qwen4) + CPU/vpack kernels.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["standard"]),
                "include_decisions": True,
                "include_ocr": True,
                "ocr_hard_slice_variant": "fast-25p",
                "puredocbench_track": "real",
                "include_longembed_passkey": True,
                "include_long_context": True,
                "datasets": std_ds,
                "manifest_sha256": _sha256_obj(std_ds),
            },
            "text-2m": {
                "description": "High accuracy-per-minute text-only gauntlet sized to Apple Silicon batching waves (Cat 1 encoders incl. LongEmbed passkey+2wikimqa + Cat 3/4 LLMs incl. fast-qwen4 + CPU/vpack; NO decisions, NO OCR).",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["text-2m"]),
                "include_decisions": False,
                "include_ocr": False,
                "include_longembed_passkey": True,
                "include_long_context": True,
                "datasets": t2m_ds,
                "manifest_sha256": _sha256_obj(t2m_ds),
            },
            "medium-2m": {
                "description": "Compact ~2-minute full-stack mixed-difficulty gauntlet interleaving Easy, Medium, and Hard items across all 9 packages + CPU/vpack.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["medium-2m"]),
                "include_decisions": True,
                "include_ocr": True,
                "difficulty_profile": "mixed_easy_medium_hard",
                "include_longembed_passkey": True,
                "include_long_context": False,
                "datasets": med_ds,
                "manifest_sha256": _sha256_obj(med_ds),
            },
            "long-context": {
                "description": "Dedicated cross-stack long-context gauntlet: LongEmbed passkey (16K/32K) + 2wikimqa (multi-hop) for encoders, and 8K/16K NoLiMa + MQAR across all LLMs (and stock MLX baselines).",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["long-context"]),
                "include_decisions": False,
                "include_ocr": False,
                "include_longembed_passkey": True,
                "include_long_context": True,
                "datasets": lc_ds,
                "manifest_sha256": _sha256_obj(lc_ds),
            },
            "long-context-fast": {
                "description": "Fast ~1-minute cross-stack long-context gauntlet: 2+2 LongEmbed (passkey 16K/32K + 2wikimqa) and 4 mixed 512/8K/16K NoLiMa+MQAR cases per LLM.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["long-context-fast"]),
                "include_decisions": False,
                "include_ocr": False,
                "include_longembed_passkey": True,
                "include_long_context": True,
                "datasets": lc_fast_ds,
                "manifest_sha256": _sha256_obj(lc_fast_ds),
            },
            "ocr-hard-fast": {
                "description": "Fast 25-page stratified decontaminated OCR hard slice drawn from configs/ocr_hard_slice_v2.json (all 10 strata, all 5 suites).",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["ocr-hard-fast"]),
                "include_decisions": False,
                "include_ocr": True,
                "ocr_hard_slice_variant": "fast-25p",
                "puredocbench_track": "real",
                "include_longembed_passkey": False,
                "datasets": ocr_hard_fast_ds,
                "manifest_sha256": _sha256_obj(ocr_hard_fast_ds),
            },
            "ocr-hard-full": {
                "description": "Full 100-page decontaminated OCR hard slice from configs/ocr_hard_slice_v2.json (all 10 strata, all 5 suites, baseline 0.8510 hybrid M5).",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["ocr-hard-full"]),
                "include_decisions": False,
                "include_ocr": True,
                "ocr_hard_slice_variant": "full-100p",
                "puredocbench_track": "real",
                "include_longembed_passkey": False,
                "datasets": ocr_hard_full_ds,
                "manifest_sha256": _sha256_obj(ocr_hard_full_ds),
            },
            "gov-ocr": {
                "description": "Public-domain U.S. Government OCR, Layout & KIE benchmark spanning us_gov_ocr, PureDocBench (real + legal/gov), DocLayNet-Gov, VRDU (Ad-Buy + Registration), and CORD-v2.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["gov-ocr"]),
                "include_decisions": False,
                "include_ocr": True,
                "puredocbench_track": "real",
                "include_longembed_passkey": False,
                "datasets": gov_ocr_ds,
                "manifest_sha256": _sha256_obj(gov_ocr_ds),
            },
            "gov-ocr-fast": {
                "description": "Fast 18-page public-domain U.S. Government OCR, Layout & KIE benchmark spanning all 7 gov/KIE suites.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["gov-ocr-fast"]),
                "include_decisions": False,
                "include_ocr": True,
                "puredocbench_track": "real",
                "include_longembed_passkey": False,
                "datasets": gov_ocr_fast_ds,
                "manifest_sha256": _sha256_obj(gov_ocr_fast_ds),
            },
        },
    }
    return manifest


def write_hardest_manifest(
    repo_root: Path,
    out_path: str | Path | None = None,
    *,
    lockfile_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Build and atomically write ``configs/hardest_gauntlet.lock.json``."""
    manifest = build_hardest_manifest(
        repo_root,
        lockfile_path=lockfile_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    target = Path(out_path) if out_path is not None else (repo_root / "configs" / DEFAULT_HARDEST_MANIFEST_FILENAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    return manifest, target
