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

from .hub_loader import (
    load_bfcl_v3,
    load_clinc_oos,
    load_cord_v2,
    load_fintabnet_otsl,
    load_ifbench_test,
    load_jsonschemabench,
    load_legalbench_rag,
    load_liquidai_extraction,
    load_lockfile,
    load_longembed_subset,
    load_math_500,
    load_mmlu_redux,
    load_nanobeir_subset,
    load_olmocr_bench,
    load_omnidocbench_en,
    load_ragtruth,
    load_reward_bench_2,
    load_vrdu,
    resolve_cache_dir,
    resolve_lockfile_path,
)

DEFAULT_HARDEST_MANIFEST_FILENAME = "hardest_gauntlet.lock.json"
HARDEST_MANIFEST_SCHEMA_VERSION = 1

# Profiles supported by configs/hardest_gauntlet.lock.json
GAUNTLET_PROFILES: tuple[str, ...] = ("standard", "text-2m")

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
}

HEAVY_PACKAGES: frozenset[str] = frozenset({"fast-gpt-oss", "fast-qwen4"})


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


def _summarize_selection(
    all_rows: Sequence[dict[str, Any]],
    picked_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    full_means = [r["emp_mean"] for r in all_rows if r.get("emp_mean") is not None]
    sel_means = [r["emp_mean"] for r in picked_rows if r.get("emp_mean") is not None]
    full_max_pkg = [r["emp_max_pkg_mean"] for r in all_rows if r.get("emp_max_pkg_mean") is not None]
    sel_max_pkg = [r["emp_max_pkg_mean"] for r in picked_rows if r.get("emp_max_pkg_mean") is not None]
    sel_wstd = [r["emp_within_std"] for r in picked_rows if r.get("emp_within_std") is not None]
    return {
        "n_full": len(all_rows),
        "n_selected": len(picked_rows),
        "emp_mean_full": round(sum(full_means) / len(full_means), 4) if full_means else None,
        "emp_mean_selected": round(sum(sel_means) / len(sel_means), 4) if sel_means else None,
        "emp_strongest_full": round(sum(full_max_pkg) / len(full_max_pkg), 4) if full_max_pkg else None,
        "emp_strongest_selected": round(sum(sel_max_pkg) / len(sel_max_pkg), 4) if sel_max_pkg else None,
        "emp_within_std_selected": round(sum(sel_wstd) / len(sel_wstd), 4) if sel_wstd else None,
    }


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

    def _store_list(
        ds_name: str,
        all_rows: list[dict[str, Any]],
        std_k: int,
        t2m_k: int | None,
        *,
        stratum_key: str | None = None,
        std_quotas: Mapping[str, int] | None = None,
        t2m_quotas: Mapping[str, int] | None = None,
        std_max_per_stratum: int | None = None,
        t2m_max_per_stratum: int | None = None,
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

    # --- Cat 1A: NanoBEIR-en (3 Tier-1 subsets; batch-amortized for max accuracy/min) ---
    nb_targets = {
        "NanoArguAna": (20, 16),   # Empirically hardest NanoBEIR subset (mean ~0.64)
        "NanoHotpotQA": (16, 12),  # Multi-hop retrieval
        "NanoSciFact": (16, 12),   # Scientific claim verification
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
            rows.append({"id": qid, "rank_score": rs, "meta_reason": f"qchars={len(qtxt)}", **estats})
        std_k, t2m_k = nb_targets.get(sub, (16, 12))
        std_pick = _select_stratified(rows, std_k)
        t2m_pick = std_pick[:t2m_k]
        std_qids = [r["id"] for r in std_pick]
        t2m_qids = [r["id"] for r in t2m_pick]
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

    # --- Cat 1C: LongEmbed passkey (16K & 32K long-context stress for fast-pplx) ---
    try:
        le_pack = load_longembed_subset("passkey", max_queries=200, **kw)
        qcl = le_pack.get("query_context_lengths", {})
        q16 = sorted(qid for qid, cl in qcl.items() if int(cl) == 16384 and le_pack["qrels"].get(qid))
        q32 = sorted(qid for qid, cl in qcl.items() if int(cl) == 32768 and le_pack["qrels"].get(qid))
        std_le_q = q32[:4] + q16[:4]
        t2m_le_q = q32[:3] + q16[:3]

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
    except Exception:
        pass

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
                "meta_reason": f"task={it.get('task_type')},faithful={it.get('is_faithful')},chars={ctx_len}",
                **estats,
            }
        )
    _store_list(
        "ragtruth",
        rt_rows,
        std_k=36,
        t2m_k=None,
        stratum_key="stratum",
        std_quotas={
            "Data2txt_halluc": 6, "Data2txt_faith": 6,
            "QA_halluc": 6, "QA_faith": 6,
            "Summary_halluc": 6, "Summary_faith": 6,
        },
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
                "meta_reason": f"domain={it.get('domain')},oos={is_oos}",
                **estats,
            }
        )
    _store_list(
        "clinc_oos",
        cl_rows,
        std_k=40,
        t2m_k=None,
        stratum_key="domain",
        std_quotas={"out_of_scope": 15},
        std_max_per_stratum=15,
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
                "meta_reason": f"subset={sub},chars={tot_chars}",
                **estats,
            }
        )
    _store_list(
        "reward_bench_2",
        rb_rows,
        std_k=25,
        t2m_k=None,
        stratum_key="subset",
        std_quotas={"Factuality": 5, "Focus": 5, "Math": 5, "Precise IF": 5, "Safety": 5},
    )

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
                "meta_reason": f"family={fam},n_constraints={n_inst}",
                **estats,
            }
        )
    _store_list(
        "ifbench_test",
        ifb_rows,
        std_k=16,
        t2m_k=8,
        stratum_key="primary_family",
        std_max_per_stratum=4,
        t2m_max_per_stratum=2,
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
                "meta_reason": f"subject={subj}",
                **estats,
            }
        )
    _store_list(
        "mmlu_redux_2",
        mm_rows,
        std_k=24,
        t2m_k=16,
        stratum_key="subject",
        std_max_per_stratum=2,
        t2m_max_per_stratum=2,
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
                "meta_reason": f"level={lvl},subject={it.get('subject')}",
                **estats,
            }
        )
    _store_list(
        "math_500",
        math_rows,
        std_k=10,
        t2m_k=4,
        stratum_key="level",
        std_quotas={"5": 5, "4": 3, "3": 2},
        t2m_quotas={"5": 2, "4": 2},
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
                "meta_reason": f"doc_chars={doc_len},{sch_reason}",
                **estats,
            }
        )
    _store_list("liquidai_extraction", lq_rows, std_k=24, t2m_k=16)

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
                "meta_reason": f"split={sp},n_funcs={n_fn}",
                **estats,
            }
        )
    _store_list(
        "bfcl_v3",
        bf_rows,
        std_k=24,
        t2m_k=16,
        stratum_key="split",
        std_quotas={"parallel_multiple": 7, "live_multiple": 6, "irrelevance": 6, "multiple": 5},
        t2m_quotas={"parallel_multiple": 5, "live_multiple": 4, "irrelevance": 4, "multiple": 3},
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
                "meta_reason": f"subset={sub},{sch_reason}",
                **estats,
            }
        )
    _store_list(
        "jsonschemabench",
        jsb_rows,
        std_k=16,
        t2m_k=12,
        stratum_key="subset",
        std_quotas={"Github_hard": 10, "Kubernetes": 6},
        t2m_quotas={"Github_hard": 8, "Kubernetes": 4},
    )

    # --- Cat 5: OCR & Visual KIE (standard only; omitted from text-2m) ---
    olm_items = load_olmocr_bench(tier="tier1", **kw)
    olm_obs = emp_obs.get("olmocr_bench", {})
    olm_cat_bonus = {
        "long_tiny_text": 0.95,
        "old_scans_math": 0.95,
        "table_tests": 0.90,
        "multi_column": 0.85,
        "old_scans": 0.75,
        "arxiv_math": 0.75,
        "headers_footers": 0.60,
    }
    olm_rows = []
    for it in olm_items:
        iid = gauntlet_item_key("olmocr_bench", it)
        cat = str(it.get("category", ""))
        n_tests = len(it.get("tests", ()))
        meta_s = min(1.0, 0.7 * olm_cat_bonus.get(cat, 0.5) + 0.3 * min(1.0, n_tests / 12.0))
        rs, estats = _discriminative_rank_score(olm_obs.get(iid, {}), meta_s)
        olm_rows.append(
            {
                "id": iid,
                "category": cat,
                "rank_score": rs,
                "meta_reason": f"cat={cat},tests={n_tests}",
                **estats,
            }
        )
    _store_list(
        "olmocr_bench",
        olm_rows,
        std_k=10,
        t2m_k=None,
        stratum_key="category",
        std_quotas={
            "long_tiny_text": 2, "old_scans_math": 2, "table_tests": 2,
            "multi_column": 1, "old_scans": 1, "arxiv_math": 1, "headers_footers": 1,
        },
    )

    ftn_items = load_fintabnet_otsl(tier="tier1", **kw)
    ftn_obs = emp_obs.get("fintabnet_otsl", {})
    ftn_rows = []
    for it in ftn_items:
        iid = gauntlet_item_key("fintabnet_otsl", it)
        has_span = bool(it.get("has_span", False))
        sb = str(it.get("size_bucket", "small"))
        cells = int(it.get("rows", 0)) * int(it.get("cols", 0))
        meta_s = min(1.0, (0.45 if sb == "large" else (0.25 if sb == "medium" else 0.05)) + (0.35 if has_span else 0.0) + 0.2 * min(1.0, cells / 200.0))
        rs, estats = _discriminative_rank_score(ftn_obs.get(iid, {}), meta_s)
        ftn_rows.append(
            {
                "id": iid,
                "size_bucket": sb,
                "rank_score": rs,
                "meta_reason": f"size={sb},has_span={has_span},cells={cells}",
                **estats,
            }
        )
    _store_list(
        "fintabnet_otsl",
        ftn_rows,
        std_k=8,
        t2m_k=None,
        stratum_key="size_bucket",
        std_quotas={"large": 4, "medium": 4},
    )

    omn_items = load_omnidocbench_en(tier="tier1", **kw)
    omn_obs = emp_obs.get("omnidocbench_en", {})
    omn_rows = []
    for it in omn_items:
        iid = gauntlet_item_key("omnidocbench_en", it)
        sub = str(it.get("subset", "v1.5"))
        n_tbl = len(it.get("tables", ()))
        n_eq = len(it.get("equations", ()))
        meta_s = min(1.0, (0.95 if sub in ("table_hard", "equation_hard") else 0.25) + 0.1 * min(4, n_tbl + n_eq))
        rs, estats = _discriminative_rank_score(omn_obs.get(iid, {}), meta_s)
        omn_rows.append(
            {
                "id": iid,
                "subset": sub,
                "rank_score": rs,
                "meta_reason": f"subset={sub},tables={n_tbl},eqs={n_eq},src={it.get('data_source')}",
                **estats,
            }
        )
    _store_list(
        "omnidocbench_en",
        omn_rows,
        std_k=6,
        t2m_k=None,
        stratum_key="subset",
        std_quotas={"table_hard": 2, "equation_hard": 2, "v1.5": 2},
    )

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
                "meta_reason": f"menu_bucket={mb},gt_bytes={gt_bytes}",
                **estats,
            }
        )
    _store_list(
        "cord_v2",
        cord_rows,
        std_k=6,
        t2m_k=None,
        stratum_key="menu_bucket",
        std_quotas={"5plus": 4, "2_4": 2},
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
                    "meta_reason": f"bucket={it.get('bucket')},gt_bytes={gt_bytes}",
                    **estats,
                }
            )
        _store_list(vrdu_name, v_rows, std_k=2, t2m_k=None)

    manifest: dict[str, Any] = {
        "schema_version": HARDEST_MANIFEST_SCHEMA_VERSION,
        "source_lockfile": lock_path.name,
        "source_lockfile_sha256": str(lock_sha),
        "empirical_receipt_files_mined": files_mined,
        "selection_policy": (
            "Per-model empirical+metadata ranking maximizing accuracy-signal per minute: "
            "1.35*(1-max_pkg_mean) + 1.80*within_pkg_std + 0.45*(1-overall_mean) + frontier_bonus + 0.30*meta, "
            "excluding globally saturated 1.0 items and sizing waves to Apple Silicon's B=8..16 decode batching knee."
        ),
        "profiles": {
            "standard": {
                "description": "Full-stack hardest gauntlet across all 9 model packages (Cat 1-5) + CPU/vpack kernels.",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["standard"]),
                "include_decisions": True,
                "include_ocr": True,
                "include_longembed_passkey": True,
                "datasets": std_ds,
                "manifest_sha256": _sha256_obj(std_ds),
            },
            "text-2m": {
                "description": "High accuracy-per-minute text-only gauntlet sized to Apple Silicon batching waves (Cat 1 encoders + Cat 3/4 LLMs + CPU/vpack; NO decisions, NO OCR).",
                "packages": list(GAUNTLET_PROFILE_PACKAGES["text-2m"]),
                "include_decisions": False,
                "include_ocr": False,
                "include_longembed_passkey": True,
                "datasets": t2m_ds,
                "manifest_sha256": _sha256_obj(t2m_ds),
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
