#!/usr/bin/env python3
"""Deterministic Manuscript Style & arXiv-Readiness Auditor (pure stdlib).

Checks a LaTeX manuscript against the empirical style gates derived from 51
top-cited OpenAlex/arXiv papers (22 full-TeX source analyses) in
`frontier-math-prover/references/manuscript-style-and-templates.md`.

Usage:
  python3 -S -B scripts/check_manuscript_style.py [--track auto|a|b] [--strict] [--json] main.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ARXIV_ABSTRACT_CHAR_LIMIT = 1920
ABSTRACT_WARN_CHARS = 1800
ABSTRACT_WARN_WORDS = 250
TITLE_WARN_WORDS = 14
THEOREM_WARN_WORDS = 140
SENTENCE_WARN_WORDS = 65

# Engineering / audit micro-receipt tokens that belong in a Verification Table
# or Appendix rather than inside the Abstract or eternal \begin{theorem}.
RECEIPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NDJSON_count", re.compile(r"\bNDJSON\b", re.IGNORECASE)),
    ("wave_label", re.compile(r"\bWave[\s~-]*[1-9]\b")),
    ("referee_banner", re.compile(r"\b0\s*P0\b|\bblind[- ]referee\b", re.IGNORECASE)),
    ("nanoda_kernel", re.compile(r"\bnanoda(?:\\_bin|_bin)?\b|\bleanchecker\b", re.IGNORECASE)),
    ("fe_upward", re.compile(r"\bFE(?:\\_|_)UPWARD\b")),
    ("mpmath_iv", re.compile(r"\bmpmath\.iv\b")),
    ("python_cli", re.compile(r"\bpython3\s+-S\b")),
    ("float64_lp", re.compile(r"\bfloat64\b", re.IGNORECASE)),
    ("rss_gib", re.compile(r"\bRSS\b|\bpeak\s+RSS\b")),
)


def strip_comments(tex: str) -> str:
    out: list[str] = []
    for line in tex.splitlines():
        buf: list[str] = []
        i = 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line):
                buf.append(line[i : i + 2])
                i += 2
                continue
            if line[i] == "%":
                break
            buf.append(line[i])
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def expand_inputs(path: Path, root: Path, depth: int = 0) -> str:
    if depth > 4 or not path.exists():
        return ""
    txt = strip_comments(path.read_text(encoding="utf-8", errors="replace"))

    def _repl(m: re.Match[str]) -> str:
        target = m.group(2).strip()
        if target.endswith("fs_macros") or target.endswith("fs_macros.tex"):
            return ""
        candidates = [
            path.parent / (target if target.endswith(".tex") else f"{target}.tex"),
            root / (target if target.endswith(".tex") else f"{target}.tex"),
        ]
        for cand in candidates:
            if cand.exists():
                return "\n" + expand_inputs(cand, root, depth + 1) + "\n"
        return ""

    return re.sub(r"\\(input|include)\{([^}]+)\}", _repl, txt)


def clean_prose_words(text: str) -> list[str]:
    s = re.sub(
        r"\\(?:cite\w*|ref|eqref|cref|Cref|label|url|href)\*?(\[[^\]]*\])?\{[^}]*\}",
        " ",
        text,
    )
    s = re.sub(r"\\begin\{(?:equation|align|gather)\*?\}.*?\\end\{(?:equation|align|gather)\*?\}", " MATH ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " MATH ", s, flags=re.S)
    s = re.sub(r"\$[^$]+\$", " MATH ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[\{\}\[\]~]", " ", s)
    return re.findall(r"[A-Za-z0-9'-]+", s)


def extract_braced(text: str, start_brace: int) -> str:
    depth = 0
    for i in range(start_brace, len(text)):
        if text[i] == "\\" and i + 1 < len(text):
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start_brace + 1 : i]
    return text[start_brace + 1 :]


def find_receipt_hits(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in RECEIPT_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def detect_track(full_tex: str) -> str:
    dc = re.search(r"\\documentclass(?:\[([^\]]*)\])?\{([^}]+)\}", full_tex)
    opts = (dc.group(1) or "") if dc else ""
    cls = (dc.group(2) or "") if dc else ""
    if "IEEEtran" in cls or "amsart" in cls or "aomart" in cls:
        return "a"
    if "twocolumn" in opts or re.search(r"\\section\*?\{[^}]*Experiment", full_tex, re.I):
        return "b"
    return "a"


def long_sentences(text: str, threshold: int) -> list[int]:
    # Strip figures/tables/equations/lists before splitting sentences
    cleaned = re.sub(r"\\begin\{(?:figure|table|equation|align|fsalgorithm|algorithm)\*?\}.*?\\end\{(?:figure|table|equation|align|fsalgorithm|algorithm)\*?\}", " ", text, flags=re.S)
    cleaned = re.sub(r"\\\[.*?\\\]", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"\b(?:Fig|Tab|Thm|Lem|Prop|Cor|Sec|App|Eq|vs|al|resp|e\.g|i\.e)\.", "ABBR", cleaned)
    lengths: list[int] = []
    for sent in re.split(r"(?<=[.!?])\s+", cleaned):
        w = len(clean_prose_words(sent))
        if w > threshold:
            lengths.append(w)
    return lengths


def audit_manuscript(path: Path, track: str) -> dict:
    full = expand_inputs(path, path.parent)
    resolved_track = detect_track(full) if track == "auto" else track

    fails: list[str] = []
    warns: list[str] = []
    metrics: dict[str, object] = {"file": str(path), "track": resolved_track.upper()}

    body = full.split(r"\begin{document}", 1)[1] if r"\begin{document}" in full else full
    app_split = re.split(r"\\appendix\b", body, maxsplit=1)
    main_body = app_split[0]
    app_body = app_split[1] if len(app_split) > 1 else ""

    # 1. Title check
    ti_m = re.search(r"\\title(?:\[[^\]]*\])?\{", full)
    title_words = 0
    if ti_m:
        raw_title = extract_braced(full, ti_m.end() - 1)
        title_words = len(clean_prose_words(raw_title))
        if title_words > TITLE_WARN_WORDS:
            warns.append(f"Title has {title_words} words (target <= {TITLE_WARN_WORDS} words).")
    else:
        warns.append("Missing \\title{...} declaration.")
    metrics["title_words"] = title_words

    # 2. Abstract check (hard arXiv 1,920-char gate + zero micro-receipts)
    ab_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    if ab_m:
        ab_raw = re.sub(r"^\\normalsize\s*", "", ab_m.group(1).strip())
        ab_flat = re.sub(r"\s+", " ", ab_raw).strip()
        ab_chars = len(ab_flat)
        ab_words = len(clean_prose_words(ab_flat))
        metrics["abstract_words"] = ab_words
        metrics["abstract_chars"] = ab_chars
        if ab_chars > ARXIV_ABSTRACT_CHAR_LIMIT:
            fails.append(
                f"Abstract is {ab_chars} chars ({ab_words}w), exceeding arXiv's {ARXIV_ABSTRACT_CHAR_LIMIT}-char limit."
            )
        elif ab_chars > ABSTRACT_WARN_CHARS or ab_words > ABSTRACT_WARN_WORDS:
            warns.append(
                f"Abstract is {ab_chars} chars ({ab_words}w); tighten below {ABSTRACT_WARN_CHARS} chars / {ABSTRACT_WARN_WORDS}w."
            )
        if re.search(r"\\begin\{(?:enumerate|itemize)\}", ab_raw):
            fails.append("Abstract contains a list environment; use one crisp 5-move paragraph.")
        ab_receipts = find_receipt_hits(ab_raw)
        if ab_receipts:
            fails.append(f"Abstract embeds verification micro-receipts {ab_receipts}; move to Verification Table / Appendix.")
        ab_long = long_sentences(ab_raw, SENTENCE_WARN_WORDS)
        if ab_long:
            warns.append(f"Abstract has {len(ab_long)} sentence(s) > {SENTENCE_WARN_WORDS} words (max {max(ab_long)}w).")
    else:
        fails.append("Missing \\begin{abstract}...\\end{abstract} block.")

    # 3. Introduction & Page 1-2 Hero Figure check
    intro_m = re.search(r"\\section\*?\{[^}]*(?:Introduction|Overview)[^}]*\}(.*?)\\section\*?\{", main_body, re.S | re.I)
    intro_raw = intro_m.group(1) if intro_m else ""
    intro_words = len(clean_prose_words(intro_raw))
    figs_in_intro = len(re.findall(r"\\begin\{figure\*?\}", intro_raw))
    total_figs = len(re.findall(r"\\begin\{figure\*?\}", main_body))
    metrics["intro_words"] = intro_words
    metrics["figs_in_intro"] = figs_in_intro
    metrics["main_figs"] = total_figs
    if resolved_track == "b" and figs_in_intro == 0:
        warns.append("Track B Introduction has no Page 1-2 Hero Figure 1 (73% of top-cited ML/Systems exemplars include one).")
    if total_figs == 0:
        warns.append("Main body has 0 figures; add at least one conceptual diagram or Pareto/phase figure.")
    intro_limit = 2200 if resolved_track == "a" else 1500
    if intro_words > intro_limit:
        warns.append(f"Introduction is {intro_words} words (Track {resolved_track.upper()} target <= {intro_limit}w).")
    intro_long = long_sentences(intro_raw, SENTENCE_WARN_WORDS)
    if intro_long:
        warns.append(f"Introduction has {len(intro_long)} sentence(s) > {SENTENCE_WARN_WORDS} words (max {max(intro_long)}w).")

    # 4. Theorem purity check
    thm_matches = list(re.finditer(r"\\begin\{(theorem|thm)\}(.*?)\\end\{\1\}", main_body, re.S))
    metrics["main_theorems"] = len(thm_matches)
    for idx, tm in enumerate(thm_matches, 1):
        tbody = tm.group(2)
        tw = len(clean_prose_words(tbody))
        t_receipts = find_receipt_hits(tbody)
        if t_receipts:
            fails.append(f"Theorem {idx} embeds computational/verification receipts {t_receipts}; keep theorems eternal and move receipts to a Verification Table.")
        if tw > THEOREM_WARN_WORDS:
            warns.append(f"Theorem {idx} is {tw} words (target 30-90w; <= {THEOREM_WARN_WORDS}w).")

    # 5. Notation / Definition & Algorithm hygiene
    defs_count = len(re.findall(r"\\begin\{(?:definition|defn)\}", main_body, re.I))
    has_notation_tab = bool(re.search(r"\\caption(?:\[[^\]]*\])?\{[^}]*notation", main_body, re.I))
    algs_count = len(re.findall(r"\\begin\{(?:algorithm\*?|fsalgorithm)\}", main_body))
    proofs_in_main = len(re.findall(r"\\begin\{proof\}", main_body))
    main_words = len(clean_prose_words(main_body))
    app_words = len(clean_prose_words(app_body))
    metrics.update(
        {
            "main_words": main_words,
            "appendix_words": app_words,
            "main_definitions": defs_count,
            "has_notation_table": has_notation_tab,
            "main_algorithms": algs_count,
            "main_proofs": proofs_in_main,
        }
    )

    if resolved_track == "a" and defs_count == 0 and not has_notation_tab:
        warns.append("Track A main body has neither a formal \\begin{definition} nor a Notation Table.")
    if resolved_track == "b":
        if algs_count == 0:
            warns.append("Track B main body has 0 algorithm blocks (add an algorithm/fsalgorithm for any new method/kernel).")
        if proofs_in_main > 1:
            warns.append(f"Track B main body contains {proofs_in_main} full \\begin{{proof}} blocks (13/15 top exemplars use 1-para proof sketches in main text and move full proofs to Appendix).")
        if main_words > 8500:
            warns.append(f"Track B main body is ~{main_words} words (target 4,000-7,800w / 8-10 pages, moving overflow to Appendix).")

    status = "FAIL" if fails else ("WARN" if warns else "PASS")
    return {"status": status, "metrics": metrics, "fails": fails, "warns": warns}


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit LaTeX manuscript style against top-cited arXiv/OpenAlex gates.")
    ap.add_argument("tex_files", nargs="+", type=Path, help="Path(s) to main.tex file(s).")
    ap.add_argument("--track", choices=("auto", "a", "b"), default="auto", help="Manuscript track: a (Math/IT), b (ML/Systems), or auto.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL.")
    ap.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = ap.parse_args()

    reports = [audit_manuscript(p, args.track) for p in args.tex_files]
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            m = r["metrics"]
            print(
                f"[{r['status']}] {m['file']} (Track {m['track']}): "
                f"title={m['title_words']}w | abst={m.get('abstract_words', 0)}w/{m.get('abstract_chars', 0)}c | "
                f"intro={m['intro_words']}w (F1={m['figs_in_intro']}) | main={m['main_words']}w app={m['appendix_words']}w | "
                f"figs={m['main_figs']} algs={m['main_algorithms']} thms={m['main_theorems']} defs={m['main_definitions']}"
            )
            for f in r["fails"]:
                print(f"  [FAIL] {f}")
            for w in r["warns"]:
                print(f"  [WARN] {w}")

    has_fail = any(r["status"] == "FAIL" for r in reports)
    has_warn = any(r["status"] == "WARN" for r in reports)
    if has_fail or (args.strict and has_warn):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
