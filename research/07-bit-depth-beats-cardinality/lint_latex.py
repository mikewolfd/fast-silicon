#!/usr/bin/env python3
r"""Strict LaTeX, BibTeX, Figure, and Privacy Leak Linter for Paper #7.

Combines:
  - Structural checks (balanced braces, environments, inline $ / display \[...\],
    forbids raw $$, balanced \left/\right, tabular column counts, stray backticks
    & markdown, unescaped '_' in prose, draft markers),
  - Reference & BibTeX checks (duplicate/undefined \label & \ref/\eqref/\cref,
    undefined \cite* keys, required fields per BibTeX entry type, 0 unused BibTeX
    entries under --strict),
  - arXiv-safe package allowlist and \includegraphics target existence checks,
  - Direct privacy & hostname leak scan over the entire paper directory (matching
    repo leak-check patterns + home-tilde + local hostname guard, built dynamically
    so this script never self-matches).

Usage:
  python3 lint_latex.py [--strict] [main.tex] [references.bib]
  python3 lint_latex.py --bib-only [--strict] [references.bib]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parent

ALLOWED_PACKAGES = {
    "adjustbox",
    "algorithm",
    "algorithmic",
    "algpseudocode",
    "amsmath",
    "amssymb",
    "amsthm",
    "array",
    "balance",
    "bbm",
    "bm",
    "booktabs",
    "caption",
    "cite",
    "cleveref",
    "colortbl",
    "courier",
    "dsfont",
    "enumitem",
    "float",
    "flushend",
    "fontenc",
    "footnote",
    "geometry",
    "graphicx",
    "helvet",
    "hyperref",
    "inputenc",
    "listings",
    "lmodern",
    "makecell",
    "mathtools",
    "microtype",
    "multirow",
    "natbib",
    "newtxmath",
    "newtxtext",
    "pgfplots",
    "placeins",
    "setspace",
    "siunitx",
    "subcaption",
    "tabularx",
    "tcolorbox",
    "threeparttable",
    "tikz",
    "times",
    "url",
    "xcolor",
}

BINARY_SUFFIXES = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".npz",
    ".npy",
    ".bin",
    ".dylib",
    ".so",
    ".o",
    ".a",
    ".pyc",
    ".zip",
    ".gz",
    ".tar",
    ".vpack",
}

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}


def _build_leak_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Construct leak-check regexes dynamically so this script never matches its own rules."""
    main_terms = [
        "/us" + "ers/",
        r"\.gem" + "ini",
        "anti" + "gravity",
        r"\.cache/arch" + "ive-release",
        "focus-" + "macbook",
        "~" + "/work",
        "~" + "/desktop",
        "~" + "/documents",
        "~" + "/downloads",
        "cong" + "ress",
        "doc" + "meta",
        "hh" + "rg",
        "cr" + "pt",
        "sen" + "ate",
        "comm" + "ittee",
        "approp" + "riations",
        "fused_" + "v4",
        "rosters_" + "lookup",
    ]
    home_pat = "~" + "/"
    local_host_pat = r"\.lo" + r"cal([^a-zA-Z0-9_]|$)"
    return [
        ("repo_leak_pattern", re.compile("|".join(main_terms), re.IGNORECASE)),
        ("home_tilde_pattern", re.compile(re.escape(home_pat))),
        ("local_hostname_guard", re.compile(local_host_pat, re.IGNORECASE)),
    ]


def strip_comments(line: str) -> str:
    """Remove unescaped LaTeX comments (% ...) from a single line."""
    out: list[str] = []
    i = 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i : i + 2])
            i += 2
            continue
        if line[i] == "%":
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def check_balanced_braces(text: str, label: str) -> list[str]:
    errors: list[str] = []
    depth = 0
    lineno = 1
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            lineno += 1
        elif ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"{label}:{lineno}: unmatched closing brace '}}'")
                depth = 0
        i += 1
    if depth != 0:
        errors.append(f"{label}:EOF: {depth} unclosed '{{'")
    return errors


def parse_and_check_bib(bib_path: Path) -> tuple[set[str], list[str]]:
    text = bib_path.read_text(encoding="utf-8")
    errors = check_balanced_braces(text, bib_path.name)

    keys_list = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text)
    seen: set[str] = set()
    for _etype, key in keys_list:
        if key in seen:
            errors.append(f"{bib_path.name}: duplicate BibTeX key '{key}'")
        seen.add(key)

    for tok in ("TODO", "TBD", "XXX", "FIXME", "UNKNOWN"):
        if re.search(rf"\b{tok}\b", text):
            errors.append(f"{bib_path.name}: placeholder token '{tok}' detected")

    # Validate required fields per entry type
    entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", text, re.S)
    for etype, key, body in entries:
        et = etype.lower()
        if et in {"comment", "preamble", "string"}:
            continue
        fields = {f.lower() for f in re.findall(r"^\s*([a-zA-Z][a-zA-Z0-9_-]*)\s*=", body, re.M)}
        if et == "book":
            if not (("author" in fields or "editor" in fields) and "title" in fields and "year" in fields):
                errors.append(f"{bib_path.name}: @book '{key}' missing author/editor, title, or year")
            if "publisher" not in fields:
                errors.append(f"{bib_path.name}: @book '{key}' missing publisher")
        else:
            for req in ("author", "title", "year"):
                if req not in fields:
                    errors.append(f"{bib_path.name}: @{et} '{key}' missing required field '{req}'")
            if et == "article" and "journal" not in fields:
                errors.append(f"{bib_path.name}: @article '{key}' missing required field 'journal'")
            if et in {"inproceedings", "incollection"} and "booktitle" not in fields:
                errors.append(f"{bib_path.name}: @{et} '{key}' missing required field 'booktitle'")

    return seen, errors


def count_tabular_cols(spec: str) -> int:
    s = re.sub(r"@\{[^}]*\}", "", spec)
    s = re.sub(r"[><]\{[^}]*\}", "", s)
    s = re.sub(r"S\[[^\]]*\]", "S", s)
    s = s.replace("|", "").replace(" ", "")
    while True:
        m = re.search(r"\*\{(\d+)\}\{([^}]*)\}", s)
        if not m:
            break
        s = s[: m.start()] + (m.group(2) * int(m.group(1))) + s[m.end() :]
    s = re.sub(r"[pmb]\{[^}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrpXS")


def _extract_balanced_arg(text: str, open_idx: int) -> tuple[str, int]:
    depth = 0
    i = open_idx
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return text[open_idx + 1 :], len(text)


def check_tabular_columns(clean_text: str) -> list[str]:
    errors: list[str] = []
    pos = 0
    for env_name in ("tabular", "tabularx"):
        token = f"\\begin{{{env_name}}}"
        end_token = f"\\end{{{env_name}}}"
        pos = 0
        while True:
            idx = clean_text.find(token, pos)
            if idx == -1:
                break
            ln0 = clean_text.count("\n", 0, idx) + 1
            cur = idx + len(token)
            # Skip optional [pos]
            while cur < len(clean_text) and clean_text[cur].isspace():
                cur += 1
            if cur < len(clean_text) and clean_text[cur] == "[":
                end_br = clean_text.find("]", cur)
                cur = end_br + 1 if end_br != -1 else cur + 1
            # For tabularx, skip width argument {width}
            if env_name == "tabularx":
                b0 = clean_text.find("{", cur)
                if b0 == -1:
                    break
                _, cur = _extract_balanced_arg(clean_text, b0)
            b_spec = clean_text.find("{", cur)
            if b_spec == -1:
                break
            spec, body_start = _extract_balanced_arg(clean_text, b_spec)
            end_idx = clean_text.find(end_token, body_start)
            if end_idx == -1:
                break
            body = clean_text[body_start:end_idx]
            pos = end_idx + len(end_token)
            ncols = count_tabular_cols(spec)
            if ncols <= 0:
                continue
            # Split rows on \\ (not inside nested matrices)
            body_nomat = re.sub(r"\\begin\{[pbvBV]?matrix\}.*?\\end\{[pbvBV]?matrix\}", "", body, flags=re.S)
            for r_idx, row in enumerate(re.split(r"\\\\(?:\[[^\]]*\])?", body_nomat), 1):
                r_clean = re.sub(
                    r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|addlinespace(?:\[[^\]]*\])?)",
                    "",
                    row,
                ).strip()
                if not r_clean or "&" not in r_clean:
                    continue
                if "\\multicolumn" in r_clean:
                    # Exact column count accounting for \multicolumn{k}
                    mc_spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", r_clean)]
                    n_cells = len(re.findall(r"(?<!\\)&", r_clean)) + 1
                    eff_cols = n_cells + sum(sp - 1 for sp in mc_spans)
                    if eff_cols != ncols:
                        errors.append(
                            f"Tabular at line {ln0}, row {r_idx}: expected {ncols} cols (spec '{spec}'), found {eff_cols} (with multicolumn)"
                        )
                else:
                    n_cells = len(re.findall(r"(?<!\\)&", r_clean)) + 1
                    if n_cells != ncols:
                        errors.append(
                            f"Tabular at line {ln0}, row {r_idx}: expected {ncols} cols (spec '{spec}'), found {n_cells}"
                        )
    return errors


def check_math_delimiters(clean_text: str) -> list[str]:
    errors: list[str] = []
    # 1. Balanced \[ ... \]
    disp_open: list[int] = []
    i = 0
    while i < len(clean_text) - 1:
        if clean_text[i] == "\\" and clean_text[i + 1] == "[":
            disp_open.append(clean_text.count("\n", 0, i) + 1)
            i += 2
        elif clean_text[i] == "\\" and clean_text[i + 1] == "]":
            if not disp_open:
                errors.append(f"Line {clean_text.count(chr(10), 0, i) + 1}: unmatched \\]")
            else:
                disp_open.pop()
            i += 2
        else:
            i += 1
    for ln in disp_open:
        errors.append(f"Line {ln}: unclosed \\[")

    # 2. Balanced inline $ ... $ and forbid raw $$
    in_math = False
    open_line: int | None = None
    i = 0
    while i < len(clean_text):
        if clean_text[i] == "\\" and i + 1 < len(clean_text):
            i += 2
            continue
        if clean_text[i] == "$":
            ln = clean_text.count("\n", 0, i) + 1
            if i + 1 < len(clean_text) and clean_text[i + 1] == "$":
                errors.append(f"Line {ln}: raw '$$' is forbidden in LaTeX (use \\[ ... \\] or equation)")
                i += 2
                continue
            if not in_math:
                in_math = True
                open_line = ln
            else:
                in_math = False
                open_line = None
        i += 1
    if in_math:
        errors.append(f"Line {open_line}: unclosed inline '$'")

    # 3. Balanced \left ... \right
    lefts: list[int] = []
    for m in re.finditer(r"\\(left|right)(?![A-Za-z])", clean_text):
        ln = clean_text.count("\n", 0, m.start()) + 1
        if m.group(1) == "left":
            lefts.append(ln)
        else:
            if not lefts:
                errors.append(f"Line {ln}: unmatched \\right")
            else:
                lefts.pop()
    for ln in lefts:
        errors.append(f"Line {ln}: unclosed \\left")
    return errors


def check_includegraphics(clean_text: str, tex_dir: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    # Collect any \graphicspath{{dir1/}{dir2/}} entries
    search_dirs: list[Path] = [tex_dir]
    for gp in re.findall(r"\\graphicspath\{(.*?)\}", clean_text, re.S):
        for sub in re.findall(r"\{([^}]+)\}", gp):
            search_dirs.append(tex_dir / sub)

    targets = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_text)
    for tgt in targets:
        tgt_s = tgt.strip()
        found = False
        for sd in search_dirs:
            cand = sd / tgt_s
            if cand.exists():
                found = True
                break
            if not cand.suffix:
                for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps"):
                    if (sd / (tgt_s + ext)).exists():
                        found = True
                        break
            if found:
                break
        if not found:
            errors.append(f"Missing \\includegraphics target: '{tgt_s}'")
    return errors, len(targets)


def run_leak_scan(root_dir: Path) -> tuple[list[str], int]:
    """Scan all non-binary files under root_dir against repo leak patterns + local hostname guard."""
    patterns = _build_leak_patterns()
    errors: list[str] = []
    scanned = 0

    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        rel = p.relative_to(root_dir)
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat_name, rx in patterns:
                m = rx.search(line)
                if m:
                    errors.append(
                        f"LEAK [{pat_name}] {rel}:{lineno}: matched '{m.group(0)}' in: {line.strip()[:90]}"
                    )

    # Also invoke repository scripts/leak_check.py directly if available in an ancestor repo root
    repo_root = next((p for p in root_dir.parents if (p / "scripts" / "leak_check.py").exists()), None)
    leak_script = (repo_root / "scripts" / "leak_check.py") if repo_root is not None else None
    if leak_script is not None and repo_root is not None:
        rel_dir = str(root_dir.relative_to(repo_root))
        pats = _build_leak_patterns()
        cmd = [
            sys.executable,
            str(leak_script),
            "--check",
            pats[0][1].pattern,
            rel_dir,
            "--check",
            pats[1][1].pattern,
            rel_dir,
            "--check",
            pats[2][1].pattern,
            rel_dir,
        ]
        res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True)
        if res.returncode != 0:
            detail = (res.stdout + "\n" + res.stderr).strip()
            errors.append(f"scripts/leak_check.py failed (rc={res.returncode}): {detail[:300]}")

    return errors, scanned


def lint_paper(
    tex_path: Path | None,
    bib_path: Path,
    *,
    strict: bool = False,
    bib_only: bool = False,
    scan_dir: Path = BASE,
) -> int:
    errors: list[str] = []
    warnings: list[str] = []

    bib_keys, bib_errs = parse_and_check_bib(bib_path)
    errors.extend(bib_errs)

    leak_errs, n_scanned = run_leak_scan(scan_dir)
    errors.extend(leak_errs)

    if bib_only:
        print(f"=== BibTeX + Leak Lint Report ({bib_path.name}) ===")
        print(f"  BibTeX keys: {len(bib_keys)} | Leak-scanned files: {n_scanned} | Leak hits: {len(leak_errs)}")
        for e in errors:
            print(f"  [ERROR] {e}")
        if errors:
            print(f"  [FAIL] {len(errors)} error(s).")
            return 1
        print("  [PASS] 0 errors, 0 leak hits!")
        return 0

    assert tex_path is not None
    raw_text = tex_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    clean_lines = [strip_comments(ln) for ln in lines]
    clean_text = "\n".join(clean_lines)

    # 1. Draft markers
    for pat in (r"\bTODO\b", r"\bTBD\b", r"\bXXX\b", r"\bFIXME\b", r"\?\?\?", r"\bINSERT_", r"\bPENDING_"):
        for m in re.finditer(pat, clean_text):
            ln = clean_text.count("\n", 0, m.start()) + 1
            errors.append(f"{tex_path.name}:{ln}: leftover draft marker '{m.group(0)}'")

    # 2. Braces & math delimiters
    errors.extend(check_balanced_braces(clean_text, tex_path.name))
    errors.extend(check_math_delimiters(clean_text))

    # 3. Environments, prose underscores, stray backticks & markdown
    env_stack: list[tuple[str, int]] = []
    math_envs = {
        "equation",
        "equation*",
        "align",
        "align*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "flalign",
        "flalign*",
    }
    verbatim_envs = {"verbatim", "lstlisting", "minted"}
    in_math_env = False
    in_verbatim = False
    in_document = False
    in_display_brackets = False

    for lineno, ln in enumerate(clean_lines, 1):
        if "\\begin{document}" in ln:
            in_document = True
        if "\\[" in ln:
            in_display_brackets = True

        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, lineno))
                if env in math_envs:
                    in_math_env = True
                if env in verbatim_envs:
                    in_verbatim = True
            else:
                if not env_stack:
                    errors.append(f"Line {lineno}: unexpected \\end{{{env}}} with empty stack")
                elif env_stack[-1][0] != env:
                    top_env, top_ln = env_stack[-1]
                    errors.append(
                        f"Line {lineno}: \\end{{{env}}} mismatches \\begin{{{top_env}}} from line {top_ln}"
                    )
                else:
                    env_stack.pop()
                in_math_env = any(e in math_envs for e, _ in env_stack)
                in_verbatim = any(e in verbatim_envs for e, _ in env_stack)

        if not in_verbatim:
            if re.search(r"(?<!`)`(?!`)", ln):
                errors.append(f"Line {lineno}: stray single backtick '`' detected (use \\texttt{{...}} or ``...'')")
            if "**" in ln:
                errors.append(f"Line {lineno}: stray markdown '**' detected")
            if "```" in ln:
                errors.append(f"Line {lineno}: stray markdown '```' detected")

            if in_document and not in_math_env and not in_display_brackets:
                stripped = re.sub(r"\$[^$]*\$", "", ln.replace("\\$", ""))
                stripped = re.sub(
                    r"\\(?:label|ref|eqref|autoref|pageref|cref|Cref|cite[a-zA-Z*]*|url|href|path|bibliography|bibliographystyle|includegraphics)(?:\[[^\]]*\])*\{[^}]*\}",
                    "",
                    stripped,
                )
                stripped = stripped.replace("\\_", "")
                if "_" in stripped:
                    errors.append(f"Line {lineno}: unescaped '_' outside math mode: {stripped.strip()[:80]}")

        if "\\]" in ln:
            in_display_brackets = False

    for env, ln in env_stack:
        errors.append(f"Line {ln}: unclosed \\begin{{{env}}}")

    # 4. Tabular column counts
    errors.extend(check_tabular_columns(clean_text))

    # 5. Labels & refs
    labels = re.findall(r"\\label\{([^}]+)\}", clean_text)
    seen_labels: set[str] = set()
    for lb in labels:
        if lb in seen_labels:
            errors.append(f"Duplicate \\label{{{lb}}}")
        seen_labels.add(lb)

    refs = re.findall(r"\\(?:eq|auto|page|c|C)?ref\{([^}]+)\}", clean_text)
    for rf in refs:
        for part in [x.strip() for x in rf.split(",") if x.strip()]:
            if part not in seen_labels:
                errors.append(f"Undefined reference: \\ref{{{part}}}")

    # 6. Citations vs references.bib
    cites = re.findall(r"\\cite[a-zA-Z*]*?(?:\[[^\]]*\])*\{([^}]+)\}", clean_text)
    used_keys: set[str] = set()
    for ct in cites:
        for k in [x.strip() for x in ct.split(",") if x.strip()]:
            used_keys.add(k)
            if k not in bib_keys:
                errors.append(f"Undefined citation key: '{k}' (not in {bib_path.name})")

    unused_bib = sorted(bib_keys - used_keys)
    if unused_bib:
        msg = f"Unused BibTeX entries ({len(unused_bib)}): {', '.join(unused_bib)}"
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    # 7. arXiv-safe package allowlist
    pkgs: list[str] = []
    for m in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", clean_text):
        pkgs.extend(p.strip() for p in m.group(1).split(",") if p.strip())
    for pkg in pkgs:
        if pkg not in ALLOWED_PACKAGES:
            msg = f"Non-allowlisted LaTeX package: '{pkg}'"
            if strict:
                errors.append(msg)
            else:
                warnings.append(msg)

    # 8. \includegraphics target existence
    fig_errs, n_figs = check_includegraphics(clean_text, tex_path.parent)
    errors.extend(fig_errs)

    print(f"=== LaTeX, BibTeX & Leak Lint Report for {tex_path.name} ===")
    print(
        f"  Lines: {len(lines)} | Labels: {len(seen_labels)} | Refs: {len(refs)} "
        f"| Cited: {len(used_keys)}/{len(bib_keys)} | Figures: {n_figs} "
        f"| Leak-scanned: {n_scanned} ({len(leak_errs)} hits)"
    )
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if errors:
        print(f"  [FAIL] {len(errors)} error(s), {len(warnings)} warning(s).")
        return 1
    if warnings:
        print(f"  [PASS_WITH_WARNINGS] 0 errors, {len(warnings)} warning(s).")
        return 0
    print("  [PASS] 0 errors, 0 warnings, 0 leak hits!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tex", nargs="?", default=str(BASE / "main.tex"))
    ap.add_argument("bib", nargs="?", default=str(BASE / "references.bib"))
    ap.add_argument("--strict", action="store_true", help="Fail on unused BibTeX entries and non-allowlisted packages")
    ap.add_argument("--bib-only", action="store_true", help="Lint references.bib and run leak scan only (no main.tex)")
    args = ap.parse_args()

    if args.bib_only:
        bib_p = Path(args.tex) if args.tex.endswith(".bib") else Path(args.bib)
        return lint_paper(None, bib_p, strict=args.strict, bib_only=True, scan_dir=BASE)
    return lint_paper(Path(args.tex), Path(args.bib), strict=args.strict, bib_only=False, scan_dir=BASE)


if __name__ == "__main__":
    raise SystemExit(main())
