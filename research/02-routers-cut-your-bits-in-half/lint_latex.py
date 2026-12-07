#!/usr/bin/env python3
"""Strict LaTeX syntax, environment, brace, math, tabular, label/ref, and BibTeX cite linter."""
from __future__ import annotations

import re
import sys
from pathlib import Path


def strip_comments(line: str) -> str:
    """Remove unescaped LaTeX comments (% ...) from a line."""
    out = []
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


def parse_bib_keys(bib_path: Path) -> set[str]:
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))


def count_tabular_cols(spec: str) -> int:
    # Strip @{...}, >{...}, <{...}, |, spaces, *{n}{...}
    s = re.sub(r"@\{[^}]*\}", "", spec)
    s = re.sub(r"[><]\{[^}]*\}", "", s)
    s = s.replace("|", "").replace(" ", "")
    # Expand *{n}{x}
    while True:
        m = re.search(r"\*\{(\d+)\}\{([^}]*)\}", s)
        if not m:
            break
        s = s[: m.start()] + (m.group(2) * int(m.group(1))) + s[m.end() :]
    # Strip p{...}, m{...}, b{...} widths
    s = re.sub(r"[pmb]\{[^}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrpX")


def lint_tex(tex_path: Path, bib_path: Path) -> int:
    raw_text = tex_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check zero leftover insertion/pending placeholders
    for tok in ("INSERT_W3IE_", "PENDING_", "INSERT_"):
        if tok in raw_text:
            errors.append(f"Unresolved placeholder token '{tok}' remains in {tex_path.name}")

    # 2. Strip comments for structural checks
    clean_lines = [strip_comments(ln) for ln in lines]
    clean_text = "\n".join(clean_lines)

    # 3. Balanced braces (ignoring escaped \{ and \})
    brace_depth = 0
    for lineno, ln in enumerate(clean_lines, 1):
        i = 0
        while i < len(ln):
            if ln[i] == "\\" and i + 1 < len(ln):
                i += 2
                continue
            if ln[i] == "{":
                brace_depth += 1
            elif ln[i] == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"Line {lineno}: unmatched closing brace '}}'")
                    brace_depth = 0
            i += 1
    if brace_depth != 0:
        errors.append(f"EOF: unclosed braces (depth={brace_depth})")

    # 4. Balanced \begin{env} / \end{env} + track math/tabular environments
    env_stack: list[tuple[str, int]] = []
    math_envs = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"}
    in_math_env = False
    tabular_cols: int | None = None
    in_document = False

    for lineno, ln in enumerate(clean_lines, 1):
        if "\\begin{document}" in ln:
            in_document = True
        for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, lineno))
                if env in math_envs:
                    in_math_env = True
                if env == "tabular":
                    # Extract balanced column spec right after \begin{tabular}
                    after = ln[m.end() :].lstrip()
                    if after.startswith("["):
                        br_end = after.find("]")
                        if br_end >= 0:
                            after = after[br_end + 1 :].lstrip()
                    if after.startswith("{"):
                        d_b = 0
                        spec_chars = []
                        for ch_s in after[1:]:
                            if ch_s == "{":
                                d_b += 1
                            elif ch_s == "}":
                                if d_b == 0:
                                    break
                                d_b -= 1
                            spec_chars.append(ch_s)
                        tabular_cols = count_tabular_cols("".join(spec_chars))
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
                if env in math_envs:
                    in_math_env = any(e in math_envs for e, _ in env_stack)
                if env == "tabular":
                    tabular_cols = None

        # Check tabular row column counts
        if tabular_cols is not None and "&" in ln and "\\begin{tabular}" not in ln:
            if "\\multicolumn" not in ln:
                n_amp = len(re.findall(r"(?<!\\)&", ln))
                if n_amp != tabular_cols - 1:
                    errors.append(
                        f"Line {lineno}: tabular row has {n_amp + 1} columns, expected {tabular_cols}"
                    )

        # Check stray backticks (markdown leftover; allow `` and '' LaTeX quotes)
        if re.search(r"(?<!`)`(?!`)", ln):
            errors.append(f"Line {lineno}: stray single backtick '`' detected (use \\texttt{{...}} or ``...'')")

        # Check unescaped underscore in prose (outside math mode, tikz/pgfplots & label/ref/cite/input)
        in_tikz = any(e in {"tikzpicture", "axis", "groupplot", "semilogyaxis", "loglogaxis"} for e, _ in env_stack)
        if in_document and not in_math_env and not in_tikz:
            # Remove inline math $...$, \(...\), and commands with safe args
            stripped = re.sub(r"\$[^$]*\$", "", ln)
            stripped = re.sub(r"\\(?:label|ref|eqref|cite\w*|url|href|bibliography|bibliographystyle|includegraphics|input)\{[^}]*\}", "", stripped)
            stripped = stripped.replace("\\_", "")
            if "_" in stripped:
                errors.append(f"Line {lineno}: unescaped '_' outside math mode: {stripped.strip()[:80]}")

    for env, ln in env_stack:
        errors.append(f"Line {ln}: unclosed \\begin{{{env}}}")

    # 5. Balanced inline $ math (excluding \$ and $$)
    for lineno, ln in enumerate(clean_lines, 1):
        s = re.sub(r"(?<!\\)\\\$", "", ln)
        s = s.replace("$$", "")
        cnt = s.count("$")
        if cnt % 2 != 0:
            errors.append(f"Line {lineno}: odd number of inline '$' delimiters ({cnt})")

    # 6. Labels & refs
    labels = re.findall(r"\\label\{([^\}]+)\}", clean_text)
    seen_labels: set[str] = set()
    for lb in labels:
        if lb in seen_labels:
            errors.append(f"Duplicate \\label{{{lb}}}")
        seen_labels.add(lb)

    refs = re.findall(r"\\(?:eq|auto|page|c|C)?ref\{([^\}]+)\}", clean_text)
    for rf in refs:
        for part in [x.strip() for x in rf.split(",") if x.strip()]:
            if part not in seen_labels:
                errors.append(f"Undefined reference: \\ref{{{part}}}")

    # 7. Citations vs references.bib
    bib_keys = parse_bib_keys(bib_path)
    cites = re.findall(r"\\cite[a-zA-Z*]*?(?:\[[^\]]*\])*\{([^\}]+)\}", clean_text)
    used_keys: set[str] = set()
    for ct in cites:
        for k in [x.strip() for x in ct.split(",") if x.strip()]:
            used_keys.add(k)
            if k not in bib_keys:
                errors.append(f"Undefined citation key: '{k}' (not in {bib_path.name})")

    unused_bib = sorted(bib_keys - used_keys)
    if unused_bib:
        warnings.append(f"Unused BibTeX entries ({len(unused_bib)}): {', '.join(unused_bib)}")

    # 8. Check accidental markdown syntax or raw placeholders
    for lineno, ln in enumerate(clean_lines, 1):
        if "**" in ln:
            errors.append(f"Line {lineno}: stray markdown '**' detected")
        if "```" in ln:
            errors.append(f"Line {lineno}: stray markdown '```' detected")
        if "TODO" in ln or "TBD" in ln or "XXX" in ln or "PENDING_" in ln:
            errors.append(f"Line {lineno}: placeholder token in text")

    # 9. Balanced \left / \right
    n_left = len(re.findall(r"\\left[\(\[\{\|\.\\]", clean_text))
    n_right = len(re.findall(r"\\right[\)\]\}\|\.\\]", clean_text))
    if n_left != n_right:
        errors.append(f"Mismatched \\left ({n_left}) vs \\right ({n_right})")

    # 10. Validate any \input{...} sub-files (e.g., figures/fig*.tex) exist and have balanced braces/envs/$
    for m_in in re.finditer(r"\\input\{([^\}]+)\}", clean_text):
        rel = m_in.group(1)
        sub_p = tex_path.parent / (rel if rel.endswith(".tex") else f"{rel}.tex")
        if not sub_p.is_file():
            errors.append(f"Missing \\input file: {sub_p}")
            continue
        sub_lines = [strip_comments(l) for l in sub_p.read_text(encoding="utf-8").splitlines()]
        bd = 0
        s_stack: list[tuple[str, int]] = []
        for s_no, s_ln in enumerate(sub_lines, 1):
            j = 0
            while j < len(s_ln):
                if s_ln[j] == "\\" and j + 1 < len(s_ln):
                    j += 2
                    continue
                if s_ln[j] == "{":
                    bd += 1
                elif s_ln[j] == "}":
                    bd -= 1
                    if bd < 0:
                        errors.append(f"{rel}:{s_no}: unmatched closing brace")
                        bd = 0
                j += 1
            for sm in re.finditer(r"\\(begin|end)\{([^\}]+)\}", s_ln):
                if sm.group(1) == "begin":
                    s_stack.append((sm.group(2), s_no))
                else:
                    if not s_stack or s_stack[-1][0] != sm.group(2):
                        errors.append(f"{rel}:{s_no}: mismatched \\end{{{sm.group(2)}}}")
                    else:
                        s_stack.pop()
            s_d = re.sub(r"(?<!\\)\\\$", "", s_ln).replace("$$", "")
            if s_d.count("$") % 2 != 0:
                errors.append(f"{rel}:{s_no}: odd number of '$' delimiters")
        if bd != 0:
            errors.append(f"{rel}: unclosed braces (depth={bd})")
        for se, sl in s_stack:
            errors.append(f"{rel}:{sl}: unclosed \\begin{{{se}}}")

    print(f"=== LaTeX Lint Report for {tex_path.name} ===")
    print(f"  Lines: {len(lines)} | Labels: {len(seen_labels)} | Refs: {len(refs)} | Cited keys: {len(used_keys)}/{len(bib_keys)}")
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if not errors:
        print("  [PASS] 0 errors!")
        return 0
    print(f"  [FAIL] {len(errors)} error(s) found.")
    return 1


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    tex = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "main.tex"
    bib = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "references.bib"
    sys.exit(lint_tex(tex, bib))
