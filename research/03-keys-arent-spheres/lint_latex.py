#!/usr/bin/env python3
"""Strict LaTeX syntax, environment, brace, math, tabular, label/ref, BibTeX, and anchor linter for Paper #3."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

EXPECTED_ANCHOR = "%% INSERT_REAL_QWEN_GEOMETRY_AND_E2E_TABLES %%"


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


def parse_bib_keys(bib_path: Path) -> tuple[set[str], list[str]]:
    text = bib_path.read_text(encoding="utf-8")
    errors: list[str] = []
    keys_list = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text)
    seen: set[str] = set()
    for k in keys_list:
        if k in seen:
            errors.append(f"Duplicate BibTeX key in {bib_path.name}: '{k}'")
        seen.add(k)
    # Check balanced braces in references.bib
    depth = 0
    for lineno, ln in enumerate(text.splitlines(), 1):
        i = 0
        while i < len(ln):
            if ln[i] == "\\" and i + 1 < len(ln):
                i += 2
                continue
            if ln[i] == "{":
                depth += 1
            elif ln[i] == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{bib_path.name}:{lineno}: unmatched closing brace '}}'")
                    depth = 0
            i += 1
    if depth != 0:
        errors.append(f"{bib_path.name}:EOF: unclosed braces (depth={depth})")
    for tok in ("TODO", "TBD", "XXX", "UNKNOWN"):
        if tok in text:
            errors.append(f"{bib_path.name}: placeholder token '{tok}' detected")
    return seen, errors


def count_tabular_cols(spec: str) -> int:
    s = re.sub(r"@\{[^}]*\}", "", spec)
    s = re.sub(r"[><]\{[^}]*\}", "", s)
    s = s.replace("|", "").replace(" ", "")
    while True:
        m = re.search(r"\*\{(\d+)\}\{([^}]*)\}", s)
        if not m:
            break
        s = s[: m.start()] + (m.group(2) * int(m.group(1))) + s[m.end() :]
    s = re.sub(r"[pmb]\{[^}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrpX")


def lint_tex(tex_path: Path, bib_path: Path, require_merged: bool = False) -> int:
    raw_text = tex_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check real-LLM insertion anchor policy
    anchor_count = raw_text.count(EXPECTED_ANCHOR)
    if require_merged:
        if anchor_count > 0:
            errors.append(f"Unmerged insertion anchor '{EXPECTED_ANCHOR}' still present ({anchor_count}x)")
    else:
        if anchor_count != 1:
            errors.append(
                f"Expected exact 1 occurrence of '{EXPECTED_ANCHOR}' for pre-merge draft, found {anchor_count}"
            )

    # Check zero unexpected placeholder tokens (ignoring EXPECTED_ANCHOR itself)
    raw_no_anchor = raw_text.replace(EXPECTED_ANCHOR, "")
    for tok in ("INSERT_", "PENDING_", "TODO", "TBD", "XXX", "FIXME"):
        if tok in raw_no_anchor:
            errors.append(f"Unexpected placeholder token '{tok}' remains in {tex_path.name}")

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
    in_display_brackets = False

    for lineno, ln in enumerate(clean_lines, 1):
        if "\\begin{document}" in ln:
            in_document = True
        if "\\[" in ln:
            in_display_brackets = True

        for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, lineno))
                if env in math_envs:
                    in_math_env = True
                if env == "tabular":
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
            if "\\multicolumn" not in ln and not in_math_env:
                # Ignore & inside \begin{pmatrix}...\end{pmatrix} or similar matrix envs
                no_mat = re.sub(r"\\begin\{[pbvBV]?matrix\}.*?\\end\{[pbvBV]?matrix\}", "", ln)
                n_amp = len(re.findall(r"(?<!\\)&", no_mat))
                if n_amp != tabular_cols - 1:
                    errors.append(
                        f"Line {lineno}: tabular row has {n_amp + 1} columns, expected {tabular_cols}"
                    )

        # Check stray backticks (allow LaTeX `` and '')
        if re.search(r"(?<!`)`(?!`)", ln):
            errors.append(f"Line {lineno}: stray single backtick '`' detected (use \\texttt{{...}} or ``...'')")

        # Check unescaped underscore in prose (outside math mode & safe commands)
        if in_document and not in_math_env and not in_display_brackets:
            stripped = re.sub(r"\$[^$]*\$", "", ln)
            stripped = re.sub(
                r"\\(?:label|ref|eqref|cite\w*|url|href|bibliography|bibliographystyle|includegraphics)\{[^}]*\}",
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

    # 5. Balanced inline $ math (excluding \$ and $$) and \[ / \]
    for lineno, ln in enumerate(clean_lines, 1):
        s = re.sub(r"\\\$", "", ln)
        s = s.replace("$$", "")
        cnt = s.count("$")
        if cnt % 2 != 0:
            errors.append(f"Line {lineno}: odd number of inline '$' delimiters ({cnt})")

    n_disp_open = clean_text.count("\\[")
    n_disp_close = clean_text.count("\\]")
    if n_disp_open != n_disp_close:
        errors.append(f"Mismatched \\[ ({n_disp_open}) vs \\] ({n_disp_close})")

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
    bib_keys, bib_errs = parse_bib_keys(bib_path)
    errors.extend(bib_errs)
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

    # 8. Check accidental markdown syntax
    for lineno, ln in enumerate(clean_lines, 1):
        if "**" in ln:
            errors.append(f"Line {lineno}: stray markdown '**' detected")
        if "```" in ln:
            errors.append(f"Line {lineno}: stray markdown '```' detected")

    # 9. Balanced \left / \right
    n_left = len(re.findall(r"\\left[\(\[\{\|\.\\]", clean_text))
    n_right = len(re.findall(r"\\right[\)\]\}\|\.\\]", clean_text))
    if n_left != n_right:
        errors.append(f"Mismatched \\left ({n_left}) vs \\right ({n_right})")

    print(f"=== LaTeX Lint Report for {tex_path.name} ===")
    print(
        f"  Lines: {len(lines)} | Labels: {len(seen_labels)} | Refs: {len(refs)} "
        f"| Cited keys: {len(used_keys)}/{len(bib_keys)} | Anchor intact: {anchor_count == 1}"
    )
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if not errors and not warnings:
        print("  [PASS] 0 errors, 0 warnings!")
        return 0
    if not errors:
        print(f"  [PASS_WITH_WARNINGS] 0 errors, {len(warnings)} warning(s).")
        return 0
    print(f"  [FAIL] {len(errors)} error(s), {len(warnings)} warning(s) found.")
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    p.add_argument("tex", nargs="?", default=str(base / "main.tex"))
    p.add_argument("bib", nargs="?", default=str(base / "references.bib"))
    p.add_argument("--require-merged", action="store_true", help="Fail if insertion anchor is still present")
    args = p.parse_args()
    sys.exit(lint_tex(Path(args.tex), Path(args.bib), require_merged=args.require_merged))
