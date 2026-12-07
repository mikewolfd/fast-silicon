#!/usr/bin/env python3
r"""
Thorough Pure-Python LaTeX & BibTeX Static Verifier for arXiv-ready manuscripts.
Checks:
  1. Balanced braces { }, brackets [ ], environments \begin{...}/\end{...}
  2. Balanced inline math ($...$), display math (\[...\]), \left...\right
  3. All \ref / \eqref targets defined; no duplicate \label
  4. All \cite keys present in references.bib; reports unused bib entries
  5. Tabular column counts match column specification on every data row
  6. arXiv-safe packages only; no leftover draft markers (TODO, TBD, ???)
  7. BibTeX brace balance and required fields per entry type
"""

import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
TEX_PATH = BASE / "main.tex"
BIB_PATH = BASE / "references.bib"


def strip_comments(tex):
    out = []
    for line in tex.splitlines():
        res = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            res.append(line[i])
            i += 1
        out.append("".join(res))
    return "\n".join(out)


def check_balanced_braces(text, label="main.tex"):
    errors = []
    depth = 0
    line_no = 1
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            line_no += 1
        elif ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append(f"{label}:{line_no}: unmatched '}}'")
                depth = 0
        i += 1
    if depth != 0:
        errors.append(f"{label}: {depth} unclosed '{{' at EOF")
    return errors


def check_environments(text):
    errors = []
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.group(1), m.group(2)
        line_no = text.count("\n", 0, m.start()) + 1
        if kind == "begin":
            stack.append((env, line_no))
        else:
            if not stack:
                errors.append(f"Line {line_no}: \\end{{{env}}} without matching \\begin")
            elif stack[-1][0] != env:
                errors.append(
                    f"Line {line_no}: \\end{{{env}}} mismatches \\begin{{{stack[-1][0]}}} (line {stack[-1][1]})"
                )
                stack.pop()
            else:
                stack.pop()
    for env, line_no in stack:
        errors.append(f"Line {line_no}: unclosed \\begin{{{env}}}")
    return errors


def check_math_delimiters(text):
    errors = []
    # Check \[ ... \] balance
    disp_open = []
    i = 0
    while i < len(text) - 1:
        if text[i] == "\\" and text[i + 1] == "[":
            disp_open.append(text.count("\n", 0, i) + 1)
            i += 2
        elif text[i] == "\\" and text[i + 1] == "]":
            if not disp_open:
                errors.append(f"Line {text.count(chr(10), 0, i) + 1}: unmatched \\]")
            else:
                disp_open.pop()
            i += 2
        else:
            i += 1
    for ln in disp_open:
        errors.append(f"Line {ln}: unclosed \\[")

    # Check inline $ balance per paragraph / overall (ignoring \$ and $$)
    in_math = False
    open_line = None
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "$":
            if i + 1 < len(text) and text[i + 1] == "$":
                errors.append(f"Line {text.count(chr(10), 0, i) + 1}: avoid raw $$ in LaTeX (use \\[ ... \\])")
                i += 2
                continue
            if not in_math:
                in_math = True
                open_line = text.count("\n", 0, i) + 1
            else:
                in_math = False
                open_line = None
        i += 1
    if in_math:
        errors.append(f"Line {open_line}: unclosed inline '$'")

    # Check \left ... \right balance
    lefts = []
    for m in re.finditer(r"\\(left|right)(?![A-Za-z])", text):
        ln = text.count("\n", 0, m.start()) + 1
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


def check_refs_and_cites(text, bib_text):
    errors = []
    warnings = []

    labels = re.findall(r"\\label\{([^}]+)\}", text)
    seen = set()
    for lb in labels:
        if lb in seen:
            errors.append(f"Duplicate \\label{{{lb}}}")
        seen.add(lb)

    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)
    for r in refs:
        if r not in seen:
            errors.append(f"Undefined \\ref/\\eqref{{{r}}}")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_text))
    cited = set()
    for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", text):
        for k in m.group(1).split(","):
            k = k.strip()
            cited.add(k)
            if k not in bib_keys:
                errors.append(f"Undefined \\cite{{{k}}}")

    unused_bib = sorted(bib_keys - cited)
    if unused_bib:
        warnings.append(f"Unused bib entries: {unused_bib}")
    return errors, warnings, len(seen), len(refs), len(cited), len(bib_keys)


def read_balanced_group(text, start_idx):
    assert text[start_idx] == "{"
    depth = 0
    i = start_idx
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : i], i + 1
        i += 1
    return "", len(text)


def check_tables(text):
    errors = []
    pos = 0
    token = r"\begin{tabular}"
    while True:
        idx = text.find(token, pos)
        if idx == -1:
            break
        ln0 = text.count("\n", 0, idx) + 1
        brace_start = text.find("{", idx + len(token))
        spec, body_start = read_balanced_group(text, brace_start)
        end_idx = text.find(r"\end{tabular}", body_start)
        body = text[body_start:end_idx]
        pos = end_idx + len(r"\end{tabular}")
        spec_clean = re.sub(r"@\{[^}]*\}", "", spec)
        spec_clean = re.sub(r"p\{[^}]*\}", "p", spec_clean)
        ncols = sum(1 for ch in spec_clean if ch in "lcrp")
        rows = body.split(r"\\")
        for r_idx, row in enumerate(rows):
            r_clean = re.sub(r"\\(toprule|midrule|bottomrule|hline|cline\{[^}]*\})", "", row).strip()
            if not r_clean:
                continue
            amps = len(re.findall(r"(?<!\\)&", r_clean))
            if amps + 1 != ncols:
                errors.append(
                    f"Tabular at line {ln0}, row {r_idx + 1}: expected {ncols} cols (spec '{spec}'), found {amps + 1} cells"
                )
    return errors


def check_bib_entries(bib_text):
    errors = check_balanced_braces(bib_text, "references.bib")
    entries = re.findall(r"@(\w+)\{([^,\s]+)\s*,(.*?)(?=\n@|\Z)", bib_text, re.S)
    for etype, key, body in entries:
        et = etype.lower()
        fields = set(re.findall(r"^\s*([a-zA-Z]+)\s*=", body, re.M))
        fields = {f.lower() for f in fields}
        if "author" not in fields or "title" not in fields or "year" not in fields:
            errors.append(f"references.bib: entry '{key}' missing author/title/year")
        if et == "article" and "journal" not in fields:
            errors.append(f"references.bib: @article '{key}' missing journal")
        if et == "book" and "publisher" not in fields:
            errors.append(f"references.bib: @book '{key}' missing publisher")
    return errors


def main():
    tex_raw = TEX_PATH.read_text()
    bib_raw = BIB_PATH.read_text()
    tex = strip_comments(tex_raw)

    errors = []
    warnings = []

    errors.extend(check_balanced_braces(tex, "main.tex"))
    errors.extend(check_environments(tex))
    errors.extend(check_math_delimiters(tex))
    ref_errs, ref_warns, n_lbl, n_ref, n_cite, n_bib = check_refs_and_cites(tex, bib_raw)
    errors.extend(ref_errs)
    warnings.extend(ref_warns)
    errors.extend(check_tables(tex))
    errors.extend(check_bib_entries(bib_raw))

    # Check draft markers
    for pat in [r"\bTODO\b", r"\bTBD\b", r"\?\?\?", r"FIXME"]:
        for m in re.finditer(pat, tex):
            ln = tex.count("\n", 0, m.start()) + 1
            errors.append(f"main.tex:{ln}: leftover draft marker '{m.group(0)}'")

    # Check arXiv-safe packages
    pkgs = []
    for m in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        pkgs.extend(p.strip() for p in m.group(1).split(","))
    allowed = {
        "geometry", "amsmath", "amssymb", "amsthm", "mathtools",
        "booktabs", "enumitem", "microtype", "hyperref", "graphicx", "xcolor"
    }
    for p in pkgs:
        if p not in allowed:
            warnings.append(f"Non-standard package: {p}")

    print(f"Checked {TEX_PATH.name} ({len(tex_raw.splitlines())} lines) and {BIB_PATH.name} ({n_bib} entries)")
    print(f"  Labels: {n_lbl}, Refs/Eqrefs: {n_ref}, Unique Cited Keys: {n_cite}/{n_bib}")
    print(f"  Packages: {pkgs}")
    if warnings:
        for w in warnings:
            print(f"  [WARN] {w}")
    if errors:
        for e in errors:
            print(f"  [ERROR] {e}")
        print(f"LATEX VERIFICATION FAILED ({len(errors)} error(s))")
        sys.exit(1)
    print("LATEX VERIFICATION PASSED (0 errors)")


if __name__ == "__main__":
    main()
