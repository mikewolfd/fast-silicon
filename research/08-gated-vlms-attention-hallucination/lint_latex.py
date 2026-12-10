#!/usr/bin/env python3
"""Unified LaTeX, BibTeX, Leak-Hygiene, and JSON Receipt Verifier for Paper #8.

Combines structural LaTeX linting (balanced braces, environments, math delimiters, no $$,
tabular column counts, stray markdown/backticks/unescaped underscores, label/ref integrity,
includegraphics target verification), BibTeX syntax & required-field validation (with
0 unused entries under --strict), dynamic repository leak scanning (Makefile LEAK_PATTERN
+ LEAK_HOME_PATTERN via scripts/leak_check.py + extra local/tmp/venv checks), and strict
JSON receipt auditing (no NaN/Infinity, p_vis_overflow == False, swap_delta_mib <= 0.0).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


EXTRA_LEAK_PATTERNS: tuple[str, ...] = (
    r"\.lo" + r"cal([^a-zA-Z0-9_]|$)",
    r"/private/tmp/" + "paper08",
    r"coreai-" + "bench",
)

ALLOWED_ARXIV_PACKAGES: frozenset[str] = frozenset(
    {
        "geometry",
        "amsmath",
        "amssymb",
        "amsthm",
        "mathtools",
        "booktabs",
        "enumitem",
        "microtype",
        "hyperref",
        "graphicx",
        "xcolor",
        "natbib",
        "multirow",
        "subcaption",
        "algorithm",
        "algorithmic",
        "algpseudocode",
        "tabularx",
        "array",
        "url",
        "cleveref",
        "siunitx",
        "float",
        "caption",
        "adjustbox",
        "fontenc",
        "inputenc",
        "lmodern",
        "times",
        "mathptmx",
        "pifont",
        "tcolorbox",
    }
)


def strip_comments(line: str) -> str:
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


def count_tabular_cols(spec: str) -> int:
    s = re.sub(r"@\{[^}]*\}", "", spec)
    s = re.sub(r"[><]\{[^}]*\}", "", s)
    s = s.replace("|", "").replace(" ", "")
    while True:
        m = re.search(r"\*\{(\d+)\}\{([^}]*)\}", s)
        if not m:
            break
        s = s[: m.start()] + (m.group(2) * int(m.group(1))) + s[m.end() :]
    s = re.sub(r"[pmbS]\{[^}]*\}", "p", s)
    return sum(1 for ch in s if ch in "lcrpXS")


def parse_and_audit_bib(bib_path: Path) -> tuple[set[str], list[str]]:
    if not bib_path.is_file():
        return set(), [f"Missing BibTeX file: {bib_path.name}"]
    text = bib_path.read_text(encoding="utf-8")
    errors: list[str] = []
    errors.extend(check_balanced_braces(text, bib_path.name))

    keys_list = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text)
    seen: set[str] = set()
    for etype, k in keys_list:
        if etype.lower() in ("comment", "preamble", "string"):
            continue
        if k in seen:
            errors.append(f"{bib_path.name}: duplicate BibTeX key '{k}'")
        seen.add(k)

    # Split entries cleanly to verify required fields
    entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", text, re.S)
    for etype, key, body in entries:
        et = etype.lower()
        if et in ("comment", "preamble", "string"):
            continue
        fields = {f.lower() for f in re.findall(r"^\s*([a-zA-Z0-9_-]+)\s*=", body, re.M)}
        for req in ("author", "title", "year"):
            if req not in fields:
                errors.append(f"{bib_path.name}: entry '{key}' (@{et}) missing required field '{req}'")
        if et == "article" and "journal" not in fields:
            errors.append(f"{bib_path.name}: @article '{key}' missing required field 'journal'")
        if et == "inproceedings" and "booktitle" not in fields:
            errors.append(f"{bib_path.name}: @inproceedings '{key}' missing required field 'booktitle'")
        if et == "book" and "publisher" not in fields:
            errors.append(f"{bib_path.name}: @book '{key}' missing required field 'publisher'")
        if et == "misc" and not ({"howpublished", "eprint", "note", "url"} & fields):
            errors.append(f"{bib_path.name}: @misc '{key}' missing eprint/howpublished/note/url")

    for tok in ("TODO", "TBD", "XXX", "FIXME", "UNKNOWN", "?????"):
        if re.search(rf"\b{re.escape(tok)}\b", text):
            errors.append(f"{bib_path.name}: placeholder token '{tok}' detected")

    return seen, errors


def audit_tex(tex_path: Path, bib_keys: set[str], *, strict: bool = False) -> tuple[list[str], list[str], dict[str, Any]]:
    raw_text = tex_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    clean_lines = [strip_comments(ln) for ln in lines]
    clean_text = "\n".join(clean_lines)

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Draft / placeholder markers
    for pat in (r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b", r"\bXXX\b", r"\?\?\?", r"INSERT_", r"PENDING_"):
        for m in re.finditer(pat, clean_text):
            ln = clean_text.count("\n", 0, m.start()) + 1
            errors.append(f"{tex_path.name}:{ln}: draft marker '{m.group(0)}' present")

    # 2. Balanced braces
    errors.extend(check_balanced_braces(clean_text, tex_path.name))

    # 3. Balanced environments, math delimiters (forbid $$), tabular cols, stray markdown/backticks/underscores
    env_stack: list[tuple[str, int]] = []
    math_envs = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"}
    in_math_env = False
    in_display_brackets = False
    in_document = False
    tabular_cols: int | None = None

    for lineno, ln in enumerate(clean_lines, 1):
        if "\\begin{document}" in ln:
            in_document = True
        if "\\[" in ln:
            in_display_brackets = True

        # Forbid raw $$ display math
        no_esc_dollar = re.sub(r"\\\$", "", ln)
        if "$$" in no_esc_dollar:
            errors.append(f"{tex_path.name}:{lineno}: raw '$$' display math forbidden (use \\[ ... \\])")

        # Odd inline $ count
        s_inline = no_esc_dollar.replace("$$", "")
        if s_inline.count("$") % 2 != 0:
            errors.append(f"{tex_path.name}:{lineno}: unbalanced inline '$' delimiters")

        for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, lineno))
                if env in math_envs:
                    in_math_env = True
                if env in ("tabular", "tabularx"):
                    after = ln[m.end() :].lstrip()
                    if env == "tabularx" and after.startswith("{"):
                        # Skip width arg {..}
                        d_w = 0
                        end_w = 0
                        for idx_w, ch_w in enumerate(after):
                            if ch_w == "{":
                                d_w += 1
                            elif ch_w == "}":
                                d_w -= 1
                                if d_w == 0:
                                    end_w = idx_w + 1
                                    break
                        after = after[end_w:].lstrip()
                    if after.startswith("["):
                        br_end = after.find("]")
                        if br_end >= 0:
                            after = after[br_end + 1 :].lstrip()
                    if after.startswith("{"):
                        d_b = 0
                        spec_chars: list[str] = []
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
                    errors.append(f"{tex_path.name}:{lineno}: unexpected \\end{{{env}}} with empty stack")
                elif env_stack[-1][0] != env:
                    top_env, top_ln = env_stack[-1]
                    errors.append(
                        f"{tex_path.name}:{lineno}: \\end{{{env}}} mismatches \\begin{{{top_env}}} (line {top_ln})"
                    )
                else:
                    env_stack.pop()
                if env in math_envs:
                    in_math_env = any(e in math_envs for e, _ in env_stack)
                if env in ("tabular", "tabularx"):
                    tabular_cols = None

        # Tabular row column check
        if tabular_cols is not None and "&" in ln and "\\begin{tabular" not in ln:
            if "\\multicolumn" not in ln and not in_math_env:
                no_mat = re.sub(r"\\begin\{[pbvBV]?matrix\}.*?\\end\{[pbvBV]?matrix\}", "", ln)
                n_amp = len(re.findall(r"(?<!\\)&", no_mat))
                if n_amp != tabular_cols - 1:
                    errors.append(
                        f"{tex_path.name}:{lineno}: tabular row has {n_amp + 1} cols, expected {tabular_cols}"
                    )

        # Stray markdown / inline-code backticks (allow LaTeX single opening quotes like `word' and ``quoted'')
        if "**" in ln:
            errors.append(f"{tex_path.name}:{lineno}: stray markdown '**' detected")
        if "```" in ln:
            errors.append(f"{tex_path.name}:{lineno}: stray markdown '```' detected")
        if re.search(r"(?<!`)`[^`\n]+`(?!`)", ln):
            errors.append(f"{tex_path.name}:{lineno}: stray markdown inline backtick code detected (use \\texttt{{...}})")

        # Unescaped underscore outside math mode & safe commands
        if in_document and not in_math_env and not in_display_brackets:
            stripped = ln.replace("\\$", "")
            stripped = re.sub(r"\$[^$]*\$", "", stripped)
            stripped = re.sub(
                r"\\(?:label|ref|eqref|autoref|cref|Cref|cite\w*|url|href|bibliography|bibliographystyle|includegraphics)(?:\[[^\]]*\])*\{[^}]*\}",
                "",
                stripped,
            )
            stripped = stripped.replace("\\_", "")
            if "_" in stripped:
                errors.append(f"{tex_path.name}:{lineno}: unescaped '_' outside math: {stripped.strip()[:80]}")

        if "\\]" in ln:
            in_display_brackets = False

    for env, ln in env_stack:
        errors.append(f"{tex_path.name}:{ln}: unclosed \\begin{{{env}}}")

    # Display \[ \] and \left \right balance
    if clean_text.count("\\[") != clean_text.count("\\]"):
        errors.append(
            f"{tex_path.name}: mismatched \\[ ({clean_text.count('\\[')}) vs \\] ({clean_text.count('\\]')})"
        )
    n_left = len(re.findall(r"\\left[\(\[\{\|\.\\]", clean_text))
    n_right = len(re.findall(r"\\right[\)\]\}\|\.\\]", clean_text))
    if n_left != n_right:
        errors.append(f"{tex_path.name}: mismatched \\left ({n_left}) vs \\right ({n_right})")

    # 4. Labels & refs
    labels = re.findall(r"\\label\{([^\}]+)\}", clean_text)
    seen_labels: set[str] = set()
    for lb in labels:
        if lb in seen_labels:
            errors.append(f"{tex_path.name}: duplicate \\label{{{lb}}}")
        seen_labels.add(lb)

    refs = re.findall(r"\\(?:eq|auto|page|c|C)?ref\{([^\}]+)\}", clean_text)
    for rf in refs:
        for part in [x.strip() for x in rf.split(",") if x.strip()]:
            if part not in seen_labels:
                errors.append(f"{tex_path.name}: undefined reference \\ref{{{part}}}")

    # 5. Citations vs BibTeX
    cites = re.findall(r"\\cite[a-zA-Z*]*?(?:\[[^\]]*\])*\{([^\}]+)\}", clean_text)
    used_keys: set[str] = set()
    for ct in cites:
        for k in [x.strip() for x in ct.split(",") if x.strip()]:
            used_keys.add(k)
            if k not in bib_keys:
                errors.append(f"{tex_path.name}: undefined citation key '{k}'")

    unused_bib = sorted(bib_keys - used_keys)
    if unused_bib:
        msg = f"Unused BibTeX entries ({len(unused_bib)}): {', '.join(unused_bib)}"
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    # 6. \includegraphics target existence
    base_dir = tex_path.parent
    inc_targets = re.findall(r"\\includegraphics(?:\[[^\]]*\])*\{([^\}]+)\}", clean_text)
    for tgt in inc_targets:
        tgt_s = tgt.strip()
        cands = [base_dir / tgt_s] + [base_dir / f"{tgt_s}{ext}" for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps")]
        if not any(c.is_file() for c in cands):
            errors.append(f"{tex_path.name}: missing \\includegraphics target '{tgt_s}'")

    # 7. Package audit
    pkgs: list[str] = []
    for m in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", clean_text):
        pkgs.extend(p.strip() for p in m.group(1).split(",") if p.strip())
    for p in pkgs:
        if p not in ALLOWED_ARXIV_PACKAGES:
            warnings.append(f"{tex_path.name}: non-standard arXiv package '{p}'")

    stats = {
        "lines": len(lines),
        "labels": len(seen_labels),
        "refs": len(refs),
        "cited_keys": len(used_keys),
        "total_bib_keys": len(bib_keys),
        "includegraphics": len(inc_targets),
    }
    return errors, warnings, stats


def audit_leaks(paper_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Run repository scripts/leak_check.py with Makefile patterns + extra local/tmp/venv checks."""
    errors: list[str] = []
    repo_root = paper_dir.parents[1]
    rel_paper = str(paper_dir.relative_to(repo_root))
    leak_script = repo_root / "scripts" / "leak_check.py"
    makefile = repo_root / "Makefile"
    used_repo_script = False

    if leak_script.is_file() and makefile.is_file():
        mk_txt = makefile.read_text(encoding="utf-8")
        m_main = re.search(r"^LEAK_PATTERN\s*:=\s*(.+)$", mk_txt, re.M)
        m_home = re.search(r"^LEAK_HOME_PATTERN\s*:=\s*(.+)$", mk_txt, re.M)
        cmd = [sys.executable, str(leak_script)]
        if m_main:
            cmd.extend(["--check", m_main.group(1).strip(), rel_paper])
        if m_home:
            cmd.extend(["--check", m_home.group(1).strip(), rel_paper])
        if len(cmd) > 2:
            used_repo_script = True
            res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
            if res.returncode != 0:
                out_msg = (res.stdout + "\n" + res.stderr).strip()
                errors.append(f"scripts/leak_check.py failed (exit {res.returncode}):\n{out_msg}")

    # Extra Paper #8 hygiene patterns (mDNS hostnames, temp staging path, external venv)
    this_file = Path(__file__).resolve()
    compiled = [re.compile(p, re.IGNORECASE) for p in EXTRA_LEAK_PATTERNS]
    n_scanned = 0
    for p in sorted(paper_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.resolve() == this_file:
            continue
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".npz", ".pyc"):
            continue
        if "__pycache__" in p.parts:
            continue
        n_scanned += 1
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), 1):
            for pat in compiled:
                if pat.search(line):
                    rel = str(p.relative_to(paper_dir))
                    errors.append(f"extra-leak:{rel}:{lineno}: matched '{pat.pattern}': {line.strip()[:100]}")

    return errors, {"used_repo_leak_check": used_repo_script, "files_scanned": n_scanned}


def _audit_json_tree(obj: Any, source: str, errors: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("p_vis_overflow", "any_p_vis_overflow") and v is True:
                errors.append(f"{source}: '{k}' is True (expected False)")
            if k == "n_p_vis_overflow" and isinstance(v, (int, float)) and v > 0:
                errors.append(f"{source}: '{k}'={v} > 0")
            if k == "swap_delta_mib" and isinstance(v, (int, float)):
                if not math.isfinite(float(v)) or float(v) > 0.0:
                    errors.append(f"{source}: swap_delta_mib={v} > 0.0")
            _audit_json_tree(v, source, errors)
    elif isinstance(obj, list):
        for item in obj:
            _audit_json_tree(item, source, errors)
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{source}: non-finite float {obj!r} detected")


def audit_json_receipts(receipts_dir: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    n_json = 0
    n_jsonl = 0
    if not receipts_dir.is_dir():
        return errors, {"n_json": 0, "n_jsonl": 0}

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant '{tok}' forbidden")

    for p in sorted(receipts_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix == ".json":
            n_json += 1
            try:
                data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)
                json.dumps(data, allow_nan=False)
                _audit_json_tree(data, p.name, errors)
            except Exception as exc:
                errors.append(f"{p.name}: strict JSON audit failed: {exc}")
        elif p.suffix == ".jsonl":
            n_jsonl += 1
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line, parse_constant=_reject_const)
                    json.dumps(row, allow_nan=False)
                    _audit_json_tree(row, f"{p.name}:{lineno}", errors)
                except Exception as exc:
                    errors.append(f"{p.name}:{lineno}: strict JSONL audit failed: {exc}")

    return errors, {"n_json": n_json, "n_jsonl": n_jsonl}


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex", default=str(base / "main.tex"), help="Path to main.tex")
    ap.add_argument("--bib", default=str(base / "references.bib"), help="Path to references.bib")
    ap.add_argument("--receipts-dir", default=str(base / "artifact" / "receipts"), help="Receipts directory")
    ap.add_argument("--strict", action="store_true", help="Treat unused BibTeX entries as hard errors")
    ap.add_argument("--bib-only", action="store_true", help="Skip main.tex checks when drafting pre-manuscript")
    args = ap.parse_args(argv)

    tex_path = Path(args.tex)
    bib_path = Path(args.bib)
    receipts_dir = Path(args.receipts_dir)

    errors: list[str] = []
    warnings: list[str] = []

    bib_keys, bib_errs = parse_and_audit_bib(bib_path)
    errors.extend(bib_errs)

    tex_stats: dict[str, Any] = {}
    if not args.bib_only:
        if not tex_path.is_file():
            errors.append(f"Missing LaTeX manuscript: {tex_path.name} (pass --bib-only before drafting)")
        else:
            t_errs, t_warns, tex_stats = audit_tex(tex_path, bib_keys, strict=bool(args.strict))
            errors.extend(t_errs)
            warnings.extend(t_warns)

    leak_errs, leak_stats = audit_leaks(base)
    errors.extend(leak_errs)

    json_errs, json_stats = audit_json_receipts(receipts_dir)
    errors.extend(json_errs)

    print("=== Paper #8 Unified LaTeX / BibTeX / Leak / JSON Audit ===")
    print(f"  BibTeX entries: {len(bib_keys)} | Receipts audited: {json_stats['n_json']} JSON, {json_stats['n_jsonl']} JSONL")
    print(f"  Leak scan: repo_script={leak_stats['used_repo_leak_check']}, extra_files_scanned={leak_stats['files_scanned']}")
    if tex_stats:
        print(
            f"  TeX: {tex_stats['lines']} lines | Labels={tex_stats['labels']} | Refs={tex_stats['refs']} "
            f"| Cited={tex_stats['cited_keys']}/{tex_stats['total_bib_keys']} | Figures={tex_stats['includegraphics']}"
        )
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")

    if errors:
        print(f"  [FAIL] {len(errors)} error(s), {len(warnings)} warning(s)")
        return 1
    print(f"  [PASS] 0 errors, {len(warnings)} warning(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
