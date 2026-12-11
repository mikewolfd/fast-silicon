#!/usr/bin/env python3
"""Deterministic Lean 4 Proof Soundness, Signature, Axiom, and Vacuity Auditor.

Implements mechanical checks recommended by:
- LeanTrail (arXiv:2610.35926): deterministic sorry/axiom audit decoupled from LLMs
- Beyond LLM Judge (arXiv:2610.20573): comment-stripped extraction & opaque-conclusion vacuity probe
- Magenta / EasyProver (arXiv:2609.11319, 2610.38174): frozen statement signature & axiom allowlist
- Google Anneal (THREAT_MODEL.md / boundary-audit): default-deny pre-flight guards against
  elaborator/metaprogram smuggling (`run_cmd`, `by_elab`, `initialize`, `include_str`, `._unsafe_rec`, `decide!`)

Zero external dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Forbidden constructs in verified Lean 4 proof artifacts
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("sorry", re.compile(r"\bsorry\b"), "Unproved placeholder `sorry`"),
    ("admit", re.compile(r"\badmit\b"), "Unproved placeholder `admit`"),
    ("sorryAx", re.compile(r"\bsorryAx\b"), "Direct reference to `sorryAx`"),
    ("axiom", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b"), "User-introduced `axiom` declaration"),
    ("native_decide", re.compile(r"\bnative_decide\b"), "Untrusted compiler evaluation `native_decide`"),
    ("decide_bang", re.compile(r"\bdecide!"), "Untrusted native evaluation `decide!`"),
    ("ofReduceBool", re.compile(r"\b(?:Lean\.)?(?:ofReduceBool|trustCompiler)\b"), "Direct reference to `Lean.ofReduceBool`/`Lean.trustCompiler`"),
    ("unsafe", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?unsafe\b"), "`unsafe` declaration"),
    ("unsafe_rec", re.compile(r"\._unsafe_rec\b"), "Direct invocation of `._unsafe_rec`"),
    ("implemented_by", re.compile(r"@\[\s*[^\]]*\bimplemented_by\b"), "`implemented_by` override"),
    ("extern", re.compile(r"@\[\s*[^\]]*\bextern\b"), "`extern` foreign implementation"),
    ("elab_smuggle", re.compile(r"\b(?:run_cmd|by_elab|builtin_initialize|include_str)\b"), "Untrusted elaborator/metaprogram smuggling (`run_cmd`/`by_elab`/`builtin_initialize`/`include_str`)"),
    ("initialize", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?initialize\b"), "Top-level `initialize` hook (untrusted metaprogramming side effect)"),
    ("empty_by", re.compile(r":=\s*by\s*(?:\n\s*(?:theorem|lemma|def|abbrev|structure|class|inductive|end|namespace)\b|\Z)"), "Empty `by` tactic block"),
]

WARNING_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("partial_def", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?partial\s+def\b"), "`partial def` (non-terminating recursion)"),
    ("trivial_rfl", re.compile(r"(?m)^\s*(?:theorem|lemma)\s+\S+[^:\n]*:[^:=]*:=\s*(?:rfl|by\s+rfl)\s*$"), "Trivial `rfl` proof (check for tautological definition)"),
]

DECL_START_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive)\s+([A-Za-z0-9_'.]+)"
)


def strip_lean_comments(src: str, preserve_strings: bool = True) -> str:
    """Strip Lean 4 `--` line comments and nested `/- ... -/` block comments.

    Preserves newline counts so line numbers remain accurate.
    Optionally replaces string literal contents with spaces so forbidden-token
    scans do not false-positive on text inside strings.
    """
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(ch + nxt if preserve_strings else "  ")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append('"')
                i += 1
                continue
            out.append(ch if (preserve_strings or ch == "\n") else " ")
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append('"')
            i += 1
            continue

        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def find_decl_spans(code_no_comments: str) -> dict[str, dict[str, object]]:
    """Extract top-level declarations and their normalized signatures up to `:=` or `where`."""
    matches = list(DECL_START_RE.finditer(code_no_comments))
    decls: dict[str, dict[str, object]] = {}

    for idx, m in enumerate(matches):
        kind = m.group(1)
        name = m.group(2)
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(code_no_comments)
        chunk = code_no_comments[start:end]

        # Locate top-level `:=` or `where` delimiter outside (), [], {}
        sig_end = None
        depth = 0
        j = m.end() - start
        while j < len(chunk):
            c = chunk[j]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0:
                if chunk[j:j + 2] == ":=":
                    sig_end = j
                    break
                if chunk[j:j + 5] == "where" and (j == 0 or chunk[j - 1].isspace()) and (
                    j + 5 == len(chunk) or chunk[j + 5].isspace()
                ):
                    sig_end = j
                    break
            j += 1

        raw_sig = chunk[:sig_end] if sig_end is not None else chunk
        norm_sig = re.sub(r"\s+", " ", raw_sig).strip()
        decls[name] = {
            "kind": kind,
            "name": name,
            "start": start,
            "end": end,
            "sig_end_abs": start + sig_end if sig_end is not None else None,
            "raw_sig": raw_sig,
            "norm_sig": norm_sig,
            "line": code_no_comments.count("\n", 0, start) + 1,
        }
    return decls


def scan_forbidden(code_masked: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    for label, pat, desc in FORBIDDEN_PATTERNS:
        for m in pat.finditer(code_masked):
            line = code_masked.count("\n", 0, m.start()) + 1
            errors.append(f"[FAIL:{label}] line {line}: {desc}")

    for label, pat, desc in WARNING_PATTERNS:
        for m in pat.finditer(code_masked):
            line = code_masked.count("\n", 0, m.start()) + 1
            warnings.append(f"[WARN:{label}] line {line}: {desc}")

    return errors, warnings


def compare_signatures(
    spec_text: str, cand_text: str, target_theorems: list[str] | None
) -> list[str]:
    spec_decls = find_decl_spans(strip_lean_comments(spec_text))
    cand_decls = find_decl_spans(strip_lean_comments(cand_text))
    errors: list[str] = []

    names_to_check = target_theorems if target_theorems else list(spec_decls.keys())
    for name in names_to_check:
        if name not in spec_decls:
            errors.append(f"[FAIL:spec_missing] Target `{name}` not found in spec file")
            continue
        if name not in cand_decls:
            errors.append(f"[FAIL:missing_decl] Required declaration `{name}` missing in candidate")
            continue
        if spec_decls[name]["norm_sig"] != cand_decls[name]["norm_sig"]:
            errors.append(
                f"[FAIL:signature_drift] `{name}` signature changed!\n"
                f"  Spec:      {spec_decls[name]['norm_sig']}\n"
                f"  Candidate: {cand_decls[name]['norm_sig']}"
            )
    return errors


def build_vacuity_probe(src: str, theorem_name: str) -> str:
    """Replace the target theorem's conclusion with an opaque uninhabited Prop `_AuditVacQ`.

    If Lean still compiles the modified file, the proof body is goal-independent
    (most commonly deriving `False` from contradictory hypotheses).
    """
    clean = strip_lean_comments(src)
    decls = find_decl_spans(clean)
    if theorem_name not in decls:
        raise ValueError(f"Theorem `{theorem_name}` not found in file")

    info = decls[theorem_name]
    sig_end_abs = info["sig_end_abs"]
    if sig_end_abs is None:
        raise ValueError(f"Could not locate `:=` for `{theorem_name}`")

    start = int(info["start"])
    sig = clean[start:int(sig_end_abs)]

    # Find the top-level `:` separating binders from the return type
    depth = 0
    colon_pos = None
    i = 0
    while i < len(sig):
        c = sig[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and c == ":" and (i + 1 >= len(sig) or sig[i + 1] != "="):
            colon_pos = i
            break
        i += 1

    if colon_pos is None:
        raise ValueError(f"Could not locate top-level return-type `:` for `{theorem_name}`")

    # Preserve outer top-level `∀ ...,` and `H →` prefixes so `intro` tactics still elaborate
    ret_type = sig[colon_pos + 1 :]
    replace_offset = 0
    depth = 0
    k = 0
    while k < len(ret_type):
        c = ret_type[k]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if c == "→":
                replace_offset = k + 1
            elif ret_type[k : k + 2] == "->":
                replace_offset = k + 2
                k += 1
            elif c == "," and re.search(r"(?:∀|\bforall\b)", ret_type[replace_offset:k]):
                replace_offset = k + 1
        k += 1

    new_sig = sig[: colon_pos + 1] + ret_type[:replace_offset] + " _AuditVacQ "
    probe_header = "opaque _AuditVacQ : Prop\n"
    rewritten = clean[:start] + probe_header + new_sig + clean[int(sig_end_abs):]
    return rewritten


def run_lean_file(lean_path: Path, lake_dir: Path | None) -> tuple[int, str]:
    if lake_dir is not None and shutil.which("lake"):
        cmd = ["lake", "env", "lean", str(lean_path)]
        cwd = str(lake_dir)
    elif shutil.which("lean"):
        cmd = ["lean", str(lean_path)]
        cwd = str(lake_dir) if lake_dir else None
    else:
        return 127, "Neither `lake` nor `lean` found on PATH."

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, combined.strip()


def run_axiom_check(
    cand_path: Path, theorems: list[str], lake_dir: Path | None
) -> list[str]:
    errors: list[str] = []
    src = cand_path.read_text(encoding="utf-8")
    clean = strip_lean_comments(src)
    decls = find_decl_spans(clean)
    targets = theorems if theorems else [
        n for n, d in decls.items() if d["kind"] in ("theorem", "lemma")
    ]
    if not targets:
        return ["[FAIL:no_theorems] No theorem/lemma declarations found for #print axioms check"]

    print_lines = "\n".join(f"#print axioms {t}" for t in targets)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(cand_path.parent), delete=False, encoding="utf-8"
    ) as tf:
        tf.write(src + "\n\n-- Audit axiom check\n" + print_lines + "\n")
        tmp_path = Path(tf.name)

    try:
        rc, out = run_lean_file(tmp_path, lake_dir)
        if rc != 0:
            errors.append(f"[FAIL:lean_compile] Lean compilation failed (exit {rc}):\n{out}")
            return errors

        # Parse `'foo' depends on axioms: [propext, Classical.choice, Quot.sound]`
        for line in out.splitlines():
            m = re.search(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
            if m:
                thm = m.group(1)
                axioms = {a.strip() for a in m.group(2).split(",") if a.strip()}
                bad = sorted(axioms - STANDARD_AXIOMS)
                if bad:
                    errors.append(
                        f"[FAIL:nonstandard_axioms] `{thm}` depends on disallowed axioms: {bad}"
                    )
    finally:
        tmp_path.unlink(missing_ok=True)

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Lean 4 proof soundness, signature, axiom, and vacuity auditor."
    )
    parser.add_argument("candidate", type=Path, help="Candidate Lean 4 file to audit")
    parser.add_argument("--spec", type=Path, help="Frozen specification Lean 4 file to verify signatures against")
    parser.add_argument(
        "--theorem",
        action="append",
        dest="theorems",
        help="Target theorem name (repeatable). Defaults to all declarations in --spec or all theorems in candidate.",
    )
    parser.add_argument(
        "--strip-comments",
        action="store_true",
        help="Print comment-stripped Lean source (for independent back-translation review) and exit.",
    )
    parser.add_argument(
        "--emit-vacuity-probe",
        type=Path,
        help="Write an opaque-conclusion vacuity probe Lean file for the first --theorem and exit.",
    )
    parser.add_argument(
        "--run-lean",
        action="store_true",
        help="Compile candidate with `lake env lean` / `lean` and verify `#print axioms` allowlist.",
    )
    parser.add_argument(
        "--vacuity-check",
        action="store_true",
        help="With --run-lean and --theorem, compile the opaque-conclusion probe and fail if it succeeds.",
    )
    parser.add_argument(
        "--lake-dir",
        type=Path,
        default=None,
        help="Working directory containing lakefile.lean / lakefile.toml for `lake env lean`.",
    )
    args = parser.parse_args()

    if not args.candidate.is_file():
        print(f"ERROR: Candidate file not found: {args.candidate}", file=sys.stderr)
        return 2

    src = args.candidate.read_text(encoding="utf-8")

    if args.strip_comments:
        stripped = strip_lean_comments(src, preserve_strings=True)
        # Collapse blank spaces left on comment-only lines for cleaner reading
        lines = [line.rstrip() for line in stripped.splitlines()]
        print("\n".join(lines))
        return 0

    if args.emit_vacuity_probe:
        if not args.theorems:
            print("ERROR: --emit-vacuity-probe requires --theorem <Name>", file=sys.stderr)
            return 2
        probe = build_vacuity_probe(src, args.theorems[0])
        args.emit_vacuity_probe.write_text(probe, encoding="utf-8")
        print(f"[OK] Wrote opaque-conclusion vacuity probe for `{args.theorems[0]}` to {args.emit_vacuity_probe}")
        return 0

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Static forbidden construct scan (comments and string bodies masked)
    masked = strip_lean_comments(src, preserve_strings=False)
    e1, w1 = scan_forbidden(masked)
    errors.extend(e1)
    warnings.extend(w1)

    # 2. Frozen specification signature check
    if args.spec:
        if not args.spec.is_file():
            print(f"ERROR: Spec file not found: {args.spec}", file=sys.stderr)
            return 2
        spec_src = args.spec.read_text(encoding="utf-8")
        errors.extend(compare_signatures(spec_src, src, args.theorems))

    # 3. Optional live Lean kernel + `#print axioms` + vacuity check
    if args.run_lean:
        errors.extend(run_axiom_check(args.candidate, args.theorems or [], args.lake_dir))
        if args.vacuity_check:
            targets = args.theorems or []
            if not targets:
                warnings.append("[WARN:vacuity_skipped] Pass --theorem <Name> to run --vacuity-check")
            for t in targets:
                try:
                    probe = build_vacuity_probe(src, t)
                except ValueError as exc:
                    errors.append(f"[FAIL:vacuity_build] {exc}")
                    continue
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".lean", dir=str(args.candidate.parent), delete=False, encoding="utf-8"
                ) as tf:
                    tf.write(probe)
                    probe_path = Path(tf.name)
                try:
                    rc, out = run_lean_file(probe_path, args.lake_dir)
                    if rc == 0:
                        errors.append(
                            f"[FAIL:vacuous_proof] `{t}` still compiled with opaque conclusion `_AuditVacQ`! "
                            "Hypotheses are likely contradictory (deriving False)."
                        )
                finally:
                    probe_path.unlink(missing_ok=True)

    for w in warnings:
        print(w)
    for e in errors:
        print(e)

    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1

    print(f"AUDIT PASSED (0 errors, {len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
