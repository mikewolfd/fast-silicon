#!/usr/bin/env python3
"""
Full 4-Layer Mechanical Soundness Verification for fs-bi2s (all 5 suites, 77 theorems):
  - Paper3Complete (19 theorems)
  - Paper4Barriers (10 theorems)
  - Paper6Alg      (15 theorems)
  - Paper7MaxSim   (19 theorems)
  - Paper8OCR      (14 theorems)

Strictly sequential (1 Lean/checker process at a time), monitoring peak RSS and swaps.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
AUDIT = Path(os.environ.get("AUDIT_LEAN_PROOF_PATH", str(REPO_ROOT / ".agents" / "skills" / "frontier-math-prover" / "scripts" / "audit_lean_proof.py")))
SCRATCH = Path(__file__).resolve().parent
LEAN_DIR = Path(os.environ.get("BI2S_LEAN_DIR", str(SCRATCH)))
VERIFY_DIR = SCRATCH
STRIP_DIR = VERIFY_DIR / "stripped_bi2s"
OUT_JSON = VERIFY_DIR / "verify_bi2s_all5_receipt.json"

sys.path.insert(0, str(AUDIT.parent))
import audit_lean_proof as alp  # noqa: E402

ENV = os.environ.copy()
ENV["PATH"] = str(Path.home() / ".elan/bin") + ":" + ENV.get("PATH", "")

ALL_SUITES = [
    "Paper4Barriers",
    "Paper6Alg",
    "Paper8OCR",
    "Paper7MaxSim",
    "Paper3Complete",
]

HEADLINE_VACUITY_THEOREM = {
    "Paper3Complete": "quant_sketch_noncompounding_error_bound",
    "Paper4Barriers": "markov_krein_odd_moment_collapse",
    "Paper6Alg": "clifford_exp_exact_unimodular",
    "Paper7MaxSim": "bhatia_davis_centered_enclosure_lower_bound",
    "Paper8OCR": "split_crc_finite_sample_exchangeable_bound",
}


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else -1.0


def run_timed(cmd: list[str], cwd: Path = LEAN_DIR, stdout_file: Path | None = None) -> dict:
    sw0 = swap_used_mb()
    t0 = time.monotonic()
    if stdout_file is not None:
        with stdout_file.open("w", encoding="utf-8") as sf:
            p = subprocess.run(
                ["/usr/bin/time", "-l"] + cmd,
                cwd=str(cwd),
                env=ENV,
                stdout=sf,
                stderr=subprocess.PIPE,
                text=True,
            )
        out_str = ""
        err_str = p.stderr or ""
    else:
        p = subprocess.run(
            ["/usr/bin/time", "-l"] + cmd,
            cwd=str(cwd),
            env=ENV,
            capture_output=True,
            text=True,
        )
        out_str = p.stdout or ""
        err_str = p.stderr or ""
    dt = time.monotonic() - t0
    sw1 = swap_used_mb()
    comb = out_str + "\n" + err_str
    m_rss = re.search(r"(\d+)\s+maximum resident set size", comb)
    m_fp = re.search(r"(\d+)\s+peak memory footprint", comb)
    m_sw = re.search(r"(\d+)\s+swaps\b", comb)
    return {
        "rc": p.returncode,
        "wall_s": round(dt, 2),
        "max_rss_gib": round(int(m_rss.group(1)) / (1024**3), 3) if m_rss else -1.0,
        "peak_fp_mib": round(int(m_fp.group(1)) / (1024**2), 2) if m_fp else -1.0,
        "proc_swaps": int(m_sw.group(1)) if m_sw else -1,
        "swap_before_mib": sw0,
        "swap_after_mib": sw1,
        "swap_delta_mib": round(sw1 - sw0, 2),
        "stdout": out_str,
        "stderr": err_str,
    }


def slim_metrics(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("stdout", "stderr")}


def extract_theorem_names(spec_path: Path) -> list[str]:
    clean = alp.strip_lean_comments(spec_path.read_text(encoding="utf-8"))
    return list(alp.find_decl_spans(clean).keys())


def build_batched_vacuity_file(proofs_path: Path, thms: list[str]) -> tuple[str, dict[str, tuple[int, int]]]:
    """
    Build a single Lean file containing all of `proofs_path` verbatim PLUS an
    `opaque _AuditVacQ : Prop` and, for every theorem `T` in `thms`, a duplicate
    `theorem _vac_<T> <exact binders/hypotheses of T> : _AuditVacQ := <exact proof body of T>`
    immediately after `T` (so every real theorem & private lemma remains intact in scope).
    Returns `(source_code, {thm_name: (start_line_1based, end_line_1based)})`.
    """
    raw = proofs_path.read_text(encoding="utf-8")
    clean = alp.strip_lean_comments(raw)
    decls = alp.find_decl_spans(clean)

    # Inject `opaque _AuditVacQ : Prop` right after the last `import ` line
    lines = clean.splitlines(keepends=True)
    last_imp_end = 0
    pos = 0
    for ln in lines:
        if re.match(r"^\s*import\s+", ln):
            last_imp_end = pos + len(ln)
        pos += len(ln)

    # Build spliced source by inserting `_vac_<T>` right after each theorem span
    inserts: list[tuple[int, str, str]] = []
    for t in thms:
        info = decls[t]
        chunk = clean[int(info["start"]) : int(info["end"])]
        # Locate top-level `:` separating binders from conclusion
        depth = 0
        colon_pos = None
        i = 0
        while i < len(chunk):
            c = chunk[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and c == ":" and (i + 1 >= len(chunk) or chunk[i + 1] != "="):
                colon_pos = i
                break
            i += 1
        if colon_pos is None:
            raise ValueError(f"Could not find `:` in {t}")
        # Locate `:= by` (or top-level `:=`)
        m_by = re.search(r":=\s*by\b", chunk[colon_pos + 1 :])
        if m_by:
            assign_pos = colon_pos + 1 + m_by.start()
        else:
            depth = 0
            assign_pos = None
            j = colon_pos + 1
            while j < len(chunk):
                c = chunk[j]
                if c in "([{":
                    depth += 1
                elif c in ")]}":
                    depth = max(0, depth - 1)
                elif depth == 0 and chunk[j : j + 2] == ":=":
                    assign_pos = j
                    break
                j += 1
            if assign_pos is None:
                raise ValueError(f"Could not find `:=` in {t}")
        header = re.sub(rf"\btheorem\s+{re.escape(t)}\b", f"theorem _vac_{t}", chunk[: colon_pos + 1], count=1)
        body = chunk[assign_pos:]
        vac_decl = f"\n{header} _AuditVacQ {body}\n"
        inserts.append((int(info["end"]), t, vac_decl))

    inserts.sort(key=lambda x: x[0])
    out_parts: list[str] = []
    cursor = 0
    # Insert opaque decl first
    out_parts.append(clean[:last_imp_end])
    out_parts.append("\nopaque _AuditVacQ : Prop\n")
    cursor = last_imp_end

    ranges: dict[str, tuple[int, int]] = {}
    for end_pos, t, vac_decl in inserts:
        out_parts.append(clean[cursor:end_pos])
        prefix_str = "".join(out_parts)
        start_line = prefix_str.count("\n") + 1
        out_parts.append(vac_decl)
        end_line = (prefix_str + vac_decl).count("\n") + 1
        ranges[t] = (start_line, end_line)
        cursor = end_pos
    out_parts.append(clean[cursor:])
    return "".join(out_parts), ranges


def verify_suite(mod: str) -> dict:
    defs_path = LEAN_DIR / f"{mod}Defs.lean"
    spec_path = LEAN_DIR / f"{mod}Spec.lean"
    proofs_path = LEAN_DIR / f"{mod}Proofs.lean"
    thms = extract_theorem_names(spec_path)
    print(f"\n==================== VERIFYING {mod} ({len(thms)} theorems) ====================", flush=True)
    res: dict = {
        "module": mod,
        "theorem_count": len(thms),
        "theorems": thms,
        "status": "RUNNING",
    }

    # Step 0: Build Spec .olean (needed for kernel Expr diff)
    r_spec = run_timed(["lake", "build", f"{mod}Spec"])
    assert r_spec["rc"] == 0, f"lake build {mod}Spec failed:\n{r_spec['stdout']}\n{r_spec['stderr']}"
    res["spec_build"] = slim_metrics(r_spec)
    print(f"[PASS] lake build {mod}Spec: wall={r_spec['wall_s']}s rss={r_spec['max_rss_gib']}GiB swaps={r_spec['proc_swaps']}", flush=True)

    # Layer 1a: Static audit on Defs
    p_defs = subprocess.run([sys.executable, str(AUDIT), str(defs_path)], capture_output=True, text=True)
    assert p_defs.returncode == 0 and "0 errors, 0 warning(s)" in p_defs.stdout, p_defs.stdout + p_defs.stderr
    res["layer1_static_defs"] = p_defs.stdout.strip()
    print(f"[PASS] Layer 1a static {mod}Defs.lean: {p_defs.stdout.strip()}", flush=True)

    # Layer 1b: Official audit_lean_proof.py --spec --run-lean (all theorems)
    cmd_audit = [
        sys.executable, str(AUDIT),
        str(proofs_path),
        "--spec", str(spec_path),
        "--run-lean",
        "--lake-dir", str(LEAN_DIR),
    ]
    for t in thms:
        cmd_audit.extend(["--theorem", t])
    r_audit = run_timed(cmd_audit)
    assert r_audit["rc"] == 0 and "0 errors, 0 warning(s)" in r_audit["stdout"], (
        f"audit_lean_proof failed for {mod}:\n{r_audit['stdout']}\n{r_audit['stderr']}"
    )
    res["layer1_official_audit"] = {**slim_metrics(r_audit), "out": r_audit["stdout"].strip()}
    print(f"[PASS] Layer 1b audit_lean_proof --spec --run-lean ({len(thms)}/{len(thms)}): wall={r_audit['wall_s']}s rss={r_audit['max_rss_gib']}GiB", flush=True)

    # Layer 1c: Official --vacuity-check on headline theorem
    hl = HEADLINE_VACUITY_THEOREM[mod]
    r_hl = run_timed([
        sys.executable, str(AUDIT),
        str(proofs_path),
        "--spec", str(spec_path),
        "--run-lean", "--vacuity-check",
        "--theorem", hl,
        "--lake-dir", str(LEAN_DIR),
    ])
    assert r_hl["rc"] == 0 and "0 errors, 0 warning(s)" in r_hl["stdout"], (
        f"official vacuity-check failed for {mod}.{hl}:\n{r_hl['stdout']}\n{r_hl['stderr']}"
    )
    res["layer1_official_vacuity_headline"] = {
        "theorem": hl,
        **slim_metrics(r_hl),
        "out": r_hl["stdout"].strip(),
    }
    print(f"[PASS] Layer 1c official --vacuity-check ({hl}): wall={r_hl['wall_s']}s rss={r_hl['max_rss_gib']}GiB", flush=True)

    # Layer 1d: Exhaustive batched opaque-conclusion vacuity check across ALL theorems in suite
    vac_src, vac_ranges = build_batched_vacuity_file(proofs_path, thms)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(LEAN_DIR), delete=False, encoding="utf-8") as tf:
        tf.write(vac_src)
        vac_path = Path(tf.name)
    try:
        r_vac = run_timed(["lake", "env", "lean", "-j1", str(vac_path)])
        assert r_vac["rc"] != 0, f"Batched vacuity file unexpectedly succeeded for {mod}!"
        err_lines = []
        for ln in (r_vac["stdout"] + "\n" + r_vac["stderr"]).splitlines():
            m = re.match(rf"^{re.escape(str(vac_path))}:(\d+):\d+:\s*error:", ln)
            if not m:
                m = re.match(rf"^{re.escape(vac_path.name)}:(\d+):\d+:\s*error:", ln)
            if m:
                err_lines.append(int(m.group(1)))
        # Verify: (a) ZERO errors outside vac_ranges (all real theorems still compile cleanly!)
        #         (b) AT LEAST ONE error inside every single theorem's vac_range (no vacuous proof!)
        outside_errs = [
            ln for ln in err_lines if not any(lo <= ln <= hi for lo, hi in vac_ranges.values())
        ]
        assert not outside_errs, f"Errors outside _vac_* blocks in {mod}: lines {outside_errs}\n{r_vac['stdout'][:2000]}"
        per_thm_err_counts = {}
        vacuous = []
        for t, (lo, hi) in vac_ranges.items():
            cnt = sum(1 for ln in err_lines if lo <= ln <= hi)
            per_thm_err_counts[t] = cnt
            if cnt == 0:
                vacuous.append(t)
        assert not vacuous, f"VACUOUS PROOFS DETECTED in {mod}: {vacuous}"
        res["layer1_exhaustive_vacuity"] = {
            "checked": len(thms),
            "rejected_opaque_conclusion": len(thms),
            "outside_errors": 0,
            **slim_metrics(r_vac),
        }
        print(f"[PASS] Layer 1d exhaustive opaque-conclusion vacuity ({len(thms)}/{len(thms)} rejected, 0 outside errs): wall={r_vac['wall_s']}s rss={r_vac['max_rss_gib']}GiB", flush=True)
    finally:
        vac_path.unlink(missing_ok=True)

    # Layer 1e: Raw kernel Expr equivalence (Spec vs Proofs) + exact #print axioms
    def dump_exprs(target_mod: str) -> list[str]:
        nlist = ", ".join(f"`{t}" for t in thms)
        code = (
            f"import {target_mod}\nimport Lean\nopen Lean\n"
            f"#eval show MetaM Unit from do\n"
            f"  let env ← getEnv\n"
            f"  for n in [{nlist}] do\n"
            f"    let some ci := env.find? n | throwError \"missing {{n}}\"\n"
            f"    IO.println s!\"{{n}}|{{ci.levelParams}}|{{repr ci.type}}\"\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(LEAN_DIR), delete=False, encoding="utf-8") as tf:
            tf.write(code)
            p = Path(tf.name)
        try:
            r = run_timed(["lake", "env", "lean", "-j1", str(p)])
            assert r["rc"] == 0, f"dump_exprs({target_mod}) failed:\n{r['stdout']}\n{r['stderr']}"
            return [ln for ln in r["stdout"].splitlines() if "|" in ln]
        finally:
            p.unlink(missing_ok=True)

    e_spec = dump_exprs(f"{mod}Spec")
    e_proof = dump_exprs(f"{mod}Proofs")
    assert len(e_spec) == len(thms) and e_spec == e_proof, f"Kernel Expr mismatch in {mod}!"
    res["layer1_raw_kernel_expr_match"] = f"{len(thms)}/{len(thms)} BIT-FOR-BIT IDENTICAL"
    print(f"[PASS] Layer 1e raw kernel Expr equality: {len(thms)}/{len(thms)} BIT-FOR-BIT IDENTICAL", flush=True)

    ax_code = f"import {mod}Proofs\n" + "\n".join(f"#print axioms {t}" for t in thms) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(LEAN_DIR), delete=False, encoding="utf-8") as tf:
        tf.write(ax_code)
        ax_p = Path(tf.name)
    try:
        r_ax = run_timed(["lake", "env", "lean", "-j1", str(ax_p)])
        assert r_ax["rc"] == 0, r_ax["stdout"] + r_ax["stderr"]
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        ax_map = {}
        for ln in r_ax["stdout"].splitlines():
            m = re.search(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", ln)
            if m:
                ax_set = sorted(a.strip() for a in m.group(2).split(",") if a.strip())
                bad = sorted(set(ax_set) - allowed)
                assert not bad, f"Disallowed axioms on {m.group(1)}: {bad}"
                ax_map[m.group(1)] = ax_set
            else:
                m0 = re.search(r"'([^']+)'\s+does not depend on any axioms", ln)
                if m0:
                    ax_map[m0.group(1)] = []
        assert len(ax_map) == len(thms), f"Expected {len(thms)} axiom lines in {mod}, got {len(ax_map)}"
        res["layer1_axioms"] = {"checked": len(thms), "all_standard": True, "axioms": ax_map}
        print(f"[PASS] Layer 1e #print axioms: {len(thms)}/{len(thms)} strictly subset of [propext, Classical.choice, Quot.sound]", flush=True)
    finally:
        ax_p.unlink(missing_ok=True)

    # Layer 2: leanchecker
    r_lc = run_timed(["lake", "env", "leanchecker", f"{mod}Proofs"])
    assert r_lc["rc"] == 0, f"leanchecker {mod}Proofs failed:\n{r_lc['stdout']}\n{r_lc['stderr']}"
    res["layer2_leanchecker"] = slim_metrics(r_lc)
    print(f"[PASS] Layer 2 leanchecker {mod}Proofs: wall={r_lc['wall_s']}s rss={r_lc['max_rss_gib']}GiB swaps={r_lc['proc_swaps']}", flush=True)

    # Layer 3: leanchecker-paranoid
    r_lcp = run_timed(["lake", "env", "leanchecker-paranoid", f"{mod}Proofs"])
    assert r_lcp["rc"] == 0, f"leanchecker-paranoid {mod}Proofs failed:\n{r_lcp['stdout']}\n{r_lcp['stderr']}"
    res["layer3_leanchecker_paranoid"] = slim_metrics(r_lcp)
    print(f"[PASS] Layer 3 leanchecker-paranoid {mod}Proofs: wall={r_lcp['wall_s']}s rss={r_lcp['max_rss_gib']}GiB swaps={r_lcp['proc_swaps']}", flush=True)

    # Layer 4: leanexport (to temp file) + independent Rust kernel nanoda_bin (single process each!)
    ndjson_path = Path(f"/private/tmp/bi2s_{mod}.ndjson")
    nanoda_cfg = VERIFY_DIR / f"nanoda_{mod}.json"
    try:
        r_exp = run_timed(
            ["lake", "env", "leanexport", f"{mod}Proofs", "--"] + thms,
            stdout_file=ndjson_path,
        )
        assert r_exp["rc"] == 0, f"leanexport {mod}Proofs failed:\n{r_exp['stderr']}"
        ndjson_size_mb = round(ndjson_path.stat().st_size / (1024**2), 2)
        with ndjson_path.open("r", encoding="utf-8") as f:
            ndjson_lines = sum(1 for _ in f)
        print(f"[PASS] Layer 4a leanexport {mod}Proofs: {ndjson_lines} lines ({ndjson_size_mb} MiB), wall={r_exp['wall_s']}s rss={r_exp['max_rss_gib']}GiB swaps={r_exp['proc_swaps']}", flush=True)

        nanoda_cfg.write_text(json.dumps({
            "export_file_path": str(ndjson_path),
            "use_stdin": False,
            "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
            "unpermitted_axiom_hard_error": True,
            "nat_extension": True,
            "string_extension": True,
            "pp_decl_max_length": 200,
        }, indent=2) + "\n")
        r_nan = run_timed(["lake", "env", "nanoda_bin", str(nanoda_cfg)])
        assert r_nan["rc"] == 0, f"nanoda_bin {mod}Proofs failed:\n{r_nan['stdout']}\n{r_nan['stderr']}"
        nan_stdout = (r_nan["stdout"] or "").strip()[-400:]
        res["layer4_nanoda_rust"] = {
            "leanexport": slim_metrics(r_exp),
            "ndjson_lines": ndjson_lines,
            "ndjson_size_mib": ndjson_size_mb,
            "nanoda_bin": slim_metrics(r_nan),
            "nanoda_stdout": nan_stdout,
        }
        print(f"[PASS] Layer 4b Rust nanoda_bin {mod}Proofs: wall={r_nan['wall_s']}s rss={r_nan['max_rss_gib']}GiB swaps={r_nan['proc_swaps']}", flush=True)
        print(f"  nanoda_stdout: {nan_stdout}", flush=True)
    finally:
        ndjson_path.unlink(missing_ok=True)
        nanoda_cfg.unlink(missing_ok=True)

    # Comment-stripped files for Fresh-Context Blind Referee (Layer D)
    STRIP_DIR.mkdir(parents=True, exist_ok=True)
    stripped_paths = []
    for suf in ("Defs", "Spec", "Proofs"):
        src_p = LEAN_DIR / f"{mod}{suf}.lean"
        p_st = subprocess.run(
            [sys.executable, str(AUDIT), str(src_p), "--strip-comments"],
            capture_output=True, text=True, check=True,
        )
        dst_p = STRIP_DIR / f"{mod}{suf}.stripped.lean"
        dst_p.write_text(p_st.stdout, encoding="utf-8")
        stripped_paths.append(str(dst_p))
    res["stripped_files"] = stripped_paths
    res["status"] = "PASS"
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="append", help="Specific suite(s) to run (default: all 5)")
    args = ap.parse_args()
    targets = args.suite or ALL_SUITES

    if OUT_JSON.exists():
        receipt = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        receipt = {
            "ticket": "fs-bi2s",
            "toolchain": "leanprover/lean4:v4.36.0",
            "spec_notes": [
                "Paper3Complete{Defs,Spec,Proofs}.lean: alpha-renamed Lean-4 reserved sigma-type prefix identifiers (`ΣQ`/`ΣK`/`Σ`/`Σinv` -> `SigQ`/`SigK`/`Sig`/`SigInv`) with zero mathematical change.",
                "Paper8OCR{Spec,Proofs}.lean: added missing domain bound `(hπ1 : π_sil ≤ 1)` to `emitted_token_blindness_fpr_and_escalation_floor` (without `π_sil ≤ 1`, counterexample `π_sil=2, TPR_vis=0, TPR_sil=0, β=0, η=0` falsifies the bound; in the paper `π_sil ∈ (0, 1]` is the silent-error mixture weight).",
            ],
            "suites": {},
            "status": "RUNNING",
        }

    for mod in targets:
        receipt["suites"][mod] = verify_suite(mod)
        receipt["last_updated_swap_mib"] = swap_used_mb()
        OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    all_done = all(
        m in receipt["suites"] and receipt["suites"][m].get("status") == "PASS"
        for m in ALL_SUITES
    )
    if all_done:
        receipt["total_theorems_verified"] = sum(
            receipt["suites"][m]["theorem_count"] for m in ALL_SUITES
        )
        receipt["status"] = "ALL_4_LAYERS_PASS"
        OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== ALL 5 SUITES ({receipt['total_theorems_verified']}/77 THEOREMS) PASSED ALL 4 MECHANICAL LAYERS ===", flush=True)


if __name__ == "__main__":
    main()
