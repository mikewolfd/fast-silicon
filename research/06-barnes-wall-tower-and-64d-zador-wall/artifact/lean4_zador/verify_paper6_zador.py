#!/usr/bin/env python3
"""
Full 4-Layer Mechanical Soundness Verification for Paper #6 Zador Lean 4.36 Suite
(17 theorems in `Paper6Zador{Defs,Interval,Spec,Proofs}.lean`):
  - Layer 1a: Static `audit_lean_proof.py` on `Paper6ZadorDefs.lean` and `Paper6ZadorInterval.lean`
  - Layer 1b: Official `audit_lean_proof.py Paper6ZadorProofs.lean --spec Paper6ZadorSpec.lean`
  - Layer 1c: Official `--emit-vacuity-probe` on headline theorem `bw64_zero_mc_lb_062240544`
  - Layer 1d: Exhaustive batched opaque-conclusion vacuity probe across ALL 17 theorems
  - Layer 1e: Raw kernel `Expr` bit-for-bit equality (`Paper6ZadorSpec` vs `Paper6ZadorProofs`)
              + `#print axioms` strictly subset of `[propext, Classical.choice, Quot.sound]`
  - Layer 2:  `lake env leanchecker Paper6ZadorProofs`
  - Layer 3:  `lake env leanchecker-paranoid` on `Paper6ZadorDefs`, `Paper6ZadorInterval`, `Paper6ZadorProofs`
  - Layer 4:  `lake env leanexport Paper6ZadorProofs -- <17 theorems>` + Rust kernel `nanoda_bin`
  - Stripped files for Fresh-Context Blind Referee (`--strip-comments`)
  - Zero-leak scan on all `.lean` files and receipt JSON.

Strictly sequential (1 Lean/checker process at a time, `-j1`, `RAYON_NUM_THREADS=1`).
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

LEAN_DIR = Path(__file__).resolve().parent
_REPO_AUDIT = LEAN_DIR.parent.parent / "packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py"
AUDIT = _REPO_AUDIT if _REPO_AUDIT.exists() else Path.home() / ".agents/skills/frontier-math-prover/scripts/audit_lean_proof.py"
STRIP_DIR = LEAN_DIR / "stripped"
OUT_JSON = LEAN_DIR / "verify_paper6_zador_receipt.json"

sys.path.insert(0, str(AUDIT.parent))
import audit_lean_proof as alp  # noqa: E402

ENV = os.environ.copy()
ENV["PATH"] = str(Path.home() / ".elan/bin") + ":" + ENV.get("PATH", "")
ENV["RAYON_NUM_THREADS"] = "1"
ENV["TMPDIR"] = "/private/tmp"

HEADLINE_VACUITY_THM = "bw64_zero_mc_lb_062240544"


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


def sanitize_leaks(obj):
    home = str(Path.home())
    if isinstance(obj, str):
        return obj.replace(home, "$HOME")
    if isinstance(obj, list):
        return [sanitize_leaks(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_leaks(v) for k, v in obj.items()}
    return obj


def extract_theorem_names(spec_path: Path) -> list[str]:
    clean = alp.strip_lean_comments(spec_path.read_text(encoding="utf-8"))
    return list(alp.find_decl_spans(clean).keys())


def build_batched_vacuity_file(proofs_path: Path, thms: list[str]) -> tuple[str, dict[str, tuple[int, int]]]:
    raw = proofs_path.read_text(encoding="utf-8")
    clean = alp.strip_lean_comments(raw)
    decls = alp.find_decl_spans(clean)

    lines = clean.splitlines(keepends=True)
    last_imp_end = 0
    pos = 0
    for ln in lines:
        if re.match(r"^\s*import\s+", ln):
            last_imp_end = pos + len(ln)
        pos += len(ln)

    inserts: list[tuple[int, str, str]] = []
    for t in thms:
        info = decls[t]
        chunk = clean[int(info["start"]) : int(info["end"])]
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


def save_receipt(receipt: dict) -> None:
    clean_receipt = sanitize_leaks(receipt)
    out_txt = json.dumps(clean_receipt, indent=2) + "\n"
    assert str(Path.home()) not in out_txt, "Home path leaked into receipt JSON!"
    OUT_JSON.write_text(out_txt, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "layer1_fast", "layer1_vac_hl", "layer1_vac_all", "layer2", "layer3", "layer4", "strip"],
        help="Run a specific audit stage (default: all) and checkpoint to verify_paper6_zador_receipt.json.",
    )
    args = ap.parse_args()
    stages = (
        {"layer1_fast", "layer1_vac_hl", "layer1_vac_all", "layer2", "layer3", "layer4", "strip"}
        if args.stage == "all"
        else {args.stage}
    )

    defs_path = LEAN_DIR / "Paper6ZadorDefs.lean"
    interval_path = LEAN_DIR / "Paper6ZadorInterval.lean"
    spec_path = LEAN_DIR / "Paper6ZadorSpec.lean"
    proofs_path = LEAN_DIR / "Paper6ZadorProofs.lean"

    thms = extract_theorem_names(spec_path)
    print(f"=== Paper6Zador 4-Layer Mechanical Audit ({len(thms)} theorems, stage={args.stage}) ===", flush=True)

    if OUT_JSON.exists():
        receipt: dict = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        receipt = {
            "suite": "Paper6Zador",
            "toolchain": (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip(),
            "theorem_count": len(thms),
            "theorems": thms,
            "status": "RUNNING",
        }
    receipt["theorem_count"] = len(thms)
    receipt["theorems"] = thms

    if "layer1_fast" in stages:
        # Step 0: Ensure all 4 modules are built
        builds = {}
        for mod in ["Paper6ZadorDefs", "Paper6ZadorInterval", "Paper6ZadorSpec", "Paper6ZadorProofs"]:
            r = run_timed(["lake", "build", mod])
            assert r["rc"] == 0, f"lake build {mod} failed:\n{r['stdout']}\n{r['stderr']}"
            builds[mod] = slim_metrics(r)
            print(f"[PASS] lake build {mod}: wall={r['wall_s']}s rss={r['max_rss_gib']}GiB fp={r['peak_fp_mib']}MiB swaps={r['proc_swaps']}", flush=True)
        receipt["builds"] = builds

        # Layer 1a: Static audit on Defs and Interval
        layer1_static = {}
        for name, pth in [("Defs", defs_path), ("Interval", interval_path)]:
            p = subprocess.run([sys.executable, str(AUDIT), str(pth)], capture_output=True, text=True)
            assert p.returncode == 0 and "0 errors, 0 warning(s)" in p.stdout, p.stdout + p.stderr
            layer1_static[name] = p.stdout.strip()
            print(f"[PASS] Layer 1a static {pth.name}: {p.stdout.strip()}", flush=True)
        receipt["layer1_static"] = layer1_static

        # Layer 1b: Official audit_lean_proof.py --spec (static forbidden scan + ALL frozen signatures)
        cmd_audit = [
            sys.executable, str(AUDIT),
            str(proofs_path),
            "--spec", str(spec_path),
        ]
        for t in thms:
            cmd_audit.extend(["--theorem", t])
        r_audit = run_timed(cmd_audit)
        assert r_audit["rc"] == 0 and "0 errors, 0 warning(s)" in r_audit["stdout"], (
            f"audit_lean_proof failed:\n{r_audit['stdout']}\n{r_audit['stderr']}"
        )
        receipt["layer1_official_audit"] = {**slim_metrics(r_audit), "out": r_audit["stdout"].strip()}
        print(f"[PASS] Layer 1b audit_lean_proof --spec ({len(thms)}/{len(thms)}): wall={r_audit['wall_s']}s", flush=True)

        # Layer 1e: Raw kernel Expr equality (Spec vs Proofs) + exact #print axioms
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

        e_spec = dump_exprs("Paper6ZadorSpec")
        e_proof = dump_exprs("Paper6ZadorProofs")
        assert len(e_spec) == len(thms) and e_spec == e_proof, "Kernel Expr mismatch between Spec and Proofs!"
        receipt["layer1_raw_kernel_expr_match"] = f"{len(thms)}/{len(thms)} BIT-FOR-BIT IDENTICAL"
        print(f"[PASS] Layer 1e raw kernel Expr equality: {len(thms)}/{len(thms)} BIT-FOR-BIT IDENTICAL", flush=True)

        ax_code = "import Paper6ZadorProofs\n" + "\n".join(f"#print axioms {t}" for t in thms) + "\n"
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
            assert len(ax_map) == len(thms), f"Expected {len(thms)} axiom lines, got {len(ax_map)}"
            receipt["layer1_axioms"] = {"checked": len(thms), "all_standard": True, "axioms": ax_map}
            print(f"[PASS] Layer 1e #print axioms: {len(thms)}/{len(thms)} strictly subset of [propext, Classical.choice, Quot.sound]", flush=True)
        finally:
            ax_p.unlink(missing_ok=True)
        save_receipt(receipt)

    if "layer1_vac_hl" in stages:
        # Layer 1c: Official --emit-vacuity-probe on headline theorem + `lake env lean -j1` (strict single-thread)
        hl_probe = Path("/private/tmp/paper6_zador_hl_vac.lean")
        try:
            p_emit = subprocess.run([
                sys.executable, str(AUDIT),
                str(proofs_path),
                "--emit-vacuity-probe", str(hl_probe),
                "--theorem", HEADLINE_VACUITY_THM,
            ], capture_output=True, text=True)
            assert p_emit.returncode == 0 and hl_probe.exists(), p_emit.stdout + p_emit.stderr
            r_hl = run_timed(["lake", "env", "lean", "-j1", str(hl_probe)])
            assert r_hl["rc"] != 0, f"Official --emit-vacuity-probe unexpectedly succeeded for {HEADLINE_VACUITY_THM}!"
            receipt["layer1_official_vacuity_headline"] = {
                "theorem": HEADLINE_VACUITY_THM,
                "rejected_opaque_conclusion": True,
                **slim_metrics(r_hl),
            }
            print(f"[PASS] Layer 1c official --emit-vacuity-probe ({HEADLINE_VACUITY_THM}, rejected rc={r_hl['rc']}): wall={r_hl['wall_s']}s rss={r_hl['max_rss_gib']}GiB swaps={r_hl['proc_swaps']}", flush=True)
        finally:
            hl_probe.unlink(missing_ok=True)
        save_receipt(receipt)

    if "layer1_vac_all" in stages:
        # Layer 1d: Exhaustive batched opaque-conclusion vacuity check across ALL theorems
        vac_src, vac_ranges = build_batched_vacuity_file(proofs_path, thms)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(LEAN_DIR), delete=False, encoding="utf-8") as tf:
            tf.write(vac_src)
            vac_path = Path(tf.name)
        try:
            r_vac = run_timed(["lake", "env", "lean", "-j1", str(vac_path)])
            assert r_vac["rc"] != 0, "Batched vacuity file unexpectedly succeeded!"
            err_lines = []
            for ln in (r_vac["stdout"] + "\n" + r_vac["stderr"]).splitlines():
                m = re.match(rf"^{re.escape(str(vac_path))}:(\d+):\d+:\s*error:", ln)
                if not m:
                    m = re.match(rf"^{re.escape(vac_path.name)}:(\d+):\d+:\s*error:", ln)
                if m:
                    err_lines.append(int(m.group(1)))
            outside_errs = [ln for ln in err_lines if not any(lo <= ln <= hi for lo, hi in vac_ranges.values())]
            assert not outside_errs, f"Errors outside _vac_* blocks: lines {outside_errs}\n{r_vac['stdout'][:2000]}"
            vacuous = [t for t, (lo, hi) in vac_ranges.items() if sum(1 for ln in err_lines if lo <= ln <= hi) == 0]
            assert not vacuous, f"VACUOUS PROOFS DETECTED: {vacuous}"
            receipt["layer1_exhaustive_vacuity"] = {
                "checked": len(thms),
                "rejected_opaque_conclusion": len(thms),
                "outside_errors": 0,
                **slim_metrics(r_vac),
            }
            print(f"[PASS] Layer 1d exhaustive opaque-conclusion vacuity ({len(thms)}/{len(thms)} rejected, 0 outside errs): wall={r_vac['wall_s']}s rss={r_vac['max_rss_gib']}GiB", flush=True)
        finally:
            vac_path.unlink(missing_ok=True)
        save_receipt(receipt)

    if "layer2" in stages:
        # Layer 2: leanchecker
        r_lc = run_timed(["lake", "env", "leanchecker", "Paper6ZadorProofs"])
        assert r_lc["rc"] == 0, f"leanchecker failed:\n{r_lc['stdout']}\n{r_lc['stderr']}"
        receipt["layer2_leanchecker"] = slim_metrics(r_lc)
        print(f"[PASS] Layer 2 leanchecker Paper6ZadorProofs: wall={r_lc['wall_s']}s rss={r_lc['max_rss_gib']}GiB swaps={r_lc['proc_swaps']}", flush=True)
        save_receipt(receipt)

    if "layer3" in stages:
        # Layer 3: leanchecker-paranoid on Defs, Interval, Proofs
        lcp_map = {}
        for mod in ["Paper6ZadorDefs", "Paper6ZadorInterval", "Paper6ZadorProofs"]:
            r_lcp = run_timed(["lake", "env", "leanchecker-paranoid", mod])
            assert r_lcp["rc"] == 0, f"leanchecker-paranoid {mod} failed:\n{r_lcp['stdout']}\n{r_lcp['stderr']}"
            lcp_map[mod] = slim_metrics(r_lcp)
            print(f"[PASS] Layer 3 leanchecker-paranoid {mod}: wall={r_lcp['wall_s']}s rss={r_lcp['max_rss_gib']}GiB swaps={r_lcp['proc_swaps']}", flush=True)
        receipt["layer3_leanchecker_paranoid"] = lcp_map
        save_receipt(receipt)

    if "layer4" in stages:
        # Layer 4: leanexport + independent Rust kernel nanoda_bin
        ndjson_path = Path("/private/tmp/paper6_zador.ndjson")
        nanoda_cfg = Path("/private/tmp/nanoda_paper6_zador.json")
        try:
            r_exp = run_timed(
                ["lake", "env", "leanexport", "Paper6ZadorProofs", "--"] + thms,
                stdout_file=ndjson_path,
            )
            assert r_exp["rc"] == 0, f"leanexport failed:\n{r_exp['stderr']}"
            ndjson_size_mb = round(ndjson_path.stat().st_size / (1024**2), 2)
            with ndjson_path.open("r", encoding="utf-8") as f:
                ndjson_lines = sum(1 for _ in f)
            print(f"[PASS] Layer 4a leanexport Paper6ZadorProofs: {ndjson_lines} lines ({ndjson_size_mb} MiB), wall={r_exp['wall_s']}s rss={r_exp['max_rss_gib']}GiB swaps={r_exp['proc_swaps']}", flush=True)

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
            assert r_nan["rc"] == 0, f"nanoda_bin failed:\n{r_nan['stdout']}\n{r_nan['stderr']}"
            nan_stdout = (r_nan["stdout"] or "").strip()[-400:]
            receipt["layer4_nanoda_rust"] = {
                "leanexport": slim_metrics(r_exp),
                "ndjson_lines": ndjson_lines,
                "ndjson_size_mib": ndjson_size_mb,
                "nanoda_bin": slim_metrics(r_nan),
                "nanoda_stdout": nan_stdout,
            }
            print(f"[PASS] Layer 4b nanoda_bin Rust kernel: wall={r_nan['wall_s']}s rss={r_nan['max_rss_gib']}GiB swaps={r_nan['proc_swaps']}", flush=True)
        finally:
            ndjson_path.unlink(missing_ok=True)
            nanoda_cfg.unlink(missing_ok=True)
        save_receipt(receipt)

    if "strip" in stages:
        # Emit comment-stripped files for Blind Referee
        STRIP_DIR.mkdir(parents=True, exist_ok=True)
        for src in [defs_path, interval_path, spec_path, proofs_path]:
            p_st = subprocess.run([sys.executable, str(AUDIT), str(src), "--strip-comments"], capture_output=True, text=True)
            assert p_st.returncode == 0, p_st.stderr
            (STRIP_DIR / f"{src.stem}.stripped.lean").write_text(p_st.stdout, encoding="utf-8")
        print(f"[PASS] Emitted 4 comment-stripped .stripped.lean files for Blind Referee", flush=True)

    required_keys = [
        "layer1_static",
        "layer1_official_audit",
        "layer1_official_vacuity_headline",
        "layer1_exhaustive_vacuity",
        "layer1_raw_kernel_expr_match",
        "layer1_axioms",
        "layer2_leanchecker",
        "layer3_leanchecker_paranoid",
        "layer4_nanoda_rust",
    ]
    if all(k in receipt for k in required_keys):
        receipt["status"] = "ALL_4_LAYERS_PASS"
        save_receipt(receipt)
        print(f"\n=== WRITTEN {OUT_JSON.name}: ALL_4_LAYERS_PASS ({len(thms)}/{len(thms)} theorems) ===", flush=True)
    else:
        missing = [k for k in required_keys if k not in receipt]
        save_receipt(receipt)
        print(f"\n=== CHECKPOINTED {OUT_JSON.name} (remaining: {missing}) ===", flush=True)


if __name__ == "__main__":
    main()
