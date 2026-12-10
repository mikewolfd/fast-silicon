#!/usr/bin/env python3
"""
Mission V2.1: Exact-Q Audit of McCullough's 21 Uncounted Orbits (Proposition 4)
and Complete 307-Orbit Leech Lattice Hole Census Cross-Check.

STRICT RULES:
- Pure Python stdlib only (fractions, math, json, collections, pathlib, time, resource).
- ZERO SciPy, ZERO NumPy, ZERO float64 in any exact identity or assertion.
- Reads CC-BY-4.0 data from mccullough_zenodo/extracted/LEECH_VORONOI_MOMENTS/.
"""

from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import resource
import subprocess
import time

SCRATCH = Path(__file__).resolve().parent
EXTRACTED = SCRATCH / "mccullough_zenodo" / "extracted" / "LEECH_VORONOI_MOMENTS"
CENSUS_PATH = EXTRACTED / "data" / "leech_hole_census.json"
POD_SUMMARY_PATH = EXTRACTED / "logs" / "pod_summary.json"
OUT_RECEIPT = SCRATCH / "audit_21_orbits_receipt.json"

CO0 = 8315553613086720000
FACT24 = math.factorial(24)
CAP = 10 ** 6

# Exact Shimada record numbers from LEECH_VORONOI_MOMENTS.tex:338 & logs/pod_summary.json
SHIMADA_21_LIST = [
    (18,  "deep",    (("a", 5), ("a", 5), ("a", 5), ("a", 5), ("d", 4)), "A5^4 D4"),
    (19,  "deep",    (("d", 4),) * 6, "D4^6"),
    (20,  "deep",    (("a", 4),) * 6, "A4^6"),
    (21,  "deep",    (("a", 3),) * 8, "A3^8"),
    (22,  "deep",    (("a", 2),) * 12, "A2^12"),
    (23,  "deep",    (("a", 1),) * 24, "A1^24"),
    (288, "shallow", (("d", 4),) * 5 + (("d", 5),), "d5 d4^5"),
    (293, "shallow", (("a", 2),) * 10 + (("a", 5),), "a5 a2^10"),
    (294, "shallow", (("a", 1),) + (("d", 4),) * 6, "d4^6 a1"),
    (295, "shallow", (("a", 1),) * 3 + (("a", 2),) + (("d", 4),) * 5, "d4^5 a2 a1^3"),
    (296, "shallow", (("a", 1),) * 6 + (("a", 3),) + (("d", 4),) * 4, "d4^4 a3 a1^6"),
    (297, "shallow", (("a", 1),) * 9 + (("d", 4),) * 4, "d4^4 a1^9"),
    (298, "shallow", (("a", 3),) * 7 + (("d", 4),), "d4 a3^7"),
    (299, "shallow", (("a", 1),) * 21 + (("d", 4),), "d4 a1^21"),
    (301, "shallow", (("a", 3),) * 7 + (("a", 4),), "a4 a3^7"),
    (302, "shallow", (("a", 1),) + (("a", 3),) * 8, "a3^8 a1"),
    (303, "shallow", (("a", 2),) * 11 + (("a", 3),), "a3 a2^11"),
    (304, "shallow", (("a", 1),) * 22 + (("a", 3),), "a3 a1^22"),
    (305, "shallow", (("a", 1),) + (("a", 2),) * 12, "a2^12 a1"),
    (306, "shallow", (("a", 1),) * 23 + (("a", 2),), "a2 a1^23"),
    (307, "shallow", (("a", 1),) * 25, "a1^25"),
]

# Deep-hole Niemeier (g_inf, g_1, g_2) from Conway-Parker-Sloane (SPLAG Ch. 16 & 23)
DEEP_DECOMP = {
    "A5^4 D4": (72,   2, 24),
    "D4^6":    (64,   3, 720),
    "A4^6":    (125,  2, 120),
    "A3^8":    (256,  2, 1344),
    "A2^12":   (729,  2, 95040),
    "A1^24":   (4096, 1, 244823040),
}


def factorize(n: int) -> dict[int, int]:
    out = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def fmt_factors(n: int) -> str:
    if n == 1:
        return "1"
    f = factorize(n)
    return " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(f.items()))


def frac_dec(q: Fraction, digits: int = 12) -> str:
    sign = "-" if q < 0 else ""
    a = abs(q)
    scaled = (a.numerator * (10 ** digits)) // a.denominator
    ip, fp = divmod(scaled, 10 ** digits)
    return f"{sign}{ip}.{fp:0{digits}d}"


def aut_component(kind: str, t: str, r: int) -> int:
    if kind == "shallow":
        if t == "a":
            return 1 if r == 1 else 2
        if t == "d":
            assert r >= 4
            return 6 if r == 4 else 2
        if t == "e":
            return {6: 2, 7: 1, 8: 1}[r]
    else:
        if t == "a":
            return 2 if r == 1 else 2 * (r + 1)
        if t == "d":
            assert r >= 4
            return 24 if r == 4 else 8
        if t == "e":
            return {6: 6, 7: 2, 8: 1}[r]
    raise ValueError(f"Unknown component ({kind}, {t}, {r})")


def aut_diagram_order(kind: str, comps: tuple[tuple[str, int], ...]) -> int:
    a = 1
    for (t, r), k in Counter(comps).items():
        a *= (aut_component(kind, t, r) ** k) * math.factorial(k)
    return a


def det_cartan(t: str, r: int) -> int:
    if t == "a":
        return r + 1
    if t == "d":
        return 4
    if t == "e":
        return {6: 3, 7: 2, 8: 1}[r]
    raise ValueError((t, r))


def coxeter_number(t: str, r: int) -> int:
    if t == "a":
        return r + 1
    if t == "d":
        return 2 * r - 2
    if t == "e":
        return {6: 12, 7: 18, 8: 30}[r]
    raise ValueError((t, r))


def eta_component_q(t: str, r: int) -> Fraction:
    # Freudenthal-de Vries: eta(R) = 1^T C(R)^{-1} 1 = r * H * (H + 1) / 12
    H = coxeter_number(t, r)
    return Fraction(r * H * (H + 1), 12)


def exact_derived_from_diagram(kind: str, comps: tuple[tuple[str, int], ...]) -> dict:
    det_prod = 1
    for t, r in comps:
        det_prod *= det_cartan(t, r)
    if kind == "deep":
        root_det = math.isqrt(det_prod)
        assert root_det * root_det == det_prod, f"det not square for deep hole {comps}"
        svol = root_det
        for t, r in comps:
            svol *= coxeter_number(t, r)
        return {
            "vertices": sum(r + 1 for _, r in comps),
            "det": det_prod,
            "eta": None,
            "radius2": Fraction(2),
            "svol": Fraction(svol),
        }
    eta = sum((eta_component_q(t, r) for t, r in comps), Fraction(0))
    eta_det = eta * det_prod
    a = math.isqrt(eta_det.numerator)
    b = math.isqrt(eta_det.denominator)
    assert a * a == eta_det.numerator and b * b == eta_det.denominator and b == 1
    return {
        "vertices": sum(r for _, r in comps),
        "det": det_prod,
        "eta": eta,
        "radius2": Fraction(2) - Fraction(1) / eta,
        "svol": Fraction(a),
    }


def diagram_label(kind: str, comps: tuple[tuple[str, int], ...]) -> str:
    parts = []
    for c in sorted(set(comps), key=lambda x: (-x[1], x[0])):
        k = comps.count(c)
        ch = c[0].upper() if kind == "deep" else c[0]
        parts.append(f"{ch}{c[1]}" + (f"^{k}" if k > 1 else ""))
    return " ".join(parts)


def get_swap_used_mb():
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        parts = out.replace("=", " = ").split()
        for i, p in enumerate(parts):
            if p == "used" and i + 2 < len(parts):
                v = parts[i + 2]
                return float(v[:-1]) * (1024.0 if v.endswith("G") else 1.0)
    except Exception:
        return None
    return None


def main():
    t0 = time.perf_counter()
    swap_start = get_swap_used_mb()

    cen = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    pod = json.loads(POD_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert int(cen["Co0"]) == CO0
    assert FACT24 % CO0 == 0 and FACT24 // CO0 == 74613
    holes = cen["holes"]
    assert len(holes) == 307

    # Cross-check ALL 307 orbits in exact Q
    tot_vol = Fraction(0)
    tot_svol_over_g = Fraction(0)
    tot_deep_vol = Fraction(0)
    tot_shallow_vol = Fraction(0)
    n_deep = 0
    n_shallow = 0

    by_key = {}
    all_records = []
    for h in holes:
        kind = h["kind"]
        comps = tuple(sorted((str(t).lower(), int(r)) for t, r in h["components"]))
        g = int(h["g"])
        D = exact_derived_from_diagram(kind, comps)
        svol = int(D["svol"])
        assert svol == int(h["svol"]) == int(h["vol_times_24fact"])
        assert D["vertices"] == int(h["vertices"])
        assert D["det"] == int(h["d"])
        assert D["radius2"] == Fraction(h["radius2"])
        assert CO0 % g == 0
        N_per = CO0 // g
        assert N_per == int(h["N_per_domain"])
        assert N_per * D["vertices"] == int(h["N_at_origin"])

        aut_ord = aut_diagram_order(kind, comps)
        # Lagrange's theorem: faithful action of Stab(P) on vertices embeds Stab(P) <= Aut(diagram)
        assert aut_ord % g == 0, f"g={g} does not divide |Aut|={aut_ord} for {h['name']}"
        comp_ratio = aut_ord // g

        v_p = Fraction(N_per * svol, FACT24)
        assert v_p == Fraction(svol, 74613 * g)
        tot_vol += v_p
        tot_svol_over_g += Fraction(svol, g)
        if kind == "deep":
            n_deep += 1
            tot_deep_vol += v_p
        else:
            n_shallow += 1
            tot_shallow_vol += v_p

        rec = {
            "census_name": h["name"],
            "label": diagram_label(kind, comps),
            "kind": kind,
            "comps": comps,
            "vertices": D["vertices"],
            "radius2": D["radius2"],
            "svol": svol,
            "g": g,
            "aut_order": aut_ord,
            "compression_ratio": comp_ratio,
            "N_per_domain": N_per,
            "vol_share": v_p,
        }
        all_records.append(rec)
        by_key.setdefault((kind, comps), []).append(rec)

    assert n_deep == 23 and n_shallow == 284
    assert tot_vol == Fraction(1, 1), f"Total volume != 1: {tot_vol}"
    assert tot_svol_over_g == Fraction(74613, 1), f"sum svol/g != 74613: {tot_svol_over_g}"

    # Verify repeated diagrams (4 pairs, all strictly below CAP)
    repeated = {k: v for k, v in by_key.items() if len(v) > 1}
    assert len(repeated) == 4
    repeated_summary = []
    for (kind, comps), lst in sorted(repeated.items()):
        assert all(r["aut_order"] <= CAP for r in lst)
        repeated_summary.append({
            "label": lst[0]["label"],
            "kind": kind,
            "count": len(lst),
            "aut_order": lst[0]["aut_order"],
            "g_values": [r["g"] for r in lst],
        })

    # Verify EXACTLY 21 orbits exceed CAP = 10^6 and match SHIMADA_21_LIST & pod_summary.json!
    uncounted_from_cap = [r for r in all_records if r["aut_order"] > CAP]
    counted_from_cap = [r for r in all_records if r["aut_order"] <= CAP]
    assert len(uncounted_from_cap) == 21, f"Expected 21 uncounted, got {len(uncounted_from_cap)}"
    assert len(counted_from_cap) == 286

    # Verify exact 1-to-1 bijection with SHIMADA_21_LIST and pod_summary["unverified_g"]
    pod_unv = [(int(num), name) for num, name in pod["unverified_g"]]
    assert pod_unv == [(num, lbl) for num, _, _, lbl in SHIMADA_21_LIST]

    audit_rows = []
    vol_21 = Fraction(0)
    vol_6_deep = Fraction(0)
    vol_15_shallow = Fraction(0)
    svol_over_g_21 = Fraction(0)

    print("=" * 118)
    print("EXACT-Q AUDIT OF ALL 21 UNCOUNTED ORBITS (|Aut(diagram)| > 10^6, McCullough Prop. 4)")
    print("=" * 118)
    print(f"{'#':>3} | {'Kind':>7} | {'Diagram':<14} | {'g':>14} | {'|Aut(diag)|':>24} | {'|Aut|/g':>20} | {'V_P (exact)':>18} | {'V_P (%)':>9}")
    print("-" * 118)

    for shim_num, kind, comps_raw, shim_label in SHIMADA_21_LIST:
        comps = tuple(sorted(comps_raw))
        matches = by_key[(kind, comps)]
        assert len(matches) == 1, f"Expected unique orbit for {shim_label}, got {len(matches)}"
        r = matches[0]
        assert r["aut_order"] > CAP
        assert r["label"] == shim_label, f"Label mismatch: {r['label']} vs {shim_label}"

        vol_21 += r["vol_share"]
        svol_over_g_21 += Fraction(r["svol"], r["g"])
        if kind == "deep":
            vol_6_deep += r["vol_share"]
            g_inf, g_1, g_2 = DEEP_DECOMP[shim_label]
            assert g_inf * g_1 * g_2 == r["g"], f"Deep decomp mismatch for {shim_label}"
            decomp_info = {"g_inf": g_inf, "g_1": g_1, "g_2": g_2}
        else:
            vol_15_shallow += r["vol_share"]
            decomp_info = None

        pct = frac_dec(r["vol_share"] * 100, 6)
        aut_str = str(r["aut_order"]) if r["aut_order"] < 10**18 else f"{r['aut_order']:.4e}"
        rat_str = str(r["compression_ratio"]) if r["compression_ratio"] < 10**16 else f"{r['compression_ratio']:.4e}"
        print(f"{shim_num:3d} | {kind:>7} | {shim_label:<14} | {r['g']:>14,d} | {aut_str:>24} | {rat_str:>20} | {str(r['vol_share']):>18} | {pct:>8}%")

        audit_rows.append({
            "shimada_number": shim_num,
            "kind": kind,
            "diagram": shim_label,
            "census_name": r["census_name"],
            "components": [[t, rank] for t, rank in comps],
            "vertices": r["vertices"],
            "radius2_exact": str(r["radius2"]),
            "svol_24fact_vol": r["svol"],
            "g_bcq": r["g"],
            "g_factored": fmt_factors(r["g"]),
            "aut_diagram_order": str(r["aut_order"]),
            "aut_diagram_digits": len(str(r["aut_order"])),
            "aut_diagram_factored": fmt_factors(r["aut_order"]),
            "g_divides_aut_diagram": True,
            "compression_ratio_aut_over_g": str(r["compression_ratio"]),
            "compression_ratio_factored": fmt_factors(r["compression_ratio"]) if r["compression_ratio"] < 10**18 else "large_factorial",
            "N_per_domain": r["N_per_domain"],
            "vol_share_exact": str(r["vol_share"]),
            "vol_share_dec12": frac_dec(r["vol_share"], 12),
            "vol_share_pct": pct,
            "deep_niemeier_decomp": decomp_info,
        })

    print("-" * 118)
    assert vol_21 == Fraction(719, 162792), f"21-orbit volume sum mismatch: {vol_21} != 719/162792"
    assert str(vol_21) == pod["unverified_share"]
    assert vol_6_deep + vol_15_shallow == vol_21

    print(f"[PASS] All 307 orbits verified in exact Q (23 deep + 284 shallow; Lagrange g | |Aut(diag)| on 307/307).")
    print(f"[PASS] Total 307-orbit volume sum      = {tot_vol} (exact; sum 24! vol(P)/g = {tot_svol_over_g} == 24!/|Co_0|).")
    print(f"[PASS] Deep (23) / Shallow (284) split = {tot_deep_vol} ({frac_dec(tot_deep_vol*100, 6)}%) / {tot_shallow_vol} ({frac_dec(tot_shallow_vol*100, 6)}%).")
    print(f"[PASS] Exact 21-orbit volume share     = {vol_21} == 719/162792 ({frac_dec(vol_21*100, 6)}%)!")
    print(f"       -  6 uncounted deep orbits      = {vol_6_deep} ({frac_dec(vol_6_deep*100, 6)}%)")
    print(f"       - 15 uncounted shallow orbits   = {vol_15_shallow} ({frac_dec(vol_15_shallow*100, 6)}%)")

    # Also report the 5 largest |Aut(diagram)| among the 286 COUNTED orbits (near CAP = 10^6)
    top5_counted = sorted(counted_from_cap, key=lambda x: x["aut_order"], reverse=True)[:5]
    print("\nBoundary check — Top 5 largest |Aut(diagram)| among the 286 COUNTED orbits (<= 10^6):")
    for r in top5_counted:
        print(f"  {r['kind']:>7} {r['label']:<16} |Aut|={r['aut_order']:>9,d}  g={r['g']:>7,d}  |Aut|/g={r['compression_ratio']:>6,d}")

    elapsed = time.perf_counter() - t0
    swap_end = get_swap_used_mb()
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    receipt = {
        "mission": "V2.1",
        "source_census_file": str(CENSUS_PATH),
        "zero_scipy": True,
        "zero_numpy": True,
        "zero_float_arithmetic": True,
        "global_307_orbit_checks": {
            "Co0_order": CO0,
            "Co0_factored": fmt_factors(CO0),
            "fact24_over_Co0_exact": 74613,
            "total_orbits": 307,
            "deep_orbits": n_deep,
            "shallow_orbits": n_shallow,
            "all_307_derived_fields_recomputed_exact": True,
            "all_307_g_divides_aut_diagram": True,
            "sum_vol_307_exact": str(tot_vol),
            "sum_svol_over_g_307_exact": str(tot_svol_over_g),
            "deep_23_total_vol_exact": str(tot_deep_vol),
            "deep_23_total_vol_pct": frac_dec(tot_deep_vol * 100, 6),
            "shallow_284_total_vol_exact": str(tot_shallow_vol),
            "shallow_284_total_vol_pct": frac_dec(tot_shallow_vol * 100, 6),
            "repeated_diagram_pairs": repeated_summary,
            "counted_orbits_aut_le_1e6": len(counted_from_cap),
            "uncounted_orbits_aut_gt_1e6": len(uncounted_from_cap),
        },
        "uncounted_21_summary": {
            "exact_vol_share_21": str(vol_21),
            "matches_719_over_162792": (vol_21 == Fraction(719, 162792)),
            "vol_share_21_dec12": frac_dec(vol_21, 12),
            "vol_share_21_pct": frac_dec(vol_21 * 100, 6),
            "sum_svol_over_g_21_exact": str(svol_over_g_21),
            "deep_6_vol_share_exact": str(vol_6_deep),
            "deep_6_vol_share_pct": frac_dec(vol_6_deep * 100, 6),
            "shallow_15_vol_share_exact": str(vol_15_shallow),
            "shallow_15_vol_share_pct": frac_dec(vol_15_shallow * 100, 6),
            "shimada_catalogue_sha256": pod["catalogue_sha256"],
            "shimada_catalogue_bytes": pod["catalogue_bytes"],
        },
        "boundary_top5_counted_orbits": [
            {
                "kind": r["kind"],
                "diagram": r["label"],
                "aut_order": r["aut_order"],
                "g": r["g"],
                "compression_ratio": r["compression_ratio"],
            }
            for r in top5_counted
        ],
        "orbits_21": audit_rows,
        "resources": {
            "elapsed_sec": round(elapsed, 4),
            "peak_rss_mib": round(rss_mb, 2),
            "swap_start_mib": swap_start,
            "swap_end_mib": swap_end,
        },
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt: {OUT_RECEIPT} (elapsed={elapsed:.3f}s, peak_rss={rss_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
