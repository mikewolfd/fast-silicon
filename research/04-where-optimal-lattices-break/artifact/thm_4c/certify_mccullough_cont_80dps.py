#!/usr/bin/env python3
"""
Mission C1: McCullough Zenodo Integrity Verification & 80-dps SciPy-Free
Continuous Real-p Certification of kappa_p(Lambda_24) > 0 on (0, 200+]
(and Cauchy-Schwarz R_cov^2=2 bootstrap extension past p = 202).

STRICT RULES:
- ZERO SciPy! Pure Python stdlib + mpmath (iv.dps = 80).
- Tier C (307-Hole-Census-Backed, Zero-MC): relies on McCullough's exact rational
  moments mu_0..mu_100 (doi:10.5281/zenodo.23324991, CC-BY-4.0), which rest on the
  Borcherds-Conway-Queen / Shimada 307-hole census (Proposition 4: |Co_0| + 21
  stabilizer upper bounds g_0(P) <= g(P)).

Mathematical Proof of Continuous Real-p Certification:
  Let T = ||x||_2^2 on V(Lambda_24) (Vol(V) = 1, 0 <= T <= R_cov^2 = 2).
  For all real q > -24, E_q = integral_V ||x||^q dx = E[T^{q/2}].
  1. Log-convexity: By Holder's inequality, f(q) = log E_q is convex on (-24, inf).
     Consequently, the difference quotient (f(p) - f(p-2))/2 = (1/2) log(E_p/E_{p-2})
     is monotonically non-decreasing in p on (0, inf)!
     Hence for EVERY integer n >= 0 and EVERY real p in [2n, 2n+2]:
         E_p / E_{p-2} <= E_{2n+2} / E_{2n} = mu_{n+1} / mu_n.
     (At n = 0, p in (0, 2], this coincides with the Chebyshev / Jensen-Lyapunov
     inequality E_p <= E_2 * E_{p-2} since t -> t is increasing and t -> t^{(p-2)/2}
     is non-increasing.)
  2. Monotonicity of a_{24,p}: a_{24,p} = 48(p+22) / (25(p+24)) = (48/25)(1 - 2/(p+24))
     is strictly increasing in p on (0, inf).
     Hence for EVERY real p in [2n, 2n+2] (and p in (0, 2] for n = 0):
         M_1sh(p) = a_{24,p} - E_p/E_{p-2} >= a_{24,2n} - mu_{n+1}/mu_n.
  3. Piecewise-linear forward+backward secant kink refinement (n >= 2):
     On p = 2n + 2t (t in [0, 1]):
       log E_{2n+2t} <= (1-t) log mu_n + t log mu_{n+1},
       log E_{2n-2+2t} >= max(log mu_{n-1} + t*Delta_{n-2}, log mu_n - (1-t)*Delta_n),
     where Delta_k = log(mu_{k+1}/mu_k). The kink is at t* = (Delta_n - Delta_{n-1})/(Delta_n - Delta_{n-2}).
     This yields a slightly sharper lower bound on [2n, 2n+2] that we cross-check against (1)-(2).
  4. Exact Cauchy-Schwarz extension past p = 200 using R_cov^2 = 2:
     Since 2 - T >= 0 on V, dnu_k = (2 - T) T^{k-1} dx is a positive measure, so
       (2 mu_k - mu_{k+1})^2 <= (2 mu_{k-1} - mu_k)(2 mu_{k+1} - mu_{k+2}).
     Writing delta_k = 2 - mu_{k+1}/mu_k (positive and non-increasing in k):
       delta_{k+1} >= (delta_k^2 / (2 - delta_k)) * ((2 - delta_{k-1}) / delta_{k-1}).
     For k = 99 (using exact mu_98, mu_99, mu_100), this gives a direct exact upper bound
     on mu_101 / mu_100 = 2 - delta_100, certifying ALL real p in [200, 202]!
     Iterating with delta_{k-1} <= delta_{99} (exact upper bound since delta is non-increasing)
     extends the rigorous continuous certification even further past p = 202 using ONLY mu_0..mu_100!
"""

import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import mpmath as mp
from mpmath import iv

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

iv.dps = 80
mp.mp.dps = 80

SCRATCH = Path(__file__).resolve().parent
ZENODO_DIR = SCRATCH / "mccullough_zenodo"
EXTRACTED_DIR = ZENODO_DIR / "extracted" / "LEECH_VORONOI_MOMENTS"
MOMENTS_CSV = EXTRACTED_DIR / "data" / "leech_moments.csv"
CHECKSUMS_FILE = EXTRACTED_DIR / "CHECKSUMS.sha256"
META_FILE = SCRATCH / "zenodo_23324990_meta.json"
OUT_RECEIPT = SCRATCH / "mccullough_cont_receipt.json"


def lo_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.a._mpi_[0])


def hi_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.b._mpi_[1])


def mid_mpf(x_iv) -> mp.mpf:
    return (lo_mpf(x_iv) + hi_mpf(x_iv)) / mp.mpf(2)


def frac_to_iv(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def verify_zenodo_integrity():
    """Verify all 22 SHA-256 hashes in CHECKSUMS.sha256 and 4 archive MD5s from metadata."""
    lines = [ln.strip() for ln in CHECKSUMS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sha_results = []
    for ln in lines:
        expected_hash, rel_path = ln.split(None, 1)
        rel_path = rel_path.strip()
        fpath = EXTRACTED_DIR / rel_path
        assert fpath.is_file(), f"Missing Zenodo file: {fpath}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}"
        sha_results.append({"file": rel_path, "sha256": actual_hash, "verified": True})

    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    md5_results = []
    for fentry in meta["files"]:
        fname = fentry["key"]
        expected_md5 = fentry["checksum"].split(":", 1)[1]
        fpath = ZENODO_DIR / fname
        assert fpath.is_file(), f"Missing Zenodo archive file: {fpath}"
        actual_md5 = hashlib.md5(fpath.read_bytes()).hexdigest()
        assert actual_md5 == expected_md5, f"MD5 mismatch for {fname}: {actual_md5} != {expected_md5}"
        md5_results.append({"file": fname, "md5": actual_md5, "size": fentry["size"], "verified": True})

    return {
        "concept_doi": meta["conceptdoi"],
        "version_doi": meta["doi"],
        "record_id": meta["id"],
        "license": meta["metadata"]["license"]["id"],
        "creator": meta["metadata"]["creators"][0]["name"],
        "orcid": meta["metadata"]["creators"][0]["orcid"],
        "publication_date": meta["metadata"]["publication_date"],
        "extracted_sha256_count": len(sha_results),
        "extracted_sha256_all_pass": True,
        "archive_md5_count": len(md5_results),
        "archive_md5_all_pass": True,
        "moments_csv_sha256": next(r["sha256"] for r in sha_results if r["file"] == "data/leech_moments.csv"),
        "census_json_sha256": next(r["sha256"] for r in sha_results if r["file"] == "data/leech_hole_census.json"),
        "face_recursion_sha256": next(r["sha256"] for r in sha_results if r["file"] == "code/face_recursion.py"),
    }


def load_exact_moments():
    """Load exact rational mu_0..mu_100 from data/leech_moments.csv."""
    mu = {}
    with MOMENTS_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n = int(row["n"])
            mu[n] = Fraction(int(row["numerator"]), int(row["denominator"]))
    assert sorted(mu.keys()) == list(range(101)), f"Expected n=0..100, got {len(mu)} rows"
    assert mu[0] == Fraction(1, 1)
    for n in range(1, 101):
        assert Fraction(0) < mu[n] < Fraction(1 << n), f"Moment range failed at n={n}"
    for n in range(1, 100):
        assert mu[n] * mu[n] < mu[n - 1] * mu[n + 1], f"Log-convexity failed at n={n}"
    return [mu[n] for n in range(101)]


def a24_q(p: Fraction) -> Fraction:
    return Fraction(48, 25) * (p + 22) / (p + 24)


def a24_iv(p_iv):
    return (iv.mpf(48) * (p_iv + iv.mpf(22))) / (iv.mpf(25) * (p_iv + iv.mpf(24)))


def main():
    t0 = time.time()
    print("=" * 84)
    print("MISSION C1: McCULLOUGH ZENODO INTEGRITY & 80-DPS CONTINUOUS (0, 200+] CERTIFICATION")
    print("=" * 84)

    integrity = verify_zenodo_integrity()
    print(f"[PASS] Verified all {integrity['extracted_sha256_count']}/22 SHA-256 hashes + "
          f"{integrity['archive_md5_count']}/4 archive MD5s.")
    print(f"       Citation: {integrity['creator']} (ORCID {integrity['orcid']}), "
          f"DOI {integrity['concept_doi']} (v. {integrity['version_doi']}), {integrity['license']}")

    mu_q = load_exact_moments()
    mu_iv = [frac_to_iv(m) for m in mu_q]
    print(f"[PASS] Loaded exact rational mu_0..mu_100 (verified 0 < mu_n < 2^n and strict log-convexity).")

    # Verify exact G = mu_1 / 24
    G_iv = mu_iv[1] / iv.mpf(24)
    print(f"       Exact G(Lambda_24) = mu_1/24 = {mp.nstr(mid_mpf(G_iv), 35)} (width={mp.nstr(hi_mpf(G_iv)-lo_mpf(G_iv), 4)})")

    # Ratios r_n = mu_{n+1} / mu_n = E_{2n+2} / E_{2n}, n = 0..99
    r_q = [mu_q[n + 1] / mu_q[n] for n in range(100)]
    r_iv = [mu_iv[n + 1] / mu_iv[n] for n in range(100)]
    Delta_iv = [iv.log(r) for r in r_iv]

    # Method A: Exact Q & 80-dps iv monotonicity certification on (0, 200]
    # For EVERY n in 0..99 and EVERY real p in [2n, 2n+2] (with (0, 2] for n=0):
    #   M_1sh(p) >= a_{24, 2n} - mu_{n+1} / mu_n.
    intervals_0_200 = []
    min_margin_0_200 = None
    min_margin_interval = None
    min_kappa_lb_2_200 = None

    # Also check pointwise M_1sh(2n) for n = 1..100 to verify monotonic shrinkage
    pt_margins_q = []
    for n in range(1, 101):
        m_pt = a24_q(Fraction(2 * n)) - r_q[n - 1]
        pt_margins_q.append(m_pt)
    # Check where pointwise M_1sh(2n) is strictly decreasing
    pt_strict_dec_all = all(pt_margins_q[i] > pt_margins_q[i + 1] for i in range(len(pt_margins_q) - 1))
    print(f"       Pointwise M_1sh(2n) strictly decreasing for all n=1..100? {pt_strict_dec_all}")
    print(f"       M_1sh(2)   = {float(pt_margins_q[0]):.12f}")
    print(f"       M_1sh(200) = {float(pt_margins_q[99]):.12f}")

    # Certify all 100 intervals covering (0, 200]
    for n in range(100):
        # Method A (exact Q + 80-dps iv)
        m_exact_q = a24_q(Fraction(2 * n)) - r_q[n]
        assert m_exact_q > 0, f"Method A failed in exact Q at n={n} ([{2*n}, {2*n+2}])"

        m_iv_a = a24_iv(iv.mpf(2 * n)) - r_iv[n]
        assert lo_mpf(m_iv_a) > 0, f"Method A failed in 80-dps iv at n={n}"
        # Cross-check enclosure
        assert lo_mpf(m_iv_a) <= mp.mpf(m_exact_q.numerator) / mp.mpf(m_exact_q.denominator) <= hi_mpf(m_iv_a)

        # Method B (piecewise-linear secant kink bound for n >= 2)
        m_iv_b_lo = lo_mpf(m_iv_a)
        if n >= 2:
            # On [2n, 2n+2], p = 2n + 2t, t in [0, 1].
            # Forward secant upper bound on log(E_p/E_{p-2}) is Delta_{n-1} + t*(Delta_n - Delta_{n-2})
            # Backward secant upper bound is Delta_n.
            # Kink t* = (Delta_n - Delta_{n-1}) / (Delta_n - Delta_{n-2}) in (0, 1).
            t_star = (Delta_iv[n] - Delta_iv[n - 1]) / (Delta_iv[n] - Delta_iv[n - 2])
            assert 0 < lo_mpf(t_star) and hi_mpf(t_star) < 1
            # For t in [0, t*]: a_{24, 2n+2t} >= a_{24, 2n} and log(E_p/E_{p-2}) <= Delta_n
            # (Even sharper: split [0, t*] into 2 halves or bound at t* gives Delta_n, same as Method A on [0, t*],
            # while on [t*, 1] we have a_{24, 2n + 2*t_star} - exp(Delta_n) > Method A!)
            # To make [0, t*] strictly tighter too, evaluate on M_sub=4 subintervals of [0, t*]
            best_left = None
            t_hi_s = hi_mpf(t_star)
            for j in range(4):
                tj0 = t_hi_s * mp.mpf(j) / mp.mpf(4)
                tj1 = t_hi_s * mp.mpf(j + 1) / mp.mpf(4)
                a_sub = a24_iv(iv.mpf(2 * n) + iv.mpf(2) * iv.mpf(tj0))
                log_ub = Delta_iv[n - 1] + iv.mpf(tj1) * (Delta_iv[n] - Delta_iv[n - 2])
                log_ub = iv.mpf((min(lo_mpf(log_ub), lo_mpf(Delta_iv[n])), min(hi_mpf(log_ub), hi_mpf(Delta_iv[n]))))
                m_sub = lo_mpf(a_sub - iv.exp(log_ub))
                best_left = m_sub if best_left is None else min(best_left, m_sub)
            m_right = lo_mpf(a24_iv(iv.mpf(2 * n) + iv.mpf(2) * iv.mpf(lo_mpf(t_star))) - iv.exp(Delta_iv[n]))
            m_iv_b_lo = min(best_left, m_right)
            assert m_iv_b_lo >= lo_mpf(m_iv_a) - mp.mpf("1e-70")

        # Lower bound on kappa_p(Lambda_24) on [2n, 2n+2] for n >= 1:
        # kappa_p >= (25*p*(24+p)/14352) * M_1sh(p) * E_{p-2}
        # Note E_{p-2} >= E_{2n-2} (wait: for n >= 1, ||x||^2 could be < 1 on part of V,
        # so E_q is NOT necessarily increasing near q=0! Check: E_0=1, E_2=1.578, and by log-convexity
        # with E_2 > E_0, f'(q) >= (log E_2 - log E_0)/2 > 0 for all q >= 2!
        # For q in [0, 2], backward secant from [2,4] gives E_q >= E_2 * (E_2/E_4) = E_2^2 / E_4 > 0.992!)
        if n >= 2:
            Epm2_lb = mu_iv[n - 1]  # since E_{2n-2} < E_{2n} => log-convexity implies E_q strictly increasing on [2n-2, inf)!
            assert hi_mpf(mu_iv[n - 2]) < lo_mpf(mu_iv[n - 1])
            pref_lb = iv.mpf(25 * (2 * n) * (24 + 2 * n)) / iv.mpf(14352)
            k_lb = lo_mpf(pref_lb * m_iv_a * Epm2_lb)
        elif n == 1:
            # For q = p-2 in [0, 2], backward secant from [2, 4] gives log E_q >= log E_2 - (1 - q/2)*Delta_1 >= log E_2 - Delta_1
            Epm2_lb = mu_iv[1] * mu_iv[1] / mu_iv[2]
            pref_lb = iv.mpf(25 * 2 * 26) / iv.mpf(14352)
            k_lb = lo_mpf(pref_lb * m_iv_a * Epm2_lb)
        else:
            k_lb = None  # on (0, 2], prefactor 25*p*(24+p)/14352 -> 0 as p -> 0+, while M_1sh(p) > 0.18194!

        if k_lb is not None:
            assert k_lb > 0
            if min_kappa_lb_2_200 is None or k_lb < min_kappa_lb_2_200:
                min_kappa_lb_2_200 = k_lb

        m_lo = lo_mpf(m_iv_a)
        if min_margin_0_200 is None or m_lo < min_margin_0_200:
            min_margin_0_200 = m_lo
            min_margin_interval = [2 * n, 2 * n + 2]

        if n in (0, 1, 2, 4, 9, 14, 20, 29, 49, 74, 98, 99):
            intervals_0_200.append({
                "n": n,
                "p_interval": [2 * n, 2 * n + 2],
                "M_1sh_lb_methodA_80dps": mp.nstr(m_lo, 20),
                "M_1sh_lb_methodB_kink_80dps": mp.nstr(m_iv_b_lo, 20),
                "r_n_mid": mp.nstr(mid_mpf(r_iv[n]), 20),
                "a24_2n_mid": mp.nstr(mid_mpf(a24_iv(iv.mpf(2 * n))), 20),
                "kappa_lb_80dps": mp.nstr(k_lb, 15) if k_lb is not None else "positive_all_p_gt_0",
            })

    print(f"[PASS] Certified M_1sh(p) > 0 for ALL CONTINUOUS REAL p in (0, 200] (100 intervals, 80-dps iv + exact Q)!")
    print(f"       Global minimum M_1sh lower bound on (0, 200]: {mp.nstr(min_margin_0_200, 18)} (on {min_margin_interval})")
    print(f"       Global minimum kappa_p lower bound on [2, 200]: {mp.nstr(min_kappa_lb_2_200, 15)}")

    # Extension past p = 200 using exact Cauchy-Schwarz on (2 - T) T^{k-1} dx >= 0 (uses ONLY mu_98, mu_99, mu_100 + R_cov^2=2!)
    delta_98_q = Fraction(2) - r_q[98]  # 2 - mu_99/mu_98
    delta_99_q = Fraction(2) - r_q[99]  # 2 - mu_100/mu_99
    assert delta_98_q > delta_99_q > 0
    # Step 1 (n=100, [200, 202]): exact CS using exact delta_98, delta_99
    delta_100_lb_q = (delta_99_q * delta_99_q / delta_98_q) * (r_q[98] / r_q[99])
    # Wait: check algebra!
    # (2 mu_99 - mu_100)^2 <= (2 mu_98 - mu_99)(2 mu_100 - mu_101)
    # => (mu_99 * delta_99)^2 <= (mu_98 * delta_98) * (mu_100 * delta_100)
    # => delta_100 >= (delta_99^2 / delta_98) * (mu_99 / mu_98) * (mu_99 / mu_100)
    #              = (delta_99^2 / delta_98) * (r_98 / r_99)!
    # Check: mu_99/mu_98 = r_98, mu_100/mu_99 = r_99 => mu_99^2 / (mu_98 * mu_100) = r_98 / r_99! EXACT!
    r100_ub_q = Fraction(2) - delta_100_lb_q
    m_200_202_q = a24_q(Fraction(200)) - r100_ub_q
    assert m_200_202_q > 0

    # Verify in 80-dps iv too:
    d98_iv = iv.mpf(2) - r_iv[98]
    d99_iv = iv.mpf(2) - r_iv[99]
    d100_lb_iv = (d99_iv * d99_iv / d98_iv) * (r_iv[98] / r_iv[99])
    r100_ub_iv = iv.mpf(2) - d100_lb_iv
    m_200_202_iv = a24_iv(iv.mpf(200)) - r100_ub_iv
    assert lo_mpf(m_200_202_iv) > 0
    print(f"[PASS] Certified M_1sh(p) > 0 on [200, 202] via 1-line Cauchy-Schwarz on (2-T)T^98:")
    print(f"       mu_101/mu_100 <= {mp.nstr(hi_mpf(r100_ub_iv), 18)}, M_1sh([200, 202]) >= {mp.nstr(lo_mpf(m_200_202_iv), 18)}")

    # Iterative Cauchy-Schwarz bootstrap past p = 202 using ONLY mu_98, mu_99, mu_100 + R_cov^2 = 2!
    # At step k >= 100 (for [2k+2, 2k+4], bounding delta_{k+1}):
    #   delta_{k+1} >= (delta_k^2 / (2 - delta_k)) * ((2 - delta_{k-1}) / delta_{k-1})
    # Since delta_j is non-increasing in j (as r_j is non-decreasing):
    #   delta_{k-1} <= delta_{99} (exact!)  =>  (2 - delta_{k-1}) / delta_{k-1} >= (2 - delta_{99}) / delta_{99} = r_99 / delta_99!
    # And x -> x^2 / (2 - x) is strictly increasing on (0, 2), so replacing delta_k by its certified lower bound d_lb
    # yields a 100% rigorous lower bound on delta_{k+1}!
    # EVEN TIGHTER: we know delta_k <= delta_{k-1}, so (2 - delta_{k-1}) / delta_{k-1} >= r_{99} / delta_{99} is always valid,
    # and we can stop as soon as a_{24, 2k+2} - (2 - d_{k+1, lb}) <= 0.
    factor_99_iv = r_iv[99] / d99_iv  # lower bound on (2 - delta_{k-1}) / delta_{k-1} for all k >= 100
    d_cur_lb = lo_mpf(d100_lb_iv)
    p_boot_max = 202
    boot_last_margin = lo_mpf(m_200_202_iv)
    boot_table = [{
        "p_interval": [200, 202],
        "r_ub_80dps": mp.nstr(hi_mpf(r100_ub_iv), 16),
        "M_1sh_lb_80dps": mp.nstr(lo_mpf(m_200_202_iv), 16),
    }]
    k = 100
    while True:
        k += 1  # certifies [2k, 2k+2] using delta_k_lb
        d_iv_c = iv.mpf(d_cur_lb)
        d_next_iv = (d_iv_c * d_iv_c / (iv.mpf(2) - d_iv_c)) * factor_99_iv
        d_next_lb = lo_mpf(d_next_iv)
        r_next_ub = hi_mpf(iv.mpf(2) - iv.mpf(d_next_lb))
        m_next_lb = lo_mpf(a24_iv(iv.mpf(2 * k)) - iv.mpf(r_next_ub))
        if m_next_lb <= 0:
            break
        d_cur_lb = d_next_lb
        p_boot_max = 2 * k + 2
        boot_last_margin = m_next_lb
        if (2 * k + 2) in (210, 220, 240, 260, 280, 300, 350, 400):
            boot_table.append({
                "p_interval": [2 * k, 2 * k + 2],
                "r_ub_80dps": mp.nstr(r_next_ub, 16),
                "M_1sh_lb_80dps": mp.nstr(m_next_lb, 16),
            })
        if k > 500:
            break
    boot_table.append({
        "p_interval": [p_boot_max - 2, p_boot_max],
        "r_ub_80dps": mp.nstr(hi_mpf(iv.mpf(2) - iv.mpf(d_cur_lb)), 16),
        "M_1sh_lb_80dps": mp.nstr(boot_last_margin, 16),
    })
    print(f"[PASS] Iterative Cauchy-Schwarz R_cov^2=2 bootstrap (using ONLY mu_0..mu_100!) certifies ALL real p in (0, {p_boot_max}]!")
    print(f"       Margin on [{p_boot_max-2}, {p_boot_max}]: M_1sh >= {mp.nstr(boot_last_margin, 15)}")

    # Deliberate Negative Controls (MUST FAIL CLOSED!)
    print("\nRunning deliberate negative controls:")
    # NC-1: Fake threshold a = 1.50 on (0, 2] and at p = 200
    nc1_p02 = lo_mpf(iv.mpf("1.50") - r_iv[0])
    nc1_p200 = lo_mpf(iv.mpf("1.50") - r_iv[99])
    assert nc1_p02 < 0 and nc1_p200 < 0
    print(f"  [PASS] NC-1: Artificial threshold a=1.50 fails closed: (0,2] lb={mp.nstr(nc1_p02, 8)}, [198,200] lb={mp.nstr(nc1_p200, 8)}")

    # NC-2: Monotonic shrinkage of M_1sh(2n) toward 0 (checking n=1..100 strictly decreasing)
    assert pt_strict_dec_all
    print(f"  [PASS] NC-2: M_1sh(2n) shrinks strictly monotonically across all n=1..100 "
          f"({float(pt_margins_q[0]):.6f} -> {float(pt_margins_q[99]):.6f})")

    # NC-3: Corrupting mu_100 upward by 5% fails both log-convexity / M_1sh check
    r99_corrupt = (mu_iv[100] * iv.mpf("1.05")) / mu_iv[99]
    nc3_margin = lo_mpf(a24_iv(iv.mpf(198)) - r99_corrupt)
    assert nc3_margin < 0
    print(f"  [PASS] NC-3: +5% corrupted mu_100 fails closed on [198,200]: M_1sh lb={mp.nstr(nc3_margin, 8)} < 0")

    # NC-4: Bootstrap MUST fail closed at the next interval [p_boot_max, p_boot_max+2]
    d_iv_fail = iv.mpf(d_cur_lb)
    d_fail_lb = lo_mpf((d_iv_fail * d_iv_fail / (iv.mpf(2) - d_iv_fail)) * factor_99_iv)
    nc4_fail = lo_mpf(a24_iv(iv.mpf(p_boot_max)) - (iv.mpf(2) - iv.mpf(d_fail_lb)))
    assert nc4_fail <= 0
    print(f"  [PASS] NC-4: Bootstrap fails closed at [{p_boot_max}, {p_boot_max+2}]: M_1sh lb={mp.nstr(nc4_fail, 8)} <= 0")

    receipt = {
        "mission": "C1",
        "dependency_tier": "Tier C (307-Hole-Census-Backed, Zero-MC; McCullough Prop. 4: |Co_0| + 21 stabilizer upper bounds g_0(P) <= g(P))",
        "precision_dps": 80,
        "zero_scipy": True,
        "zero_monte_carlo": True,
        "zenodo_integrity": integrity,
        "G_exact_80dps": mp.nstr(mid_mpf(G_iv), 50),
        "continuous_0_200": {
            "range": [0.0, 200.0],
            "num_intervals": 100,
            "certified_all_real_p": True,
            "min_M_1sh_lb_80dps": mp.nstr(min_margin_0_200, 25),
            "min_M_1sh_interval": min_margin_interval,
            "min_kappa_lb_on_2_200_80dps": mp.nstr(min_kappa_lb_2_200, 20),
            "M_1sh_on_0_2_lb_80dps": mp.nstr(lo_mpf(iv.mpf(44) / iv.mpf(25) - mu_iv[1]), 25),
            "pointwise_M_1sh_strictly_decreasing_1_to_100": pt_strict_dec_all,
            "selected_intervals": intervals_0_200,
        },
        "continuous_200_202_cauchy_schwarz": {
            "range": [200.0, 202.0],
            "certified_all_real_p": True,
            "mu101_over_mu100_ub_80dps": mp.nstr(hi_mpf(r100_ub_iv), 25),
            "M_1sh_lb_80dps": mp.nstr(lo_mpf(m_200_202_iv), 25),
        },
        "continuous_cauchy_schwarz_bootstrap_reach": {
            "range": [0.0, float(p_boot_max)],
            "certified_all_real_p": True,
            "last_interval_M_1sh_lb_80dps": mp.nstr(boot_last_margin, 20),
            "selected_bootstrap_intervals": boot_table,
        },
        "negative_controls": {
            "nc1_fake_a_1p50_0_2_lb": mp.nstr(nc1_p02, 12),
            "nc1_fake_a_1p50_198_200_lb": mp.nstr(nc1_p200, 12),
            "nc2_monotonic_shrinkage_1_to_100": pt_strict_dec_all,
            "nc3_corrupt_mu100_plus5pct_lb": mp.nstr(nc3_margin, 12),
            "nc4_bootstrap_stop_lb": mp.nstr(nc4_fail, 12),
            "all_passed": True,
        },
        "wall_seconds": round(time.time() - t0, 3),
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt: {OUT_RECEIPT} (wall={receipt['wall_seconds']}s)")


if __name__ == "__main__":
    main()
