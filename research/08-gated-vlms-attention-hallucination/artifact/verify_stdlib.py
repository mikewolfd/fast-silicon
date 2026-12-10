#!/usr/bin/env python3
"""Tier-1 Zero-Float Exact Rational & 50-Digit Decimal Verifier for Paper #8.

Invoke with:
    python3 -S -B artifact/verify_stdlib.py

Guarantees:
1. Pure Python standard library only (runs cleanly under `-S -B`).
2. AST self-audit verifying ZERO float literals and ZERO `float()` calls in this file.
3. Exact `fractions.Fraction` verification of:
   - Theorem 2 (Split-Conformal Risk Control with `+B/(n+1)` and left-continuous strict `<`
     under arbitrary score ties): 1,000 exact finite-sample permutation multisets (including
     all-tied, heavy-tie, adversarial-boundary-tie, and distinct-score cases), contrasted
     against BOTH negative controls:
       (a) non-strict `<=` with exact mathematical supremum over R (breaks left-continuity),
       (b) omitting `+B/(n+1)` finite-sample correction.
   - Theorem 1 (Sharp Softmax TV Envelope Phi(alpha, Delta_z) & Gated Output Perturbation):
     exact rational extreme-point Jensen split, exact sign-regime formulas f(x) and g(y),
     exact rational concavity and zero-derivative stationarity via rational square-root
     parameterization (a*c0 = r^2, b*c1 = s^2), exact boundary alpha=1 identity, and
     exact squared-L2 gated output perturbation bound using exact rational vectors.
4. String-initialized 50-digit `decimal.Decimal` (`Decimal.exp`, `Decimal.sqrt`, zero float
   literals) verification of the transcendental TV envelope Phi(alpha, Delta_z), exact
   2-point tightness, and small-alpha asymptotics across 500 (alpha, Delta_z) grid points.
"""

from __future__ import annotations

import argparse
import ast
from decimal import Decimal, getcontext
from fractions import Fraction
import json
from pathlib import Path
import random
import sys
from typing import Any


def ast_self_audit(source_path: Path) -> dict[str, Any]:
    """Verify this script contains zero float literals, zero float() calls, and no math import."""
    src = source_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(source_path))
    float_literals: list[int] = []
    float_calls: list[int] = []
    math_imports: list[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals.append(int(getattr(node, "lineno", -1)))
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "float":
                float_calls.append(int(getattr(node, "lineno", -1)))
            elif isinstance(fn, ast.Attribute) and fn.attr == "float":
                float_calls.append(int(getattr(node, "lineno", -1)))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    math_imports.append(int(getattr(node, "lineno", -1)))
        elif isinstance(node, ast.ImportFrom):
            if node.module == "math":
                math_imports.append(int(getattr(node, "lineno", -1)))

    passed = (len(float_literals) == 0) and (len(float_calls) == 0) and (len(math_imports) == 0)
    return {
        "n_float_literals": len(float_literals),
        "n_float_calls": len(float_calls),
        "n_math_imports": len(math_imports),
        "float_literal_lines": float_literals,
        "float_call_lines": float_calls,
        "math_import_lines": math_imports,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Theorem 2: Exact Rational Split-Conformal Risk Control under Arbitrary Ties
# ---------------------------------------------------------------------------


def _crc_lambda_left_cont(
    cal_scores: list[Fraction],
    cal_losses: list[Fraction],
    alpha: Fraction,
    bound_b: Fraction,
) -> tuple[str, Fraction | None]:
    """Exact supremum of {lam in R : (sum_{s_i < lam} l_i + B) / (n + 1) <= alpha}.

    Returns ("pos_inf", None), ("finite", lam), or ("neg_inf", None).
    Because sum_{s_i < lam} l_i is non-decreasing and left-continuous, the feasible set is
    closed on the right: its supremum is either +inf (if total + B <= (n+1)*alpha),
    -inf (if B > (n+1)*alpha), or the largest unique score u where sum_{s_i < u} l_i + B <= (n+1)*alpha.
    """
    m = len(cal_scores) + 1
    rhs = alpha * m
    total_loss = sum(cal_losses, Fraction(0))
    if total_loss + bound_b <= rhs:
        return ("pos_inf", None)
    if bound_b > rhs:
        return ("neg_inf", None)

    uniq_desc = sorted(set(cal_scores), reverse=True)
    for u in uniq_desc:
        s_lt = sum((l for s, l in zip(cal_scores, cal_losses) if s < u), Fraction(0))
        if s_lt + bound_b <= rhs:
            return ("finite", u)
    return ("neg_inf", None)


def _eval_loss_strict_lt(score: Fraction, loss: Fraction, lam: tuple[str, Fraction | None]) -> Fraction:
    kind, val = lam
    if kind == "pos_inf":
        return loss
    if kind == "neg_inf":
        return Fraction(0)
    assert val is not None
    return loss if score < val else Fraction(0)


def _crc_lambda_right_cont_sup(
    cal_scores: list[Fraction],
    cal_losses: list[Fraction],
    alpha: Fraction,
    bound_b: Fraction,
) -> tuple[str, Fraction | None]:
    """Negative control 1: exact mathematical supremum over R for non-strict `<=`.

    For l_lam^{<=}(x, y) = L(x, y) * I[S(x) <= lam], the empirical risk is right-continuous.
    Therefore the feasible set {lam in R : (sum_{s_i <= lam} l_i + B)/(n+1) <= alpha} is:
      - R (sup = +inf) if sum(all) + B <= (n+1)*alpha,
      - empty (sup = -inf) if B > (n+1)*alpha,
      - (-inf, u_first) where u_first is the SMALLEST unique score whose cumulative sum
        sum_{s_i <= u_first} l_i + B > (n+1)*alpha! Its exact supremum over R is u_first.
    """
    m = len(cal_scores) + 1
    rhs = alpha * m
    total_loss = sum(cal_losses, Fraction(0))
    if total_loss + bound_b <= rhs:
        return ("pos_inf", None)
    if bound_b > rhs:
        return ("neg_inf", None)

    uniq_asc = sorted(set(cal_scores))
    for u in uniq_asc:
        s_le = sum((l for s, l in zip(cal_scores, cal_losses) if s <= u), Fraction(0))
        if s_le + bound_b > rhs:
            return ("finite", u)
    return ("pos_inf", None)


def _eval_loss_nonstrict_le(score: Fraction, loss: Fraction, lam: tuple[str, Fraction | None]) -> Fraction:
    kind, val = lam
    if kind == "pos_inf":
        return loss
    if kind == "neg_inf":
        return Fraction(0)
    assert val is not None
    return loss if score <= val else Fraction(0)


def verify_theorem2_exact(seed: int = 20261209, n_multisets: int = 1000) -> dict[str, Any]:
    rng = random.Random(seed)
    valid_violations = 0
    neg_nonstrict_violations = 0
    neg_no_b_violations = 0
    all_tied_count = 0
    all_tied_valid_violations = 0
    all_tied_nonstrict_violations = 0
    worst_valid_excess = Fraction(-1000)
    worst_nonstrict_excess = Fraction(-1000)
    worst_no_b_excess = Fraction(-1000)

    for d in range(n_multisets):
        m = rng.randint(6, 28)  # m = n + 1
        bound_b = Fraction(rng.choice([1, 2, 5]), rng.choice([1, 2]))
        regime = d % 4

        if regime == 0:
            # All-tied distribution (every point shares identical score)
            all_tied_count += 1
            s0 = Fraction(rng.randint(-3, 3), rng.choice([1, 2, 3]))
            scores = [s0 for _ in range(m)]
            losses = [bound_b * Fraction(rng.randint(1, 10), 10) for _ in range(m)]
        elif regime == 1:
            # Heavy discrete ties (2-4 buckets) + continuous rational losses in [0, B]
            n_buckets = rng.randint(2, 4)
            buckets = [Fraction(k, 2) for k in range(n_buckets)]
            scores = [rng.choice(buckets) for _ in range(m)]
            losses = [bound_b * Fraction(rng.randint(0, 12), 12) for _ in range(m)]
        elif regime == 2:
            # Adversarial exact boundary ties: losses chosen so partial sums hit alpha exactly
            buckets = [Fraction(0), Fraction(1), Fraction(2)]
            scores = [rng.choice(buckets) for _ in range(m)]
            losses = [bound_b if rng.randint(0, 1) == 1 else Fraction(0) for _ in range(m)]
            if all(l == 0 for l in losses):
                losses[0] = bound_b
        else:
            # Distinct rational scores + mixed binary/rational losses
            scores = [Fraction(rng.randint(-1000, 1000), 100) for _ in range(m)]
            losses = [bound_b if rng.randint(0, 2) == 0 else Fraction(0) for _ in range(m)]

        # Target risk alpha in (B/(m), 0.75 * B) plus exact boundary points k*B/m
        if regime == 2:
            k_target = rng.randint(1, max(1, m // 2))
            alpha = bound_b * Fraction(k_target, m)
        else:
            alpha = bound_b * Fraction(rng.randint(1, 12), 20)

        valid_sum = Fraction(0)
        nonstrict_sum = Fraction(0)
        no_b_sum = Fraction(0)

        for test_i in range(m):
            cal_s = scores[:test_i] + scores[test_i + 1 :]
            cal_l = losses[:test_i] + losses[test_i + 1 :]
            s_test = scores[test_i]
            l_test = losses[test_i]

            lam_v = _crc_lambda_left_cont(cal_s, cal_l, alpha, bound_b)
            valid_sum += _eval_loss_strict_lt(s_test, l_test, lam_v)

            lam_ns = _crc_lambda_right_cont_sup(cal_s, cal_l, alpha, bound_b)
            nonstrict_sum += _eval_loss_nonstrict_le(s_test, l_test, lam_ns)

            lam_nb = _crc_lambda_left_cont(cal_s, cal_l, alpha, Fraction(0))
            no_b_sum += _eval_loss_strict_lt(s_test, l_test, lam_nb)

        risk_valid = valid_sum / m
        risk_ns = nonstrict_sum / m
        risk_nb = no_b_sum / m

        ex_v = risk_valid - alpha
        ex_ns = risk_ns - alpha
        ex_nb = risk_nb - alpha

        if ex_v > worst_valid_excess:
            worst_valid_excess = ex_v
        if ex_ns > worst_nonstrict_excess:
            worst_nonstrict_excess = ex_ns
        if ex_nb > worst_no_b_excess:
            worst_no_b_excess = ex_nb

        if risk_valid > alpha:
            valid_violations += 1
            if regime == 0:
                all_tied_valid_violations += 1
        if risk_ns > alpha:
            neg_nonstrict_violations += 1
            if regime == 0:
                all_tied_nonstrict_violations += 1
        if risk_nb > alpha:
            neg_no_b_violations += 1

    passed = (
        valid_violations == 0
        and worst_valid_excess <= Fraction(0)
        and neg_nonstrict_violations > 0
        and neg_no_b_violations > 0
        and all_tied_valid_violations == 0
        and all_tied_nonstrict_violations > 0
    )
    return {
        "n_multisets": n_multisets,
        "all_tied_multisets": all_tied_count,
        "valid_strict_lt_violations": valid_violations,
        "all_tied_valid_violations": all_tied_valid_violations,
        "worst_valid_excess_exact": str(worst_valid_excess),
        "worst_valid_excess_is_nonpositive": worst_valid_excess <= Fraction(0),
        "neg_ctrl_nonstrict_le_sup_violations": neg_nonstrict_violations,
        "all_tied_nonstrict_le_violations": all_tied_nonstrict_violations,
        "worst_nonstrict_excess_exact": str(worst_nonstrict_excess),
        "neg_ctrl_omit_B_correction_violations": neg_no_b_violations,
        "worst_omit_B_excess_exact": str(worst_no_b_excess),
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Theorem 1: Exact Rational Concavity, Extreme-Point Algebra & Gated Output
# ---------------------------------------------------------------------------


def _exact_tv_rational(p_vis: list[Fraction], p_nonvis: Fraction, c_vis: list[Fraction]) -> Fraction:
    """Exact 0.5 * L1 distance in Fraction arithmetic."""
    s_vis = sum((p * c for p, c in zip(p_vis, c_vis)), Fraction(0))
    z_prime = p_nonvis + s_vis
    l1 = p_nonvis * abs(Fraction(1) / z_prime - Fraction(1))
    for p, c in zip(p_vis, c_vis):
        l1 += p * abs(c / z_prime - Fraction(1))
    return l1 / 2


def verify_theorem1_exact_rational(seed: int = 20261209) -> dict[str, Any]:
    rng = random.Random(seed)

    # 1. Exact Jensen extreme-point reduction (Step 1) + exact sign-regime formulas (Step 2)
    n_jensen_trials = 300
    jensen_violations = 0
    formula_mismatches = 0
    concavity_violations = 0
    second_deriv_violations = 0

    for _ in range(n_jensen_trials):
        q_den = rng.randint(2, 9)
        p_num = rng.randint(q_den + 1, 4 * q_den)
        a = Fraction(p_num, q_den)
        b = Fraction(q_den, p_num)
        d = a - b

        k = rng.randint(2, 7)
        raw_w = [rng.randint(1, 20) for _ in range(k + 1)]
        tot_w = sum(raw_w)
        p_vis = [Fraction(w, tot_w) for w in raw_w[:k]]
        p_nonvis = Fraction(raw_w[k], tot_w)
        alpha = sum(p_vis, Fraction(0))
        c0 = p_nonvis + alpha * b
        c1 = p_nonvis + alpha * a

        # Interior multipliers c_j in (b, a)
        c_vis = [b + d * Fraction(rng.randint(0, 10), 10) for _ in range(k)]
        tv_orig = _exact_tv_rational(p_vis, p_nonvis, c_vis)

        # Split every interior coordinate into exact binary mass at {a, b} preserving S & Z'
        alpha_plus = Fraction(0)
        alpha_minus = Fraction(0)
        for p, c in zip(p_vis, c_vis):
            w_plus = p * (c - b) / d
            w_minus = p * (a - c) / d
            alpha_plus += w_plus
            alpha_minus += w_minus

        assert alpha_plus + alpha_minus == alpha
        s_orig = sum((p * c for p, c in zip(p_vis, c_vis)), Fraction(0))
        s_split = a * alpha_plus + b * alpha_minus
        assert s_orig == s_split

        tv_split = _exact_tv_rational([alpha_plus, alpha_minus], p_nonvis, [a, b])
        if tv_split < tv_orig:
            jensen_violations += 1

        # Exact sign-regime formula check
        if s_split >= alpha:
            f_val = (a * alpha_plus) / (c0 + d * alpha_plus) - alpha_plus
            if tv_split != f_val:
                formula_mismatches += 1
        else:
            g_val = alpha_minus * (Fraction(1) - b / (c1 - d * alpha_minus))
            if tv_split != g_val:
                formula_mismatches += 1

        # Exact strict concavity check for f on [0, alpha] and g on [0, alpha]
        u1 = Fraction(rng.randint(0, 4), 10) * alpha
        u2 = Fraction(rng.randint(6, 10), 10) * alpha
        theta = Fraction(rng.randint(1, 9), 10)
        um = theta * u1 + (Fraction(1) - theta) * u2

        def f_fn(x: Fraction) -> Fraction:
            return (a * x) / (c0 + d * x) - x

        def g_fn(y: Fraction) -> Fraction:
            return y * (Fraction(1) - b / (c1 - d * y))

        if f_fn(um) <= theta * f_fn(u1) + (Fraction(1) - theta) * f_fn(u2):
            concavity_violations += 1
        if g_fn(um) <= theta * g_fn(u1) + (Fraction(1) - theta) * g_fn(u2):
            concavity_violations += 1

        # Exact algebraic second derivatives
        f_pp = (-2 * a * c0 * d) / ((c0 + d * um) ** 3)
        g_pp = (-2 * b * c1 * d) / ((c1 - d * um) ** 3)
        if not (f_pp < 0 and g_pp < 0):
            second_deriv_violations += 1

    # 2. Exact rational stationary points via rational square-root parameterization
    #    For a = p/q > 1 and rational r with 1 < r^2 < a:
    #      alpha = (a - r^2)/(a - 1) => a*c0 = r^2 => sqrt(a*c0) = r in Q!
    #    For rational s with 1/a < s^2 < 1:
    #      alpha = (a*s^2 - 1)/(a - 1) => b*c1 = s^2 => sqrt(b*c1) = s in Q!
    n_stationary_checks = 0
    stationary_failures = 0
    for q_den in (1, 2, 3, 4):
        for p_num in range(q_den + 2, 4 * q_den + 2):
            a = Fraction(p_num, q_den)
            b = Fraction(q_den, p_num)
            d = a - b
            # Branch 1 exact rational stationary points
            for num_r in range(11, 25):
                r = Fraction(num_r, 10)
                if Fraction(1) < r * r < a:
                    alpha = (a - r * r) / (a - Fraction(1))
                    c0 = (Fraction(1) - alpha) + alpha * b
                    assert a * c0 == r * r
                    x_star = (r - c0) / d
                    # Exact first derivative f'(x) = a*c0 / (c0 + d*x)^2 - 1 == 0 at x_star
                    f_prime = (a * c0) / ((c0 + d * x_star) ** 2) - Fraction(1)
                    if f_prime != Fraction(0):
                        stationary_failures += 1
                    # Verify x_star beats nearby rational perturbations in [0, alpha]
                    x_clip = min(alpha, max(Fraction(0), x_star))
                    f_opt = (a * x_clip) / (c0 + d * x_clip) - x_clip
                    for frac_k in range(0, 11):
                        x_test = alpha * Fraction(frac_k, 10)
                        f_test = (a * x_test) / (c0 + d * x_test) - x_test
                        if f_test > f_opt:
                            stationary_failures += 1
                    n_stationary_checks += 1

            # Branch 2 exact rational stationary points
            for num_s in range(3, 10):
                s = Fraction(num_s, 10)
                if b < s * s < Fraction(1):
                    alpha = (a * s * s - Fraction(1)) / (a - Fraction(1))
                    c1 = (Fraction(1) - alpha) + alpha * a
                    assert b * c1 == s * s
                    y_star = (c1 - s) / d
                    g_prime = Fraction(1) - (b * c1) / ((c1 - d * y_star) ** 2)
                    if g_prime != Fraction(0):
                        stationary_failures += 1
                    y_clip = min(alpha, max(Fraction(0), y_star))
                    g_opt = y_clip * (Fraction(1) - b / (c1 - d * y_clip))
                    for frac_k in range(0, 11):
                        y_test = alpha * Fraction(frac_k, 10)
                        g_test = y_test * (Fraction(1) - b / (c1 - d * y_test))
                        if g_test > g_opt:
                            stationary_failures += 1
                    n_stationary_checks += 1

            # Boundary alpha = 1 identity: f(x1*) == g(y2*) == (a - 1)/(a + 1)
            x1_b = Fraction(1) / (a + Fraction(1))
            f_b = (a * x1_b) / (b + d * x1_b) - x1_b
            y2_b = a / (a + Fraction(1))
            g_b = y2_b * (Fraction(1) - b / (a - d * y2_b))
            tanh_rat = (a - Fraction(1)) / (a + Fraction(1))
            if not (f_b == tanh_rat and g_b == tanh_rat):
                stationary_failures += 1
            n_stationary_checks += 1

    # 3. Exact rational gated output perturbation bound (Step 3) via squared L2 norm
    #    Using exact Pythagorean-norm 3D vectors so ||v||_2, ||dv||_2 are exact Fractions!
    pyth_dirs: list[tuple[Fraction, Fraction, Fraction]] = [
        (Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)),
        (Fraction(2, 3), Fraction(-1, 3), Fraction(2, 3)),
        (Fraction(-2, 3), Fraction(2, 3), Fraction(1, 3)),
        (Fraction(2, 7), Fraction(3, 7), Fraction(6, 7)),
        (Fraction(-3, 7), Fraction(6, 7), Fraction(2, 7)),
        (Fraction(3, 5), Fraction(4, 5), Fraction(0)),
        (Fraction(0), Fraction(-3, 5), Fraction(4, 5)),
    ]
    n_gated_exact = 250
    gated_exact_violations = 0
    for _ in range(n_gated_exact):
        q_den = rng.randint(2, 6)
        p_num = rng.randint(q_den + 1, 3 * q_den)
        a = Fraction(p_num, q_den)
        b = Fraction(q_den, p_num)
        d = a - b

        n_vis = rng.randint(2, 5)
        n_txt = rng.randint(1, 4)
        n_tot = n_vis + n_txt
        raw_w = [rng.randint(1, 10) for _ in range(n_tot)]
        tot_w = sum(raw_w)
        p1 = [Fraction(w, tot_w) for w in raw_w]
        c_vis = [b + d * Fraction(rng.randint(0, 8), 8) for _ in range(n_vis)]
        c_all = c_vis + [Fraction(1) for _ in range(n_txt)]
        z_prime = sum((p * c for p, c in zip(p1, c_all)), Fraction(0))
        p2 = [(p * c) / z_prime for p, c in zip(p1, c_all)]

        # Construct v1, v2 with exact rational Euclidean norms
        v1: list[tuple[Fraction, Fraction, Fraction]] = []
        v2: list[tuple[Fraction, Fraction, Fraction]] = []
        m_v = Fraction(0)
        delta_v = Fraction(0)
        for j in range(n_tot):
            mag = Fraction(rng.randint(1, 6), 2)
            ux, uy, uz = rng.choice(pyth_dirs)
            vec1 = (mag * ux, mag * uy, mag * uz)
            v1.append(vec1)
            if mag > m_v:
                m_v = mag
            if j < n_vis:
                dmag = Fraction(rng.randint(0, 4), 4)
                dx, dy, dz = rng.choice(pyth_dirs)
                vec2 = (vec1[0] + dmag * dx, vec1[1] + dmag * dy, vec1[2] + dmag * dz)
                v2.append(vec2)
                if dmag > delta_v:
                    delta_v = dmag
                # Exact rational upper bound on ||vec2||_2 <= mag + dmag (triangle inequality)
                if mag + dmag > m_v:
                    m_v = mag + dmag
            else:
                v2.append(vec1)

        g_vec = tuple(Fraction(rng.randint(1, 9), 10) for _ in range(3))
        g_tilde = max(g_vec)

        y1 = [Fraction(0), Fraction(0), Fraction(0)]
        y2 = [Fraction(0), Fraction(0), Fraction(0)]
        for j in range(n_tot):
            for c_idx in range(3):
                y1[c_idx] += g_vec[c_idx] * p1[j] * v1[j][c_idx]
                y2[c_idx] += g_vec[c_idx] * p2[j] * v2[j][c_idx]

        diff_sq = sum(((y2[c_idx] - y1[c_idx]) ** 2 for c_idx in range(3)), Fraction(0))
        tv_exact = sum((abs(p2[j] - p1[j]) for j in range(n_tot)), Fraction(0)) / 2
        alpha2 = sum(p2[:n_vis], Fraction(0))
        rhs = g_tilde * (alpha2 * delta_v + 2 * m_v * tv_exact)
        if diff_sq > rhs * rhs:
            gated_exact_violations += 1

    passed = (
        jensen_violations == 0
        and formula_mismatches == 0
        and concavity_violations == 0
        and second_deriv_violations == 0
        and stationary_failures == 0
        and gated_exact_violations == 0
    )
    return {
        "n_jensen_and_concavity_trials": n_jensen_trials,
        "jensen_violations": jensen_violations,
        "sign_regime_formula_mismatches": formula_mismatches,
        "concavity_violations": concavity_violations,
        "second_derivative_violations": second_deriv_violations,
        "n_exact_rational_stationary_checks": n_stationary_checks,
        "stationary_failures": stationary_failures,
        "n_exact_rational_gated_output_trials": n_gated_exact,
        "gated_output_violations": gated_exact_violations,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Theorem 1: 50-Digit String-Initialized Decimal Transcendental Verification
# ---------------------------------------------------------------------------


def _phi_decimal(alpha: Decimal, delta_z: Decimal) -> Decimal:
    zero = Decimal("0")
    one = Decimal("1")
    if alpha <= zero or delta_z <= zero:
        return zero
    a = delta_z.exp()
    b = (-delta_z).exp()
    if alpha >= one:
        return (a - one) / (a + one)
    d = a - b

    c0 = (one - alpha) + alpha * b
    x_star = ((a * c0).sqrt() - c0) / d
    x1 = min(alpha, max(zero, x_star))
    f1 = (a * x1) / (c0 + d * x1) - x1

    c1 = (one - alpha) + alpha * a
    y_star = (c1 - (b * c1).sqrt()) / d
    y2 = min(alpha, max(zero, y_star))
    g2 = y2 * (one - b / (c1 - d * y2))
    return f1 if f1 >= g2 else g2


def _tv_two_point_decimal(x_plus: Decimal, x_minus: Decimal, nonvis: Decimal, a: Decimal, b: Decimal) -> Decimal:
    two = Decimal("2")
    z_p = nonvis + a * x_plus + b * x_minus
    l1 = (
        abs((a * x_plus) / z_p - x_plus)
        + abs((b * x_minus) / z_p - x_minus)
        + abs(nonvis / z_p - nonvis)
    )
    return l1 / two


def verify_theorem1_decimal_50digit(seed: int = 20261209) -> dict[str, Any]:
    getcontext().prec = 60  # 60 working digits -> >= 50-digit guaranteed accuracy
    rng = random.Random(seed)
    zero = Decimal("0")
    one = Decimal("1")
    tol = Decimal("1e-50")

    # 25 alpha grid points x 20 Delta_z grid points = 500 grid points (all string/int initialized!)
    alphas = [
        Decimal("0.0001"),
        Decimal("0.001"),
        Decimal("0.005"),
        Decimal("0.01"),
        Decimal("0.025"),
        Decimal("0.05"),
        Decimal("0.1"),
        Decimal("0.15"),
        Decimal("0.2"),
        Decimal("0.25"),
        Decimal("0.3"),
        Decimal("0.35"),
        Decimal("0.4"),
        Decimal("0.45"),
        Decimal("0.5"),
        Decimal("0.55"),
        Decimal("0.6"),
        Decimal("0.65"),
        Decimal("0.7"),
        Decimal("0.75"),
        Decimal("0.8"),
        Decimal("0.85"),
        Decimal("0.9"),
        Decimal("0.99"),
        Decimal("1"),
    ]
    delta_zs = [
        Decimal("0.001"),
        Decimal("0.01"),
        Decimal("0.05"),
        Decimal("0.1"),
        Decimal("0.2"),
        Decimal("0.35"),
        Decimal("0.5"),
        Decimal("0.75"),
        Decimal("1"),
        Decimal("1.25"),
        Decimal("1.5"),
        Decimal("1.75"),
        Decimal("2"),
        Decimal("2.5"),
        Decimal("3"),
        Decimal("3.5"),
        Decimal("4"),
        Decimal("4.5"),
        Decimal("5"),
        Decimal("6"),
    ]
    assert len(alphas) * len(delta_zs) == 500

    max_tightness_gap = zero
    max_perturbation_violation = Decimal("-1")
    n_grid_points = 0
    n_random_pert_checks = 0

    for alpha in alphas:
        nonvis = one - alpha
        for dz in delta_zs:
            n_grid_points += 1
            phi = _phi_decimal(alpha, dz)
            a = dz.exp()
            b = (-dz).exp()
            d = a - b

            if alpha == one:
                # Exact attainment at x1* = 1/(a+1)
                x1 = one / (a + one)
                tv_att = _tv_two_point_decimal(x1, one - x1, zero, a, b)
            else:
                c0 = nonvis + alpha * b
                x1 = min(alpha, max(zero, ((a * c0).sqrt() - c0) / d))
                tv1 = _tv_two_point_decimal(x1, alpha - x1, nonvis, a, b)

                c1 = nonvis + alpha * a
                y2 = min(alpha, max(zero, (c1 - (b * c1).sqrt()) / d))
                tv2 = _tv_two_point_decimal(alpha - y2, y2, nonvis, a, b)
                tv_att = tv1 if tv1 >= tv2 else tv2

            gap = abs(phi - tv_att)
            if gap > max_tightness_gap:
                max_tightness_gap = gap

            # Test 4 random interior multi-token Decimal perturbations per grid point (2,000 total)
            for _ in range(4):
                n_random_pert_checks += 1
                m_vis = 5
                ws = [Decimal(rng.randint(1, 100)) for _ in range(m_vis)]
                w_tot = sum(ws, zero)
                ps = [alpha * (w / w_tot) for w in ws]
                cs = [
                    (dz * Decimal(rng.randint(-1000, 1000)) / Decimal(1000)).exp()
                    for _ in range(m_vis)
                ]
                z_p = nonvis + sum((p * c for p, c in zip(ps, cs)), zero)
                l1 = abs(nonvis / z_p - nonvis) + sum(
                    (abs((p * c) / z_p - p) for p, c in zip(ps, cs)), zero
                )
                tv_rand = l1 / Decimal("2")
                viol = tv_rand - phi
                if viol > max_perturbation_violation:
                    max_perturbation_violation = viol

    # Small-alpha asymptotic check: Phi(alpha, dz) / (alpha * (e^dz - 1)) -> 1
    alpha_tiny = Decimal("1e-12")
    dz_test = Decimal("2")
    asymp_ratio = _phi_decimal(alpha_tiny, dz_test) / (alpha_tiny * (dz_test.exp() - one))
    asymp_err = abs(asymp_ratio - one)

    passed = (
        max_tightness_gap <= tol
        and max_perturbation_violation <= tol
        and asymp_err < Decimal("1e-10")
    )
    return {
        "working_precision_digits": 60,
        "verified_tolerance": str(tol),
        "n_grid_points": n_grid_points,
        "n_random_perturbation_checks": n_random_pert_checks,
        "max_tightness_gap": format(max_tightness_gap, "e"),
        "max_perturbation_violation": format(max_perturbation_violation, "e"),
        "small_alpha_asymptotic_error_at_1e_12": format(asymp_err, "e"),
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Theorem 2 Extension: Exact Rational SCRC-I-DKW Reduction & Negative Control
# ---------------------------------------------------------------------------


def verify_scrc_i_dkw_exact_rational(seed: int = 20261209, n_trials: int = 500) -> dict[str, Any]:
    """Exact Fraction verification of tightened SCRC-I-DKW (`alpha_eff = (alpha - B*delta) * xi_lcb`).

    Verifies:
      1. Across 500 exact rational probability distributions over calibration outcomes satisfying
         Split-CRC marginal risk <= alpha_eff, DKW failure mass P(G^c) <= delta, and coverage on
         A cap G at least xi_lcb = xi - eps, the unconditional abstain-0 expected selective risk
         satisfies E[1_A * SelRisk] <= alpha with ZERO violations.
      2. Negative control: omitting the `-B*delta` slack (`alpha_naive = alpha * xi_lcb`) violates
         E[1_A * SelRisk] > alpha on exact rational witnesses.
      3. Exact rational coverage gating `Fraction(n_acc, n) >= xi` on 200 finite-sample multisets
         preserves exact Split-CRC expectation without rounding drift.
    """
    rng = random.Random(seed + 101)
    tight_violations = 0
    neg_no_slack_violations = 0
    worst_tight_excess = Fraction(-1000)
    worst_no_slack_excess = Fraction(-1000)

    for _ in range(n_trials):
        bound_b = Fraction(rng.choice([1, 2, 5]), rng.choice([1, 2]))
        delta = Fraction(rng.randint(1, 3), 20)  # 0.05 .. 0.15
        # Ensure alpha > B * delta
        alpha_margin = Fraction(rng.randint(1, 10), 40) * bound_b
        alpha = bound_b * delta + alpha_margin
        xi = Fraction(rng.randint(5, 9), 10)
        eps = Fraction(rng.randint(1, 3), 20)
        xi_lcb = xi - eps
        assert xi_lcb > 0

        alpha_eff = (alpha - bound_b * delta) * xi_lcb
        alpha_naive = alpha * xi_lcb

        # Partition probability space into k_good outcomes in (A cap G) plus 1 bad outcome in (A cap G^c)
        # Worst-case adversary pushes p_bad = delta and loss on G^c = bound_b,
        # and allocates marginal loss budget across good states at minimum coverage c_g >= xi_lcb.
        p_bad = delta * Fraction(rng.randint(5, 10), 10)
        p_good_tot = Fraction(1) - p_bad
        k_good = rng.randint(2, 5)
        raw_w = [rng.randint(1, 10) for _ in range(k_good)]
        tot_w = sum(raw_w)
        weights = [p_good_tot * Fraction(w, tot_w) for w in raw_w]
        covs = [xi_lcb + (Fraction(1) - xi_lcb) * Fraction(rng.randint(0, 6), 10) for _ in range(k_good)]

        # Tightened controller: allocate exact budget alpha_eff across good states (capped by B * cov_g)
        rem = alpha_eff
        exp_sel_tight = p_bad * bound_b
        for w_g, c_g in zip(weights, covs):
            max_marg = bound_b * c_g
            m_g = min(max_marg, rem / w_g) if w_g > 0 else Fraction(0)
            rem -= w_g * m_g
            exp_sel_tight += w_g * (m_g / c_g)

        ex_t = exp_sel_tight - alpha
        if ex_t > worst_tight_excess:
            worst_tight_excess = ex_t
        if exp_sel_tight > alpha:
            tight_violations += 1

        # Negative control (omits -B*delta slack): allocate budget alpha_naive at worst-case c_g = xi_lcb
        rem_n = alpha_naive
        exp_sel_naive = delta * bound_b  # adversary sets p_bad = delta, loss = B on G^c
        for w_g in weights:
            m_g = min(bound_b * xi_lcb, rem_n / w_g) if w_g > 0 else Fraction(0)
            rem_n -= w_g * m_g
            exp_sel_naive += w_g * (m_g / xi_lcb)
        ex_n = exp_sel_naive - alpha
        if ex_n > worst_no_slack_excess:
            worst_no_slack_excess = ex_n
        if exp_sel_naive > alpha:
            neg_no_slack_violations += 1

    # Finite-sample exact rational coverage-gated Split-CRC check on 200 multisets
    n_gate_multisets = 200
    gate_marg_violations = 0
    for _ in range(n_gate_multisets):
        m = rng.randint(8, 22)
        n = m - 1
        bound_b = Fraction(1)
        alpha_eff = Fraction(rng.randint(2, 6), 20)
        xi = Fraction(rng.choice([3, 4]), 5)  # 3/5 or 4/5
        buckets = [Fraction(k, 3) for k in range(5)]
        scores = [rng.choice(buckets) for _ in range(m)]
        losses = [Fraction(rng.randint(0, 1)) for _ in range(m)]

        gated_sum = Fraction(0)
        for test_i in range(m):
            cal_s = scores[:test_i] + scores[test_i + 1 :]
            cal_l = losses[:test_i] + losses[test_i + 1 :]
            lam = _crc_lambda_left_cont(cal_s, cal_l, alpha_eff, bound_b)
            kind, u = lam
            if kind == "pos_inf":
                n_acc = n
            elif kind == "neg_inf":
                n_acc = 0
            else:
                assert u is not None
                n_acc = sum(1 for sv in cal_s if sv < u)
            # Exact rational coverage gate: abstain -> 0 loss if n_acc / n < xi
            if Fraction(n_acc, n) < xi:
                lam_gated: tuple[str, Fraction | None] = ("neg_inf", None)
            else:
                lam_gated = lam
            gated_sum += _eval_loss_strict_lt(scores[test_i], losses[test_i], lam_gated)
        if gated_sum / m > alpha_eff:
            gate_marg_violations += 1

    passed = (
        tight_violations == 0
        and worst_tight_excess <= Fraction(0)
        and neg_no_slack_violations > 0
        and gate_marg_violations == 0
    )
    return {
        "n_reduction_trials": n_trials,
        "tightened_scrc_i_dkw_violations": tight_violations,
        "worst_tightened_excess_exact": str(worst_tight_excess),
        "neg_ctrl_omit_b_delta_slack_violations": neg_no_slack_violations,
        "worst_no_slack_excess_exact": str(worst_no_slack_excess),
        "n_exact_coverage_gate_multisets": n_gate_multisets,
        "coverage_gate_marginal_violations": gate_marg_violations,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Exact Rational Sun & Xu (2014) DeLong Variance Parity & se==0 Guard
# ---------------------------------------------------------------------------


def _comb_int(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    num = 1
    den = 1
    for i in range(1, k + 1):
        num *= n - k + i
        den *= i
    return num // den


def _midranks_exact(xs: list[Fraction]) -> list[Fraction]:
    n = len(xs)
    order = sorted(range(n), key=lambda idx: xs[idx])
    ranks: list[Fraction] = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[order[j]] == xs[order[i]]:
            j += 1
        avg_r = Fraction(i + j + 1, 2)  # exact 1-indexed average rank
        for t in range(i, j):
            ranks[order[t]] = avg_r
        i = j
    return ranks


def _delong_sun_xu_exact(
    pos: list[Fraction], neg: list[Fraction]
) -> tuple[Fraction, list[Fraction], list[Fraction], Fraction]:
    m = len(pos)
    n = len(neg)
    tx = _midranks_exact(pos)
    ty = _midranks_exact(neg)
    tz = _midranks_exact(pos + neg)
    v10 = [(tz[i] - tx[i]) / Fraction(n) for i in range(m)]
    v01 = [Fraction(1) - (tz[m + j] - ty[j]) / Fraction(m) for j in range(n)]
    auc = sum(v10, Fraction(0)) / Fraction(m)
    s10 = sum(((v - auc) ** 2 for v in v10), Fraction(0)) / Fraction(m - 1)
    s01 = sum(((v - auc) ** 2 for v in v01), Fraction(0)) / Fraction(n - 1)
    var = s10 / Fraction(m) + s01 / Fraction(n)
    return auc, v10, v01, var


def _delong_bruteforce_exact(
    pos: list[Fraction], neg: list[Fraction]
) -> tuple[Fraction, list[Fraction], list[Fraction], Fraction]:
    m = len(pos)
    n = len(neg)
    v10: list[Fraction] = []
    for x in pos:
        s = Fraction(0)
        for y in neg:
            if x > y:
                s += Fraction(1)
            elif x == y:
                s += Fraction(1, 2)
        v10.append(s / Fraction(n))
    v01: list[Fraction] = []
    for y in neg:
        s = Fraction(0)
        for x in pos:
            if x > y:
                s += Fraction(1)
            elif x == y:
                s += Fraction(1, 2)
        v01.append(s / Fraction(m))
    auc = sum(v10, Fraction(0)) / Fraction(m)
    s10 = sum(((v - auc) ** 2 for v in v10), Fraction(0)) / Fraction(m - 1)
    s01 = sum(((v - auc) ** 2 for v in v01), Fraction(0)) / Fraction(n - 1)
    var = s10 / Fraction(m) + s01 / Fraction(n)
    return auc, v10, v01, var


def verify_delong_exact_rational(seed: int = 20261209, n_trials: int = 100) -> dict[str, Any]:
    """Exact Fraction parity check: Sun & Xu (2014) fast DeLong vs O(mn) brute-force + se==0 guard."""
    rng = random.Random(seed + 202)
    auroc_mismatches = 0
    placement_mismatches = 0
    var_mismatches = 0
    paired_var_mismatches = 0
    perfect_sep_checks = 0
    perfect_sep_p_failures = 0

    for t in range(n_trials):
        m = rng.randint(4, 14)
        n = rng.randint(4, 14)
        regime = t % 4
        if regime == 0:
            # Heavy discrete ties
            pos_a = [Fraction(rng.randint(0, 3), 2) for _ in range(m)]
            neg_a = [Fraction(rng.randint(0, 3), 2) for _ in range(n)]
            pos_b = [Fraction(rng.randint(0, 3), 2) for _ in range(m)]
            neg_b = [Fraction(rng.randint(0, 3), 2) for _ in range(n)]
        elif regime == 1:
            # All-tied scores (var == 0, auc == 1/2)
            pos_a = [Fraction(7, 4) for _ in range(m)]
            neg_a = [Fraction(7, 4) for _ in range(n)]
            pos_b = [Fraction(rng.randint(-5, 5), 3) for _ in range(m)]
            neg_b = [Fraction(rng.randint(-5, 5), 3) for _ in range(n)]
        elif regime == 2:
            # Perfect separation (var == 0, auc == 1) -> tests exact Mann-Whitney minimum p-value
            pos_a = [Fraction(10 + rng.randint(0, 5), 1) for _ in range(m)]
            neg_a = [Fraction(rng.randint(-5, 5), 1) for _ in range(n)]
            pos_b = [Fraction(rng.randint(-5, 5), 1) for _ in range(m)]
            neg_b = [Fraction(10 + rng.randint(0, 5), 1) for _ in range(n)]
        else:
            # General rational scores with partial ties
            pos_a = [Fraction(rng.randint(-20, 20), 7) for _ in range(m)]
            neg_a = [Fraction(rng.randint(-20, 20), 7) for _ in range(n)]
            pos_b = [Fraction(rng.randint(-20, 20), 7) for _ in range(m)]
            neg_b = [Fraction(rng.randint(-20, 20), 7) for _ in range(n)]

        fa_auc, fa_v10, fa_v01, fa_var = _delong_sun_xu_exact(pos_a, neg_a)
        ba_auc, ba_v10, ba_v01, ba_var = _delong_bruteforce_exact(pos_a, neg_a)
        fb_auc, fb_v10, fb_v01, _ = _delong_sun_xu_exact(pos_b, neg_b)
        bb_auc, bb_v10, bb_v01, _ = _delong_bruteforce_exact(pos_b, neg_b)

        if fa_auc != ba_auc or fb_auc != bb_auc:
            auroc_mismatches += 1
        if fa_v10 != ba_v10 or fa_v01 != ba_v01 or fb_v10 != bb_v10 or fb_v01 != bb_v01:
            placement_mismatches += 1
        if fa_var != ba_var:
            var_mismatches += 1

        # Exact paired difference variance
        fd10 = [(fa_v10[i] - fa_auc) - (fb_v10[i] - fb_auc) for i in range(m)]
        fd01 = [(fa_v01[j] - fa_auc) - (fb_v01[j] - fb_auc) for j in range(n)]
        f_vdiff = sum((x * x for x in fd10), Fraction(0)) / Fraction((m - 1) * m) + sum(
            (x * x for x in fd01), Fraction(0)
        ) / Fraction((n - 1) * n)

        bd10 = [(ba_v10[i] - ba_auc) - (bb_v10[i] - bb_auc) for i in range(m)]
        bd01 = [(ba_v01[j] - ba_auc) - (bb_v01[j] - bb_auc) for j in range(n)]
        b_vdiff = sum((x * x for x in bd10), Fraction(0)) / Fraction((m - 1) * m) + sum(
            (x * x for x in bd01), Fraction(0)
        ) / Fraction((n - 1) * n)

        if f_vdiff != b_vdiff:
            paired_var_mismatches += 1

        if regime == 2:
            perfect_sep_checks += 1
            p_min = min(Fraction(1), Fraction(2, _comb_int(m + n, m)))
            if not (fa_auc == Fraction(1) and fa_var == Fraction(0) and p_min > Fraction(0) and p_min <= Fraction(1)):
                perfect_sep_p_failures += 1

    passed = (
        auroc_mismatches == 0
        and placement_mismatches == 0
        and var_mismatches == 0
        and paired_var_mismatches == 0
        and perfect_sep_checks > 0
        and perfect_sep_p_failures == 0
    )
    return {
        "n_trials": n_trials,
        "auroc_mismatches": auroc_mismatches,
        "placement_mismatches": placement_mismatches,
        "variance_mismatches": var_mismatches,
        "paired_variance_mismatches": paired_var_mismatches,
        "perfect_separation_se0_checks": perfect_sep_checks,
        "perfect_separation_p_failures": perfect_sep_p_failures,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-1 zero-float stdlib verifier for Paper #8 theorems and statistical identities."
    )
    parser.add_argument(
        "--check",
        "--no-write",
        dest="check_only",
        action="store_true",
        help="Read-only audit: verify parity against committed receipt without modifying disk.",
    )
    args = parser.parse_args()

    this_file = Path(__file__).resolve()
    audit = ast_self_audit(this_file)
    assert audit["passed"], f"AST zero-float audit failed: {audit}"

    t2 = verify_theorem2_exact(seed=20261209, n_multisets=1000)
    scrc = verify_scrc_i_dkw_exact_rational(seed=20261209, n_trials=500)
    delong = verify_delong_exact_rational(seed=20261209, n_trials=100)
    t1_rat = verify_theorem1_exact_rational(seed=20261209)
    t1_dec = verify_theorem1_decimal_50digit(seed=20261209)

    receipt = {
        "verifier": "verify_stdlib.py",
        "zero_float_ast_audit": audit,
        "theorem1_exact_rational": t1_rat,
        "theorem1_decimal_50digit": t1_dec,
        "theorem2_exact_rational_crc": t2,
        "scrc_i_dkw_exact_rational": scrc,
        "delong_exact_rational_parity": delong,
        "all_passed": bool(
            audit["passed"]
            and t1_rat["passed"]
            and t1_dec["passed"]
            and t2["passed"]
            and scrc["passed"]
            and delong["passed"]
        ),
    }

    receipts_dir = this_file.parent / "receipts"
    out_path = receipts_dir / "verify_stdlib_receipt.json"
    assert receipt["all_passed"], "Tier-1 stdlib math verification failed!"
    if args.check_only:
        if not out_path.is_file():
            sys.stderr.write(f"[FAIL] Missing committed receipt: {out_path}\n")
            sys.exit(1)
        committed = json.loads(out_path.read_text(encoding="utf-8"))
        if committed != receipt:
            sys.stderr.write("[FAIL] verify_stdlib_receipt.json drifted from recomputed receipt!\n")
            sys.exit(1)
        print(json.dumps(receipt, indent=2))
        print("[PASS] --check verified exact parity with committed verify_stdlib_receipt.json (read-only).")
        return

    receipts_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
