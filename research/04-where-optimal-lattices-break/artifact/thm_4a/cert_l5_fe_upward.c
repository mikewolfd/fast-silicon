/*
 * cert_l5_fe_upward.c — Independent Hardware-Directed-Rounding IEEE-754 FE_UPWARD Certifier
 * for Theorem 4A (32D NSM Upper Bounds on L_5 (Gold x^3) and L_5^(x^5) (NS x^5)).
 *
 * Compile (strict IEEE-754 constrained floating point, ZERO fast-math, ZERO FMA contraction):
 *   clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off \
 *         cert_l5_fe_upward.c -lm -o cert_l5_fe_upward
 *
 * Rigor Guarantees:
 *   1. Mandatory runtime hardware FPCR self-test verifying FE_UPWARD & FE_DOWNWARD on
 *      scalar (+, -, *, /, fma) AND AArch64 NEON float64x2_t (vaddq_f64, vmulq_f64).
 *   2. ZERO trust in libm transcendental rounding:
 *      - pi self-certified in C via Machin's formula 16*atan(1/5) - 4*atan(1/239) with exact tail.
 *      - SCALE_L5 = 2^(-43/16) self-certified in C via 4 squarings enclosing exact ldexp(1.0, -43).
 *      - sqrt self-certified via AM-GM upper bound (1/2)*(y + a/y) >= sqrt(a) and a/u <= sqrt(a).
 *      - F^(1/32) computed via 5 nested self-certified AM-GM lower square roots (ZERO pow/log/exp).
 *      - Cap integrals int_0^{acos(c)} sin^{2K}(theta) dtheta computed via strictly-positive
 *        hypergeometric series + exact geometric tail (c > 0.6) and strictly-positive arcsin
 *        series + Wallis recurrence (c <= 0.6), verified continuous at c = 0.6.
 *   3. Dual-engine certification & diagnostic transparency:
 *      - Engine 1 (f64_iv): Pure 53-bit IEEE-754 double FE_UPWARD intervals across the full
 *        harmonic ladder (deg 0, 4, 6, 8, 10, 12) to measure exact 53-bit cancellation threshold.
 *      - Engine 2 (dd_iv):  105-bit hardware-directed-rounding double-double intervals strictly
 *        under FE_UPWARD (proven via Sterbenz's Lemma on FastTwoSumUp + IEEE-754 fma TwoProdUp)
 *        certifying BOTH Compact (dim=335, 357) and Fine ALL-13-harmonic (dim=531) grids on
 *        BOTH L_5 and L_5^(x^5) with zero MC, zero uncertified quadrature, zero shell truncation!
 */

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#pragma STDC FENV_ACCESS ON

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * 1. Hardware FPCR Directed-Rounding Control & Mandatory Self-Tests
 * ============================================================================ */

static inline double barrier_d(double x) {
    __asm__ volatile("" : "+w"(x));
    return x;
}

static inline void set_round_up(void) {
    fesetround(FE_UPWARD);
    __asm__ volatile("" ::: "memory");
}

static inline void set_round_dn(void) {
    fesetround(FE_DOWNWARD);
    __asm__ volatile("" ::: "memory");
}

static inline void set_round_near(void) {
    fesetround(FE_TONEAREST);
    __asm__ volatile("" ::: "memory");
}

static int verify_round_up_active(void) {
    double u   = barrier_d(1.0) + barrier_d(1e-17);
    double un  = barrier_d(-1.0) + barrier_d(-1e-17);
    double f1  = fma(barrier_d(1.0), barrier_d(1.0), barrier_d(1e-30));
    double f2  = fma(barrier_d(-1.0), barrier_d(1.0), barrier_d(-1e-30));
    int ok = (fegetround() == FE_UPWARD)
          && (u > 1.0) && (un == -1.0)
          && (f1 > 1.0) && (f2 == -1.0);
#if defined(__aarch64__)
    double va_arr[2] = {barrier_d(1.0), barrier_d(-1.0)};
    double vb_arr[2] = {barrier_d(1e-17), barrier_d(-1e-17)};
    float64x2_t vr = vaddq_f64(vld1q_f64(va_arr), vld1q_f64(vb_arr));
    double vo[2];
    vst1q_f64(vo, vr);
    ok = ok && (vo[0] > 1.0) && (vo[1] == -1.0);
    double ma[2] = {barrier_d(1.0 + 2.220446049250313e-16), barrier_d(-(1.0 + 2.220446049250313e-16))};
    double mb[2] = {barrier_d(1.0 + 2.220446049250313e-16), barrier_d(1.0 + 2.220446049250313e-16)};
    float64x2_t vm = vmulq_f64(vld1q_f64(ma), vld1q_f64(mb));
    double vmo[2];
    vst1q_f64(vmo, vm);
    ok = ok && (vmo[0] > -vmo[1]);
#endif
    return ok;
}

static int verify_round_dn_active(void) {
    double d   = barrier_d(1.0) + barrier_d(1e-17);
    double dn  = barrier_d(-1.0) + barrier_d(-1e-17);
    double f1  = fma(barrier_d(1.0), barrier_d(1.0), barrier_d(1e-30));
    double f2  = fma(barrier_d(-1.0), barrier_d(1.0), barrier_d(-1e-30));
    int ok = (fegetround() == FE_DOWNWARD)
          && (d == 1.0) && (dn < -1.0)
          && (f1 == 1.0) && (f2 < -1.0);
#if defined(__aarch64__)
    double va_arr[2] = {barrier_d(1.0), barrier_d(-1.0)};
    double vb_arr[2] = {barrier_d(1e-17), barrier_d(-1e-17)};
    float64x2_t vr = vaddq_f64(vld1q_f64(va_arr), vld1q_f64(vb_arr));
    double vo[2];
    vst1q_f64(vo, vr);
    ok = ok && (vo[0] == 1.0) && (vo[1] < -1.0);
#endif
    return ok;
}

/* All primitives below ASSUME FE_UPWARD is active! */
static inline double up_add(double a, double b) { return a + b; }
static inline double dn_add(double a, double b) { return -((-a) + (-b)); }
static inline double up_sub(double a, double b) { return a - b; }
static inline double dn_sub(double a, double b) { return -(b - a); }
static inline double up_mul(double a, double b) { return a * b; }
static inline double dn_mul(double a, double b) { return -((-a) * b); }
static inline double up_div(double a, double b) { return a / b; }
static inline double dn_div(double a, double b) { return -((-a) / b); }

/* ============================================================================
 * 2. Engine 1: 53-bit IEEE-754 double FE_UPWARD Interval Arithmetic (iv_t)
 * ============================================================================ */

typedef struct { double lo, hi; } iv_t;

static inline iv_t iv_mk(double lo, double hi) { iv_t r = {lo, hi}; return r; }
static inline iv_t iv_pt(double x) { iv_t r = {x, x}; return r; }
static inline iv_t iv_neg(iv_t x) { iv_t r = {-x.hi, -x.lo}; return r; }
static inline iv_t iv_add(iv_t a, iv_t b) { return iv_mk(dn_add(a.lo, b.lo), up_add(a.hi, b.hi)); }
static inline iv_t iv_sub(iv_t a, iv_t b) { return iv_mk(dn_sub(a.lo, b.hi), up_sub(a.hi, b.lo)); }

static inline iv_t iv_mul(iv_t a, iv_t b) {
    if (a.lo >= 0.0 && b.lo >= 0.0) return iv_mk(dn_mul(a.lo, b.lo), up_mul(a.hi, b.hi));
    double l1 = dn_mul(a.lo, b.lo), l2 = dn_mul(a.lo, b.hi), l3 = dn_mul(a.hi, b.lo), l4 = dn_mul(a.hi, b.hi);
    double lo = l1; if (l2 < lo) lo = l2; if (l3 < lo) lo = l3; if (l4 < lo) lo = l4;
    double u1 = up_mul(a.lo, b.lo), u2 = up_mul(a.lo, b.hi), u3 = up_mul(a.hi, b.lo), u4 = up_mul(a.hi, b.hi);
    double hi = u1; if (u2 > hi) hi = u2; if (u3 > hi) hi = u3; if (u4 > hi) hi = u4;
    return iv_mk(lo, hi);
}

static inline iv_t iv_div_pos(iv_t a, iv_t b) {
    /* Assumes b.lo > 0 */
    double lo = (a.lo >= 0.0) ? dn_div(a.lo, b.hi) : dn_div(a.lo, b.lo);
    double hi = (a.hi >= 0.0) ? up_div(a.hi, b.lo) : up_div(a.hi, b.hi);
    return iv_mk(lo, hi);
}

static inline double f64_sqrt_up(double a) {
    if (a <= 0.0) return 0.0;
    double y = sqrt(a); /* untrusted positive hint only! */
    if (!(y > 0.0)) y = 1.0;
    /* AM-GM proof: 0.5*(y + a/y) >= sqrt(a) unconditionally for ALL y > 0! */
    double q = up_div(a, y);
    double u = 0.5 * up_add(y, q);
    /* Second pass guarantees tight 1-ulp bound even if hint was rough */
    return 0.5 * up_add(u, up_div(a, u));
}

static inline double f64_sqrt_dn(double a) {
    if (a <= 0.0) return 0.0;
    double u = f64_sqrt_up(a);
    return dn_div(a, u);
}

static inline iv_t iv_sqrt(iv_t x) {
    double lo = (x.lo <= 0.0) ? 0.0 : f64_sqrt_dn(x.lo);
    double hi = (x.hi <= 0.0) ? 0.0 : f64_sqrt_up(x.hi);
    return iv_mk(lo, hi);
}

/* ============================================================================
 * 3. Engine 2: 105-bit Hardware FE_UPWARD Double-Double Intervals (dd_iv_t)
 *    Soundness: EVERY primitive is a proven chain of inequalities under FE_UPWARD!
 * ============================================================================ */

typedef struct { double hi, lo; } dd_t;
typedef struct { dd_t lo, hi; } dd_iv_t;

static inline dd_t dd_mk(double hi, double lo) { dd_t r = {hi, lo}; return r; }
static inline dd_t dd_d(double x) { dd_t r = {x, 0.0}; return r; }
static inline dd_t dd_neg(dd_t x) { dd_t r = {-x.hi, -x.lo}; return r; }

/* Exact Sterbenz FastTwoSum under FE_UPWARD (requires |a| >= |b|):
 *   s = RN_up(a + b) => t = s - a is EXACT in IEEE-754 (Sterbenz Lemma, all 4 sign cases)
 *   => e = RN_up(b - t) >= b - t = (a + b) - s  =>  s + e >= a + b EXACTLY in R! */
static inline dd_t quick_two_sum_up(double a, double b) {
    double s = a + b;
    double t = s - a;
    double e = b - t;
    return dd_mk(s, e);
}

static inline dd_t two_sum_up(double a, double b) {
    return (fabs(a) >= fabs(b)) ? quick_two_sum_up(a, b) : quick_two_sum_up(b, a);
}

/* Exact FMA TwoProd under FE_UPWARD:
 *   p = RN_up(a * b), e = RN_up(fma(a, b, -p)) >= a*b - p  =>  p + e >= a * b EXACTLY in R! */
static inline dd_t two_prod_up(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return dd_mk(p, e);
}

static inline dd_t dd_add_up(dd_t a, dd_t b) {
    dd_t s = two_sum_up(a.hi, b.hi);
    dd_t t = two_sum_up(a.lo, b.lo);
    double c = s.lo + t.hi;
    dd_t v = two_sum_up(s.hi, c);
    double w = v.lo + t.lo;
    return two_sum_up(v.hi, w);
}

static inline dd_t dd_add_dn(dd_t a, dd_t b) {
    return dd_neg(dd_add_up(dd_neg(a), dd_neg(b)));
}

static inline dd_t dd_sub_up(dd_t a, dd_t b) { return dd_add_up(a, dd_neg(b)); }
static inline dd_t dd_sub_dn(dd_t a, dd_t b) { return dd_add_dn(a, dd_neg(b)); }

static inline dd_t dd_mul_up(dd_t a, dd_t b) {
    dd_t p = two_prod_up(a.hi, b.hi);
    double c = (a.hi * b.lo + a.lo * b.hi) + a.lo * b.lo;
    double d = p.lo + c;
    return two_sum_up(p.hi, d);
}

static inline dd_t dd_mul_dn(dd_t a, dd_t b) {
    return dd_neg(dd_mul_up(dd_neg(a), b));
}

static inline double dd_to_d_up(dd_t x) { return up_add(x.hi, x.lo); }
static inline double dd_to_d_dn(dd_t x) { return dn_add(x.hi, x.lo); }

/* Provably sound min_dn(a, b) <= min(val(a), val(b)) and max_up(a, b) >= max(val(a), val(b)) */
static inline dd_t dd_min_dn(dd_t a, dd_t b) {
    dd_t dab = dd_sub_up(a, b); /* >= a - b */
    if (dd_to_d_up(dab) <= 0.0) return a;
    dd_t dba = dd_sub_up(b, a); /* >= b - a */
    if (dd_to_d_up(dba) <= 0.0) return b;
    /* Tie within ~1e-31: a - dab <= a - max(0, a - b) = min(a, b) provably! */
    return dd_sub_dn(a, dab);
}

static inline dd_t dd_max_up(dd_t a, dd_t b) {
    return dd_neg(dd_min_dn(dd_neg(a), dd_neg(b)));
}

/* Provably sound 104-bit division for b > 0: q1 + q2 >= a / b! */
static inline dd_t dd_div_pos_up(dd_t a, dd_t b) {
    double b_lo = dd_to_d_dn(b);
    double b_hi = dd_to_d_up(b);
    if (!(b_lo > 0.0)) { fprintf(stderr, "FATAL: dd_div_pos_up non-positive divisor\n"); exit(2); }
    double q1 = a.hi / b.hi; /* untrusted candidate leading limb */
    dd_t q1b_dn = dd_mul_dn(dd_d(q1), b);       /* <= q1 * b */
    dd_t r_up   = dd_sub_up(a, q1b_dn);         /* >= a - q1 * b */
    double r_d  = dd_to_d_up(r_up);             /* >= a - q1 * b */
    double q2   = (r_d >= 0.0) ? up_div(r_d, b_lo) : up_div(r_d, b_hi); /* >= (a - q1*b)/b */
    return two_sum_up(q1, q2);
}

static inline dd_t dd_div_pos_dn(dd_t a, dd_t b) {
    return dd_neg(dd_div_pos_up(dd_neg(a), b));
}

/* Provably sound 104-bit AM-GM sqrt (ZERO trust in libm sqrt!):
 *   For ANY positive y > 0: 0.5 * (y + a/y) >= sqrt(a) identically!
 *   And a / sqrt_up(a) <= sqrt(a) identically! */
static inline dd_t dd_sqrt_up(dd_t a) {
    double a_hi_d = dd_to_d_up(a);
    if (a_hi_d <= 0.0) return dd_d(0.0);
    double y0 = sqrt(a_hi_d); /* untrusted positive hint only */
    if (!(y0 > 0.0)) y0 = 1.0;
    dd_t y1 = dd_add_up(dd_d(y0), dd_div_pos_up(a, dd_d(y0)));
    y1.hi *= 0.5; y1.lo *= 0.5; /* exact exponent shift! */
    dd_t y2 = dd_add_up(y1, dd_div_pos_up(a, y1));
    y2.hi *= 0.5; y2.lo *= 0.5;
    return y2;
}

static inline dd_t dd_sqrt_dn(dd_t a) {
    if (dd_to_d_dn(a) <= 0.0) return dd_d(0.0);
    dd_t u = dd_sqrt_up(a);
    return dd_div_pos_dn(a, u);
}

static inline dd_iv_t ddi_mk(dd_t lo, dd_t hi) { dd_iv_t r = {lo, hi}; return r; }
static inline dd_iv_t ddi_pt(double x) { dd_iv_t r = {dd_d(x), dd_d(x)}; return r; }
static inline dd_iv_t ddi_from4(double lh, double ll, double hh, double hl) {
    dd_iv_t r = {dd_mk(lh, ll), dd_mk(hh, hl)};
    return r;
}
static inline dd_iv_t ddi_neg(dd_iv_t x) { return ddi_mk(dd_neg(x.hi), dd_neg(x.lo)); }
static inline dd_iv_t ddi_add(dd_iv_t a, dd_iv_t b) { return ddi_mk(dd_add_dn(a.lo, b.lo), dd_add_up(a.hi, b.hi)); }
static inline dd_iv_t ddi_sub(dd_iv_t a, dd_iv_t b) { return ddi_mk(dd_sub_dn(a.lo, b.hi), dd_sub_up(a.hi, b.lo)); }

static inline dd_iv_t ddi_mul(dd_iv_t a, dd_iv_t b) {
    double al = dd_to_d_dn(a.lo), ah = dd_to_d_up(a.hi);
    double bl = dd_to_d_dn(b.lo), bh = dd_to_d_up(b.hi);
    if (al >= 0.0 && bl >= 0.0) return ddi_mk(dd_mul_dn(a.lo, b.lo), dd_mul_up(a.hi, b.hi));
    if (ah <= 0.0 && bl >= 0.0) return ddi_mk(dd_mul_dn(a.lo, b.hi), dd_mul_up(a.hi, b.lo));
    if (al >= 0.0 && bh <= 0.0) return ddi_mk(dd_mul_dn(a.hi, b.lo), dd_mul_up(a.lo, b.hi));
    if (ah <= 0.0 && bh <= 0.0) return ddi_mk(dd_mul_dn(a.hi, b.hi), dd_mul_up(a.lo, b.lo));
    dd_t l1 = dd_mul_dn(a.lo, b.lo), l2 = dd_mul_dn(a.lo, b.hi);
    dd_t l3 = dd_mul_dn(a.hi, b.lo), l4 = dd_mul_dn(a.hi, b.hi);
    dd_t lo = dd_min_dn(dd_min_dn(l1, l2), dd_min_dn(l3, l4));
    dd_t u1 = dd_mul_up(a.lo, b.lo), u2 = dd_mul_up(a.lo, b.hi);
    dd_t u3 = dd_mul_up(a.hi, b.lo), u4 = dd_mul_up(a.hi, b.hi);
    dd_t hi = dd_max_up(dd_max_up(u1, u2), dd_max_up(u3, u4));
    return ddi_mk(lo, hi);
}

static inline dd_iv_t ddi_div_pos(dd_iv_t a, dd_iv_t b) {
    /* Assumes b.lo > 0 */
    double al = dd_to_d_dn(a.lo), ah = dd_to_d_up(a.hi);
    dd_t lo = (al >= 0.0) ? dd_div_pos_dn(a.lo, b.hi) : dd_div_pos_dn(a.lo, b.lo);
    dd_t hi = (ah >= 0.0) ? dd_div_pos_up(a.hi, b.lo) : dd_div_pos_up(a.hi, b.hi);
    return ddi_mk(lo, hi);
}

static inline dd_iv_t ddi_sqrt(dd_iv_t x) {
    dd_t lo = (dd_to_d_dn(x.lo) <= 0.0) ? dd_d(0.0) : dd_sqrt_dn(x.lo);
    dd_t hi = (dd_to_d_up(x.hi) <= 0.0) ? dd_d(0.0) : dd_sqrt_up(x.hi);
    return ddi_mk(lo, hi);
}

static inline dd_iv_t ddi_pow_uint(dd_iv_t base, int e) {
    dd_iv_t res = ddi_pt(1.0), b = base;
    while (e > 0) {
        if (e & 1) res = ddi_mul(res, b);
        e >>= 1;
        if (e > 0) b = ddi_mul(b, b);
    }
    return res;
}

static inline iv_t ddi_to_iv(dd_iv_t x) {
    return iv_mk(dd_to_d_dn(x.lo), dd_to_d_up(x.hi));
}

static inline double ddi_width(dd_iv_t x) {
    return dd_to_d_up(dd_sub_up(x.hi, x.lo));
}

static inline double ddi_mid(dd_iv_t x) {
    return 0.5 * (dd_to_d_dn(x.lo) + dd_to_d_up(x.hi));
}

static inline int ddi_is_exact_zero(dd_iv_t x) {
    return x.lo.hi == 0.0 && x.lo.lo == 0.0 && x.hi.hi == 0.0 && x.hi.lo == 0.0;
}

/* ============================================================================
 * 3b. Exact Directed Decimal Formatting (100% Immune to libc printf Rounding!)
 *     Assumes FE_UPWARD is active; scales by exact powers of 10 in dd_t, takes
 *     integer ceil/floor to uint64_t, verifies the exact inequality in dd_t,
 *     and formats purely via integer %llu digits.
 * ============================================================================ */

static void fmt_dd_fixed_up(dd_t x_hi, int dec, char *buf, size_t bufsz) {
    uint64_t p10 = 1ULL;
    for (int i = 0; i < dec; i++) p10 *= 10ULL;
    /* dec <= 15 => p10 <= 1e15 < 2^50, exact in IEEE-754 double! */
    if (dec < 0 || dec > 15) { fprintf(stderr, "FATAL: fmt_dd_fixed_up bad dec=%d\n", dec); exit(13); }
    double scale = (double)p10;
    dd_t scaled_up = dd_mul_up(x_hi, dd_d(scale));
    double s_up = dd_to_d_up(scaled_up);
    if (!(s_up >= 0.0 && s_up < 4.5e15)) {
        fprintf(stderr, "FATAL: fmt_dd_fixed_up out of range (s_up=%.6e)\n", s_up);
        exit(13);
    }
    uint64_t digits = (uint64_t)ceil(s_up);
    /* Self-check in dd_t: (double)digits is EXACT (< 2^53) and scale is EXACT, so
     * digits >= scaled_up >= 10^dec * val(x_hi) proves digits / 10^dec >= val(x_hi) in R! */
    while (dd_to_d_dn(dd_sub_dn(dd_d((double)digits), scaled_up)) < 0.0) {
        digits++;
    }
    if (dd_to_d_dn(dd_sub_dn(dd_d((double)digits), dd_mul_up(x_hi, dd_d(scale)))) < 0.0) {
        fprintf(stderr, "FATAL: fmt_dd_fixed_up exact self-check failed!\n");
        exit(13);
    }
    uint64_t ip = digits / p10;
    uint64_t fp = digits % p10;
    snprintf(buf, bufsz, "%llu.%0*llu", (unsigned long long)ip, dec, (unsigned long long)fp);
}

static void fmt_dd_fixed_dn(dd_t x_lo, int dec, char *buf, size_t bufsz) {
    uint64_t p10 = 1ULL;
    for (int i = 0; i < dec; i++) p10 *= 10ULL;
    if (dec < 0 || dec > 15) { fprintf(stderr, "FATAL: fmt_dd_fixed_dn bad dec=%d\n", dec); exit(13); }
    double scale = (double)p10;
    dd_t scaled_dn = dd_mul_dn(x_lo, dd_d(scale));
    double s_dn = dd_to_d_dn(scaled_dn);
    if (!(s_dn >= 0.0 && s_dn < 4.5e15)) {
        fprintf(stderr, "FATAL: fmt_dd_fixed_dn out of range (s_dn=%.6e)\n", s_dn);
        exit(13);
    }
    uint64_t digits = (uint64_t)floor(s_dn);
    /* Self-check in dd_t: scaled_dn >= digits proves digits / 10^dec <= val(x_lo) in R! */
    while (digits > 0ULL && dd_to_d_dn(dd_sub_dn(scaled_dn, dd_d((double)digits))) < 0.0) {
        digits--;
    }
    if (dd_to_d_dn(dd_sub_dn(dd_mul_dn(x_lo, dd_d(scale)), dd_d((double)digits))) < 0.0) {
        fprintf(stderr, "FATAL: fmt_dd_fixed_dn exact self-check failed!\n");
        exit(13);
    }
    uint64_t ip = digits / p10;
    uint64_t fp = digits % p10;
    snprintf(buf, bufsz, "%llu.%0*llu", (unsigned long long)ip, dec, (unsigned long long)fp);
}

static void fmt_dd_sci_up(dd_t x_hi, int frac_digits, char *buf, size_t bufsz) {
    if (frac_digits < 1 || frac_digits > 12) {
        fprintf(stderr, "FATAL: fmt_dd_sci_up bad frac_digits=%d\n", frac_digits);
        exit(13);
    }
    double x_d = dd_to_d_up(x_hi);
    if (x_d <= 0.0) {
        snprintf(buf, bufsz, "0.%0*llue+00", frac_digits, 0ULL);
        return;
    }
    uint64_t p10_f = 1ULL;
    for (int i = 0; i < frac_digits; i++) p10_f *= 10ULL;
    int e = (int)floor(log10(x_d));
    uint64_t digits = 0ULL;
    for (int it = 0; it < 6; it++) {
        int shift = frac_digits - e;
        dd_t sc;
        if (shift >= 0) {
            dd_iv_t p10 = ddi_pow_uint(ddi_pt(10.0), shift);
            sc = dd_mul_up(x_hi, p10.hi);
        } else {
            dd_iv_t p10 = ddi_pow_uint(ddi_pt(10.0), -shift);
            sc = dd_div_pos_up(x_hi, p10.lo);
        }
        double sc_d = dd_to_d_up(sc);
        digits = (uint64_t)ceil(sc_d);
        while (dd_to_d_dn(dd_sub_dn(dd_d((double)digits), sc)) < 0.0) digits++;
        if (digits >= 10ULL * p10_f) { e++; continue; }
        if (digits > 0ULL && digits < p10_f) { e--; continue; }
        /* Exact self-check: digits * 10^(e - frac_digits) >= val(x_hi) in R! */
        int ok = 0;
        if (shift >= 0) {
            dd_iv_t p10 = ddi_pow_uint(ddi_pt(10.0), shift);
            ok = (dd_to_d_dn(dd_sub_dn(dd_d((double)digits), dd_mul_up(x_hi, p10.hi))) >= 0.0);
        } else {
            dd_iv_t p10 = ddi_pow_uint(ddi_pt(10.0), -shift);
            ok = (dd_to_d_dn(dd_sub_dn(dd_mul_dn(dd_d((double)digits), p10.lo), x_hi)) >= 0.0);
        }
        if (!ok) {
            fprintf(stderr, "FATAL: fmt_dd_sci_up exact self-check failed!\n");
            exit(13);
        }
        break;
    }
    if (digits < p10_f || digits >= 10ULL * p10_f) {
        fprintf(stderr, "FATAL: fmt_dd_sci_up normalization failed (digits=%llu, e=%d)\n",
                (unsigned long long)digits, e);
        exit(13);
    }
    snprintf(buf, bufsz, "%llu.%0*llue%+03d",
             (unsigned long long)(digits / p10_f), frac_digits,
             (unsigned long long)(digits % p10_f), e);
}

/* ============================================================================
 * 4. Self-Certified Constants: pi (Machin), SCALE_L5 = 2^(-43/16), v32, v31
 * ============================================================================ */

static dd_iv_t g_PI_DD, g_HALF_PI_DD, g_SCALE_L5_DD, g_V32_DD, g_V31_DD;
static iv_t    g_PI_F64, g_HALF_PI_F64, g_SCALE_L5_F64, g_V32_F64, g_V31_F64;
static dd_iv_t g_WALLIS_HALF_PI_DD[32]; /* I_K(0) = (pi/2) * (2K-1)!!/(2K)!! */
static iv_t    g_WALLIS_HALF_PI_F64[32];
static double  g_COMB[25][25];          /* Exact integer binomial coefficients C(n, k) */

static dd_iv_t dd_atan_inv_int(int m, int n_terms) {
    /* Alternating series atan(1/m) = sum_{k=0}^{n-1} (-1)^k / ((2k+1) * m^{2k+1}).
     * For even n_terms, partial sum S_n <= atan(1/m) <= S_n + 1/((2n+1)*m^{2n+1})! */
    dd_iv_t inv_m  = ddi_div_pos(ddi_pt(1.0), ddi_pt((double)m));
    dd_iv_t inv_m2 = ddi_mul(inv_m, inv_m);
    dd_iv_t p = inv_m;
    dd_iv_t acc = ddi_pt(0.0);
    for (int k = 0; k < n_terms; k++) {
        dd_iv_t term = ddi_div_pos(p, ddi_pt((double)(2 * k + 1)));
        acc = (k & 1) ? ddi_sub(acc, term) : ddi_add(acc, term);
        p = ddi_mul(p, inv_m2);
    }
    dd_iv_t rem = ddi_div_pos(p, ddi_pt((double)(2 * n_terms + 1)));
    /* With n_terms even, true remainder is in [0, rem.hi] */
    return ddi_mk(acc.lo, dd_add_up(acc.hi, rem.hi));
}

static void init_certified_constants(void) {
    /* Binomial table C(n, k) for n <= 24 (max C(24,12) = 2,704,156 < 2^22, exact doubles!) */
    memset(g_COMB, 0, sizeof(g_COMB));
    for (int n = 0; n <= 24; n++) {
        g_COMB[n][0] = g_COMB[n][n] = 1.0;
        for (int k = 1; k < n; k++) g_COMB[n][k] = g_COMB[n - 1][k - 1] + g_COMB[n - 1][k];
    }

    /* 1. Self-certified pi via Machin: pi = 16*atan(1/5) - 4*atan(1/239) */
    dd_iv_t a5   = dd_atan_inv_int(5, 30);    /* (1/5)^61 < 1e-42 */
    dd_iv_t a239 = dd_atan_inv_int(239, 10);  /* (1/239)^21 < 1e-49 */
    g_PI_DD = ddi_sub(ddi_mul(ddi_pt(16.0), a5), ddi_mul(ddi_pt(4.0), a239));
    g_HALF_PI_DD = ddi_mul(ddi_pt(0.5), g_PI_DD);
    g_PI_F64 = ddi_to_iv(g_PI_DD);
    g_HALF_PI_F64 = ddi_to_iv(g_HALF_PI_DD);

    /* 2. Self-certified SCALE_L5 = 2^(-43/16) = 2^(-3) * (2^5)^(1/16) = (1/8) * sqrt(sqrt(sqrt(sqrt(32))))!
     *    ZERO pow/exp/log: literally 4 nested self-certified AM-GM square roots of 32, scaled by exact 0.125! */
    dd_iv_t s32 = ddi_pt(32.0);
    s32 = ddi_sqrt(s32); /* 2^(5/2) */
    s32 = ddi_sqrt(s32); /* 2^(5/4) */
    s32 = ddi_sqrt(s32); /* 2^(5/8) */
    s32 = ddi_sqrt(s32); /* 2^(5/16) */
    g_SCALE_L5_DD = ddi_mul(ddi_pt(0.125), s32); /* 2^(-3 + 5/16) = 2^(-43/16)! */
    g_SCALE_L5_F64 = ddi_to_iv(g_SCALE_L5_DD);

    /* Verify SCALE_L5^16 strictly encloses EXACT IEEE-754 power-of-2 ldexp(1.0, -43)! */
    dd_iv_t chk16 = ddi_pow_uint(g_SCALE_L5_DD, 16);
    double exact_2m43 = ldexp(1.0, -43);
    if (!(dd_to_d_dn(chk16.lo) <= exact_2m43 && dd_to_d_up(chk16.hi) >= exact_2m43 && ddi_width(chk16) < 1e-40)) {
        fprintf(stderr, "FATAL: SCALE_L5^16 self-certification failed!\n");
        exit(3);
    }

    /* 3. Self-certified v32 = pi^16 / 16! and v31 = 2 * prod_{j=1}^{15} (2*pi / (2j+1)) */
    dd_iv_t v32 = ddi_pt(1.0);
    for (int j = 1; j <= 16; j++) v32 = ddi_div_pos(ddi_mul(v32, g_PI_DD), ddi_pt((double)j));
    g_V32_DD = v32;
    g_V32_F64 = ddi_to_iv(g_V32_DD);

    dd_iv_t v31 = ddi_pt(2.0);
    dd_iv_t twopi = ddi_mul(ddi_pt(2.0), g_PI_DD);
    for (int j = 1; j <= 15; j++) v31 = ddi_div_pos(ddi_mul(v31, twopi), ddi_pt((double)(2 * j + 1)));
    g_V31_DD = v31;
    g_V31_F64 = ddi_to_iv(g_V31_DD);

    /* Verify v31 * (pi * 31!! / 32!!) == v32 via Wallis product! */
    g_WALLIS_HALF_PI_DD[0] = g_HALF_PI_DD;
    g_WALLIS_HALF_PI_F64[0] = g_HALF_PI_F64;
    for (int k = 1; k < 32; k++) {
        g_WALLIS_HALF_PI_DD[k] = ddi_div_pos(
            ddi_mul(g_WALLIS_HALF_PI_DD[k - 1], ddi_pt((double)(2 * k - 1))),
            ddi_pt((double)(2 * k))
        );
        g_WALLIS_HALF_PI_F64[k] = ddi_to_iv(g_WALLIS_HALF_PI_DD[k]);
    }
    dd_iv_t v32_chk = ddi_mul(g_V31_DD, ddi_mul(ddi_pt(2.0), g_WALLIS_HALF_PI_DD[16]));
    dd_iv_t v32_diff = ddi_sub(v32_chk, g_V32_DD);
    if (!(dd_to_d_dn(v32_diff.lo) <= 0.0 && dd_to_d_up(v32_diff.hi) >= 0.0)) {
        fprintf(stderr, "FATAL: v31 * 2*I_16(0) != v32!\n");
        exit(4);
    }
}

/* ============================================================================
 * 5. Self-Certified Cap Integrals int_0^{acos(c)} sin^{2K}(th) dth & J[p][q]
 *    ZERO libm atan2/acos/asin! Formula A (positive series) + Formula B (arcsin+Wallis)
 * ============================================================================ */

/* Evaluate I_K(c_pt) for K = K_min..K_max at a SINGLE exact point c_pt in [0, 1] (dd_t) */
static void int_sin_even_pt_dd(dd_t c_pt, int K_min, int K_max, dd_iv_t out_I[32]) {
    double c_dn = dd_to_d_dn(c_pt), c_up = dd_to_d_up(c_pt);
    if (c_dn >= 1.0) {
        for (int K = K_min; K <= K_max; K++) out_I[K] = ddi_pt(0.0);
        return;
    }
    if (c_up <= 0.0) {
        for (int K = K_min; K <= K_max; K++) out_I[K] = g_WALLIS_HALF_PI_DD[K];
        return;
    }
    dd_iv_t c_iv = ddi_mk(c_pt, c_pt);
    dd_iv_t c2 = ddi_mul(c_iv, c_iv);
    dd_iv_t w = ddi_sub(ddi_pt(1.0), c2);
    if (dd_to_d_dn(w.lo) < 0.0) w.lo = dd_d(0.0);
    dd_iv_t s = ddi_sqrt(w);

    if (c_dn > 0.6) {
        /* Formula A: Strictly-positive hypergeometric series in w < 0.64! ZERO cancellation!
         * Sound adaptive stop: exit early as soon as exact geometric tail < 1e-34 * acc[K_max],
         * ALWAYS adding the exact geometric tail upper bound at the actual stopping index r_stop! */
        const int R_max = 180;
        dd_iv_t acc[32];
        for (int K = K_min; K <= K_max; K++) acc[K] = ddi_pt(0.0);
        dd_iv_t term_base = ddi_pt(1.0); /* a_r * w^r */
        int r_stop = R_max;
        for (int r = 0; r < R_max; r++) {
            for (int K = K_min; K <= K_max; K++) {
                dd_iv_t t = ddi_div_pos(term_base, ddi_pt((double)(2 * (K + r) + 1)));
                acc[K] = ddi_add(acc[K], t);
            }
            dd_iv_t fac = ddi_div_pos(ddi_pt((double)(2 * r + 1)), ddi_pt((double)(2 * r + 2)));
            term_base = ddi_mul(term_base, ddi_mul(fac, w));
            if (r >= 6 && dd_to_d_up(term_base.hi) <= 1e-33 * dd_to_d_dn(c2.lo) * dd_to_d_dn(acc[K_max].lo)) {
                r_stop = r + 1;
                break;
            }
        }
        /* Exact geometric upper bound on tail r >= r_stop: term_base / ((2(K+r_stop)+1) * c^2) */
        dd_iv_t tail_base = ddi_div_pos(term_base, c2);
        dd_iv_t w_pow = ddi_pow_uint(w, K_min);
        for (int K = K_min; K <= K_max; K++) {
            dd_iv_t tail_hi = ddi_div_pos(tail_base, ddi_pt((double)(2 * (K + r_stop) + 1)));
            dd_iv_t sum_iv = ddi_mk(acc[K].lo, dd_add_up(acc[K].hi, tail_hi.hi));
            out_I[K] = ddi_mul(ddi_mul(w_pow, s), sum_iv);
            if (K < K_max) w_pow = ddi_mul(w_pow, w);
        }
    } else {
        /* Formula B: c <= 0.6 => c^2 <= 0.36; strictly-positive arcsin series + Wallis! */
        const int R = 85; /* 0.36^85 < 2e-38 */
        dd_iv_t as_acc = ddi_pt(0.0);
        dd_iv_t p = c_iv; /* a_r * c^(2r+1) */
        for (int r = 0; r < R; r++) {
            as_acc = ddi_add(as_acc, ddi_div_pos(p, ddi_pt((double)(2 * r + 1))));
            dd_iv_t fac = ddi_div_pos(ddi_pt((double)(2 * r + 1)), ddi_pt((double)(2 * r + 2)));
            p = ddi_mul(p, ddi_mul(fac, c2));
        }
        dd_iv_t as_tail = ddi_div_pos(p, ddi_mul(ddi_pt((double)(2 * R + 1)), w));
        dd_iv_t asin_iv = ddi_mk(as_acc.lo, dd_add_up(as_acc.hi, as_tail.hi));
        dd_iv_t I_cur = ddi_sub(g_HALF_PI_DD, asin_iv); /* I_0 = acos(c) */
        dd_iv_t cs = ddi_mul(c_iv, s);
        dd_iv_t sp = cs; /* c * s * w^(k-1) */
        for (int k = 1; k <= K_max; k++) {
            I_cur = ddi_div_pos(
                ddi_sub(ddi_mul(ddi_pt((double)(2 * k - 1)), I_cur), sp),
                ddi_pt((double)(2 * k))
            );
            if (dd_to_d_dn(I_cur.lo) < 0.0) I_cur.lo = dd_d(0.0);
            if (k >= K_min) out_I[k] = I_cur;
            if (k < K_max) sp = ddi_mul(sp, w);
        }
    }
}

/* Compute J_pos_pt(p, M) = int_{c_pt}^1 t^p (1-t^2)^(M+1/2) dt at exact point c_pt in [0, 1] */
static void build_J_pos_pt_dd(dd_t c_pt, int max_p, int max_q, dd_iv_t J[25][13]) {
    const int M_min = 15;
    dd_iv_t I_arr[32];
    int_sin_even_pt_dd(c_pt, M_min + 1, M_min + max_q + 1, I_arr);

    double c_dn = dd_to_d_dn(c_pt);
    if (c_dn >= 1.0) {
        for (int q = 0; q <= max_q; q++)
            for (int p = 0; p <= max_p; p++) J[p][q] = ddi_pt(0.0);
        return;
    }
    dd_iv_t c_iv = ddi_mk(c_pt, c_pt);
    dd_iv_t w = ddi_sub(ddi_pt(1.0), ddi_mul(c_iv, c_iv));
    if (dd_to_d_dn(w.lo) < 0.0) w.lo = dd_d(0.0);
    dd_iv_t s = ddi_sqrt(w);
    dd_iv_t cp[25];
    cp[0] = ddi_pt(1.0);
    for (int p = 1; p <= max_p; p++) cp[p] = ddi_mul(cp[p - 1], c_iv);

    dd_iv_t s_odd = ddi_mul(s, ddi_pow_uint(w, M_min + 1));
    for (int q = 0; q <= max_q; q++) {
        int M = M_min + q;
        J[0][q] = I_arr[M + 1];
        if (max_p >= 1) J[1][q] = ddi_div_pos(s_odd, ddi_pt((double)(2 * M + 3)));
        for (int p = 2; p <= max_p; p++) {
            dd_iv_t num = ddi_add(
                ddi_mul(ddi_pt((double)(p - 1)), J[p - 2][q]),
                ddi_mul(cp[p - 1], s_odd)
            );
            J[p][q] = ddi_div_pos(num, ddi_pt((double)(2 * M + p + 2)));
        }
        if (q < max_q) s_odd = ddi_mul(s_odd, w);
    }
}

/* Full scaled cap table J_scaled[p][q] for ball radius r_iv, signed cap height h_iv (dd_iv)!
 * Uses EXACT monotonicity of J(p, M; c) in c to eliminate c vs (1-c^2) dependency widening! */
static void build_J_cap_table_dd(
    dd_iv_t r_iv, dd_iv_t h_iv, int is_whole_ball, int max_p, int max_q, dd_iv_t out[25][13]
) {
    dd_iv_t J[25][13];
    if (is_whole_ball) {
        /* c = -1: odd p = 0, even p = 2 * J_pos(p, M; 0) */
        dd_iv_t J0[25][13];
        build_J_pos_pt_dd(dd_d(0.0), max_p, max_q, J0);
        for (int q = 0; q <= max_q; q++) {
            for (int p = 0; p <= max_p; p++) {
                J[p][q] = (p & 1) ? ddi_pt(0.0) : ddi_mul(ddi_pt(2.0), J0[p][q]);
            }
        }
    } else {
        dd_iv_t c0 = ddi_div_pos(h_iv, r_iv);
        if (dd_to_d_dn(c0.lo) >= 1.0) {
            for (int q = 0; q <= max_q; q++)
                for (int p = 0; p <= max_p; p++) out[p][q] = ddi_pt(0.0);
            return;
        }
        /* Clamp c0 to [-1, 1] */
        if (dd_to_d_dn(c0.lo) < -1.0) c0.lo = dd_d(-1.0);
        if (dd_to_d_up(c0.hi) >  1.0) c0.hi = dd_d( 1.0);

        if (dd_to_d_dn(c0.lo) >= 0.0) {
            /* c0 in [0, 1]: strictly decreasing in c => lo from c0.hi, hi from c0.lo! */
            dd_iv_t J_lo[25][13], J_hi[25][13];
            build_J_pos_pt_dd(c0.hi, max_p, max_q, J_lo);
            build_J_pos_pt_dd(c0.lo, max_p, max_q, J_hi);
            for (int q = 0; q <= max_q; q++)
                for (int p = 0; p <= max_p; p++)
                    J[p][q] = ddi_mk(J_lo[p][q].lo, J_hi[p][q].hi);
        } else if (dd_to_d_up(c0.hi) <= 0.0) {
            /* c0 in [-1, 0]: a = -c0 in [a_lo, a_hi] subset [0, 1].
             * Even p: 2*J0 - J_pos(a) (increasing in a => lo from a_lo, hi from a_hi)
             * Odd  p: J_pos(a)        (decreasing in a => lo from a_hi, hi from a_lo) */
            dd_t a_lo = dd_neg(c0.hi), a_hi = dd_neg(c0.lo);
            dd_iv_t J0[25][13], Ja_lo[25][13], Ja_hi[25][13];
            build_J_pos_pt_dd(dd_d(0.0), max_p, max_q, J0);
            build_J_pos_pt_dd(a_lo, max_p, max_q, Ja_lo);
            build_J_pos_pt_dd(a_hi, max_p, max_q, Ja_hi);
            for (int q = 0; q <= max_q; q++) {
                for (int p = 0; p <= max_p; p++) {
                    if (p & 1) {
                        J[p][q] = ddi_mk(Ja_hi[p][q].lo, Ja_lo[p][q].hi);
                    } else {
                        dd_iv_t twoJ0 = ddi_mul(ddi_pt(2.0), J0[p][q]);
                        dd_iv_t vl = ddi_sub(twoJ0, Ja_lo[p][q]);
                        dd_iv_t vh = ddi_sub(twoJ0, Ja_hi[p][q]);
                        J[p][q] = ddi_mk(vl.lo, vh.hi);
                    }
                }
            }
        } else {
            /* Straddles 0: c0.lo < 0 < c0.hi */
            dd_t a_hi = dd_neg(c0.lo);
            dd_iv_t J0[25][13], J_pos_hi[25][13], J_neg_hi[25][13];
            build_J_pos_pt_dd(dd_d(0.0), max_p, max_q, J0);
            build_J_pos_pt_dd(c0.hi, max_p, max_q, J_pos_hi);
            build_J_pos_pt_dd(a_hi,  max_p, max_q, J_neg_hi);
            for (int q = 0; q <= max_q; q++) {
                for (int p = 0; p <= max_p; p++) {
                    if (p & 1) {
                        dd_t lo = dd_min_dn(J_pos_hi[p][q].lo, J_neg_hi[p][q].lo);
                        J[p][q] = ddi_mk(lo, J0[p][q].hi);
                    } else {
                        dd_iv_t vh = ddi_sub(ddi_mul(ddi_pt(2.0), J0[p][q]), J_neg_hi[p][q]);
                        J[p][q] = ddi_mk(J_pos_hi[p][q].lo, vh.hi);
                    }
                }
            }
        }
    }

    /* Scale by v31 * (31 / (31 + 2q)) * r^(32 + p + 2q) */
    dd_iv_t r2 = ddi_mul(r_iv, r_iv);
    dd_iv_t rn = ddi_pow_uint(r2, 16);
    dd_iv_t r_pows[25];
    r_pows[0] = ddi_pt(1.0);
    for (int p = 1; p <= max_p; p++) r_pows[p] = ddi_mul(r_pows[p - 1], r_iv);
    dd_iv_t r2_pow = ddi_pt(1.0);
    for (int q = 0; q <= max_q; q++) {
        dd_iv_t qfac = ddi_mul(
            ddi_mul(g_V31_DD, ddi_div_pos(ddi_pt(31.0), ddi_pt((double)(31 + 2 * q)))),
            ddi_mul(rn, r2_pow)
        );
        for (int p = 0; p <= max_p; p++) {
            out[p][q] = ddi_mul(ddi_mul(qfac, r_pows[p]), J[p][q]);
        }
        if (q < max_q) r2_pow = ddi_mul(r2_pow, r2);
    }
}

/* Fast scalar volume of a single 32D spherical cap (used by 0-0 block, W3_int, and W1 tail) */
static dd_iv_t vol_cap_32_dd(dd_iv_t r_iv, dd_iv_t h_iv) {
    dd_iv_t c0 = ddi_div_pos(h_iv, r_iv);
    if (dd_to_d_dn(c0.lo) >= 1.0) return ddi_pt(0.0);
    dd_iv_t rn = ddi_pow_uint(ddi_mul(r_iv, r_iv), 16);
    if (dd_to_d_up(c0.hi) <= -1.0) return ddi_mul(g_V32_DD, rn);
    if (dd_to_d_dn(c0.lo) < -1.0) c0.lo = dd_d(-1.0);
    if (dd_to_d_up(c0.hi) >  1.0) c0.hi = dd_d( 1.0);

    dd_iv_t I_iv;
    if (dd_to_d_dn(c0.lo) >= 0.0) {
        dd_iv_t Ia[32], Ib[32];
        int_sin_even_pt_dd(c0.hi, 16, 16, Ia);
        int_sin_even_pt_dd(c0.lo, 16, 16, Ib);
        I_iv = ddi_mk(Ia[16].lo, Ib[16].hi);
    } else if (dd_to_d_up(c0.hi) <= 0.0) {
        dd_iv_t Ia[32], Ib[32];
        int_sin_even_pt_dd(dd_neg(c0.hi), 16, 16, Ia);
        int_sin_even_pt_dd(dd_neg(c0.lo), 16, 16, Ib);
        dd_iv_t full = ddi_mul(ddi_pt(2.0), g_WALLIS_HALF_PI_DD[16]);
        I_iv = ddi_mk(ddi_sub(full, Ia[16]).lo, ddi_sub(full, Ib[16]).hi);
    } else {
        dd_iv_t Ia[32], Ib[32];
        int_sin_even_pt_dd(c0.hi, 16, 16, Ia);
        int_sin_even_pt_dd(dd_neg(c0.lo), 16, 16, Ib);
        dd_iv_t full = ddi_mul(ddi_pt(2.0), g_WALLIS_HALF_PI_DD[16]);
        I_iv = ddi_mk(Ia[16].lo, ddi_sub(full, Ib[16]).hi);
    }
    return ddi_mul(ddi_mul(g_V31_DD, rn), I_iv);
}

static dd_iv_t vol_two_balls_32_dd(dd_iv_t ra, dd_iv_t rb, dd_iv_t d, dd_iv_t ra2, dd_iv_t rb2, dd_iv_t d2) {
    if (dd_to_d_dn(d.lo) >= dd_to_d_up(dd_add_up(ra.hi, rb.hi))) return ddi_pt(0.0);
    /* Contained check: d.hi <= |ra - rb|.lo */
    if (dd_to_d_up(d.hi) <= dd_to_d_dn(dd_sub_dn(rb.lo, ra.hi))) {
        return ddi_mul(g_V32_DD, ddi_pow_uint(ra2, 16));
    }
    if (dd_to_d_up(d.hi) <= dd_to_d_dn(dd_sub_dn(ra.lo, rb.hi))) {
        return ddi_mul(g_V32_DD, ddi_pow_uint(rb2, 16));
    }
    dd_iv_t two_d = ddi_mul(ddi_pt(2.0), d);
    dd_iv_t ha = ddi_div_pos(ddi_sub(ddi_add(d2, ra2), rb2), two_d);
    dd_iv_t hb = ddi_div_pos(ddi_sub(ddi_add(d2, rb2), ra2), two_d);
    return ddi_add(vol_cap_32_dd(ra, ha), vol_cap_32_dd(rb, hb));
}

/* ============================================================================
 * 6. Parallel 53-bit double FE_UPWARD Cap Integrals (Engine 1 Diagnostic)
 * ============================================================================ */

static void int_sin_even_pt_f64(double c, int K_min, int K_max, iv_t out_I[32]) {
    if (c >= 1.0) { for (int K = K_min; K <= K_max; K++) out_I[K] = iv_pt(0.0); return; }
    if (c <= 0.0) { for (int K = K_min; K <= K_max; K++) out_I[K] = g_WALLIS_HALF_PI_F64[K]; return; }
    iv_t c_iv = iv_pt(c);
    iv_t c2 = iv_mul(c_iv, c_iv);
    iv_t w = iv_sub(iv_pt(1.0), c2);
    if (w.lo < 0.0) w.lo = 0.0;
    iv_t s = iv_sqrt(w);
    if (c > 0.6) {
        const int R_max = 95;
        iv_t acc[32]; for (int K = K_min; K <= K_max; K++) acc[K] = iv_pt(0.0);
        iv_t tb = iv_pt(1.0);
        int r_stop = R_max;
        for (int r = 0; r < R_max; r++) {
            for (int K = K_min; K <= K_max; K++) acc[K] = iv_add(acc[K], iv_div_pos(tb, iv_pt((double)(2 * (K + r) + 1))));
            tb = iv_mul(tb, iv_mul(iv_div_pos(iv_pt((double)(2 * r + 1)), iv_pt((double)(2 * r + 2))), w));
            if (r >= 4 && tb.hi <= 1e-17 * c2.lo * acc[K_max].lo) { r_stop = r + 1; break; }
        }
        iv_t tail_base = iv_div_pos(tb, c2);
        iv_t wp = iv_pt(1.0);
        for (int k = 0; k < K_min; k++) wp = iv_mul(wp, w);
        for (int K = K_min; K <= K_max; K++) {
            iv_t th = iv_div_pos(tail_base, iv_pt((double)(2 * (K + r_stop) + 1)));
            out_I[K] = iv_mul(iv_mul(wp, s), iv_mk(acc[K].lo, up_add(acc[K].hi, th.hi)));
            if (K < K_max) wp = iv_mul(wp, w);
        }
    } else {
        const int R = 48;
        iv_t as_acc = iv_pt(0.0), p = c_iv;
        for (int r = 0; r < R; r++) {
            as_acc = iv_add(as_acc, iv_div_pos(p, iv_pt((double)(2 * r + 1))));
            p = iv_mul(p, iv_mul(iv_div_pos(iv_pt((double)(2 * r + 1)), iv_pt((double)(2 * r + 2))), c2));
        }
        iv_t as_tail = iv_div_pos(p, iv_mul(iv_pt((double)(2 * R + 1)), w));
        iv_t I_cur = iv_sub(g_HALF_PI_F64, iv_mk(as_acc.lo, up_add(as_acc.hi, as_tail.hi)));
        iv_t sp = iv_mul(c_iv, s);
        for (int k = 1; k <= K_max; k++) {
            I_cur = iv_div_pos(iv_sub(iv_mul(iv_pt((double)(2 * k - 1)), I_cur), sp), iv_pt((double)(2 * k)));
            if (I_cur.lo < 0.0) I_cur.lo = 0.0;
            if (k >= K_min) out_I[k] = I_cur;
            if (k < K_max) sp = iv_mul(sp, w);
        }
    }
}

static void build_J_pos_pt_f64(double c, int max_p, int max_q, iv_t J[25][13]) {
    const int M_min = 15;
    iv_t I_arr[32];
    int_sin_even_pt_f64(c, M_min + 1, M_min + max_q + 1, I_arr);
    if (c >= 1.0) {
        for (int q = 0; q <= max_q; q++) for (int p = 0; p <= max_p; p++) J[p][q] = iv_pt(0.0);
        return;
    }
    iv_t c_iv = iv_pt(c);
    iv_t w = iv_sub(iv_pt(1.0), iv_mul(c_iv, c_iv)); if (w.lo < 0.0) w.lo = 0.0;
    iv_t s = iv_sqrt(w);
    iv_t cp[25]; cp[0] = iv_pt(1.0);
    for (int p = 1; p <= max_p; p++) cp[p] = iv_mul(cp[p - 1], c_iv);
    iv_t wp = iv_pt(1.0); for (int k = 0; k < M_min + 1; k++) wp = iv_mul(wp, w);
    iv_t s_odd = iv_mul(s, wp);
    for (int q = 0; q <= max_q; q++) {
        int M = M_min + q;
        J[0][q] = I_arr[M + 1];
        if (max_p >= 1) J[1][q] = iv_div_pos(s_odd, iv_pt((double)(2 * M + 3)));
        for (int p = 2; p <= max_p; p++) {
            iv_t num = iv_add(iv_mul(iv_pt((double)(p - 1)), J[p - 2][q]), iv_mul(cp[p - 1], s_odd));
            J[p][q] = iv_div_pos(num, iv_pt((double)(2 * M + p + 2)));
        }
        if (q < max_q) s_odd = iv_mul(s_odd, w);
    }
}

static void build_J_cap_table_f64(
    iv_t r_iv, iv_t h_iv, int is_whole_ball, int max_p, int max_q, iv_t out[25][13]
) {
    iv_t J[25][13];
    if (is_whole_ball) {
        iv_t J0[25][13]; build_J_pos_pt_f64(0.0, max_p, max_q, J0);
        for (int q = 0; q <= max_q; q++)
            for (int p = 0; p <= max_p; p++) J[p][q] = (p & 1) ? iv_pt(0.0) : iv_mul(iv_pt(2.0), J0[p][q]);
    } else {
        iv_t c0 = iv_div_pos(h_iv, r_iv);
        if (c0.lo >= 1.0) {
            for (int q = 0; q <= max_q; q++) for (int p = 0; p <= max_p; p++) out[p][q] = iv_pt(0.0);
            return;
        }
        if (c0.lo < -1.0) c0.lo = -1.0;
        if (c0.hi >  1.0) c0.hi =  1.0;
        if (c0.lo >= 0.0) {
            iv_t Jl[25][13], Jh[25][13];
            build_J_pos_pt_f64(c0.hi, max_p, max_q, Jl);
            build_J_pos_pt_f64(c0.lo, max_p, max_q, Jh);
            for (int q = 0; q <= max_q; q++)
                for (int p = 0; p <= max_p; p++) J[p][q] = iv_mk(Jl[p][q].lo, Jh[p][q].hi);
        } else if (c0.hi <= 0.0) {
            iv_t J0[25][13], Jal[25][13], Jah[25][13];
            build_J_pos_pt_f64(0.0, max_p, max_q, J0);
            build_J_pos_pt_f64(-c0.hi, max_p, max_q, Jal);
            build_J_pos_pt_f64(-c0.lo, max_p, max_q, Jah);
            for (int q = 0; q <= max_q; q++) {
                for (int p = 0; p <= max_p; p++) {
                    if (p & 1) J[p][q] = iv_mk(Jah[p][q].lo, Jal[p][q].hi);
                    else {
                        iv_t t0 = iv_mul(iv_pt(2.0), J0[p][q]);
                        J[p][q] = iv_mk(iv_sub(t0, Jal[p][q]).lo, iv_sub(t0, Jah[p][q]).hi);
                    }
                }
            }
        } else {
            iv_t J0[25][13], Jph[25][13], Jnh[25][13];
            build_J_pos_pt_f64(0.0, max_p, max_q, J0);
            build_J_pos_pt_f64(c0.hi, max_p, max_q, Jph);
            build_J_pos_pt_f64(-c0.lo, max_p, max_q, Jnh);
            for (int q = 0; q <= max_q; q++) {
                for (int p = 0; p <= max_p; p++) {
                    if (p & 1) J[p][q] = iv_mk(fmin(Jph[p][q].lo, Jnh[p][q].lo), J0[p][q].hi);
                    else J[p][q] = iv_mk(Jph[p][q].lo, iv_sub(iv_mul(iv_pt(2.0), J0[p][q]), Jnh[p][q]).hi);
                }
            }
        }
    }
    iv_t r2 = iv_mul(r_iv, r_iv), rn = iv_pt(1.0);
    for (int k = 0; k < 16; k++) rn = iv_mul(rn, r2);
    iv_t rp[25]; rp[0] = iv_pt(1.0);
    for (int p = 1; p <= max_p; p++) rp[p] = iv_mul(rp[p - 1], r_iv);
    iv_t r2p = iv_pt(1.0);
    for (int q = 0; q <= max_q; q++) {
        iv_t qf = iv_mul(iv_mul(g_V31_F64, iv_div_pos(iv_pt(31.0), iv_pt((double)(31 + 2 * q)))), iv_mul(rn, r2p));
        for (int p = 0; p <= max_p; p++) out[p][q] = iv_mul(iv_mul(qf, rp[p]), J[p][q]);
        if (q < max_q) r2p = iv_mul(r2p, r2);
    }
}

static iv_t vol_cap_32_f64(iv_t r_iv, iv_t h_iv) {
    iv_t c0 = iv_div_pos(h_iv, r_iv);
    if (c0.lo >= 1.0) return iv_pt(0.0);
    iv_t r2 = iv_mul(r_iv, r_iv), rn = iv_pt(1.0);
    for (int k = 0; k < 16; k++) rn = iv_mul(rn, r2);
    if (c0.hi <= -1.0) return iv_mul(g_V32_F64, rn);
    if (c0.lo < -1.0) c0.lo = -1.0;
    if (c0.hi >  1.0) c0.hi =  1.0;
    iv_t I_iv;
    if (c0.lo >= 0.0) {
        iv_t Ia[32], Ib[32];
        int_sin_even_pt_f64(c0.hi, 16, 16, Ia);
        int_sin_even_pt_f64(c0.lo, 16, 16, Ib);
        I_iv = iv_mk(Ia[16].lo, Ib[16].hi);
    } else if (c0.hi <= 0.0) {
        iv_t Ia[32], Ib[32];
        int_sin_even_pt_f64(-c0.hi, 16, 16, Ia);
        int_sin_even_pt_f64(-c0.lo, 16, 16, Ib);
        iv_t full = iv_mul(iv_pt(2.0), g_WALLIS_HALF_PI_F64[16]);
        I_iv = iv_mk(iv_sub(full, Ia[16]).lo, iv_sub(full, Ib[16]).hi);
    } else {
        iv_t Ia[32], Ib[32];
        int_sin_even_pt_f64(c0.hi, 16, 16, Ia);
        int_sin_even_pt_f64(-c0.lo, 16, 16, Ib);
        iv_t full = iv_mul(iv_pt(2.0), g_WALLIS_HALF_PI_F64[16]);
        I_iv = iv_mk(Ia[16].lo, iv_sub(full, Ib[16]).hi);
    }
    return iv_mul(iv_mul(g_V31_F64, rn), I_iv);
}

static iv_t vol_two_balls_32_f64(iv_t ra, iv_t rb, iv_t d, iv_t ra2, iv_t rb2, iv_t d2) {
    if (d.lo >= up_add(ra.hi, rb.hi)) return iv_pt(0.0);
    if (d.hi <= dn_sub(rb.lo, ra.hi)) {
        iv_t rn = iv_pt(1.0); for (int k = 0; k < 16; k++) rn = iv_mul(rn, ra2);
        return iv_mul(g_V32_F64, rn);
    }
    if (d.hi <= dn_sub(ra.lo, rb.hi)) {
        iv_t rn = iv_pt(1.0); for (int k = 0; k < 16; k++) rn = iv_mul(rn, rb2);
        return iv_mul(g_V32_F64, rn);
    }
    iv_t two_d = iv_mul(iv_pt(2.0), d);
    iv_t ha = iv_div_pos(iv_sub(iv_add(d2, ra2), rb2), two_d);
    iv_t hb = iv_div_pos(iv_sub(iv_add(d2, rb2), ra2), two_d);
    return iv_add(vol_cap_32_f64(ra, ha), vol_cap_32_f64(rb, hb));
}

/* ============================================================================
 * 7. Binary Input Loader & Pre-Expanded Shell (p, q) Tables
 * ============================================================================ */

typedef struct { int p, q; dd_iv_t val; } term0h_t;
typedef struct { int p1, p2, q; dd_iv_t val; } termhh_t;

typedef struct {
    int n2;
    int64_t Nk;
    int n_m0h[13];
    term0h_t *m0h[13];
    int n_mhh[91];
    termhh_t *mhh[91];

    /* Expanded in C strictly under FE_UPWARD! */
    dd_iv_t d_dd, d2_dd;
    int m0h_mp[13], m0h_mq[13];
    dd_iv_t m0h_c1_dd[13][13][7];
    dd_iv_t m0h_c2_dd[13][13][7];
    int mhh_mp[91], mhh_mq[91];
    dd_iv_t mhh_c1_dd[91][25][13];
    dd_iv_t mhh_c2_dd[91][25][13];

    iv_t d_f64, d2_f64;
    iv_t m0h_c1_f64[13][13][7];
    iv_t m0h_c2_f64[13][13][7];
    iv_t mhh_c1_f64[91][25][13];
    iv_t mhh_c2_f64[91][25][13];
} shell_data_t;

typedef struct {
    int nh_cur;
    int len;
    double *w;
} witness_t;

typedef struct {
    char name[64];
    int n_harms;
    int harm_ids[13];
    witness_t *w_list; /* length G_r - 1 (for k = 1..G_r-1) */
} subset_cfg_t;

typedef struct {
    char name[64];
    int G_r, G_h, n_subsets;
    double *ts_r;
    double *ts_h;
    subset_cfg_t *subsets;
} grid_cfg_t;

typedef struct {
    int nh, n_shells, n_configs;
    int deg[13];
    dd_iv_t v0_gram_dd[13][13];
    iv_t    v0_gram_f64[13][13];
    shell_data_t *shells;
    grid_cfg_t *configs;
} input_bundle_t;

static void xread(void *buf, size_t sz, size_t cnt, FILE *f) {
    if (fread(buf, sz, cnt, f) != cnt) { fprintf(stderr, "FATAL: unexpected EOF reading binary input\n"); exit(5); }
}

static void load_inputs(const char *path, input_bundle_t *in) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen inputs"); exit(5); }
    char magic[8];
    xread(magic, 1, 8, f);
    if (memcmp(magic, "L5FEUP01", 8) != 0) { fprintf(stderr, "FATAL: bad magic\n"); exit(5); }
    int32_t ver, nh, n_sh, n_cfg;
    xread(&ver, 4, 1, f); xread(&nh, 4, 1, f); xread(&n_sh, 4, 1, f); xread(&n_cfg, 4, 1, f);
    if (ver != 1 || nh != 13 || n_sh != 14) { fprintf(stderr, "FATAL: unexpected dimensions\n"); exit(5); }
    in->nh = nh; in->n_shells = n_sh; in->n_configs = n_cfg;
    xread(in->deg, 4, (size_t)nh, f);
    for (int i = 0; i < nh; i++) {
        for (int j = 0; j < nh; j++) {
            double d4[4]; xread(d4, 8, 4, f);
            in->v0_gram_dd[i][j] = ddi_from4(d4[0], d4[1], d4[2], d4[3]);
            in->v0_gram_f64[i][j] = ddi_to_iv(in->v0_gram_dd[i][j]);
        }
    }
    in->shells = (shell_data_t *)calloc((size_t)n_sh, sizeof(shell_data_t));
    for (int s = 0; s < n_sh; s++) {
        shell_data_t *sh = &in->shells[s];
        int32_t n2; int64_t Nk;
        xread(&n2, 4, 1, f); xread(&Nk, 8, 1, f);
        sh->n2 = n2; sh->Nk = Nk;
        for (int h = 0; h < nh; h++) {
            int32_t nt; xread(&nt, 4, 1, f);
            sh->n_m0h[h] = nt;
            sh->m0h[h] = (term0h_t *)malloc((size_t)nt * sizeof(term0h_t));
            for (int t = 0; t < nt; t++) {
                int32_t pq[2]; double d4[4];
                xread(pq, 4, 2, f); xread(d4, 8, 4, f);
                sh->m0h[h][t].p = pq[0]; sh->m0h[h][t].q = pq[1];
                sh->m0h[h][t].val = ddi_from4(d4[0], d4[1], d4[2], d4[3]);
            }
        }
        int pid = 0;
        for (int i1 = 0; i1 < nh; i1++) {
            for (int i2 = i1; i2 < nh; i2++, pid++) {
                int32_t nt; xread(&nt, 4, 1, f);
                sh->n_mhh[pid] = nt;
                sh->mhh[pid] = (termhh_t *)malloc((size_t)nt * sizeof(termhh_t));
                for (int t = 0; t < nt; t++) {
                    int32_t ppq[3]; double d4[4];
                    xread(ppq, 4, 3, f); xread(d4, 8, 4, f);
                    sh->mhh[pid][t].p1 = ppq[0]; sh->mhh[pid][t].p2 = ppq[1]; sh->mhh[pid][t].q = ppq[2];
                    sh->mhh[pid][t].val = ddi_from4(d4[0], d4[1], d4[2], d4[3]);
                }
            }
        }
    }
    in->configs = (grid_cfg_t *)calloc((size_t)n_cfg, sizeof(grid_cfg_t));
    for (int c = 0; c < n_cfg; c++) {
        grid_cfg_t *cg = &in->configs[c];
        xread(cg->name, 1, 64, f);
        int32_t hdr[3]; xread(hdr, 4, 3, f);
        cg->G_r = hdr[0]; cg->G_h = hdr[1]; cg->n_subsets = hdr[2];
        cg->ts_r = (double *)malloc((size_t)cg->G_r * sizeof(double));
        cg->ts_h = (double *)malloc((size_t)cg->G_h * sizeof(double));
        xread(cg->ts_r, 8, (size_t)cg->G_r, f);
        xread(cg->ts_h, 8, (size_t)cg->G_h, f);
        if (cg->G_r < 2 || cg->G_h < 1) {
            fprintf(stderr, "FATAL: invalid grid dimensions G_r=%d G_h=%d\n", cg->G_r, cg->G_h); exit(7);
        }
        for (int k = 1; k < cg->G_r; k++) {
            if (!(cg->ts_r[k] > cg->ts_r[k - 1])) {
                fprintf(stderr, "FATAL: ts_r not strictly increasing on load at k=%d\n", k); exit(7);
            }
        }
        if (!(cg->ts_h[0] > 0.0)) {
            fprintf(stderr, "FATAL: ts_h[0] must be strictly positive\n"); exit(7);
        }
        for (int j = 1; j < cg->G_h; j++) {
            if (!(cg->ts_h[j] > cg->ts_h[j - 1])) {
                fprintf(stderr, "FATAL: ts_h not strictly increasing on load at j=%d\n", j); exit(7);
            }
        }
        cg->subsets = (subset_cfg_t *)calloc((size_t)cg->n_subsets, sizeof(subset_cfg_t));
        for (int si = 0; si < cg->n_subsets; si++) {
            subset_cfg_t *sc = &cg->subsets[si];
            xread(sc->name, 1, 64, f);
            int32_t nsub; xread(&nsub, 4, 1, f);
            sc->n_harms = nsub;
            if (nsub > 0) xread(sc->harm_ids, 4, (size_t)nsub, f);
            sc->w_list = (witness_t *)calloc((size_t)(cg->G_r - 1), sizeof(witness_t));
            for (int k = 0; k < cg->G_r - 1; k++) {
                int32_t wh[2]; xread(wh, 4, 2, f);
                sc->w_list[k].nh_cur = wh[0]; sc->w_list[k].len = wh[1];
                sc->w_list[k].w = (double *)malloc((size_t)wh[1] * sizeof(double));
                xread(sc->w_list[k].w, 8, (size_t)wh[1], f);
            }
        }
    }
    fclose(f);
}

/* Runtime exact 105-bit dd_iv Parseval, v0_gram block-SPD & m0h orthogonality verification!
 * Catches any hand-corrupted binary (e.g. sign-flipped Gamma_j or negative v0_gram diagonal)
 * immediately at load time before any Gram matrix assembly! */
static void verify_loaded_branching_dd(const input_bundle_t *in) {
    const int nh = in->nh;
    /* 1. v0_gram_dd: symmetry, off-degree exact zero, positive diagonal, and exact dd_iv block LDL^T SPD! */
    for (int i = 0; i < nh; i++) {
        if (!(dd_to_d_dn(in->v0_gram_dd[i][i].lo) > 0.0)) {
            fprintf(stderr, "FATAL: v0_gram_dd[%d][%d] not strictly positive!\n", i, i);
            exit(12);
        }
        for (int j = i + 1; j < nh; j++) {
            dd_iv_t dsym = ddi_sub(in->v0_gram_dd[i][j], in->v0_gram_dd[j][i]);
            if (dd_to_d_dn(dsym.lo) > 0.0 || dd_to_d_up(dsym.hi) < 0.0) {
                fprintf(stderr, "FATAL: v0_gram_dd asymmetry at (%d,%d)!\n", i, j);
                exit(12);
            }
            if (in->deg[i] != in->deg[j] && !ddi_is_exact_zero(in->v0_gram_dd[i][j])) {
                fprintf(stderr, "FATAL: v0_gram_dd nonzero off-degree entry (%d,%d)!\n", i, j);
                exit(12);
            }
        }
    }
    const int deg_list[5] = {4, 6, 8, 10, 12};
    for (int di = 0; di < 5; di++) {
        int idxs[13], m = 0;
        for (int i = 0; i < nh; i++) if (in->deg[i] == deg_list[di]) idxs[m++] = i;
        if (m == 0) continue;
        dd_iv_t L[13][13], D[13];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < i; j++) {
                dd_iv_t s = in->v0_gram_dd[idxs[i]][idxs[j]];
                for (int k = 0; k < j; k++) s = ddi_sub(s, ddi_mul(ddi_mul(L[i][k], L[j][k]), D[k]));
                L[i][j] = ddi_div_pos(s, D[j]);
            }
            L[i][i] = ddi_pt(1.0);
            dd_iv_t diag = in->v0_gram_dd[idxs[i]][idxs[i]];
            for (int k = 0; k < i; k++) diag = ddi_sub(diag, ddi_mul(ddi_mul(L[i][k], L[i][k]), D[k]));
            D[i] = diag;
            if (!(dd_to_d_dn(D[i].lo) > 0.0)) {
                fprintf(stderr, "FATAL: v0_gram_dd deg=%d block not strictly PD at pivot %d!\n", deg_list[di], i);
                exit(12);
            }
        }
    }

    /* 2. Exact S^{31} monomial expectations E[z^(2a) * (1 - z^2)^q] = ((2a-1)!! * prod_{r<q}(31+2r)) / prod_{r<a+q}(32+2r) */
    dd_iv_t E_s31[13][13];
    for (int a = 0; a <= 12; a++) {
        for (int q = 0; q <= 12; q++) {
            if (a + q > 12) { E_s31[a][q] = ddi_pt(0.0); continue; }
            dd_iv_t val = ddi_pt(1.0);
            for (int r = 0; r < a; r++) val = ddi_mul(val, ddi_pt((double)(2 * r + 1)));
            for (int r = 0; r < q; r++) val = ddi_mul(val, ddi_pt((double)(31 + 2 * r)));
            for (int r = 0; r < a + q; r++) val = ddi_div_pos(val, ddi_pt((double)(32 + 2 * r)));
            E_s31[a][q] = val;
        }
    }

    /* 3. Verify EVERY shell (n2 strictly increasing, Nk > 0, m0h S^{31} orthogonality, and exact mhh S^{31} Parseval!) */
    for (int s = 0; s < in->n_shells; s++) {
        const shell_data_t *sh = &in->shells[s];
        if (sh->Nk <= 0 || sh->n2 <= 0 || (s > 0 && sh->n2 <= in->shells[s - 1].n2)) {
            fprintf(stderr, "FATAL: invalid shell metadata at s=%d (n2=%d, Nk=%lld)!\n",
                    s, sh->n2, (long long)sh->Nk);
            exit(12);
        }
        /* m0h orthogonality to constant 1 on S^{31} */
        for (int h = 0; h < nh; h++) {
            dd_iv_t acc = ddi_pt(0.0);
            for (int t = 0; t < sh->n_m0h[h]; t++) {
                int p = sh->m0h[h][t].p, q = sh->m0h[h][t].q;
                if (p & 1) continue;
                acc = ddi_add(acc, ddi_mul(sh->m0h[h][t].val, E_s31[p / 2][q]));
            }
            if (dd_to_d_dn(acc.lo) > 0.0 || dd_to_d_up(acc.hi) < 0.0 || ddi_width(acc) > 1e-18) {
                fprintf(stderr, "FATAL: m0h S31 orthogonality check failed at n2=%d h=%d!\n", sh->n2, h);
                exit(12);
            }
        }
        /* mhh exact S^{31} Parseval identity: E_{S^{31}}[P_{i1,i2}(z, z, 1 - z^2)] == Nk * v0_gram[i1][i2] */
        dd_iv_t Nk_iv = ddi_pt((double)sh->Nk);
        int pid = 0;
        for (int i1 = 0; i1 < nh; i1++) {
            for (int i2 = i1; i2 < nh; i2++, pid++) {
                dd_iv_t lhs = ddi_pt(0.0);
                for (int t = 0; t < sh->n_mhh[pid]; t++) {
                    int p12 = sh->mhh[pid][t].p1 + sh->mhh[pid][t].p2;
                    int q   = sh->mhh[pid][t].q;
                    if (p12 & 1) continue;
                    lhs = ddi_add(lhs, ddi_mul(sh->mhh[pid][t].val, E_s31[p12 / 2][q]));
                }
                dd_iv_t rhs = ddi_mul(Nk_iv, in->v0_gram_dd[i1][i2]);
                dd_iv_t diff = ddi_sub(lhs, rhs);
                double scale = fmax(1.0, fabs(ddi_mid(rhs)));
                if (dd_to_d_dn(diff.lo) > 0.0 || dd_to_d_up(diff.hi) < 0.0 || ddi_width(diff) > 1e-18 * scale) {
                    fprintf(stderr, "FATAL: S31 Parseval check failed at n2=%d pair=(%d,%d) diff=[%.3e, %.3e]!\n",
                            sh->n2, i1, i2, dd_to_d_dn(diff.lo), dd_to_d_up(diff.hi));
                    exit(12);
                }
                if (i1 == i2 && !(dd_to_d_dn(lhs.lo) > 0.0)) {
                    fprintf(stderr, "FATAL: diagonal Parseval not strictly positive at n2=%d h=%d!\n", sh->n2, i1);
                    exit(12);
                }
            }
        }
    }
}

/* Expand (z - d)^p2 inside C strictly under FE_UPWARD (for BOTH dd_iv and f64_iv)! */
static void expand_shells_in_c(input_bundle_t *in) {
    for (int s = 0; s < in->n_shells; s++) {
        shell_data_t *sh = &in->shells[s];
        sh->d2_dd = ddi_mul(ddi_pt((double)sh->n2), g_SCALE_L5_DD);
        sh->d_dd  = ddi_sqrt(sh->d2_dd);
        sh->d2_f64 = ddi_to_iv(sh->d2_dd);
        sh->d_f64  = ddi_to_iv(sh->d_dd);

        dd_iv_t nd_pows[13];
        nd_pows[0] = ddi_pt(1.0);
        dd_iv_t neg_d = ddi_neg(sh->d_dd);
        for (int r = 1; r <= 12; r++) nd_pows[r] = ddi_mul(nd_pows[r - 1], neg_d);

        /* 0-h */
        for (int h = 0; h < in->nh; h++) {
            int mp = 0, mq = 0;
            for (int p = 0; p <= 12; p++)
                for (int q = 0; q <= 6; q++)
                    sh->m0h_c1_dd[h][p][q] = sh->m0h_c2_dd[h][p][q] = ddi_pt(0.0);
            for (int t = 0; t < sh->n_m0h[h]; t++) {
                int p = sh->m0h[h][t].p, q = sh->m0h[h][t].q;
                dd_iv_t val = sh->m0h[h][t].val;
                if (p > mp) mp = p;
                if (q > mq) mq = q;
                /* cap2: (p, 0, q) unshifted */
                sh->m0h_c2_dd[h][p][q] = ddi_add(sh->m0h_c2_dd[h][p][q], val);
                /* cap1: (0, p, q) -> expand (z - d)^p */
                for (int k = 0; k <= p; k++) {
                    dd_iv_t term = ddi_mul(val, ddi_mul(ddi_pt(g_COMB[p][k]), nd_pows[p - k]));
                    sh->m0h_c1_dd[h][k][q] = ddi_add(sh->m0h_c1_dd[h][k][q], term);
                }
            }
            sh->m0h_mp[h] = mp; sh->m0h_mq[h] = mq;
            for (int p = 0; p <= mp; p++) {
                for (int q = 0; q <= mq; q++) {
                    sh->m0h_c1_f64[h][p][q] = ddi_to_iv(sh->m0h_c1_dd[h][p][q]);
                    sh->m0h_c2_f64[h][p][q] = ddi_to_iv(sh->m0h_c2_dd[h][p][q]);
                }
            }
        }

        /* h1-h2 (91 pairs) */
        for (int pid = 0; pid < 91; pid++) {
            int mp = 0, mq = 0;
            for (int p = 0; p <= 24; p++)
                for (int q = 0; q <= 12; q++)
                    sh->mhh_c1_dd[pid][p][q] = sh->mhh_c2_dd[pid][p][q] = ddi_pt(0.0);
            for (int t = 0; t < sh->n_mhh[pid]; t++) {
                int p1 = sh->mhh[pid][t].p1, p2 = sh->mhh[pid][t].p2, q = sh->mhh[pid][t].q;
                dd_iv_t val = sh->mhh[pid][t].val;
                if (p1 + p2 > mp) mp = p1 + p2;
                if (q > mq) mq = q;
                /* cap1: z^p1 (z - d)^p2 */
                for (int k = 0; k <= p2; k++) {
                    dd_iv_t term = ddi_mul(val, ddi_mul(ddi_pt(g_COMB[p2][k]), nd_pows[p2 - k]));
                    sh->mhh_c1_dd[pid][p1 + k][q] = ddi_add(sh->mhh_c1_dd[pid][p1 + k][q], term);
                }
                /* cap2: z^p2 (z - d)^p1 */
                for (int k = 0; k <= p1; k++) {
                    dd_iv_t term = ddi_mul(val, ddi_mul(ddi_pt(g_COMB[p1][k]), nd_pows[p1 - k]));
                    sh->mhh_c2_dd[pid][p2 + k][q] = ddi_add(sh->mhh_c2_dd[pid][p2 + k][q], term);
                }
            }
            sh->mhh_mp[pid] = mp; sh->mhh_mq[pid] = mq;
            for (int p = 0; p <= mp; p++) {
                for (int q = 0; q <= mq; q++) {
                    sh->mhh_c1_f64[pid][p][q] = ddi_to_iv(sh->mhh_c1_dd[pid][p][q]);
                    sh->mhh_c2_f64[pid][p][q] = ddi_to_iv(sh->mhh_c2_dd[pid][p][q]);
                }
            }
        }
    }
}

static inline dd_iv_t contract_0h_dd(const dd_iv_t J[25][13], const dd_iv_t mat[13][7], int mp, int mq) {
    dd_iv_t acc = ddi_pt(0.0);
    for (int p = 0; p <= mp; p++)
        for (int q = 0; q <= mq; q++) {
            if (ddi_is_exact_zero(mat[p][q])) continue;
            acc = ddi_add(acc, ddi_mul(mat[p][q], J[p][q]));
        }
    return acc;
}

static inline dd_iv_t contract_hh_dd(const dd_iv_t J[25][13], const dd_iv_t mat[25][13], int mp, int mq) {
    dd_iv_t acc = ddi_pt(0.0);
    for (int p = 0; p <= mp; p++)
        for (int q = 0; q <= mq; q++) {
            if (ddi_is_exact_zero(mat[p][q])) continue;
            acc = ddi_add(acc, ddi_mul(mat[p][q], J[p][q]));
        }
    return acc;
}

static inline iv_t contract_0h_f64(const iv_t J[25][13], const iv_t mat[13][7], int mp, int mq) {
    iv_t acc = iv_pt(0.0);
    for (int p = 0; p <= mp; p++)
        for (int q = 0; q <= mq; q++) {
            if (mat[p][q].lo == 0.0 && mat[p][q].hi == 0.0) continue;
            acc = iv_add(acc, iv_mul(mat[p][q], J[p][q]));
        }
    return acc;
}

static inline iv_t contract_hh_f64(const iv_t J[25][13], const iv_t mat[25][13], int mp, int mq) {
    iv_t acc = iv_pt(0.0);
    for (int p = 0; p <= mp; p++)
        for (int q = 0; q <= mq; q++) {
            if (mat[p][q].lo == 0.0 && mat[p][q].hi == 0.0) continue;
            acc = iv_add(acc, iv_mul(mat[p][q], J[p][q]));
        }
    return acc;
}

/* ============================================================================
 * 8. Radial W3_int (105-bit FE_UPWARD), BM Concave Hull, Exact BM Chord, Tail
 * ============================================================================ */

static dd_t radial_W3_int_lo_dd(dd_iv_t t_iv, dd_iv_t r_iv, const input_bundle_t *in) {
    const int M = 64;
    dd_iv_t Vr = ddi_mul(g_V32_DD, ddi_pow_uint(t_iv, 16));
    /* Check if any shell active */
    if (dd_to_d_dn(in->shells[0].d_dd.lo) >= dd_to_d_up(dd_mul_up(dd_d(2.0), r_iv.hi))) {
        return dd_min_dn(Vr.lo, dd_d(1.0));
    }
    /* For t < 1.60, simple W1 bound is already exact/tight and matches alg_eval_deg12_plusA */
    if (dd_to_d_up(t_iv.hi) < 1.60) {
        dd_iv_t ps = ddi_pt(0.0);
        for (int s = 0; s < in->n_shells; s++) {
            const shell_data_t *sh = &in->shells[s];
            if (dd_to_d_dn(sh->d_dd.lo) >= dd_to_d_up(dd_mul_up(dd_d(2.0), r_iv.hi))) break;
            dd_iv_t ov = vol_two_balls_32_dd(r_iv, r_iv, sh->d_dd, t_iv, t_iv, sh->d2_dd);
            ps = ddi_add(ps, ddi_mul(ddi_pt((double)sh->Nk), ov));
        }
        dd_iv_t fw1 = ddi_div_pos(ddi_mul(Vr, Vr), ddi_add(Vr, ps));
        return dd_min_dn(fw1.lo, dd_d(1.0));
    }

    /* Choose exact strictly increasing inner bin edges 0 = e_0 < e_1 < ... < e_{M-1} < r_iv.lo, e_M = r_iv!
     * Any exact partition 0 < e_1 < ... < e_{M-1} < r is a 100% rigorous W3_int partition! */
    dd_iv_t edges[65], edges2[65], vols[65];
    edges[0] = ddi_pt(0.0); edges2[0] = ddi_pt(0.0); vols[0] = ddi_pt(0.0);
    double r_lo_d = dd_to_d_dn(r_iv.lo);
    double prev_e = 0.0;
    for (int j = 1; j < M; j++) {
        double ej = r_lo_d * pow((double)j / (double)M, 1.0 / 32.0);
        if (ej <= prev_e) ej = nextafter(prev_e, INFINITY);
        if (ej >= r_lo_d) ej = nextafter(r_lo_d, -INFINITY);
        prev_e = ej;
        edges[j] = ddi_pt(ej);
        edges2[j] = ddi_mul(edges[j], edges[j]);
        vols[j] = ddi_mul(g_V32_DD, ddi_pow_uint(edges2[j], 16));
    }
    edges[M] = r_iv; edges2[M] = t_iv; vols[M] = Vr;

    const int bps[8] = {8, 16, 24, 32, 40, 48, 56, 64}; /* M/8 .. M */
    dd_iv_t J[8][65];
    for (int bi = 0; bi < 8; bi++) {
        int ks = bps[bi];
        J[bi][0] = ddi_pt(0.0);
        for (int j = 1; j <= M; j++) {
            dd_iv_t acc = ddi_pt(0.0);
            for (int s = 0; s < in->n_shells; s++) {
                const shell_data_t *sh = &in->shells[s];
                if (dd_to_d_dn(sh->d_dd.lo) >= dd_to_d_up(dd_add_up(edges[j].hi, edges[ks].hi))) break;
                dd_iv_t ov = vol_two_balls_32_dd(edges[j], edges[ks], sh->d_dd, edges2[j], edges2[ks], sh->d2_dd);
                acc = ddi_add(acc, ddi_mul(ddi_pt((double)sh->Nk), ov));
            }
            J[bi][j] = acc;
        }
    }

    /* 9 monotone decreasing integer schedules (exact match to alg_route4a2_audit.py!) */
    static const int n_sc = 9;
    static const int sc_len[9] = {1, 2, 3, 4, 5, 4, 6, 5, 7};
    /* bp index into bps[8]: 0=8, 1=16, 2=24, 3=32, 4=40, 5=48, 6=56, 7=64 */
    static const int sc_bi[9][7] = {
        {7},
        {3, 7},
        {1, 3, 7},
        {0, 1, 3, 7},
        {0, 1, 3, 5, 7},
        {0, 1, 3, 7},
        {0, 1, 2, 3, 5, 7},
        {0, 1, 3, 5, 7},
        {0, 1, 2, 3, 4, 5, 7}
    };
    static const int sc_di[9][7] = {
        {1},
        {1, 1},
        {2, 1, 1},
        {3, 2, 1, 1},
        {4, 3, 2, 1, 1},
        {8, 4, 2, 1},
        {12, 6, 3, 2, 1, 1},
        {20, 10, 4, 2, 1},
        {30, 12, 6, 3, 2, 1, 1}
    };

    dd_t true_best_lo = dd_d(0.0);
    for (int si = 0; si < n_sc; si++) {
        dd_t tot_lo = dd_d(0.0);
        for (int i = 0; i < M; i++) {
            int m_i = 0;
            dd_iv_t dJ = ddi_pt(0.0);
            for (int t = 0; t < sc_len[si]; t++) {
                int bi = sc_bi[si][t], di = sc_di[si][t];
                if (bps[bi] >= i + 1) m_i += di;
                dd_iv_t diffJ = ddi_sub(J[bi][i + 1], J[bi][i]);
                dJ = ddi_add(dJ, ddi_mul(ddi_pt((double)di), diffJ));
            }
            dd_iv_t nu = ddi_sub(vols[i + 1], vols[i]);
            if (dd_to_d_dn(nu.lo) <= 0.0) continue;
            /* Any integer k0 >= 0 yields a 100% rigorous convex secant lower bound! */
            double mu_est = dd_to_d_up(dJ.hi) / dd_to_d_dn(nu.lo);
            int k0 = (mu_est > 0.0) ? (int)floor(mu_est) : 0;
            if (k0 < 0) k0 = 0;
            double num_fac = (double)(m_i + 2 * k0 + 1);
            double den_int = (double)(m_i + k0) * (double)(m_i + k0 + 1);
            dd_t term_num_lo = dd_sub_dn(dd_mul_dn(dd_d(num_fac), nu.lo), dJ.hi);
            dd_t term_lo = dd_div_pos_dn(dd_mul_dn(dd_d((double)m_i), term_num_lo), dd_d(den_int));
            tot_lo = dd_add_dn(tot_lo, term_lo);
        }
        /* Both tot_lo and true_best_lo are rigorous lower bounds; pick the larger! */
        if (dd_to_d_dn(tot_lo) > dd_to_d_dn(true_best_lo)) true_best_lo = tot_lo;
    }
    return dd_min_dn(true_best_lo, dd_d(1.0));
}

/* 5 nested self-certified AM-GM lower square roots: F_lo^(1/32) <= F^(1/32) */
static inline dd_t dd_pow_1_32_dn(dd_t x) {
    if (dd_to_d_dn(x) <= 0.0) return dd_d(0.0);
    dd_t g = dd_sqrt_dn(x);
    g = dd_sqrt_dn(g);
    g = dd_sqrt_dn(g);
    g = dd_sqrt_dn(g);
    g = dd_sqrt_dn(g);
    return g;
}

/* Sound Brunn-Minkowski concave hull on g_lo[0..G_r-1] anchored at (R_cov_hi, 1.0)!
 * Every chord update uses ONLY sound lower bounds; zero geometric edge-case loopholes! */
static void bm_hull_lo_dd(int G_r, const dd_iv_t *r_iv, dd_t *g_lo, dd_t R_cov_hi) {
    /* Step 1: Enforce monotonicity g_lo[k] >= g_lo[k-1] */
    for (int k = 1; k < G_r; k++) {
        if (dd_to_d_dn(g_lo[k - 1]) > dd_to_d_dn(g_lo[k])) g_lo[k] = g_lo[k - 1];
    }
    /* Step 2: Apply ALL concave chords (a, b) with 0 <= a < k < b <= G_r (node G_r = (R_cov_hi, 1))!
     * For g_lo[a] <= g_lo[b], (1-lam)*g_a + lam*g_b = g_a + lam*(g_b - g_a) is increasing in lam,
     * so lam_lo = (r_k.lo - r_a.hi) / (r_b.hi - r_a.lo) gives a 100% rigorous lower bound! */
    for (int pass = 0; pass < 2; pass++) {
        for (int a = 0; a < G_r; a++) {
            for (int b = a + 2; b <= G_r; b++) {
                dd_t rb_hi = (b == G_r) ? R_cov_hi : r_iv[b].hi;
                dd_t gb_lo = (b == G_r) ? dd_d(1.0) : g_lo[b];
                dd_t dg_lo = dd_sub_dn(gb_lo, g_lo[a]);
                if (dd_to_d_dn(dg_lo) <= 0.0) continue;
                dd_t denom_hi = dd_sub_up(rb_hi, r_iv[a].lo);
                if (dd_to_d_dn(denom_hi) <= 0.0) continue;
                for (int k = a + 1; k < b; k++) {
                    dd_t num_lo = dd_sub_dn(r_iv[k].lo, r_iv[a].hi);
                    if (dd_to_d_dn(num_lo) <= 0.0) continue;
                    dd_t lam_lo = dd_div_pos_dn(num_lo, denom_hi);
                    dd_t cand_lo = dd_add_dn(g_lo[a], dd_mul_dn(lam_lo, dg_lo));
                    if (dd_to_d_dn(cand_lo) > dd_to_d_dn(g_lo[k])) {
                        g_lo[k] = dd_min_dn(cand_lo, dd_d(1.0));
                    }
                }
            }
        }
    }
}

/* Exact subtraction-free Brunn-Minkowski chord integral LOWER BOUND on [ra, rb]:
 *   int_{ra}^{rb} ((1-s)*ga + s*gb)^32 * 2*(ra + s*dr)*dr ds
 *   = 2*dr * (ra/33 * sum_{j=0}^{32} ga^j gb^{32-j} + dr/(33*34) * sum_{j=0}^{32} (33-j) ga^j gb^{32-j})
 * 100% monotone increasing in (ra, dr, ga, gb), ZERO subtractions! */
static dd_t bm_chord_integral_F_lo_dd(dd_t ra_lo, dd_t dr_lo, dd_t ga_lo, dd_t gb_lo) {
    if (dd_to_d_dn(dr_lo) <= 0.0) return dd_d(0.0);
    dd_t gap[33], gbp[33];
    gap[0] = dd_d(1.0); gbp[0] = dd_d(1.0);
    for (int j = 1; j <= 32; j++) {
        gap[j] = dd_mul_dn(gap[j - 1], ga_lo);
        gbp[j] = dd_mul_dn(gbp[j - 1], gb_lo);
    }
    dd_t s0 = dd_d(0.0), s1 = dd_d(0.0);
    for (int j = 0; j <= 32; j++) {
        dd_t term = dd_mul_dn(gap[j], gbp[32 - j]);
        s0 = dd_add_dn(s0, term);
        s1 = dd_add_dn(s1, dd_mul_dn(dd_d((double)(33 - j)), term));
    }
    dd_t I_const = dd_div_pos_dn(s0, dd_d(33.0));
    dd_t I_s     = dd_div_pos_dn(s1, dd_d(33.0 * 34.0));
    dd_t inner   = dd_add_dn(dd_mul_dn(ra_lo, I_const), dd_mul_dn(dr_lo, I_s));
    return dd_mul_dn(dd_mul_dn(dd_d(2.0), dr_lo), inner);
}

/* Complete certified integration of G_ub from F_lo[0..G_r-1] and proved R_cov_int^2 upper bound! */
typedef struct {
    dd_t G_stair_hi_dd;
    dd_t G_chord_hi_dd;
    dd_t tail_hi_dd;
    dd_t F_end_lo_dd;
    double F_215_lo, F_230_lo, F_250_lo;
} int_res_t;

static void integrate_G_ub_dd(
    int G_r, const dd_iv_t *t_r, const dd_iv_t *r_r,
    const dd_t *F_lo_raw, double R_cov_int2_ub,
    const input_bundle_t *in, int_res_t *out
) {
    /* Certified upper bound on R_cov: R_cov_hi >= sqrt(R_cov_int2_ub * SCALE_L5) */
    dd_iv_t t_cov_iv = ddi_mul(ddi_pt(R_cov_int2_ub), g_SCALE_L5_DD);
    dd_t R_cov_hi = dd_sqrt_up(t_cov_iv.hi);
    /* Verify ZERO shell truncation: last shell d_lo > 2 * R_cov_hi! */
    if (!(dd_to_d_dn(in->shells[in->n_shells - 1].d_dd.lo) > dd_to_d_up(dd_mul_up(dd_d(2.0), R_cov_hi)))) {
        fprintf(stderr, "FATAL: shell truncation check failed (2*R_cov >= d_max_shell)!\n");
        exit(6);
    }

    dd_t *g_lo = (dd_t *)malloc((size_t)G_r * sizeof(dd_t));
    for (int k = 0; k < G_r; k++) g_lo[k] = dd_pow_1_32_dn(F_lo_raw[k]);
    bm_hull_lo_dd(G_r, r_r, g_lo, R_cov_hi);

    dd_t *F_bm_lo = (dd_t *)malloc((size_t)G_r * sizeof(dd_t));
    for (int k = 0; k < G_r; k++) {
        dd_t v = g_lo[k];
        for (int sq = 0; sq < 5; sq++) v = dd_mul_dn(v, v);
        F_bm_lo[k] = dd_min_dn(v, dd_d(1.0));
    }

    /* Packing ball integral I0 = t_pack - v32 * t_pack^17 / 17 (on [0, t_r[0] = t_pack]) */
    dd_iv_t t_pack = t_r[0];
    dd_iv_t pack_sub = ddi_div_pos(ddi_mul(g_V32_DD, ddi_pow_uint(t_pack, 17)), ddi_pt(17.0));
    dd_t I0_hi = dd_sub_up(t_pack.hi, pack_sub.lo);

    /* Main interval [t_pack, t_end]: BOTH left-Riemann staircase AND subtraction-free BM chord! */
    dd_t I_stair_hi = dd_d(0.0);
    dd_t I_chord_hi = dd_d(0.0);
    for (int k = 0; k < G_r - 1; k++) {
        dd_t dt_hi = dd_sub_up(t_r[k + 1].hi, t_r[k].lo);
        dd_t one_m_F = dd_sub_up(dd_d(1.0), F_bm_lo[k]);
        I_stair_hi = dd_add_up(I_stair_hi, dd_mul_up(one_m_F, dt_hi));

        dd_t dr_lo = dd_sub_dn(r_r[k + 1].lo, r_r[k].hi);
        dd_t intF_lo = bm_chord_integral_F_lo_dd(r_r[k].lo, dr_lo, g_lo[k], g_lo[k + 1]);
        dd_t piece_hi = dd_sub_up(dt_hi, intF_lo);
        if (dd_to_d_up(piece_hi) < 0.0) piece_hi = dd_d(0.0);
        I_chord_hi = dd_add_up(I_chord_hi, piece_hi);
    }

    /* Tail on [t_end, R_cov_hi^2]: min(BM chord tail, 40-bin W1 tail)!
     * Note: R_cov_hi is an EXACT single real upper bound >= R_cov, so R_cov_hi^2 >= R_cov^2! */
    dd_t t_end = t_r[G_r - 1].lo; /* exact point 3.25 */
    dd_t R2_hi = dd_mul_up(R_cov_hi, R_cov_hi);
    dd_t dr_tail_lo = dd_sub_dn(R_cov_hi, r_r[G_r - 1].hi);
    dd_t intF_tail_lo = bm_chord_integral_F_lo_dd(r_r[G_r - 1].lo, dr_tail_lo, g_lo[G_r - 1], dd_d(1.0));
    dd_t I_tail_bm_hi = dd_sub_up(dd_sub_up(R2_hi, t_end), intF_tail_lo);

    /* Independent 40-subinterval W1 tail on [t_end, R2_hi] */
    dd_t I_tail_w1_hi = dd_d(0.0);
    double t_start_d = dd_to_d_dn(t_end);
    double t_stop_d  = dd_to_d_up(R2_hi);
    double prev_t = t_start_d;
    for (int j = 0; j < 40; j++) {
        double next_t = (j == 39) ? t_stop_d : (t_start_d + (t_stop_d - t_start_d) * ((double)(j + 1) / 40.0));
        dd_iv_t tj = ddi_pt(prev_t);
        dd_iv_t rj = ddi_sqrt(tj);
        dd_iv_t Vr = ddi_mul(g_V32_DD, ddi_pow_uint(tj, 16));
        dd_iv_t ps = ddi_pt(0.0);
        for (int s = 0; s < in->n_shells; s++) {
            const shell_data_t *sh = &in->shells[s];
            if (dd_to_d_dn(sh->d_dd.lo) >= dd_to_d_up(dd_mul_up(dd_d(2.0), rj.hi))) break;
            dd_iv_t ov = vol_two_balls_32_dd(rj, rj, sh->d_dd, tj, tj, sh->d2_dd);
            ps = ddi_add(ps, ddi_mul(ddi_pt((double)sh->Nk), ov));
        }
        dd_iv_t fw1 = ddi_div_pos(ddi_mul(Vr, Vr), ddi_add(Vr, ps));
        dd_t f_use = (dd_to_d_dn(fw1.lo) > dd_to_d_dn(F_bm_lo[G_r - 1])) ? fw1.lo : F_bm_lo[G_r - 1];
        f_use = dd_min_dn(f_use, dd_d(1.0));
        dd_t dtj_hi = dd_sub_up(dd_d(next_t), dd_d(prev_t));
        I_tail_w1_hi = dd_add_up(I_tail_w1_hi, dd_mul_up(dd_sub_up(dd_d(1.0), f_use), dtj_hi));
        prev_t = next_t;
    }

    /* Take smaller of two independently proved upper bounds! */
    dd_t I_tail_hi = (dd_to_d_up(I_tail_bm_hi) <= dd_to_d_up(I_tail_w1_hi)) ? I_tail_bm_hi : I_tail_w1_hi;

    dd_t G_stair_dd = dd_div_pos_up(dd_add_up(dd_add_up(I0_hi, I_stair_hi), I_tail_hi), dd_d(32.0));
    dd_t G_chord_dd = dd_div_pos_up(dd_add_up(dd_add_up(I0_hi, I_chord_hi), I_tail_hi), dd_d(32.0));

    out->G_stair_hi_dd = G_stair_dd;
    out->G_chord_hi_dd = G_chord_dd;
    out->tail_hi_dd    = dd_div_pos_up(I_tail_hi, dd_d(32.0));
    out->F_end_lo_dd   = F_bm_lo[G_r - 1];

    /* Record F_lo near t = 2.15, 2.30, 2.50 */
    out->F_215_lo = out->F_230_lo = out->F_250_lo = 0.0;
    for (int k = 0; k < G_r; k++) {
        double tk = ddi_mid(t_r[k]);
        if (fabs(tk - 2.15) < 0.02 && out->F_215_lo == 0.0) out->F_215_lo = dd_to_d_dn(F_bm_lo[k]);
        if (fabs(tk - 2.30) < 0.02 && out->F_230_lo == 0.0) out->F_230_lo = dd_to_d_dn(F_bm_lo[k]);
        if (fabs(tk - 2.50) < 0.02 && out->F_250_lo == 0.0) out->F_250_lo = dd_to_d_dn(F_bm_lo[k]);
    }
    free(g_lo); free(F_bm_lo);
}

static double radial_W3_int_lo_f64(iv_t t_iv, iv_t r_iv, const input_bundle_t *in) {
    const int M = 64;
    iv_t tp = iv_pt(1.0); for (int p = 0; p < 16; p++) tp = iv_mul(tp, t_iv);
    iv_t Vr = iv_mul(g_V32_F64, tp);
    if (in->shells[0].d_f64.lo >= up_mul(2.0, r_iv.hi)) return fmin(Vr.lo, 1.0);
    if (t_iv.hi < 1.60) {
        iv_t ps = iv_pt(0.0);
        for (int s = 0; s < in->n_shells; s++) {
            const shell_data_t *sh = &in->shells[s];
            if (sh->d_f64.lo >= up_mul(2.0, r_iv.hi)) break;
            iv_t ov = vol_two_balls_32_f64(r_iv, r_iv, sh->d_f64, t_iv, t_iv, sh->d2_f64);
            ps = iv_add(ps, iv_mul(iv_pt((double)sh->Nk), ov));
        }
        iv_t fw1 = iv_div_pos(iv_mul(Vr, Vr), iv_add(Vr, ps));
        return fmin(fw1.lo, 1.0);
    }
    iv_t edges[65], edges2[65], vols[65];
    edges[0] = iv_pt(0.0); edges2[0] = iv_pt(0.0); vols[0] = iv_pt(0.0);
    double prev_e = 0.0;
    for (int j = 1; j < M; j++) {
        double ej = r_iv.lo * pow((double)j / (double)M, 1.0 / 32.0);
        if (ej <= prev_e) ej = nextafter(prev_e, INFINITY);
        if (ej >= r_iv.lo) ej = nextafter(r_iv.lo, -INFINITY);
        prev_e = ej;
        edges[j] = iv_pt(ej); edges2[j] = iv_mul(edges[j], edges[j]);
        iv_t ep = iv_pt(1.0); for (int p = 0; p < 16; p++) ep = iv_mul(ep, edges2[j]);
        vols[j] = iv_mul(g_V32_F64, ep);
    }
    edges[M] = r_iv; edges2[M] = t_iv; vols[M] = Vr;
    const int bps[8] = {8, 16, 24, 32, 40, 48, 56, 64};
    iv_t J[8][65];
    for (int bi = 0; bi < 8; bi++) {
        int ks = bps[bi]; J[bi][0] = iv_pt(0.0);
        for (int j = 1; j <= M; j++) {
            iv_t acc = iv_pt(0.0);
            for (int s = 0; s < in->n_shells; s++) {
                const shell_data_t *sh = &in->shells[s];
                if (sh->d_f64.lo >= up_add(edges[j].hi, edges[ks].hi)) break;
                iv_t ov = vol_two_balls_32_f64(edges[j], edges[ks], sh->d_f64, edges2[j], edges2[ks], sh->d2_f64);
                acc = iv_add(acc, iv_mul(iv_pt((double)sh->Nk), ov));
            }
            J[bi][j] = acc;
        }
    }
    static const int n_sc = 9;
    static const int sc_len[9] = {1, 2, 3, 4, 5, 4, 6, 5, 7};
    static const int sc_bi[9][7] = {{7},{3,7},{1,3,7},{0,1,3,7},{0,1,3,5,7},{0,1,3,7},{0,1,2,3,5,7},{0,1,3,5,7},{0,1,2,3,4,5,7}};
    static const int sc_di[9][7] = {{1},{1,1},{2,1,1},{3,2,1,1},{4,3,2,1,1},{8,4,2,1},{12,6,3,2,1,1},{20,10,4,2,1},{30,12,6,3,2,1,1}};
    double best_lo = 0.0;
    for (int si = 0; si < n_sc; si++) {
        double tot_lo = 0.0;
        for (int i = 0; i < M; i++) {
            int m_i = 0; iv_t dJ = iv_pt(0.0);
            for (int t = 0; t < sc_len[si]; t++) {
                int bi = sc_bi[si][t], di = sc_di[si][t];
                if (bps[bi] >= i + 1) m_i += di;
                dJ = iv_add(dJ, iv_mul(iv_pt((double)di), iv_sub(J[bi][i + 1], J[bi][i])));
            }
            iv_t nu = iv_sub(vols[i + 1], vols[i]);
            if (nu.lo <= 0.0) continue;
            double mu_est = up_div(dJ.hi, nu.lo);
            int k0 = (mu_est > 0.0) ? (int)floor(mu_est) : 0;
            if (k0 < 0) k0 = 0;
            double num_fac = (double)(m_i + 2 * k0 + 1);
            double den_int = (double)(m_i + k0) * (double)(m_i + k0 + 1);
            double term_num_lo = dn_sub(dn_mul(num_fac, nu.lo), dJ.hi);
            double term_lo = dn_div(dn_mul((double)m_i, term_num_lo), den_int);
            tot_lo = dn_add(tot_lo, term_lo);
        }
        if (tot_lo > best_lo) best_lo = tot_lo;
    }
    return fmin(best_lo, 1.0);
}

static inline double f64_pow_1_32_dn(double x) {
    if (x <= 0.0) return 0.0;
    double g = f64_sqrt_dn(x);
    g = f64_sqrt_dn(g); g = f64_sqrt_dn(g); g = f64_sqrt_dn(g); g = f64_sqrt_dn(g);
    return g;
}

static double bm_chord_integral_F_lo_f64(double ra_lo, double dr_lo, double ga_lo, double gb_lo) {
    if (dr_lo <= 0.0) return 0.0;
    double gap[33], gbp[33]; gap[0] = 1.0; gbp[0] = 1.0;
    for (int j = 1; j <= 32; j++) { gap[j] = dn_mul(gap[j - 1], ga_lo); gbp[j] = dn_mul(gbp[j - 1], gb_lo); }
    double s0 = 0.0, s1 = 0.0;
    for (int j = 0; j <= 32; j++) {
        double term = dn_mul(gap[j], gbp[32 - j]);
        s0 = dn_add(s0, term);
        s1 = dn_add(s1, dn_mul((double)(33 - j), term));
    }
    double I_const = dn_div(s0, 33.0), I_s = dn_div(s1, 33.0 * 34.0);
    return dn_mul(dn_mul(2.0, dr_lo), dn_add(dn_mul(ra_lo, I_const), dn_mul(dr_lo, I_s)));
}

static void integrate_G_ub_f64(
    int G_r, const iv_t *t_r, const iv_t *r_r,
    const double *F_lo_raw, double R_cov_int2_ub,
    const input_bundle_t *in, int_res_t *out
) {
    iv_t t_cov_iv = iv_mul(iv_pt(R_cov_int2_ub), g_SCALE_L5_F64);
    double R_cov_hi = f64_sqrt_up(t_cov_iv.hi);
    if (!(in->shells[in->n_shells - 1].d_f64.lo > up_mul(2.0, R_cov_hi))) {
        fprintf(stderr, "FATAL: f64 shell truncation check failed!\n"); exit(6);
    }
    double *g_lo = (double *)malloc((size_t)G_r * sizeof(double));
    for (int k = 0; k < G_r; k++) g_lo[k] = f64_pow_1_32_dn(F_lo_raw[k]);
    for (int k = 1; k < G_r; k++) if (g_lo[k - 1] > g_lo[k]) g_lo[k] = g_lo[k - 1];
    for (int pass = 0; pass < 2; pass++) {
        for (int a = 0; a < G_r; a++) {
            for (int b = a + 2; b <= G_r; b++) {
                double rb_hi = (b == G_r) ? R_cov_hi : r_r[b].hi;
                double gb_lo = (b == G_r) ? 1.0 : g_lo[b];
                double dg_lo = dn_sub(gb_lo, g_lo[a]);
                if (dg_lo <= 0.0) continue;
                double denom_hi = up_sub(rb_hi, r_r[a].lo);
                if (denom_hi <= 0.0) continue;
                for (int k = a + 1; k < b; k++) {
                    double num_lo = dn_sub(r_r[k].lo, r_r[a].hi);
                    if (num_lo <= 0.0) continue;
                    double lam_lo = dn_div(num_lo, denom_hi);
                    double cand = dn_add(g_lo[a], dn_mul(lam_lo, dg_lo));
                    if (cand > g_lo[k]) g_lo[k] = fmin(cand, 1.0);
                }
            }
        }
    }
    double *F_bm_lo = (double *)malloc((size_t)G_r * sizeof(double));
    for (int k = 0; k < G_r; k++) {
        double v = g_lo[k]; for (int sq = 0; sq < 5; sq++) v = dn_mul(v, v);
        F_bm_lo[k] = fmin(v, 1.0);
    }
    iv_t t_pack = t_r[0], tp17 = iv_pt(1.0);
    for (int p = 0; p < 17; p++) tp17 = iv_mul(tp17, t_pack);
    iv_t pack_sub = iv_div_pos(iv_mul(g_V32_F64, tp17), iv_pt(17.0));
    double I0_hi = up_sub(t_pack.hi, pack_sub.lo);

    double I_stair_hi = 0.0, I_chord_hi = 0.0;
    for (int k = 0; k < G_r - 1; k++) {
        double dt_hi = up_sub(t_r[k + 1].hi, t_r[k].lo);
        I_stair_hi = up_add(I_stair_hi, up_mul(up_sub(1.0, F_bm_lo[k]), dt_hi));
        double dr_lo = dn_sub(r_r[k + 1].lo, r_r[k].hi);
        double intF_lo = bm_chord_integral_F_lo_f64(r_r[k].lo, dr_lo, g_lo[k], g_lo[k + 1]);
        double piece_hi = up_sub(dt_hi, intF_lo);
        if (piece_hi < 0.0) piece_hi = 0.0;
        I_chord_hi = up_add(I_chord_hi, piece_hi);
    }
    double t_end = t_r[G_r - 1].lo, R2_hi = up_mul(R_cov_hi, R_cov_hi);
    double dr_tail_lo = dn_sub(R_cov_hi, r_r[G_r - 1].hi);
    double I_tail_bm_hi = up_sub(up_sub(R2_hi, t_end), bm_chord_integral_F_lo_f64(r_r[G_r - 1].lo, dr_tail_lo, g_lo[G_r - 1], 1.0));
    double I_tail_w1_hi = 0.0, prev_t = t_end;
    for (int j = 0; j < 40; j++) {
        double next_t = (j == 39) ? R2_hi : (t_end + (R2_hi - t_end) * ((double)(j + 1) / 40.0));
        iv_t tj = iv_pt(prev_t), rj = iv_sqrt(tj), tp16 = iv_pt(1.0);
        for (int p = 0; p < 16; p++) tp16 = iv_mul(tp16, tj);
        iv_t Vr = iv_mul(g_V32_F64, tp16), ps = iv_pt(0.0);
        for (int s = 0; s < in->n_shells; s++) {
            const shell_data_t *sh = &in->shells[s];
            if (sh->d_f64.lo >= up_mul(2.0, rj.hi)) break;
            ps = iv_add(ps, iv_mul(iv_pt((double)sh->Nk), vol_two_balls_32_f64(rj, rj, sh->d_f64, tj, tj, sh->d2_f64)));
        }
        iv_t fw1 = iv_div_pos(iv_mul(Vr, Vr), iv_add(Vr, ps));
        double f_use = fmin(fmax(fw1.lo, F_bm_lo[G_r - 1]), 1.0);
        I_tail_w1_hi = up_add(I_tail_w1_hi, up_mul(up_sub(1.0, f_use), up_sub(next_t, prev_t)));
        prev_t = next_t;
    }
    double I_tail_hi = fmin(I_tail_bm_hi, I_tail_w1_hi);
    out->G_stair_hi_dd = dd_d(up_div(up_add(up_add(I0_hi, I_stair_hi), I_tail_hi), 32.0));
    out->G_chord_hi_dd = dd_d(up_div(up_add(up_add(I0_hi, I_chord_hi), I_tail_hi), 32.0));
    out->tail_hi_dd    = dd_d(up_div(I_tail_hi, 32.0));
    out->F_end_lo_dd   = dd_d(F_bm_lo[G_r - 1]);
    free(g_lo); free(F_bm_lo);
}

/* ============================================================================
 * 9. Global Gram Matrix Assembly & Certification (Engine 2: dd_iv & Engine 1: f64_iv)
 * ============================================================================ */

typedef struct {
    char cfg_name[64];
    char subset_name[64];
    int G_r, G_h, dim;
    int engine_bits; /* 53 or 105 */
    double build_sec;
    double max_M_rel_width;
    double max_ray_num_rel_width;
    double max_ray_den_rel_width;
    int    ray_den_nonpos_count;
    int    dd_in_f64_mismatches;        /* strict subset containment: M_dd ⊆ M_f64 */
    int    dd_intersect_f64_mismatches; /* non-empty intersection check */
    dd_t G_L5_chord_hi_dd, G_L5_stair_hi_dd, tail_L5_hi_dd;
    dd_t G_X5_chord_hi_dd, G_X5_stair_hi_dd, tail_X5_hi_dd;
    dd_t G_R28_chord_hi_dd;
    dd_t G_W2_only_L5_chord_hi_dd;
    dd_t F_end_lo_dd;
} cert_row_t;

static void run_config_dd_iv(
    const input_bundle_t *in, const grid_cfg_t *cg,
    cert_row_t *rows_out, int *n_rows_out,
    dd_iv_t **save_M_out, int *save_dim_out /* optional export for f64 vs dd containment check */
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    const int G_r = cg->G_r, G_h = cg->G_h, nh = in->nh;
    const int dim = G_r + nh * G_h;

    dd_iv_t *t_r = (dd_iv_t *)malloc((size_t)G_r * sizeof(dd_iv_t));
    dd_iv_t *r_r = (dd_iv_t *)malloc((size_t)G_r * sizeof(dd_iv_t));
    dd_iv_t *t_h = (dd_iv_t *)malloc((size_t)G_h * sizeof(dd_iv_t));
    dd_iv_t *r_h = (dd_iv_t *)malloc((size_t)G_h * sizeof(dd_iv_t));
    dd_iv_t *b_rad = (dd_iv_t *)malloc((size_t)G_r * sizeof(dd_iv_t));

    t_r[0] = ddi_mul(ddi_pt(6.0), g_SCALE_L5_DD);
    r_r[0] = ddi_sqrt(t_r[0]);
    b_rad[0] = ddi_mul(g_V32_DD, ddi_pow_uint(t_r[0], 16));
    for (int k = 1; k < G_r; k++) {
        t_r[k] = ddi_pt(cg->ts_r[k]);
        if (dd_to_d_dn(t_r[k].lo) <= dd_to_d_up(t_r[k - 1].hi)) {
            fprintf(stderr, "FATAL: ts_r not strictly increasing at k=%d\n", k); exit(7);
        }
        r_r[k] = ddi_sqrt(t_r[k]);
        b_rad[k] = ddi_mul(g_V32_DD, ddi_pow_uint(t_r[k], 16));
    }
    for (int j = 0; j < G_h; j++) {
        t_h[j] = ddi_pt(cg->ts_h[j]);
        if (j > 0 && dd_to_d_dn(t_h[j].lo) <= dd_to_d_up(t_h[j - 1].hi)) {
            fprintf(stderr, "FATAL: ts_h not strictly increasing at j=%d\n", j); exit(7);
        }
        r_h[j] = ddi_sqrt(t_h[j]);
    }

    dd_iv_t *M = (dd_iv_t *)calloc((size_t)dim * (size_t)dim, sizeof(dd_iv_t));
    if (!M) { fprintf(stderr, "OOM M_dd\n"); exit(8); }

    /* 1. v = 0 diagonal blocks */
    for (int a = 0; a < G_r; a++)
        for (int b = a; b < G_r; b++)
            M[(size_t)a * dim + b] = M[(size_t)b * dim + a] = b_rad[a];

    for (int i1 = 0; i1 < nh; i1++) {
        int k1 = in->deg[i1], off1 = G_r + i1 * G_h;
        for (int i2 = i1; i2 < nh; i2++) {
            int k2 = in->deg[i2], off2 = G_r + i2 * G_h;
            if (k1 != k2) continue;
            dd_iv_t g12 = in->v0_gram_dd[i1][i2];
            if (ddi_is_exact_zero(g12)) continue;
            dd_iv_t fac = ddi_mul(g_V32_DD, ddi_mul(ddi_div_pos(ddi_pt(32.0), ddi_pt((double)(32 + k1 + k2))), g12));
            for (int a = 0; a < G_h; a++) {
                for (int b = 0; b < G_h; b++) {
                    int m_idx = (a <= b) ? a : b;
                    /* rm^(32 + k1 + k2) = t_h[m_idx]^(16 + (k1+k2)/2)! Exact integer power of t! */
                    dd_iv_t val = ddi_mul(fac, ddi_pow_uint(t_h[m_idx], 16 + (k1 + k2) / 2));
                    M[(size_t)(off1 + a) * dim + (off2 + b)] = val;
                    if (i1 != i2) M[(size_t)(off2 + b) * dim + (off1 + a)] = val;
                }
            }
        }
    }

    /* 2. Active shells */
    dd_iv_t max_r = (dd_to_d_up(r_r[G_r - 1].hi) >= dd_to_d_up(r_h[G_h - 1].hi)) ? r_r[G_r - 1] : r_h[G_h - 1];
    dd_iv_t J1[25][13], J2[25][13];

    for (int s = 0; s < in->n_shells; s++) {
        const shell_data_t *sh = &in->shells[s];
        if (dd_to_d_dn(sh->d_dd.lo) >= dd_to_d_up(dd_mul_up(dd_d(2.0), max_r.hi))) continue;
        dd_iv_t d = sh->d_dd, d2 = sh->d2_dd, two_d = ddi_mul(ddi_pt(2.0), d);
        dd_iv_t Nk_iv = ddi_pt((double)sh->Nk);

        /* (a) 0-0 block */
        for (int a = 0; a < G_r; a++) {
            for (int b = a; b < G_r; b++) {
                if (dd_to_d_dn(d.lo) >= dd_to_d_up(dd_add_up(r_r[a].hi, r_r[b].hi))) continue;
                dd_iv_t val = ddi_mul(Nk_iv, vol_two_balls_32_dd(r_r[a], r_r[b], d, t_r[a], t_r[b], d2));
                M[(size_t)a * dim + b] = ddi_add(M[(size_t)a * dim + b], val);
                if (a != b) M[(size_t)b * dim + a] = M[(size_t)a * dim + b];
            }
        }

        /* (b) 0-h block */
        for (int a = 0; a < G_r; a++) {
            for (int b = 0; b < G_h; b++) {
                if (dd_to_d_dn(d.lo) >= dd_to_d_up(dd_add_up(r_r[a].hi, r_h[b].hi))) continue;
                if (dd_to_d_up(d.hi) <= dd_to_d_dn(dd_sub_dn(r_h[b].lo, r_r[a].hi))) {
                    build_J_cap_table_dd(r_r[a], ddi_neg(r_r[a]), 1, 12, 6, J1);
                    for (int ih = 0; ih < nh; ih++) {
                        dd_iv_t val = contract_0h_dd(J1, sh->m0h_c1_dd[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = ddi_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                } else if (dd_to_d_up(d.hi) <= dd_to_d_dn(dd_sub_dn(r_r[a].lo, r_h[b].hi))) {
                    build_J_cap_table_dd(r_h[b], ddi_neg(r_h[b]), 1, 12, 6, J2);
                    for (int ih = 0; ih < nh; ih++) {
                        dd_iv_t val = contract_0h_dd(J2, sh->m0h_c2_dd[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = ddi_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                } else {
                    dd_iv_t ha = ddi_div_pos(ddi_sub(ddi_add(d2, t_r[a]), t_h[b]), two_d);
                    dd_iv_t hb = ddi_div_pos(ddi_sub(ddi_add(d2, t_h[b]), t_r[a]), two_d);
                    build_J_cap_table_dd(r_r[a], ha, 0, 12, 6, J1);
                    build_J_cap_table_dd(r_h[b], hb, 0, 12, 6, J2);
                    for (int ih = 0; ih < nh; ih++) {
                        dd_iv_t v1 = contract_0h_dd(J1, sh->m0h_c1_dd[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        dd_iv_t v2 = contract_0h_dd(J2, sh->m0h_c2_dd[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        dd_iv_t val = ddi_add(v1, v2);
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = ddi_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                }
            }
        }

        /* (c) h1-h2 block */
        for (int a = 0; a < G_h; a++) {
            for (int b = a; b < G_h; b++) {
                if (dd_to_d_dn(d.lo) >= dd_to_d_up(dd_add_up(r_h[a].hi, r_h[b].hi))) continue;
                int contained = (dd_to_d_up(d.hi) <= dd_to_d_dn(dd_sub_dn(r_h[b].lo, r_h[a].hi)));
                if (contained) {
                    build_J_cap_table_dd(r_h[a], ddi_neg(r_h[a]), 1, 24, 12, J1);
                } else {
                    dd_iv_t ha = ddi_div_pos(ddi_sub(ddi_add(d2, t_h[a]), t_h[b]), two_d);
                    dd_iv_t hb = ddi_div_pos(ddi_sub(ddi_add(d2, t_h[b]), t_h[a]), two_d);
                    build_J_cap_table_dd(r_h[a], ha, 0, 24, 12, J1);
                    build_J_cap_table_dd(r_h[b], hb, 0, 24, 12, J2);
                }
                int pid = 0;
                for (int i1 = 0; i1 < nh; i1++) {
                    int off1 = G_r + i1 * G_h;
                    for (int i2 = i1; i2 < nh; i2++, pid++) {
                        int off2 = G_r + i2 * G_h;
                        dd_iv_t val = contract_hh_dd(J1, sh->mhh_c1_dd[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]);
                        if (!contained) {
                            val = ddi_add(val, contract_hh_dd(J2, sh->mhh_c2_dd[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]));
                        }
                        M[(size_t)(off1 + a) * dim + (off2 + b)] = ddi_add(M[(size_t)(off1 + a) * dim + (off2 + b)], val);
                        if (i1 == i2) {
                            if (a != b) M[(size_t)(off1 + b) * dim + (off1 + a)] = M[(size_t)(off1 + a) * dim + (off1 + b)];
                        } else {
                            M[(size_t)(off2 + b) * dim + (off1 + a)] = M[(size_t)(off1 + a) * dim + (off2 + b)];
                            if (a < b) {
                                dd_iv_t val_ba = contained
                                    ? contract_hh_dd(J1, sh->mhh_c2_dd[pid], sh->mhh_mp[pid], sh->mhh_mq[pid])
                                    : ddi_add(
                                        contract_hh_dd(J2, sh->mhh_c1_dd[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]),
                                        contract_hh_dd(J1, sh->mhh_c2_dd[pid], sh->mhh_mp[pid], sh->mhh_mq[pid])
                                      );
                                M[(size_t)(off1 + b) * dim + (off2 + a)] = ddi_add(M[(size_t)(off1 + b) * dim + (off2 + a)], val_ba);
                                M[(size_t)(off2 + a) * dim + (off1 + b)] = M[(size_t)(off1 + b) * dim + (off2 + a)];
                            }
                        }
                    }
                }
            }
        }
    }

    /* Precompute certified radial W3_int lower bounds ONCE for this grid */
    dd_t *F_w3_lo = (dd_t *)malloc((size_t)G_r * sizeof(dd_t));
    F_w3_lo[0] = b_rad[0].lo;
    for (int k = 1; k < G_r; k++) F_w3_lo[k] = radial_W3_int_lo_dd(t_r[k], r_r[k], in);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double build_sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);

    /* Evaluate EVERY subset using frozen witness weights w_k! */
    for (int si = 0; si < cg->n_subsets; si++) {
        const subset_cfg_t *sc = &cg->subsets[si];
        cert_row_t *row = &rows_out[(*n_rows_out)++];
        memset(row, 0, sizeof(*row));
        strncpy(row->cfg_name, cg->name, 63);
        strncpy(row->subset_name, sc->name, 63);
        row->G_r = G_r; row->G_h = G_h; row->dim = G_r + sc->n_harms * G_h;
        row->engine_bits = 105;
        row->build_sec = build_sec;

        /* Measure max relative interval width of M_sub over this subset */
        int *sub_all = (int *)malloc((size_t)row->dim * sizeof(int));
        int ns_all = 0;
        for (int k = 0; k < G_r; k++) sub_all[ns_all++] = k;
        for (int hi = 0; hi < sc->n_harms; hi++)
            for (int j = 0; j < G_h; j++) sub_all[ns_all++] = G_r + sc->harm_ids[hi] * G_h + j;

        double max_m_rel = 0.0;
        for (int i = 0; i < ns_all; i++) {
            double diag_i = fabs(ddi_mid(M[(size_t)sub_all[i] * dim + sub_all[i]]));
            for (int j = i; j < ns_all; j++) {
                double diag_j = fabs(ddi_mid(M[(size_t)sub_all[j] * dim + sub_all[j]]));
                double scale = sqrt(diag_i * diag_j);
                double w_ij = ddi_width(M[(size_t)sub_all[i] * dim + sub_all[j]]);
                if (scale > 0.0 && w_ij / scale > max_m_rel) max_m_rel = w_ij / scale;
            }
        }
        row->max_M_rel_width = max_m_rel;
        free(sub_all);

        dd_t *F_w2_lo = (dd_t *)malloc((size_t)G_r * sizeof(dd_t));
        dd_t *F_comb_lo = (dd_t *)malloc((size_t)G_r * sizeof(dd_t));
        F_w2_lo[0] = b_rad[0].lo;
        F_comb_lo[0] = b_rad[0].lo;

        int *idxs = (int *)malloc((size_t)row->dim * sizeof(int));
        for (int k = 1; k < G_r; k++) {
            const witness_t *wt = &sc->w_list[k - 1];
            /* Strictly verify every harmonic ball included in wt is supported inside B(0, r_k)! */
            if (wt->nh_cur < 0 || wt->nh_cur > G_h) {
                fprintf(stderr, "FATAL: invalid nh_cur=%d\n", wt->nh_cur); exit(9);
            }
            for (int j = 0; j < wt->nh_cur; j++) {
                if (dd_to_d_up(t_h[j].hi) > dd_to_d_dn(t_r[k].lo)) {
                    fprintf(stderr, "FATAL: harmonic ball exceeds B(0, r_k)!\n"); exit(9);
                }
            }
            int nidx = 0;
            for (int r = 0; r <= k; r++) idxs[nidx++] = r;
            for (int hi = 0; hi < sc->n_harms; hi++)
                for (int j = 0; j < wt->nh_cur; j++) idxs[nidx++] = G_r + sc->harm_ids[hi] * G_h + j;
            if (nidx != wt->len) { fprintf(stderr, "FATAL: witness len mismatch\n"); exit(9); }

            /* Evaluate exact interval numerator w^T b and denominator w^T M w! */
            dd_iv_t num = ddi_pt(0.0);
            for (int i = 0; i <= k; i++) {
                num = ddi_add(num, ddi_mul(ddi_pt(wt->w[i]), b_rad[i]));
            }
            dd_iv_t den = ddi_pt(0.0);
            for (int i = 0; i < nidx; i++) {
                dd_iv_t wi = ddi_pt(wt->w[i]);
                dd_iv_t row_acc = ddi_pt(0.0);
                int gi = idxs[i];
                for (int j = 0; j < nidx; j++) {
                    row_acc = ddi_add(row_acc, ddi_mul(M[(size_t)gi * dim + idxs[j]], ddi_pt(wt->w[j])));
                }
                den = ddi_add(den, ddi_mul(wi, row_acc));
            }

            double nrw = ddi_width(num) / fmax(fabs(ddi_mid(num)), 1e-300);
            double drw = ddi_width(den) / fmax(fabs(ddi_mid(den)), 1e-300);
            if (nrw > row->max_ray_num_rel_width) row->max_ray_num_rel_width = nrw;
            if (drw > row->max_ray_den_rel_width) row->max_ray_den_rel_width = drw;

            if (dd_to_d_dn(num.lo) > 0.0 && dd_to_d_dn(den.lo) > 0.0) {
                /* F(r_k) >= (num.lo)^2 / den.hi! */
                dd_t n2_lo = dd_mul_dn(num.lo, num.lo);
                dd_t f_lo = dd_div_pos_dn(n2_lo, den.hi);
                if (dd_to_d_dn(f_lo) > 1.0) {
                    fprintf(stderr, "FATAL: invalid Rayleigh lower bound > 1 at k=%d (f_lo=%.15f)\n",
                            k, dd_to_d_dn(f_lo));
                    exit(14);
                }
                F_w2_lo[k] = f_lo;
            } else {
                row->ray_den_nonpos_count++;
                F_w2_lo[k] = dd_d(0.0);
            }
            F_comb_lo[k] = (dd_to_d_dn(F_w2_lo[k]) > dd_to_d_dn(F_w3_lo[k])) ? F_w2_lo[k] : F_w3_lo[k];
        }
        free(idxs);

        int_res_t res_L5, res_X5, res_R28, res_W2;
        /* Proved R_cov_int^2 upper bounds from 4A-Alg (strictly rounded up at 12th decimal!):
         *   L_5:        27.2762386987063 <= 27.276238698707
         *   L_5^(x^5):  27.1013960444662 <= 27.101396044467
         *   Elementary: 28.0 (5-line proof) */
        integrate_G_ub_dd(G_r, t_r, r_r, F_comb_lo, 27.276238698707, in, &res_L5);
        integrate_G_ub_dd(G_r, t_r, r_r, F_comb_lo, 27.101396044467, in, &res_X5);
        integrate_G_ub_dd(G_r, t_r, r_r, F_comb_lo, 28.0,            in, &res_R28);
        integrate_G_ub_dd(G_r, t_r, r_r, F_w2_lo,   27.276238698707, in, &res_W2);

        row->G_L5_chord_hi_dd        = res_L5.G_chord_hi_dd;
        row->G_L5_stair_hi_dd        = res_L5.G_stair_hi_dd;
        row->tail_L5_hi_dd           = res_L5.tail_hi_dd;
        row->G_X5_chord_hi_dd        = res_X5.G_chord_hi_dd;
        row->G_X5_stair_hi_dd        = res_X5.G_stair_hi_dd;
        row->tail_X5_hi_dd           = res_X5.tail_hi_dd;
        row->G_R28_chord_hi_dd       = res_R28.G_chord_hi_dd;
        row->G_W2_only_L5_chord_hi_dd = res_W2.G_chord_hi_dd;
        row->F_end_lo_dd             = res_L5.F_end_lo_dd;

        free(F_w2_lo); free(F_comb_lo);
    }

    if (save_M_out) { *save_M_out = M; *save_dim_out = dim; }
    else free(M);
    free(t_r); free(r_r); free(t_h); free(r_h); free(b_rad); free(F_w3_lo);
}

/* Engine 1: Pure 53-bit IEEE-754 double FE_UPWARD diagnostic across the Fine harmonic ladder!
 * Also cross-checks containment: every 105-bit dd_iv entry MUST lie inside the 53-bit f64_iv entry! */
static void run_config_f64_iv(
    const input_bundle_t *in, const grid_cfg_t *cg,
    const dd_iv_t *M_dd_ref, int dim_ref,
    cert_row_t *rows_out, int *n_rows_out
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    const int G_r = cg->G_r, G_h = cg->G_h, nh = in->nh;
    const int dim = G_r + nh * G_h;

    iv_t *t_r = (iv_t *)malloc((size_t)G_r * sizeof(iv_t));
    iv_t *r_r = (iv_t *)malloc((size_t)G_r * sizeof(iv_t));
    iv_t *t_h = (iv_t *)malloc((size_t)G_h * sizeof(iv_t));
    iv_t *r_h = (iv_t *)malloc((size_t)G_h * sizeof(iv_t));
    iv_t *b_rad = (iv_t *)malloc((size_t)G_r * sizeof(iv_t));

    t_r[0] = iv_mul(iv_pt(6.0), g_SCALE_L5_F64);
    r_r[0] = iv_sqrt(t_r[0]);
    for (int k = 1; k < G_r; k++) {
        t_r[k] = iv_pt(cg->ts_r[k]);
        if (t_r[k].lo <= t_r[k - 1].hi) {
            fprintf(stderr, "FATAL: f64 ts_r not strictly increasing at k=%d\n", k); exit(7);
        }
        r_r[k] = iv_sqrt(t_r[k]);
    }
    for (int k = 0; k < G_r; k++) {
        iv_t tp = iv_pt(1.0); for (int p = 0; p < 16; p++) tp = iv_mul(tp, t_r[k]);
        b_rad[k] = iv_mul(g_V32_F64, tp);
    }
    for (int j = 0; j < G_h; j++) {
        t_h[j] = iv_pt(cg->ts_h[j]);
        if (j > 0 && t_h[j].lo <= t_h[j - 1].hi) {
            fprintf(stderr, "FATAL: f64 ts_h not strictly increasing at j=%d\n", j); exit(7);
        }
        r_h[j] = iv_sqrt(t_h[j]);
    }

    iv_t *M = (iv_t *)calloc((size_t)dim * (size_t)dim, sizeof(iv_t));
    for (int a = 0; a < G_r; a++)
        for (int b = a; b < G_r; b++) M[(size_t)a * dim + b] = M[(size_t)b * dim + a] = b_rad[a];

    for (int i1 = 0; i1 < nh; i1++) {
        int k1 = in->deg[i1], off1 = G_r + i1 * G_h;
        for (int i2 = i1; i2 < nh; i2++) {
            int k2 = in->deg[i2], off2 = G_r + i2 * G_h;
            if (k1 != k2) continue;
            iv_t g12 = in->v0_gram_f64[i1][i2];
            if (g12.lo == 0.0 && g12.hi == 0.0) continue;
            iv_t fac = iv_mul(g_V32_F64, iv_mul(iv_div_pos(iv_pt(32.0), iv_pt((double)(32 + k1 + k2))), g12));
            for (int a = 0; a < G_h; a++) {
                for (int b = 0; b < G_h; b++) {
                    int m_idx = (a <= b) ? a : b;
                    iv_t tp = iv_pt(1.0);
                    for (int p = 0; p < 16 + (k1 + k2) / 2; p++) tp = iv_mul(tp, t_h[m_idx]);
                    iv_t val = iv_mul(fac, tp);
                    M[(size_t)(off1 + a) * dim + (off2 + b)] = val;
                    if (i1 != i2) M[(size_t)(off2 + b) * dim + (off1 + a)] = val;
                }
            }
        }
    }

    iv_t max_r = (r_r[G_r - 1].hi >= r_h[G_h - 1].hi) ? r_r[G_r - 1] : r_h[G_h - 1];
    iv_t J1[25][13], J2[25][13];

    for (int s = 0; s < in->n_shells; s++) {
        const shell_data_t *sh = &in->shells[s];
        if (sh->d_f64.lo >= up_mul(2.0, max_r.hi)) continue;
        iv_t d = sh->d_f64, d2 = sh->d2_f64, two_d = iv_mul(iv_pt(2.0), d), Nk_iv = iv_pt((double)sh->Nk);

        for (int a = 0; a < G_r; a++) {
            for (int b = a; b < G_r; b++) {
                if (d.lo >= up_add(r_r[a].hi, r_r[b].hi)) continue;
                /* Use dd cap vol narrowed to f64_iv? NO! Pure 53-bit f64_iv! */
                iv_t ov;
                if (d.hi <= dn_sub(r_r[b].lo, r_r[a].hi)) ov = b_rad[a];
                else if (d.hi <= dn_sub(r_r[a].lo, r_r[b].hi)) ov = b_rad[b];
                else {
                    iv_t ha = iv_div_pos(iv_sub(iv_add(d2, t_r[a]), t_r[b]), two_d);
                    iv_t hb = iv_div_pos(iv_sub(iv_add(d2, t_r[b]), t_r[a]), two_d);
                    build_J_cap_table_f64(r_r[a], ha, 0, 0, 0, J1);
                    build_J_cap_table_f64(r_r[b], hb, 0, 0, 0, J2);
                    ov = iv_add(J1[0][0], J2[0][0]);
                }
                iv_t val = iv_mul(Nk_iv, ov);
                M[(size_t)a * dim + b] = iv_add(M[(size_t)a * dim + b], val);
                if (a != b) M[(size_t)b * dim + a] = M[(size_t)a * dim + b];
            }
        }
        for (int a = 0; a < G_r; a++) {
            for (int b = 0; b < G_h; b++) {
                if (d.lo >= up_add(r_r[a].hi, r_h[b].hi)) continue;
                if (d.hi <= dn_sub(r_h[b].lo, r_r[a].hi)) {
                    build_J_cap_table_f64(r_r[a], iv_neg(r_r[a]), 1, 12, 6, J1);
                    for (int ih = 0; ih < nh; ih++) {
                        iv_t val = contract_0h_f64(J1, sh->m0h_c1_f64[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = iv_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                } else if (d.hi <= dn_sub(r_r[a].lo, r_h[b].hi)) {
                    build_J_cap_table_f64(r_h[b], iv_neg(r_h[b]), 1, 12, 6, J2);
                    for (int ih = 0; ih < nh; ih++) {
                        iv_t val = contract_0h_f64(J2, sh->m0h_c2_f64[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]);
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = iv_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                } else {
                    iv_t ha = iv_div_pos(iv_sub(iv_add(d2, t_r[a]), t_h[b]), two_d);
                    iv_t hb = iv_div_pos(iv_sub(iv_add(d2, t_h[b]), t_r[a]), two_d);
                    build_J_cap_table_f64(r_r[a], ha, 0, 12, 6, J1);
                    build_J_cap_table_f64(r_h[b], hb, 0, 12, 6, J2);
                    for (int ih = 0; ih < nh; ih++) {
                        iv_t val = iv_add(
                            contract_0h_f64(J1, sh->m0h_c1_f64[ih], sh->m0h_mp[ih], sh->m0h_mq[ih]),
                            contract_0h_f64(J2, sh->m0h_c2_f64[ih], sh->m0h_mp[ih], sh->m0h_mq[ih])
                        );
                        size_t col = (size_t)(G_r + ih * G_h + b);
                        M[(size_t)a * dim + col] = iv_add(M[(size_t)a * dim + col], val);
                        M[col * dim + a] = M[(size_t)a * dim + col];
                    }
                }
            }
        }
        for (int a = 0; a < G_h; a++) {
            for (int b = a; b < G_h; b++) {
                if (d.lo >= up_add(r_h[a].hi, r_h[b].hi)) continue;
                int contained = (d.hi <= dn_sub(r_h[b].lo, r_h[a].hi));
                if (contained) {
                    build_J_cap_table_f64(r_h[a], iv_neg(r_h[a]), 1, 24, 12, J1);
                } else {
                    iv_t ha = iv_div_pos(iv_sub(iv_add(d2, t_h[a]), t_h[b]), two_d);
                    iv_t hb = iv_div_pos(iv_sub(iv_add(d2, t_h[b]), t_h[a]), two_d);
                    build_J_cap_table_f64(r_h[a], ha, 0, 24, 12, J1);
                    build_J_cap_table_f64(r_h[b], hb, 0, 24, 12, J2);
                }
                int pid = 0;
                for (int i1 = 0; i1 < nh; i1++) {
                    int off1 = G_r + i1 * G_h;
                    for (int i2 = i1; i2 < nh; i2++, pid++) {
                        int off2 = G_r + i2 * G_h;
                        iv_t val = contract_hh_f64(J1, sh->mhh_c1_f64[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]);
                        if (!contained) val = iv_add(val, contract_hh_f64(J2, sh->mhh_c2_f64[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]));
                        M[(size_t)(off1 + a) * dim + (off2 + b)] = iv_add(M[(size_t)(off1 + a) * dim + (off2 + b)], val);
                        if (i1 == i2) {
                            if (a != b) M[(size_t)(off1 + b) * dim + (off1 + a)] = M[(size_t)(off1 + a) * dim + (off1 + b)];
                        } else {
                            M[(size_t)(off2 + b) * dim + (off1 + a)] = M[(size_t)(off1 + a) * dim + (off2 + b)];
                            if (a < b) {
                                iv_t vba = contained
                                    ? contract_hh_f64(J1, sh->mhh_c2_f64[pid], sh->mhh_mp[pid], sh->mhh_mq[pid])
                                    : iv_add(
                                        contract_hh_f64(J2, sh->mhh_c1_f64[pid], sh->mhh_mp[pid], sh->mhh_mq[pid]),
                                        contract_hh_f64(J1, sh->mhh_c2_f64[pid], sh->mhh_mp[pid], sh->mhh_mq[pid])
                                      );
                                M[(size_t)(off1 + b) * dim + (off2 + a)] = iv_add(M[(size_t)(off1 + b) * dim + (off2 + a)], vba);
                                M[(size_t)(off2 + a) * dim + (off1 + b)] = M[(size_t)(off1 + b) * dim + (off2 + a)];
                            }
                        }
                    }
                }
            }
        }
    }

    /* Cross-check strict subset containment (f64.lo <= dd.lo && dd.hi <= f64.hi) AND intersection! */
    int subset_mismatches = 0;
    int intersect_mismatches = 0;
    if (M_dd_ref && dim_ref == dim) {
        for (size_t idx = 0; idx < (size_t)dim * (size_t)dim; idx++) {
            double dd_lo = dd_to_d_dn(M_dd_ref[idx].lo);
            double dd_hi = dd_to_d_up(M_dd_ref[idx].hi);
            if (M[idx].lo > dd_hi || M[idx].hi < dd_lo) intersect_mismatches++;
            if (M[idx].lo > dd_lo || M[idx].hi < dd_hi) subset_mismatches++;
        }
    }
    if (subset_mismatches != 0 || intersect_mismatches != 0) {
        fprintf(stderr, "FATAL: f64_iv vs dd_iv strict subset containment check failed (subset=%d, intersect=%d)!\n",
                subset_mismatches, intersect_mismatches);
        exit(11);
    }

    /* 100% pure 53-bit IEEE-754 double FE_UPWARD radial W3_int (ZERO dd_iv code in Engine 1!) */
    double *F_w3_lo = (double *)malloc((size_t)G_r * sizeof(double));
    F_w3_lo[0] = b_rad[0].lo;
    for (int k = 1; k < G_r; k++) F_w3_lo[k] = radial_W3_int_lo_f64(t_r[k], r_r[k], in);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double build_sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);

    for (int si = 0; si < cg->n_subsets; si++) {
        const subset_cfg_t *sc = &cg->subsets[si];
        cert_row_t *row = &rows_out[(*n_rows_out)++];
        memset(row, 0, sizeof(*row));
        strncpy(row->cfg_name, cg->name, 63);
        strncpy(row->subset_name, sc->name, 63);
        row->G_r = G_r; row->G_h = G_h; row->dim = G_r + sc->n_harms * G_h;
        row->engine_bits = 53;
        row->build_sec = build_sec;
        row->dd_in_f64_mismatches = subset_mismatches;
        row->dd_intersect_f64_mismatches = intersect_mismatches;

        int *sub_all = (int *)malloc((size_t)row->dim * sizeof(int));
        int ns_all = 0;
        for (int k = 0; k < G_r; k++) sub_all[ns_all++] = k;
        for (int hi = 0; hi < sc->n_harms; hi++)
            for (int j = 0; j < G_h; j++) sub_all[ns_all++] = G_r + sc->harm_ids[hi] * G_h + j;

        double max_m_rel = 0.0;
        for (int i = 0; i < ns_all; i++) {
            double di = fabs(0.5 * (M[(size_t)sub_all[i] * dim + sub_all[i]].lo + M[(size_t)sub_all[i] * dim + sub_all[i]].hi));
            for (int j = i; j < ns_all; j++) {
                double dj = fabs(0.5 * (M[(size_t)sub_all[j] * dim + sub_all[j]].lo + M[(size_t)sub_all[j] * dim + sub_all[j]].hi));
                double sc_ij = sqrt(di * dj);
                double w_ij = up_sub(M[(size_t)sub_all[i] * dim + sub_all[j]].hi, M[(size_t)sub_all[i] * dim + sub_all[j]].lo);
                if (sc_ij > 0.0 && w_ij / sc_ij > max_m_rel) max_m_rel = w_ij / sc_ij;
            }
        }
        row->max_M_rel_width = max_m_rel;
        free(sub_all);

        double *F_w2_lo = (double *)malloc((size_t)G_r * sizeof(double));
        double *F_comb_lo = (double *)malloc((size_t)G_r * sizeof(double));
        F_w2_lo[0] = b_rad[0].lo;
        F_comb_lo[0] = b_rad[0].lo;

        int *idxs = (int *)malloc((size_t)row->dim * sizeof(int));
        for (int k = 1; k < G_r; k++) {
            const witness_t *wt = &sc->w_list[k - 1];
            /* Strictly verify every harmonic ball included in wt is supported inside B(0, r_k)! */
            if (wt->nh_cur < 0 || wt->nh_cur > G_h) {
                fprintf(stderr, "FATAL: f64 invalid nh_cur=%d\n", wt->nh_cur); exit(9);
            }
            for (int j = 0; j < wt->nh_cur; j++) {
                if (t_h[j].hi > t_r[k].lo) {
                    fprintf(stderr, "FATAL: f64 harmonic ball exceeds B(0, r_k)!\n"); exit(9);
                }
            }
            int nidx = 0;
            for (int r = 0; r <= k; r++) idxs[nidx++] = r;
            for (int hi = 0; hi < sc->n_harms; hi++)
                for (int j = 0; j < wt->nh_cur; j++) idxs[nidx++] = G_r + sc->harm_ids[hi] * G_h + j;
            if (nidx != wt->len) { fprintf(stderr, "FATAL: f64 witness len mismatch\n"); exit(9); }

            iv_t num = iv_pt(0.0);
            for (int i = 0; i <= k; i++) num = iv_add(num, iv_mul(iv_pt(wt->w[i]), b_rad[i]));
            iv_t den = iv_pt(0.0);
            for (int i = 0; i < nidx; i++) {
                iv_t wi = iv_pt(wt->w[i]), ra = iv_pt(0.0);
                int gi = idxs[i];
                for (int j = 0; j < nidx; j++) ra = iv_add(ra, iv_mul(M[(size_t)gi * dim + idxs[j]], iv_pt(wt->w[j])));
                den = iv_add(den, iv_mul(wi, ra));
            }
            double nrw = up_sub(num.hi, num.lo) / fmax(fabs(0.5 * (num.lo + num.hi)), 1e-300);
            double drw = up_sub(den.hi, den.lo) / fmax(fabs(0.5 * (den.lo + den.hi)), 1e-300);
            if (nrw > row->max_ray_num_rel_width) row->max_ray_num_rel_width = nrw;
            if (drw > row->max_ray_den_rel_width) row->max_ray_den_rel_width = drw;

            if (num.lo > 0.0 && den.lo > 0.0) {
                double f_lo = dn_div(dn_mul(num.lo, num.lo), den.hi);
                if (f_lo > 1.0) {
                    fprintf(stderr, "FATAL: f64 invalid Rayleigh lower bound > 1 at k=%d (f_lo=%.15f)\n", k, f_lo);
                    exit(14);
                }
                F_w2_lo[k] = f_lo;
            } else {
                row->ray_den_nonpos_count++;
                F_w2_lo[k] = 0.0;
            }
            F_comb_lo[k] = fmax(F_w2_lo[k], F_w3_lo[k]);
        }
        free(idxs);

        int_res_t res_L5, res_X5, res_R28, res_W2;
        integrate_G_ub_f64(G_r, t_r, r_r, F_comb_lo, 27.276238698707, in, &res_L5);
        integrate_G_ub_f64(G_r, t_r, r_r, F_comb_lo, 27.101396044467, in, &res_X5);
        integrate_G_ub_f64(G_r, t_r, r_r, F_comb_lo, 28.0,            in, &res_R28);
        integrate_G_ub_f64(G_r, t_r, r_r, F_w2_lo,   27.276238698707, in, &res_W2);
        row->G_L5_chord_hi_dd        = res_L5.G_chord_hi_dd;
        row->G_L5_stair_hi_dd        = res_L5.G_stair_hi_dd;
        row->tail_L5_hi_dd           = res_L5.tail_hi_dd;
        row->G_X5_chord_hi_dd        = res_X5.G_chord_hi_dd;
        row->G_X5_stair_hi_dd        = res_X5.G_stair_hi_dd;
        row->tail_X5_hi_dd           = res_X5.tail_hi_dd;
        row->G_R28_chord_hi_dd       = res_R28.G_chord_hi_dd;
        row->G_W2_only_L5_chord_hi_dd = res_W2.G_chord_hi_dd;
        row->F_end_lo_dd             = res_L5.F_end_lo_dd;

        free(F_w2_lo); free(F_comb_lo);
    }

    free(M); free(t_r); free(r_r); free(t_h); free(r_h); free(b_rad); free(F_w3_lo);
}

/* ============================================================================
 * 10. Comprehensive Self-Test Suite (FPCR + dd_iv + Cap Continuity + BM Chord)
 * ============================================================================ */

static int run_full_self_tests(void) {
    set_round_up();
    int ok_up = verify_round_up_active();
    set_round_dn();
    int ok_dn = verify_round_dn_active();
    set_round_up();
    if (!ok_up || !ok_dn || !verify_round_up_active()) {
        fprintf(stderr, "FATAL: Hardware FPCR directed-rounding self-test FAILED!\n");
        return 0;
    }

    init_certified_constants();

    /* Check Machin pi against known 35-digit pi */
    double pi_lo = dd_to_d_dn(g_PI_DD.lo), pi_hi = dd_to_d_up(g_PI_DD.hi);
    if (!(pi_lo <= 3.141592653589793 && pi_hi >= 3.1415926535897935 && ddi_width(g_PI_DD) < 1e-29)) {
        fprintf(stderr, "FATAL: Machin pi self-test failed (w=%.3e)!\n", ddi_width(g_PI_DD));
        return 0;
    }

    /* Check dd_iv arithmetic invariants across 10,000 varied values */
    uint64_t st = 0x123456789ABCDEF0ULL;
    for (int it = 0; it < 10000; it++) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double a = 0.05 + (double)(st & 0xFFFFFFu) / (double)0x1000000u * 50.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double b = 0.05 + (double)(st & 0xFFFFFFu) / (double)0x1000000u * 50.0;
        if (it & 1) a = -a;
        dd_iv_t A = ddi_div_pos(ddi_pt(a), ddi_pt(3.0));
        dd_iv_t B = ddi_div_pos(ddi_pt(b), ddi_pt(7.0));
        /* (A + B) - B must enclose A */
        dd_iv_t C = ddi_sub(ddi_add(A, B), B);
        if (dd_to_d_dn(C.lo) > dd_to_d_up(A.hi) || dd_to_d_up(C.hi) < dd_to_d_dn(A.lo)) {
            fprintf(stderr, "FATAL: dd_iv add/sub failed at it=%d\n", it); return 0;
        }
        /* (A * B) / B must enclose A */
        dd_iv_t D = ddi_div_pos(ddi_mul(A, B), B);
        if (dd_to_d_dn(D.lo) > dd_to_d_up(A.hi) || dd_to_d_up(D.hi) < dd_to_d_dn(A.lo)) {
            fprintf(stderr, "FATAL: dd_iv mul/div failed at it=%d\n", it); return 0;
        }
        /* sqrt(B)^2 must enclose B */
        dd_iv_t sq = ddi_sqrt(B);
        dd_iv_t sq2 = ddi_mul(sq, sq);
        if (dd_to_d_dn(sq2.lo) > dd_to_d_up(B.hi) || dd_to_d_up(sq2.hi) < dd_to_d_dn(B.lo)) {
            fprintf(stderr, "FATAL: dd_iv sqrt failed at it=%d\n", it); return 0;
        }
    }

    /* Check Formula A vs Formula B continuity at c = 0.6 +/- 1e-12 for K = 16..28! */
    dd_iv_t Ia[32], Ib[32];
    int_sin_even_pt_dd(dd_d(0.600000000001), 16, 28, Ia); /* Formula A */
    int_sin_even_pt_dd(dd_d(0.599999999999), 16, 28, Ib); /* Formula B */
    for (int K = 16; K <= 28; K++) {
        /* Since I_K(c) is decreasing in c, I_K(0.6 - 1e-12) > I_K(0.6 + 1e-12) and diff ~ O(1e-12) */
        double diff = ddi_mid(Ib[K]) - ddi_mid(Ia[K]);
        double rel_w_a = ddi_width(Ia[K]) / fmax(ddi_mid(Ia[K]), 1e-300);
        double rel_w_b = ddi_width(Ib[K]) / fmax(ddi_mid(Ib[K]), 1e-300);
        if (!(diff > 0.0 && diff / ddi_mid(Ia[K]) < 1e-9 && rel_w_a < 1e-26 && rel_w_b < 1e-20)) {
            fprintf(stderr, "FATAL: cap Formula A/B continuity failed at K=%d (rel_w_a=%.2e, rel_w_b=%.2e)\n", K, rel_w_a, rel_w_b);
            return 0;
        }
    }

    /* Also verify pure 53-bit f64 Formula A/B continuity at c = 0.6 */
    iv_t Fa[32], Fb[32];
    int_sin_even_pt_f64(0.6000000001, 16, 28, Fa);
    int_sin_even_pt_f64(0.5999999999, 16, 28, Fb);
    for (int K = 16; K <= 28; K++) {
        if (!(Fb[K].hi > Fa[K].lo && (Fa[K].hi - Fa[K].lo) / fmax(Fa[K].lo, 1e-300) < 1e-12)) {
            fprintf(stderr, "FATAL: f64 cap Formula A/B continuity failed at K=%d\n", K);
            return 0;
        }
    }

    /* Check BM chord identity at ga = gb = 1 on exact dyadic [1.5, 1.75]: 1.75^2 - 1.5^2 = 0.8125! */
    dd_t bm_chk = bm_chord_integral_F_lo_dd(dd_d(1.5), dd_d(0.25), dd_d(1.0), dd_d(1.0));
    dd_t bm_gap = dd_sub_up(dd_d(0.8125), bm_chk);
    if (!(dd_to_d_dn(bm_chk) <= 0.8125 && dd_to_d_up(bm_gap) < 1e-28)) {
        fprintf(stderr, "FATAL: BM chord identity self-test failed (gap=%.3e)!\n", dd_to_d_up(bm_gap));
        return 0;
    }

    /* Self-test exact directed decimal formatters under active FE_UPWARD */
    char tbuf1[64], tbuf2[64], tbuf3[64];
    fmt_dd_fixed_dn(dd_d(0.9999758072468164), 12, tbuf1, sizeof(tbuf1));
    fmt_dd_fixed_up(dd_d(0.0664261486306561), 15, tbuf2, sizeof(tbuf2));
    fmt_dd_sci_up(dd_div_pos_up(dd_d(1.0), dd_d(3.0)), 6, tbuf3, sizeof(tbuf3));
    if (strcmp(tbuf1, "0.999975807246") != 0 || strcmp(tbuf2, "0.066426148630657") != 0 || strcmp(tbuf3, "3.333334e-01") != 0) {
        fprintf(stderr, "FATAL: directed decimal formatter self-test failed (%s, %s, %s)!\n", tbuf1, tbuf2, tbuf3);
        return 0;
    }

    return 1;
}

typedef struct {
    char G_L5_chord[32], G_L5_stair[32], tail_L5[32];
    char G_X5_chord[32], G_X5_stair[32], tail_X5[32];
    char G_R28_chord[32], G_W2_only[32], F_end_lo[32];
    char G_L5_short[32], G_X5_short[32], G_W2_short[32];
    char max_M_w[32], max_num_w[32], max_den_w[32];
} fmt_row_t;

int main(int argc, char **argv) {
    const char *in_path = "fe_upward_inputs.bin";
    const char *json_out = "receipt_l5_fe_upward.json";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) json_out = argv[++i];
    }

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    if (!run_full_self_tests()) return 1;

    input_bundle_t in;
    load_inputs(in_path, &in);
    verify_loaded_branching_dd(&in);
    expand_shells_in_c(&in);

    cert_row_t rows[32];
    int n_rows = 0;

    /* 1. Compact grid (dim=335, 357) in 105-bit dd_iv FE_UPWARD */
    run_config_dd_iv(&in, &in.configs[0], rows, &n_rows, NULL, NULL);

    /* 2. Fine grid (dim=531 + full degree ladder) in 105-bit dd_iv FE_UPWARD */
    dd_iv_t *M_fine_dd = NULL;
    int dim_fine = 0;
    run_config_dd_iv(&in, &in.configs[1], rows, &n_rows, &M_fine_dd, &dim_fine);

    /* 3. Fine grid full degree ladder in pure 53-bit double FE_UPWARD (honest width diagnostic + strict subset xcheck!) */
    run_config_f64_iv(&in, &in.configs[1], M_fine_dd, dim_fine, rows, &n_rows);
    free(M_fine_dd);

    /* Format EVERY certified UB/LB string while FE_UPWARD is STILL ACTIVE using integer-digit
     * ceil/floor + dd_t self-checks (100% immune to libc printf rounding bugs!) */
    if (!verify_round_up_active()) {
        fprintf(stderr, "FATAL: FE_UPWARD lost before directed decimal formatting!\n");
        return 1;
    }
    char pi_w_s[32], scale_w_s[32];
    fmt_dd_sci_up(dd_sub_up(g_PI_DD.hi, g_PI_DD.lo), 6, pi_w_s, sizeof(pi_w_s));
    fmt_dd_sci_up(dd_sub_up(g_SCALE_L5_DD.hi, g_SCALE_L5_DD.lo), 6, scale_w_s, sizeof(scale_w_s));

    fmt_row_t frows[32];
    for (int i = 0; i < n_rows; i++) {
        const cert_row_t *r = &rows[i];
        fmt_row_t *fr = &frows[i];
        fmt_dd_fixed_up(r->G_L5_chord_hi_dd,         15, fr->G_L5_chord,  sizeof(fr->G_L5_chord));
        fmt_dd_fixed_up(r->G_L5_stair_hi_dd,         15, fr->G_L5_stair,  sizeof(fr->G_L5_stair));
        fmt_dd_sci_up  (r->tail_L5_hi_dd,             6, fr->tail_L5,     sizeof(fr->tail_L5));
        fmt_dd_fixed_up(r->G_X5_chord_hi_dd,         15, fr->G_X5_chord,  sizeof(fr->G_X5_chord));
        fmt_dd_fixed_up(r->G_X5_stair_hi_dd,         15, fr->G_X5_stair,  sizeof(fr->G_X5_stair));
        fmt_dd_sci_up  (r->tail_X5_hi_dd,             6, fr->tail_X5,     sizeof(fr->tail_X5));
        fmt_dd_fixed_up(r->G_R28_chord_hi_dd,        15, fr->G_R28_chord, sizeof(fr->G_R28_chord));
        fmt_dd_fixed_up(r->G_W2_only_L5_chord_hi_dd, 15, fr->G_W2_only,   sizeof(fr->G_W2_only));
        fmt_dd_fixed_dn(r->F_end_lo_dd,              12, fr->F_end_lo,    sizeof(fr->F_end_lo));
        fmt_dd_fixed_up(r->G_L5_chord_hi_dd,          9, fr->G_L5_short,  sizeof(fr->G_L5_short));
        fmt_dd_fixed_up(r->G_X5_chord_hi_dd,          9, fr->G_X5_short,  sizeof(fr->G_X5_short));
        fmt_dd_fixed_up(r->G_W2_only_L5_chord_hi_dd,  9, fr->G_W2_short,  sizeof(fr->G_W2_short));
        fmt_dd_sci_up  (dd_d(r->max_M_rel_width),       6, fr->max_M_w,   sizeof(fr->max_M_w));
        fmt_dd_sci_up  (dd_d(r->max_ray_num_rel_width), 6, fr->max_num_w, sizeof(fr->max_num_w));
        fmt_dd_sci_up  (dd_d(r->max_ray_den_rel_width), 6, fr->max_den_w, sizeof(fr->max_den_w));
    }

    /* Only restore FE_TONEAREST AFTER all certified decimal strings have been formatted & verified! */
    set_round_near();
    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double total_sec = (t_end.tv_sec - t_start.tv_sec) + 1e-9 * (t_end.tv_nsec - t_start.tv_nsec);

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_mib = (double)ru.ru_maxrss / (1024.0 * 1024.0); /* bytes on macOS */

    printf("==========================================================================================================================\n");
    printf("THEOREM 4A INDEPENDENT HARDWARE FE_UPWARD / FE_DOWNWARD CERTIFIER (Total=%.2fs, Peak RSS=%.1f MiB, 1 CPU core)\n",
           total_sec, peak_rss_mib);
    printf("Self-Tests: FPCR(scalar+FMA+NEON)=PASS | Machin_pi(w=%s)=PASS | SCALE_L5^16=PASS | Parseval/SPD=PASS | DirFmt=PASS\n",
           pi_w_s);
    printf("==========================================================================================================================\n\n");

    printf("%-17s %-16s | bits dim | %-11s %-11s %-11s | maxM_rel   maxDen_rel nonpos sub_mis int_mis\n",
           "Grid", "Subset", "G_ub(L_5)", "G_ub(X5)", "W2only(L5)");
    printf("-----------------------------------+----------+-------------------------------------+---------------------------------------------\n");
    for (int i = 0; i < n_rows; i++) {
        const cert_row_t *r = &rows[i];
        const fmt_row_t *fr = &frows[i];
        printf("%-17s %-16s | %4d %3d | %s %s %s | %.2e   %.2e   %d      %d       %d\n",
               r->cfg_name, r->subset_name, r->engine_bits, r->dim,
               fr->G_L5_short, fr->G_X5_short, fr->G_W2_short,
               r->max_M_rel_width, r->max_ray_den_rel_width, r->ray_den_nonpos_count,
               r->dd_in_f64_mismatches, r->dd_intersect_f64_mismatches);
    }

    /* Write JSON receipt using strictly directed-rounded decimal strings! */
    FILE *jf = fopen(json_out, "w");
    if (!jf) { perror("fopen json_out"); exit(10); }
    fprintf(jf, "{\n");
    fprintf(jf, "  \"certifier\": \"cert_l5_fe_upward.c\",\n");
    fprintf(jf, "  \"compiler_flags\": \"clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off\",\n");
    fprintf(jf, "  \"zero_mc\": true, \"zero_uncertified_quadrature\": true, \"zero_shell_truncation\": true, \"zero_libm_transcendentals\": true,\n");
    fprintf(jf, "  \"hw_fpcr_self_test_passed\": true,\n");
    fprintf(jf, "  \"load_time_parseval_spd_passed\": true,\n");
    fprintf(jf, "  \"directed_decimal_rounding\": true,\n");
    fprintf(jf, "  \"machin_pi_width\": %s,\n", pi_w_s);
    fprintf(jf, "  \"scale_l5_width\": %s,\n", scale_w_s);
    fprintf(jf, "  \"proved_rcov_int2_L5_used\": 27.276238698707,\n");
    fprintf(jf, "  \"proved_rcov_int2_X5_used\": 27.101396044467,\n");
    fprintf(jf, "  \"total_wall_seconds\": %.3f,\n", total_sec);
    fprintf(jf, "  \"peak_rss_mib\": %.2f,\n", peak_rss_mib);
    fprintf(jf, "  \"results\": [\n");
    for (int i = 0; i < n_rows; i++) {
        const cert_row_t *r = &rows[i];
        const fmt_row_t *fr = &frows[i];
        fprintf(jf,
            "    {\"grid\": \"%s\", \"subset\": \"%s\", \"engine_bits\": %d, \"G_r\": %d, \"G_h\": %d, \"dim\": %d, "
            "\"build_seconds\": %.3f, \"G_L5_chord_ub\": %s, \"G_L5_stair_ub\": %s, \"tail_L5_ub\": %s, "
            "\"G_X5_chord_ub\": %s, \"G_X5_stair_ub\": %s, \"tail_X5_ub\": %s, "
            "\"G_R28_chord_ub\": %s, \"G_W2_only_L5_chord_ub\": %s, \"F_end_lo\": %s, "
            "\"max_M_rel_width\": %s, \"max_ray_num_rel_width\": %s, \"max_ray_den_rel_width\": %s, "
            "\"ray_den_nonpos_count\": %d, \"dd_subset_f64_mismatches\": %d, \"dd_intersect_f64_mismatches\": %d}%s\n",
            r->cfg_name, r->subset_name, r->engine_bits, r->G_r, r->G_h, r->dim,
            r->build_sec, fr->G_L5_chord, fr->G_L5_stair, fr->tail_L5,
            fr->G_X5_chord, fr->G_X5_stair, fr->tail_X5,
            fr->G_R28_chord, fr->G_W2_only, fr->F_end_lo,
            fr->max_M_w, fr->max_num_w, fr->max_den_w,
            r->ray_den_nonpos_count, r->dd_in_f64_mismatches, r->dd_intersect_f64_mismatches,
            i < n_rows - 1 ? "," : "");
    }
    fprintf(jf, "  ]\n}\n");
    fclose(jf);
    printf("\n[SAVED] %s\n", json_out);
    return 0;
}
