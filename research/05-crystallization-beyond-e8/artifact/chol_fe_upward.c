/*
 * Fast 3-fesetround Hardware IEEE-754 Directed-Rounding (FE_UPWARD / FE_DOWNWARD)
 * Cholesky Residual Verifier.
 * Calls external TU chol_fe_kernel.c across strict fesetround() barriers:
 *   1. fesetround(FE_UPWARD)   -> llt_lower_tri_active_round(n, L, g_buf_hi)
 *   2. fesetround(FE_DOWNWARD) -> llt_lower_tri_active_round(n, L, g_buf_lo)
 *   3. fesetround(FE_UPWARD)   -> fro_norm_from_bounds_upward(n, B, g_buf_hi, g_buf_lo)
 * Preserves 100% BIT-FOR-BIT EQUALITY with original per-entry reference implementation!
 */

#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#pragma STDC FENV_ACCESS ON

extern void llt_lower_tri_active_round(int n, const double *L, double *LT, double *out);
extern double fro_norm_from_bounds_upward(int n, const double *B, const double *dot_hi, const double *dot_lo);

static double *g_buf_hi = NULL;
static double *g_buf_lo = NULL;
static double *g_buf_lt = NULL;
static size_t  g_buf_cap = 0;

static int ensure_tri_bufs(size_t needed) {
    if (needed <= g_buf_cap) return 0;
    free(g_buf_hi);
    free(g_buf_lo);
    free(g_buf_lt);
    g_buf_hi = (double *)malloc(needed * sizeof(double));
    g_buf_lo = (double *)malloc(needed * sizeof(double));
    g_buf_lt = (double *)malloc(needed * sizeof(double));
    if (!g_buf_hi || !g_buf_lo || !g_buf_lt) {
        free(g_buf_hi); free(g_buf_lo); free(g_buf_lt);
        g_buf_hi = g_buf_lo = g_buf_lt = NULL;
        g_buf_cap = 0;
        return -1;
    }
    g_buf_cap = needed;
    return 0;
}

double chol_residual_fro_fe_upward(int n, const double *B, const double *L) {
    size_t mat_len = (size_t)n * (size_t)(n + 16);
    if (ensure_tri_bufs(mat_len) != 0) return -1.0;

    int prev_mode = fegetround();

    fesetround(FE_UPWARD);
    __asm__ __volatile__("" ::: "memory");
    llt_lower_tri_active_round(n, L, g_buf_lt, g_buf_hi);

    __asm__ __volatile__("" ::: "memory");
    fesetround(FE_DOWNWARD);
    __asm__ __volatile__("" ::: "memory");
    llt_lower_tri_active_round(n, L, g_buf_lt, g_buf_lo);

    __asm__ __volatile__("" ::: "memory");
    fesetround(FE_UPWARD);
    __asm__ __volatile__("" ::: "memory");
    double fro_up = fro_norm_from_bounds_upward(n, B, g_buf_hi, g_buf_lo);

    __asm__ __volatile__("" ::: "memory");
    fesetround(prev_mode);
    return fro_up;
}

/* Original per-entry reference implementation (kept for bit-for-bit parity audit!). */
double chol_residual_fro_fe_upward_ref(int n, const double *B, const double *L) {
    int prev_mode = fegetround();
    double sum_sq_up = 0.0;

    for (int i = 0; i < n; ++i) {
        const double *Li = L + (size_t)i * (size_t)n;
        for (int j = 0; j <= i; ++j) {
            const double *Lj = L + (size_t)j * (size_t)n;
            int kmax = (i < j) ? i : j;

            fesetround(FE_UPWARD);
            double dot_hi = 0.0;
            for (int k = 0; k <= kmax; ++k) {
                volatile double prod = Li[k] * Lj[k];
                dot_hi = dot_hi + prod;
            }

            fesetround(FE_DOWNWARD);
            double dot_lo = 0.0;
            for (int k = 0; k <= kmax; ++k) {
                volatile double prod = Li[k] * Lj[k];
                dot_lo = dot_lo + prod;
            }

            fesetround(FE_UPWARD);
            double bij = B[(size_t)i * (size_t)n + (size_t)j];
            volatile double d1 = dot_hi - bij;
            volatile double d2 = bij - dot_lo;
            double e = (d1 > d2) ? d1 : d2;
            if (e < 0.0) e = 0.0;
            volatile double e2 = e * e;
            sum_sq_up = sum_sq_up + ((i == j) ? e2 : (2.0 * e2));
        }
    }

    fesetround(FE_UPWARD);
    double fro_up = sqrt(sum_sq_up);
    fesetround(prev_mode);
    return fro_up;
}

double fe_upward_liveness_diff(void) {
    int prev_mode = fegetround();
    volatile double one = 1.0, three = 3.0;
    fesetround(FE_UPWARD);
    __asm__ __volatile__("" ::: "memory");
    volatile double up = one / three;
    fesetround(FE_DOWNWARD);
    __asm__ __volatile__("" ::: "memory");
    volatile double dn = one / three;
    fesetround(prev_mode);
    return up - dn;
}
