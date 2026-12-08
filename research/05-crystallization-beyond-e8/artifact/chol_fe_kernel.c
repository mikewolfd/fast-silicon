/*
 * Separate translation unit for pure uncontracted IEEE-754 lower-triangular L * L^T
 * and Frobenius error accumulation under the caller's active hardware FPCR.RMode.
 * Compiled with: clang -O3 -frounding-math -fno-fast-math -ffp-contract=off -c chol_fe_kernel.c
 *
 * Uses exact transpose L_T[k*n + j] = L[j*n + k] so NEON loads along j..j+3 are
 * 100% contiguous 128-bit vld1q_f64 loads (zero scalar gathers!), while preserving
 * the EXACT k = 0..j summation order -> 100% BIT-FOR-BIT EQUAL to scalar reference!
 */

#include <fenv.h>
#include <math.h>
#include <stddef.h>

#pragma STDC FENV_ACCESS ON

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

void llt_lower_tri_active_round(int n, const double * restrict L, double * restrict LT, double * restrict out) {
    /* Pad LT row stride to avoid power-of-2 L1 cache set aliasing (e.g. n=576 -> ld=584)! */
    int ld = ((n + 7) & ~7);
    if ((ld & 63) == 0) ld += 8;
    for (int j = 0; j < n; ++j) {
        const double *Lj = L + (size_t)j * (size_t)n;
        for (int k = 0; k <= j; ++k) {
            LT[(size_t)k * (size_t)ld + (size_t)j] = Lj[k];
        }
    }

#if defined(__aarch64__)
    int i = 0;
    for (; i + 3 < n; i += 4) {
        const double *L0 = L + (size_t)(i + 0) * (size_t)n;
        const double *L1 = L + (size_t)(i + 1) * (size_t)n;
        const double *L2 = L + (size_t)(i + 2) * (size_t)n;
        const double *L3 = L + (size_t)(i + 3) * (size_t)n;
        double *O0 = out + (size_t)(i + 0) * (size_t)n;
        double *O1 = out + (size_t)(i + 1) * (size_t)n;
        double *O2 = out + (size_t)(i + 2) * (size_t)n;
        double *O3 = out + (size_t)(i + 3) * (size_t)n;

        int j = 0;
        for (; j + 3 <= i; j += 4) {
            float64x2_t c00 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0);
            float64x2_t c20 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0);
            float64x2_t c30 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0);

            const double *pB = LT + (size_t)j;
            for (int k = 0; k <= j; ++k, pB += ld) {
                float64x2_t b01 = vld1q_f64(pB);
                float64x2_t b23 = vld1q_f64(pB + 2);
                float64x2_t a0 = vdupq_n_f64(L0[k]);
                float64x2_t a1 = vdupq_n_f64(L1[k]);
                float64x2_t a2 = vdupq_n_f64(L2[k]);
                float64x2_t a3 = vdupq_n_f64(L3[k]);
                c00 = vaddq_f64(c00, vmulq_f64(a0, b01));
                c02 = vaddq_f64(c02, vmulq_f64(a0, b23));
                c10 = vaddq_f64(c10, vmulq_f64(a1, b01));
                c12 = vaddq_f64(c12, vmulq_f64(a1, b23));
                c20 = vaddq_f64(c20, vmulq_f64(a2, b01));
                c22 = vaddq_f64(c22, vmulq_f64(a2, b23));
                c30 = vaddq_f64(c30, vmulq_f64(a3, b01));
                c32 = vaddq_f64(c32, vmulq_f64(a3, b23));
            }
            double s00 = vgetq_lane_f64(c00, 0), s01 = vgetq_lane_f64(c00, 1);
            double s02 = vgetq_lane_f64(c02, 0), s03 = vgetq_lane_f64(c02, 1);
            double s10 = vgetq_lane_f64(c10, 0), s11 = vgetq_lane_f64(c10, 1);
            double s12 = vgetq_lane_f64(c12, 0), s13 = vgetq_lane_f64(c12, 1);
            double s20 = vgetq_lane_f64(c20, 0), s21 = vgetq_lane_f64(c20, 1);
            double s22 = vgetq_lane_f64(c22, 0), s23 = vgetq_lane_f64(c22, 1);
            double s30 = vgetq_lane_f64(c30, 0), s31 = vgetq_lane_f64(c30, 1);
            double s32 = vgetq_lane_f64(c32, 0), s33 = vgetq_lane_f64(c32, 1);

            {
                int k = j + 1;
                double a0 = L0[k], a1 = L1[k], a2 = L2[k], a3 = L3[k];
                double b1 = pB[1], b2 = pB[2], b3 = pB[3];
                s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
                s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
                s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
                s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
                pB += ld;
            }
            {
                int k = j + 2;
                double a0 = L0[k], a1 = L1[k], a2 = L2[k], a3 = L3[k];
                double b2 = pB[2], b3 = pB[3];
                s02 += a0 * b2; s03 += a0 * b3;
                s12 += a1 * b2; s13 += a1 * b3;
                s22 += a2 * b2; s23 += a2 * b3;
                s32 += a3 * b2; s33 += a3 * b3;
                pB += ld;
            }
            {
                int k = j + 3;
                double b3 = pB[3];
                s03 += L0[k] * b3; s13 += L1[k] * b3; s23 += L2[k] * b3; s33 += L3[k] * b3;
            }

            O0[j+0] = s00; O0[j+1] = s01; O0[j+2] = s02; O0[j+3] = s03;
            O1[j+0] = s10; O1[j+1] = s11; O1[j+2] = s12; O1[j+3] = s13;
            O2[j+0] = s20; O2[j+1] = s21; O2[j+2] = s22; O2[j+3] = s23;
            O3[j+0] = s30; O3[j+1] = s31; O3[j+2] = s32; O3[j+3] = s33;
        }
        for (int r = i; r < i + 4; ++r) {
            const double *Lr = L + (size_t)r * (size_t)n;
            double *Or = out + (size_t)r * (size_t)n;
            for (int c = j; c <= r; ++c) {
                const double *Lc = L + (size_t)c * (size_t)n;
                double acc = 0.0;
                for (int k = 0; k <= c; ++k) acc = acc + Lr[k] * Lc[k];
                Or[c] = acc;
            }
        }
    }
    for (; i < n; ++i) {
        const double *Li = L + (size_t)i * (size_t)n;
        double *Oi = out + (size_t)i * (size_t)n;
        for (int j = 0; j <= i; ++j) {
            const double *Lj = L + (size_t)j * (size_t)n;
            double acc = 0.0;
            for (int k = 0; k <= j; ++k) acc = acc + Li[k] * Lj[k];
            Oi[j] = acc;
        }
    }
#else
    for (int i = 0; i < n; ++i) {
        const double *Li = L + (size_t)i * (size_t)n;
        double *Oi = out + (size_t)i * (size_t)n;
        for (int j = 0; j <= i; ++j) {
            const double *Lj = L + (size_t)j * (size_t)n;
            double acc = 0.0;
            for (int k = 0; k <= j; ++k) acc = acc + Li[k] * Lj[k];
            Oi[j] = acc;
        }
    }
#endif
}

double fro_norm_from_bounds_upward(
    int n,
    const double * restrict B,
    const double * restrict dot_hi,
    const double * restrict dot_lo
) {
    double sum_sq_up = 0.0;
    for (int i = 0; i < n; ++i) {
        const double *Bi = B + (size_t)i * (size_t)n;
        const double *Hi = dot_hi + (size_t)i * (size_t)n;
        const double *Lo = dot_lo + (size_t)i * (size_t)n;
        for (int j = 0; j <= i; ++j) {
            double bij = Bi[j];
            double d1 = Hi[j] - bij;
            double d2 = bij - Lo[j];
            double e = (d1 > d2) ? d1 : d2;
            if (e < 0.0) e = 0.0;
            double e2 = e * e;
            sum_sq_up = sum_sq_up + ((i == j) ? e2 : (2.0 * e2));
        }
    }
    return sqrt(sum_sq_up);
}
