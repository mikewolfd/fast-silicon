/*
 * Exact Parallel-Tempering (Replica-Exchange) MCMC on S^23 for Leech Lattice Lambda_24.
 * Target at rung k: pi_k(omega) proportional to (R(omega)^2)^{beta_k}, where beta_k = 11 + p_k/2
 * (and rung 0 has beta_0 = 0: pure Unif(S^23), refreshed i.i.d. every sweep!).
 * Uses 100% exact C Leech ray-exit (leech_cvp.c), zero approximations, zero fallbacks.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Include exact CVP & ray-exit directly for full inlining */
#include "leech_cvp.c"

/* Fast deterministic xoshiro256** PRNG */
typedef struct { uint64_t s[4]; } rng_t;

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(rng_t *r) {
    const uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static void rng_seed(rng_t *r, uint64_t seed) {
    /* splitmix64 */
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline double rng_u01(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_norm(rng_t *r) {
    double u1 = rng_u01(r);
    if (u1 < 1e-300) u1 = 1e-300;
    double u2 = rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static void sample_unit_s23(rng_t *r, double *w) {
    double n2 = 0.0;
    for (int i = 0; i < 24; i++) {
        double g = rng_norm(r);
        w[i] = g;
        n2 += g * g;
    }
    double inv = 1.0 / sqrt(n2);
    for (int i = 0; i < 24; i++) w[i] *= inv;
}

static inline int eval_ray_s23(const double *w, double *out_R2, double *out_logR2, int *out_shell) {
    double thit = 0.0;
    int64_t vn2 = 0;
    int rc = leech_ray_exit_single(w, &thit, &vn2, NULL);
    if (rc != 0 || (vn2 != 32 && vn2 != 48)) return -1;
    double r2 = (thit * thit) * 0.125;
    *out_R2 = r2;
    *out_logR2 = log(r2);
    *out_shell = (vn2 == 48) ? 6 : 4;
    return 0;
}

static void apply_random_golay_sign_flip(rng_t *r, double *w) {
    int idx = (int)(rng_next(r) & 4095ULL);
    uint32_t cw = (uint32_t)GOLAY_B0[idx]
                | ((uint32_t)GOLAY_B1[idx] << 8)
                | ((uint32_t)GOLAY_B2[idx] << 16);
    for (int i = 0; i < 24; i++) {
        if ((cw >> i) & 1) w[i] = -w[i];
    }
}

/*
 * Run one complete parallel-tempering chain across K rungs betas[0..K-1] (betas[0] == 0.0).
 * Outputs per-rung sums over n_prod sweeps:
 *   out_mean_R2[k], out_mean_th6[k], out_mean_margin_true[k], out_mean_margin_1sh[k],
 *   out_mh_acc[k], out_swap_acc[k] (for k=0..K-2), out_max_R2[k]
 * Also records n_blocks block means (size K * n_blocks) for block-SE diagnostics!
 * Returns total ray-exit failures (MUST be 0!).
 */
int leech_run_pt_chain(
    int K, const double *betas, const double *p_vals,
    int n_burn, int n_prod, int n_blocks, uint64_t seed,
    double *out_mean_R2, double *out_mean_th6,
    double *out_mean_mtrue, double *out_mean_m1sh,
    double *out_mh_acc, double *out_swap_acc, double *out_max_R2,
    double *out_block_th6, double *out_block_R2
) {
    rng_t rng;
    rng_seed(&rng, seed);

    double *W = (double *)malloc((size_t)K * 24 * sizeof(double));
    double *R2 = (double *)malloc((size_t)K * sizeof(double));
    double *logR2 = (double *)malloc((size_t)K * sizeof(double));
    int *shell = (int *)malloc((size_t)K * sizeof(int));
    double *sigma = (double *)malloc((size_t)K * sizeof(double));
    double *mh_try = (double *)calloc((size_t)K, sizeof(double));
    double *mh_acc = (double *)calloc((size_t)K, sizeof(double));
    double *burn_try = (double *)calloc((size_t)K, sizeof(double));
    double *burn_acc = (double *)calloc((size_t)K, sizeof(double));
    double *sw_try = (double *)calloc((size_t)K, sizeof(double));
    double *sw_acc = (double *)calloc((size_t)K, sizeof(double));

    int n_fail = 0;
    for (int k = 0; k < K; k++) {
        sample_unit_s23(&rng, W + k * 24);
        if (eval_ray_s23(W + k * 24, &R2[k], &logR2[k], &shell[k]) != 0) n_fail++;
        /* Conical vertex scaling: angular scale ~ 1 / (beta + 6) */
        sigma[k] = (betas[k] <= 0.0) ? 1.0 : (0.6 / (betas[k] + 6.0));
        out_mean_R2[k] = 0.0;
        out_mean_th6[k] = 0.0;
        out_mean_mtrue[k] = 0.0;
        out_mean_m1sh[k] = 0.0;
        out_max_R2[k] = R2[k];
    }

    int block_len = n_prod / n_blocks;
    for (int i = 0; i < K * n_blocks; i++) {
        out_block_th6[i] = 0.0;
        out_block_R2[i] = 0.0;
    }

    double prop[24];
    int total_sweeps = n_burn + n_prod;
    int adapt_end = (n_burn * 7) / 10;

    for (int sw = 0; sw < total_sweeps; sw++) {
        /* 1. Rung 0: exact i.i.d. uniform S^23 refresh! */
        sample_unit_s23(&rng, W);
        if (eval_ray_s23(W, &R2[0], &logR2[0], &shell[0]) != 0) n_fail++;

        /* 2. Local symmetric spherical random-walk MH on rungs 1..K-1 (2 steps per sweep) */
        for (int k = 1; k < K; k++) {
            double *wk = W + k * 24;
            double sk = sigma[k];
            double bk = betas[k];
            for (int rep = 0; rep < 2; rep++) {
                double n2 = 0.0;
                for (int i = 0; i < 24; i++) {
                    double v = wk[i] + sk * rng_norm(&rng);
                    prop[i] = v;
                    n2 += v * v;
                }
                double inv = 1.0 / sqrt(n2);
                for (int i = 0; i < 24; i++) prop[i] *= inv;

                double pr2, plog, dlog;
                int psh;
                if (eval_ray_s23(prop, &pr2, &plog, &psh) != 0) {
                    n_fail++;
                    continue;
                }
                dlog = bk * (plog - logR2[k]);
                if (sw >= n_burn) mh_try[k] += 1.0;
                else if (sw < adapt_end) burn_try[k] += 1.0;
                if (dlog >= 0.0 || rng_u01(&rng) < exp(dlog)) {
                    memcpy(wk, prop, 24 * sizeof(double));
                    R2[k] = pr2;
                    logR2[k] = plog;
                    shell[k] = psh;
                    if (sw >= n_burn) mh_acc[k] += 1.0;
                    else if (sw < adapt_end) burn_acc[k] += 1.0;
                }
            }
            /* Exact Co_0 Golay sign-flip symmetry move (100% acceptance, preserves R^2 and shell!) */
            apply_random_golay_sign_flip(&rng, wk);
        }

        /* Adapt step sizes ONLY during first 70% of burn-in (then freeze permanently!) */
        if (sw < adapt_end && sw > 0 && (sw % 100) == 0) {
            for (int k = 1; k < K; k++) {
                if (burn_try[k] > 0.0) {
                    double rate = burn_acc[k] / burn_try[k];
                    if (rate < 0.25) sigma[k] *= 0.72;
                    else if (rate > 0.48) sigma[k] *= 1.35;
                    if (sigma[k] > 1.0) sigma[k] = 1.0;
                    if (sigma[k] < 1e-7) sigma[k] = 1e-7;
                    burn_try[k] = 0.0;
                    burn_acc[k] = 0.0;
                }
            }
        }

        /* 3. Adjacent replica-exchange swaps (alternating parity) */
        int start_k = sw & 1;
        for (int k = start_k; k < K - 1; k += 2) {
            double d = (betas[k + 1] - betas[k]) * (logR2[k] - logR2[k + 1]);
            if (sw >= n_burn) sw_try[k] += 1.0;
            if (d >= 0.0 || rng_u01(&rng) < exp(d)) {
                /* Swap states k <-> k+1 */
                double tmpW[24];
                memcpy(tmpW, W + k * 24, 24 * sizeof(double));
                memcpy(W + k * 24, W + (k + 1) * 24, 24 * sizeof(double));
                memcpy(W + (k + 1) * 24, tmpW, 24 * sizeof(double));
                double tr = R2[k]; R2[k] = R2[k + 1]; R2[k + 1] = tr;
                double tl = logR2[k]; logR2[k] = logR2[k + 1]; logR2[k + 1] = tl;
                int ts = shell[k]; shell[k] = shell[k + 1]; shell[k + 1] = ts;
                if (sw >= n_burn) sw_acc[k] += 1.0;
            }
        }

        /* 4. Production recording */
        if (sw >= n_burn) {
            int prod_idx = sw - n_burn;
            int blk = prod_idx / block_len;
            if (blk >= n_blocks) blk = n_blocks - 1;
            for (int k = 0; k < K; k++) {
                double r2 = R2[k];
                double is6 = (shell[k] == 6) ? 1.0 : 0.0;
                double rho2 = (shell[k] == 6) ? 1.5 : 1.0;
                double p = p_vals[k];
                double fac = (22.0 + p) / (24.0 + p);
                out_mean_R2[k] += r2;
                out_mean_th6[k] += is6;
                out_mean_mtrue[k] += fac * ((48.0 / 25.0) * rho2 - r2);
                out_mean_m1sh[k] += fac * ((48.0 / 25.0) - r2);
                if (r2 > out_max_R2[k]) out_max_R2[k] = r2;
                out_block_th6[k * n_blocks + blk] += is6;
                out_block_R2[k * n_blocks + blk] += r2;
            }
        }
    }

    for (int k = 0; k < K; k++) {
        out_mean_R2[k] /= (double)n_prod;
        out_mean_th6[k] /= (double)n_prod;
        out_mean_mtrue[k] /= (double)n_prod;
        out_mean_m1sh[k] /= (double)n_prod;
        out_mh_acc[k] = (mh_try[k] > 0.0) ? (mh_acc[k] / mh_try[k]) : 1.0;
        out_swap_acc[k] = (sw_try[k] > 0.0) ? (sw_acc[k] / sw_try[k]) : 0.0;
        for (int b = 0; b < n_blocks; b++) {
            out_block_th6[k * n_blocks + b] /= (double)block_len;
            out_block_R2[k * n_blocks + b] /= (double)block_len;
        }
    }

    free(W); free(R2); free(logR2); free(shell); free(sigma);
    free(mh_try); free(mh_acc); free(burn_try); free(burn_acc); free(sw_try); free(sw_acc);
    return n_fail;
}
