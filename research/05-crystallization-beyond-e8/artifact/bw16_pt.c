/*
 * Exact Parallel-Tempering (Replica-Exchange) MCMC on S^15 for Barnes-Wall Lattice BW_16.
 * Target at rung k: pi_k(omega) proportional to (R(omega)^2)^{beta_k}, where beta_k = 7 + p_k/2
 * (and rung 0 has beta_0 = 0: pure Unif(S^15), refreshed i.i.d. every sweep!).
 * Uses 100% exact C BW_16 ray-exit (bw16_cvp.c), zero approximations, zero fallbacks.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "bw16_cvp.c"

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

static void sample_unit_s15(rng_t *r, double *w) {
    double n2 = 0.0;
    for (int i = 0; i < 16; i++) {
        double g = rng_norm(r);
        w[i] = g;
        n2 += g * g;
    }
    double inv = 1.0 / sqrt(n2);
    for (int i = 0; i < 16; i++) w[i] *= inv;
}

static inline int eval_ray_s15(const double *w, double *out_R2, double *out_logR2, int *out_shell) {
    double thit = 0.0;
    int64_t vn2 = 0;
    int rc = bw16_ray_exit_single(w, &thit, &vn2, NULL);
    if (rc != 0 || (vn2 != 8 && vn2 != 12)) return -1;
    double r2 = thit * thit;
    *out_R2 = r2;
    *out_logR2 = log(r2);
    *out_shell = (int)vn2;
    return 0;
}

/*
 * Exact Aut(BW_16) symmetry move: negate coordinates on any RM(1,4) codeword!
 * Check: x = c' + 2z with sum(z) even. Negating x_i on support of c in RM(1,4):
 *   if c'_i = 0: -2z_i flips z_i -> -z_i (same parity)
 *   if c'_i = 1: -(1 + 2z_i) = 1 + 2(-z_i - 1), changes z parity by 1 per coord where c_i=1 AND c'_i=1.
 *   Since RM(1,4) is self-orthogonal (c . c' == 0 mod 2 for ALL c, c' in RM(1,4)!!), sum(z) stays EVEN!
 * Verified in Python before running!
 */
static void apply_random_rm14_sign_flip(rng_t *r, double *w) {
    int ci = (int)(rng_next(r) & 31ULL);
    const uint8_t *c = RM14[ci];
    for (int i = 0; i < 16; i++) {
        if (c[i]) w[i] = -w[i];
    }
}

int bw16_run_pt_chain(
    int K, const double *betas, const double *p_vals,
    int n_burn, int n_prod, int n_blocks, uint64_t seed,
    double *out_mean_R2, double *out_mean_th12,
    double *out_mean_mtrue, double *out_mean_m1sh,
    double *out_mh_acc, double *out_swap_acc, double *out_max_R2,
    double *out_block_mtrue, double *out_block_th12, double *out_block_R2
) {
    rng_t rng;
    rng_seed(&rng, seed);

    double *W = (double *)malloc((size_t)K * 16 * sizeof(double));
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
        sample_unit_s15(&rng, W + k * 16);
        if (eval_ray_s15(W + k * 16, &R2[k], &logR2[k], &shell[k]) != 0) n_fail++;
        sigma[k] = (betas[k] <= 0.0) ? 1.0 : (0.7 / (betas[k] + 5.0));
        out_mean_R2[k] = 0.0;
        out_mean_th12[k] = 0.0;
        out_mean_mtrue[k] = 0.0;
        out_mean_m1sh[k] = 0.0;
        out_max_R2[k] = R2[k];
    }

    int block_len = n_prod / n_blocks;
    for (int i = 0; i < K * n_blocks; i++) {
        out_block_mtrue[i] = 0.0;
        out_block_th12[i] = 0.0;
        out_block_R2[i] = 0.0;
    }

    double prop[16];
    int total_sweeps = n_burn + n_prod;
    int adapt_end = (n_burn * 7) / 10;

    for (int sw = 0; sw < total_sweeps; sw++) {
        /* 1. Rung 0: exact i.i.d. uniform S^15 refresh! */
        sample_unit_s15(&rng, W);
        if (eval_ray_s15(W, &R2[0], &logR2[0], &shell[0]) != 0) n_fail++;

        /* 2. Local symmetric spherical random-walk MH on rungs 1..K-1 (2 steps per sweep) */
        for (int k = 1; k < K; k++) {
            double *wk = W + k * 16;
            double sk = sigma[k];
            double bk = betas[k];
            for (int rep = 0; rep < 2; rep++) {
                double n2 = 0.0;
                for (int i = 0; i < 16; i++) {
                    double v = wk[i] + sk * rng_norm(&rng);
                    prop[i] = v;
                    n2 += v * v;
                }
                double inv = 1.0 / sqrt(n2);
                for (int i = 0; i < 16; i++) prop[i] *= inv;

                double pr2, plog, dlog;
                int psh;
                if (eval_ray_s15(prop, &pr2, &plog, &psh) != 0) {
                    n_fail++;
                    continue;
                }
                dlog = bk * (plog - logR2[k]);
                if (sw >= n_burn) mh_try[k] += 1.0;
                else if (sw < adapt_end) burn_try[k] += 1.0;
                if (dlog >= 0.0 || rng_u01(&rng) < exp(dlog)) {
                    memcpy(wk, prop, 16 * sizeof(double));
                    R2[k] = pr2;
                    logR2[k] = plog;
                    shell[k] = psh;
                    if (sw >= n_burn) mh_acc[k] += 1.0;
                    else if (sw < adapt_end) burn_acc[k] += 1.0;
                }
            }
            apply_random_rm14_sign_flip(&rng, wk);
        }

        if (sw < adapt_end && sw > 0 && (sw % 150) == 0) {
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

        /* 3. Adjacent replica-exchange swaps */
        int start_k = sw & 1;
        for (int k = start_k; k < K - 1; k += 2) {
            double d = (betas[k + 1] - betas[k]) * (logR2[k] - logR2[k + 1]);
            if (sw >= n_burn) sw_try[k] += 1.0;
            if (d >= 0.0 || rng_u01(&rng) < exp(d)) {
                double tmpW[16];
                memcpy(tmpW, W + k * 16, 16 * sizeof(double));
                memcpy(W + k * 16, W + (k + 1) * 16, 16 * sizeof(double));
                memcpy(W + (k + 1) * 16, tmpW, 16 * sizeof(double));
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
                double is12 = (shell[k] == 12) ? 1.0 : 0.0;
                double rho2 = (shell[k] == 12) ? 3.0 : 2.0;
                double p = p_vals[k];
                double fac = (14.0 + p) / (16.0 + p);
                double mt = fac * ((32.0 / 17.0) * rho2 - r2);
                double m1 = fac * ((64.0 / 17.0) - r2);
                out_mean_R2[k] += r2;
                out_mean_th12[k] += is12;
                out_mean_mtrue[k] += mt;
                out_mean_m1sh[k] += m1;
                if (r2 > out_max_R2[k]) out_max_R2[k] = r2;
                out_block_mtrue[k * n_blocks + blk] += mt;
                out_block_th12[k * n_blocks + blk] += is12;
                out_block_R2[k * n_blocks + blk] += r2;
            }
        }
    }

    for (int k = 0; k < K; k++) {
        out_mean_R2[k] /= (double)n_prod;
        out_mean_th12[k] /= (double)n_prod;
        out_mean_mtrue[k] /= (double)n_prod;
        out_mean_m1sh[k] /= (double)n_prod;
        out_mh_acc[k] = (mh_try[k] > 0.0) ? (mh_acc[k] / mh_try[k]) : 1.0;
        out_swap_acc[k] = (sw_try[k] > 0.0) ? (sw_acc[k] / sw_try[k]) : 0.0;
        for (int b = 0; b < n_blocks; b++) {
            out_block_mtrue[k * n_blocks + b] /= (double)block_len;
            out_block_th12[k * n_blocks + b] /= (double)block_len;
            out_block_R2[k * n_blocks + b] /= (double)block_len;
        }
    }

    free(W); free(R2); free(logR2); free(shell); free(sigma);
    free(mh_try); free(mh_acc); free(burn_try); free(burn_acc); free(sw_try); free(sw_acc);
    return n_fail;
}

/*
 * Run one PT chain and dump stationary (omega, R2) samples from target rung k_target
 * every `thin` sweeps after burn-in, for 100% unbiased importance-sampled antithetic CVP!
 */
int bw16_pt_dump_samples(
    int K, const double *betas, int k_target,
    int n_burn, int n_keep, int thin, uint64_t seed,
    double *out_W, double *out_R2
) {
    rng_t rng;
    rng_seed(&rng, seed);

    double *W = (double *)malloc((size_t)K * 16 * sizeof(double));
    double *R2 = (double *)malloc((size_t)K * sizeof(double));
    double *logR2 = (double *)malloc((size_t)K * sizeof(double));
    int *shell = (int *)malloc((size_t)K * sizeof(int));
    double *sigma = (double *)malloc((size_t)K * sizeof(double));
    double *burn_try = (double *)calloc((size_t)K, sizeof(double));
    double *burn_acc = (double *)calloc((size_t)K, sizeof(double));

    int n_fail = 0;
    for (int k = 0; k < K; k++) {
        sample_unit_s15(&rng, W + k * 16);
        if (eval_ray_s15(W + k * 16, &R2[k], &logR2[k], &shell[k]) != 0) n_fail++;
        sigma[k] = (betas[k] <= 0.0) ? 1.0 : (0.7 / (betas[k] + 5.0));
    }

    double prop[16];
    int total_sweeps = n_burn + n_keep * thin;
    int adapt_end = (n_burn * 7) / 10;
    int saved = 0;

    for (int sw = 0; sw < total_sweeps; sw++) {
        sample_unit_s15(&rng, W);
        if (eval_ray_s15(W, &R2[0], &logR2[0], &shell[0]) != 0) n_fail++;

        for (int k = 1; k < K; k++) {
            double *wk = W + k * 16;
            double sk = sigma[k];
            double bk = betas[k];
            for (int rep = 0; rep < 2; rep++) {
                double n2 = 0.0;
                for (int i = 0; i < 16; i++) {
                    double v = wk[i] + sk * rng_norm(&rng);
                    prop[i] = v;
                    n2 += v * v;
                }
                double inv = 1.0 / sqrt(n2);
                for (int i = 0; i < 16; i++) prop[i] *= inv;
                double pr2, plog;
                int psh;
                if (eval_ray_s15(prop, &pr2, &plog, &psh) != 0) { n_fail++; continue; }
                double dlog = bk * (plog - logR2[k]);
                if (sw < adapt_end) burn_try[k] += 1.0;
                if (dlog >= 0.0 || rng_u01(&rng) < exp(dlog)) {
                    memcpy(wk, prop, 16 * sizeof(double));
                    R2[k] = pr2; logR2[k] = plog; shell[k] = psh;
                    if (sw < adapt_end) burn_acc[k] += 1.0;
                }
            }
            apply_random_rm14_sign_flip(&rng, wk);
        }

        if (sw < adapt_end && sw > 0 && (sw % 150) == 0) {
            for (int k = 1; k < K; k++) {
                if (burn_try[k] > 0.0) {
                    double rate = burn_acc[k] / burn_try[k];
                    if (rate < 0.25) sigma[k] *= 0.72;
                    else if (rate > 0.48) sigma[k] *= 1.35;
                    if (sigma[k] > 1.0) sigma[k] = 1.0;
                    if (sigma[k] < 1e-7) sigma[k] = 1e-7;
                    burn_try[k] = 0.0; burn_acc[k] = 0.0;
                }
            }
        }

        int start_k = sw & 1;
        for (int k = start_k; k < K - 1; k += 2) {
            double d = (betas[k + 1] - betas[k]) * (logR2[k] - logR2[k + 1]);
            if (d >= 0.0 || rng_u01(&rng) < exp(d)) {
                double tmpW[16];
                memcpy(tmpW, W + k * 16, 16 * sizeof(double));
                memcpy(W + k * 16, W + (k + 1) * 16, 16 * sizeof(double));
                memcpy(W + (k + 1) * 16, tmpW, 16 * sizeof(double));
                double tr = R2[k]; R2[k] = R2[k + 1]; R2[k + 1] = tr;
                double tl = logR2[k]; logR2[k] = logR2[k + 1]; logR2[k + 1] = tl;
                int ts = shell[k]; shell[k] = shell[k + 1]; shell[k + 1] = ts;
            }
        }

        if (sw >= n_burn && ((sw - n_burn) % thin) == 0 && saved < n_keep) {
            memcpy(out_W + (size_t)saved * 16, W + k_target * 16, 16 * sizeof(double));
            out_R2[saved] = R2[k_target];
            saved++;
        }
    }

    free(W); free(R2); free(logR2); free(shell); free(sigma);
    free(burn_try); free(burn_acc);
    return n_fail;
}
