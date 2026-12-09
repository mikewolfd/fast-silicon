/*
 * var_cvp64.c — Certified Variational 64D Lattice Basis Reduction & Multi-Basis Extreme-Pruned CVP
 *
 * Strictly scratch-only, 0-GPU, single-threaded C shared library (caller parallelizes <= 3 processes).
 * Provides:
 *   1. Exact-unimodular Deep-LLL + GNR-Pruned BKZ-beta basis reduction directly on integer Gram G.
 *   2. Exact-Gram short-vector harvester (pruned/exact Schnorr-Euchner around 0).
 *   3. Shared-R2 Multi-Basis Extreme-Pruned CVP + Isotropic 1-opt / Top-64 2-opt Refinement:
 *      Every output z_hat in Z^n is in canonical G_0 coordinates and scored directly against the
 *      unmodified integer Gram matrix G_0:
 *        d2 = (u - z_hat)^T G_0 (u - z_hat),
 *      yielding a 100% mathematically sound one-sided variational upper bound on G(Lambda).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAXN 64

/* ---------- Exact Gram & Unimodular Operations ---------- */

static inline int64_t i64_gcd(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline void op_add_col(int64_t *G, int64_t *U, int n, int i, int j, int64_t q) {
    if (q == 0) return;
    for (int r = 0; r < n; r++) U[r * n + i] += q * U[r * n + j];
    for (int k = 0; k < n; k++) {
        __int128 val = (__int128)G[i * n + k] + (__int128)q * (__int128)G[j * n + k];
        G[i * n + k] = (int64_t)val;
    }
    for (int k = 0; k < n; k++) {
        __int128 val = (__int128)G[k * n + i] + (__int128)q * (__int128)G[k * n + j];
        G[k * n + i] = (int64_t)val;
    }
}

static inline void op_swap_col(int64_t *G, int64_t *U, int n, int i, int j) {
    if (i == j) return;
    for (int r = 0; r < n; r++) {
        int64_t t = U[r * n + i]; U[r * n + i] = U[r * n + j]; U[r * n + j] = t;
    }
    for (int k = 0; k < n; k++) {
        int64_t t = G[i * n + k]; G[i * n + k] = G[j * n + k]; G[j * n + k] = t;
    }
    for (int k = 0; k < n; k++) {
        int64_t t = G[k * n + i]; G[k * n + i] = G[k * n + j]; G[k * n + j] = t;
    }
}

static inline void op_neg_col(int64_t *G, int64_t *U, int n, int i) {
    for (int r = 0; r < n; r++) U[r * n + i] = -U[r * n + i];
    for (int k = 0; k < n; k++) G[i * n + k] = -G[i * n + k];
    for (int k = 0; k < n; k++) G[k * n + i] = -G[k * n + i];
}

static int compute_gso(int n, const int64_t *G, double mu[MAXN][MAXN], double B[MAXN]) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            double s = (double)G[i * n + j];
            for (int k = 0; k < j; k++) s -= mu[i][k] * mu[j][k] * B[k];
            mu[i][j] = s / B[j];
        }
        mu[i][i] = 1.0;
        for (int j = i + 1; j < n; j++) mu[i][j] = 0.0;
        double s = (double)G[i * n + i];
        for (int k = 0; k < i; k++) s -= mu[i][k] * mu[i][k] * B[k];
        if (s <= 1e-12) return -1;
        B[i] = s;
    }
    return 0;
}

static void size_reduce_col(int n, int64_t *G, int64_t *U, double mu[MAXN][MAXN], int k) {
    for (int j = k - 1; j >= 0; j--) {
        if (fabs(mu[k][j]) > 0.5) {
            int64_t q = (int64_t)llround(mu[k][j]);
            if (q != 0) {
                op_add_col(G, U, n, k, j, -q);
                for (int m = 0; m <= j; m++) mu[k][m] -= (double)q * mu[j][m];
            }
        }
    }
}

static int deep_lll_internal(int n, int64_t *G, int64_t *U, double mu[MAXN][MAXN], double B[MAXN], double delta, int start_k) {
    if (compute_gso(n, G, mu, B) != 0) return -1;
    int k = (start_k > 1) ? start_k : 1;
    int ops = 0;
    while (k < n) {
        size_reduce_col(n, G, U, mu, k);
        for (int j = 0; j < k; j++) {
            double s = (double)G[k * n + j];
            for (int m = 0; m < j; m++) s -= mu[k][m] * mu[j][m] * B[m];
            mu[k][j] = s / B[j];
        }
        double bk = (double)G[k * n + k];
        for (int m = 0; m < k; m++) bk -= mu[k][m] * mu[k][m] * B[m];
        B[k] = bk;

        double C = (double)G[k * n + k];
        int insert_pos = -1;
        for (int i = 0; i < k; i++) {
            if (C < delta * B[i]) { insert_pos = i; break; }
            C -= mu[k][i] * mu[k][i] * B[i];
        }
        if (insert_pos >= 0) {
            for (int m = k; m > insert_pos; m--) op_swap_col(G, U, n, m - 1, m);
            if (compute_gso(n, G, mu, B) != 0) return -1;
            k = (insert_pos > 1) ? insert_pos : 1;
            ops++;
            if (ops > 500000) break;
        } else {
            k++;
        }
    }
    return compute_gso(n, G, mu, B);
}

static int insert_block_vector(int n, int64_t *G, int64_t *U, int k, int j, int64_t *c_block) {
    int d = j - k + 1;
    int64_t g = 0;
    for (int m = 0; m < d; m++) g = i64_gcd(g, c_block[m]);
    if (g == 0) return 0;
    if (g > 1) for (int m = 0; m < d; m++) c_block[m] /= g;

    for (;;) {
        int nz = 0, p = -1;
        int64_t min_abs = INT64_MAX;
        for (int m = 0; m < d; m++) {
            if (c_block[m] != 0) {
                nz++;
                int64_t a = (c_block[m] < 0) ? -c_block[m] : c_block[m];
                if (a < min_abs) { min_abs = a; p = m; }
            }
        }
        if (nz <= 1) {
            if (p < 0) return 0;
            if (c_block[p] < 0) { op_neg_col(G, U, n, k + p); c_block[p] = -c_block[p]; }
            for (int m = k + p; m > k; m--) op_swap_col(G, U, n, m - 1, m);
            return 1;
        }
        for (int m = 0; m < d; m++) {
            if (m != p && c_block[m] != 0) {
                int64_t q = (int64_t)llround((double)c_block[m] / (double)c_block[p]);
                if (q == 0) q = (c_block[m] * c_block[p] > 0) ? 1 : -1;
                op_add_col(G, U, n, k + p, k + m, q);
                c_block[m] -= q * c_block[p];
            }
        }
    }
}

/* Pruned SE SVP in block [k..j]; prune_alpha <= 0 => exact unpruned, > 0 => (depth/d)^prune_alpha + 0.03 */
static int svp_enum_block(
    const double mu[MAXN][MAXN], const double B[MAXN],
    int k, int j, double R2_init, uint64_t node_cap, double prune_alpha,
    int64_t *best_c, double *best_norm2_out, uint64_t *nodes_out
) {
    int d = j - k + 1;
    double rho[MAXN + 1];
    double center[MAXN];
    int64_t v[MAXN];
    int64_t w[MAXN];
    int8_t dir[MAXN];
    double prune[MAXN + 1];

    for (int t = 0; t <= d; t++) {
        if (prune_alpha <= 1e-6 || d <= 22) {
            prune[t] = 1.0;
        } else {
            double frac = (double)t / (double)d;
            double val = pow(frac, prune_alpha) + 0.03;
            if (t >= d - 2) val = 1.0;
            if (val > 1.0) val = 1.0;
            prune[t] = val;
        }
    }

    for (int i = 0; i <= d; i++) rho[i] = 0.0;
    for (int i = 0; i < d; i++) { v[i] = 0; w[i] = 0; center[i] = 0.0; dir[i] = 1; }
    v[0] = 1;

    double R2 = R2_init;
    int found = 0;
    int last_nonzero = 0;
    int t = 0;
    uint64_t nodes = 0;

    while (nodes < node_cap) {
        nodes++;
        double diff = (double)v[t] - center[t];
        double new_rho = rho[t + 1] + diff * diff * B[k + t];
        int depth = d - t;

        if (new_rho < R2 * prune[depth] - 1e-12) {
            rho[t] = new_rho;
            if (t == 0) {
                R2 = new_rho;
                for (int i = 0; i < d; i++) best_c[i] = v[i];
                found = 1;
                if (last_nonzero == 0) {
                    v[0]++;
                } else {
                    w[0]++;
                    v[0] += (dir[0] > 0) ? w[0] : -w[0];
                    dir[0] = -dir[0];
                }
            } else {
                t--;
                double c = 0.0;
                for (int i = t + 1; i < d; i++) {
                    if (v[i] != 0) c -= mu[k + i][k + t] * (double)v[i];
                }
                center[t] = c;
                int64_t r = (int64_t)llround(c);
                v[t] = r;
                w[t] = 0;
                dir[t] = (c >= (double)r) ? 1 : -1;
            }
        } else {
            t++;
            if (t == d) break;
            if (t > last_nonzero) {
                last_nonzero = t;
                v[t]++;
            } else if (t == last_nonzero) {
                v[t]++;
            } else {
                w[t]++;
                v[t] += (dir[t] > 0) ? w[t] : -w[t];
                dir[t] = -dir[t];
            }
        }
    }
    *best_norm2_out = R2;
    *nodes_out = nodes;
    return found;
}

int reduce_gram_64(
    int n, int64_t *G_io, int64_t *U_io,
    int bkz_beta, int max_tours, uint64_t svp_node_cap, double prune_alpha,
    double *B_out, double *mu_out
) {
    double mu[MAXN][MAXN];
    double B[MAXN];
    if (deep_lll_internal(n, G_io, U_io, mu, B, 0.99, 1) != 0) return -1;

    if (bkz_beta >= 4 && max_tours > 0) {
        int64_t best_c[MAXN];
        for (int tour = 0; tour < max_tours; tour++) {
            int clean = 1;
            for (int k = 0; k < n - 1; k++) {
                int j = k + bkz_beta - 1;
                if (j >= n) j = n - 1;
                if (j <= k) continue;
                double best_norm2 = B[k];
                uint64_t nodes = 0;
                int found = svp_enum_block(
                    mu, B, k, j, 0.999 * B[k], svp_node_cap, prune_alpha,
                    best_c, &best_norm2, &nodes
                );
                if (found && best_norm2 < 0.995 * B[k]) {
                    int nontrivial = 0;
                    for (int m = 1; m <= j - k; m++) {
                        if (best_c[m] != 0) { nontrivial = 1; break; }
                    }
                    if (nontrivial) {
                        if (insert_block_vector(n, G_io, U_io, k, j, best_c)) {
                            if (deep_lll_internal(n, G_io, U_io, mu, B, 0.99, k) != 0) return -2;
                            clean = 0;
                        }
                    }
                }
            }
            if (clean) break;
        }
    }

    if (compute_gso(n, G_io, mu, B) != 0) return -3;
    for (int i = 0; i < n; i++) {
        B_out[i] = B[i];
        for (int j = 0; j < n; j++) mu_out[i * n + j] = mu[i][j];
    }
    return 0;
}

/* ---------- Exact Gram Evaluation & Short-Vector Harvester ---------- */

static inline double exact_gram_norm2_i64(int n, const int64_t *G, const int64_t *z) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        if (z[i] == 0) continue;
        double zi = (double)z[i];
        s += zi * zi * (double)G[i * n + i];
        for (int j = i + 1; j < n; j++) {
            if (z[j] != 0) s += 2.0 * zi * (double)z[j] * (double)G[i * n + j];
        }
    }
    return s;
}

static inline double exact_gram_residual2(int n, const int64_t *G, const double *u, const int64_t *z) {
    double e[MAXN];
    for (int i = 0; i < n; i++) e[i] = u[i] - (double)z[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double ei = e[i];
        double row = ei * (double)G[i * n + i];
        for (int j = i + 1; j < n; j++) row += 2.0 * e[j] * (double)G[i * n + j];
        s += ei * row;
    }
    return s;
}

int harvest_short_vectors_64(
    int n, const int64_t *G_red, double max_norm2, int max_vecs,
    uint64_t node_cap, double prune_alpha,
    int64_t *V_out, double *norms_out
) {
    double mu[MAXN][MAXN];
    double B[MAXN];
    if (compute_gso(n, G_red, mu, B) != 0) return -1;

    double rho[MAXN + 1];
    double center[MAXN];
    int64_t v[MAXN];
    int64_t w[MAXN];
    int8_t dir[MAXN];
    double prune[MAXN + 1];

    for (int t = 0; t <= n; t++) {
        if (prune_alpha <= 1e-6) {
            prune[t] = 1.0;
        } else {
            double frac = (double)t / (double)n;
            double val = pow(frac, prune_alpha) + 0.03;
            if (t >= n - 2) val = 1.0;
            if (val > 1.0) val = 1.0;
            prune[t] = val;
        }
    }

    for (int i = 0; i <= n; i++) rho[i] = 0.0;
    for (int i = 0; i < n; i++) { v[i] = 0; w[i] = 0; center[i] = 0.0; dir[i] = 1; }
    v[0] = 1;

    int count = 0;
    int last_nonzero = 0;
    int t = 0;
    uint64_t nodes = 0;
    double R2 = max_norm2 + 1e-6;

    while (nodes < node_cap && count < max_vecs) {
        nodes++;
        double diff = (double)v[t] - center[t];
        double new_rho = rho[t + 1] + diff * diff * B[t];
        int depth = n - t;

        if (new_rho <= R2 * prune[depth]) {
            rho[t] = new_rho;
            if (t == 0) {
                double n2 = exact_gram_norm2_i64(n, G_red, v);
                if (n2 > 1e-9 && n2 <= max_norm2 + 1e-6) {
                    for (int i = 0; i < n; i++) V_out[(size_t)count * n + i] = v[i];
                    norms_out[count] = n2;
                    count++;
                }
                if (last_nonzero == 0) {
                    v[0]++;
                } else {
                    w[0]++;
                    v[0] += (dir[0] > 0) ? w[0] : -w[0];
                    dir[0] = -dir[0];
                }
            } else {
                t--;
                double c = 0.0;
                for (int i = t + 1; i < n; i++) {
                    if (v[i] != 0) c -= mu[i][t] * (double)v[i];
                }
                center[t] = c;
                int64_t r = (int64_t)llround(c);
                v[t] = r;
                w[t] = 0;
                dir[t] = (c >= (double)r) ? 1 : -1;
            }
        } else {
            t++;
            if (t == n) break;
            if (t > last_nonzero) {
                last_nonzero = t;
                v[t]++;
            } else if (t == last_nonzero) {
                v[t]++;
            } else {
                w[t]++;
                v[t] += (dir[t] > 0) ? w[t] : -w[t];
                dir[t] = -dir[t];
            }
        }
    }
    return count;
}

/* ---------- Fast PRNG & Sub-Solvers ---------- */

typedef struct { uint64_t s[4]; } Rng;

static inline uint64_t rotl64(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(Rng *r) {
    const uint64_t result = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double rng_u01(Rng *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

static void rng_seed(Rng *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline int64_t sample_discrete_gauss(Rng *rng, double c, double inv_2sigma2) {
    int64_t r = (int64_t)llround(c);
    if (inv_2sigma2 > 40.0) return r;
    int W = (int)ceil(sqrt(14.0 / inv_2sigma2)) + 1;
    if (W > 12) W = 12;
    double probs[25];
    double tot = 0.0;
    for (int d = -W; d <= W; d++) {
        double diff = (double)(r + d) - c;
        double p = exp(-diff * diff * inv_2sigma2);
        probs[d + W] = p;
        tot += p;
    }
    double u = rng_u01(rng) * tot;
    double acc = 0.0;
    for (int d = -W; d <= W; d++) {
        acc += probs[d + W];
        if (u <= acc) return r + d;
    }
    return r;
}

static double babai_solve(
    int n, const double mu[MAXN][MAXN], const double B[MAXN],
    const double *u, int64_t *z_out
) {
    double d2 = 0.0;
    for (int j = n - 1; j >= 0; j--) {
        double c = u[j];
        for (int i = j + 1; i < n; i++) c += mu[i][j] * (u[i] - (double)z_out[i]);
        int64_t zj = (int64_t)llround(c);
        z_out[j] = zj;
        double diff = c - (double)zj;
        d2 += diff * diff * B[j];
    }
    return d2;
}

static double klein_solve(
    int n, const double mu[MAXN][MAXN], const double B[MAXN],
    const double *u, double inv_2s2, Rng *rng, int64_t *z_out
) {
    double d2 = 0.0;
    for (int j = n - 1; j >= 0; j--) {
        double c = u[j];
        for (int i = j + 1; i < n; i++) c += mu[i][j] * (u[i] - (double)z_out[i]);
        int64_t zj = sample_discrete_gauss(rng, c, B[j] * inv_2s2);
        z_out[j] = zj;
        double diff = c - (double)zj;
        d2 += diff * diff * B[j];
    }
    return d2;
}

/* Pruned SE CVP with contiguous mu_T[j][i] = mu[i][j] for ARM64 NEON vectorization.
 * Returns 1 if strictly better than *R2_io, updating z_best and *R2_io.
 */
static int pruned_se_cvp_improve(
    int n, const double mu_T[MAXN][MAXN], const double B[MAXN],
    const double *u, double *R2_io, uint64_t node_cap,
    double prune_alpha, double prune_cadd,
    int64_t *z_best
) {
    double rho[MAXN + 1];
    double center[MAXN];
    double e[MAXN];
    double sigma[MAXN][MAXN + 1];
    int r_prop[MAXN + 1];
    int64_t z[MAXN];
    int64_t w[MAXN];
    int8_t dir[MAXN];
    double prune[MAXN + 1];

    for (int d = 0; d <= n; d++) {
        if (prune_cadd >= 0.5) {
            double x = (double)d / (double)n;
            double sd = sqrt(2.0 * x * (1.0 - x) / (double)(n + 2));
            double w_r = fmin(1.0, x / 0.55);
            double zq = prune_alpha + (prune_cadd - prune_alpha) * w_r * w_r;
            double val = x + zq * sd;
            if (d >= n - 4) val = 1.0;
            if (val < 0.015) val = 0.015;
            if (val > 1.0) val = 1.0;
            prune[d] = val;
        } else if (prune_alpha <= 1e-6) {
            prune[d] = 1.0;
        } else {
            double frac = (double)d / (double)n;
            double val = pow(frac, prune_alpha) + prune_cadd;
            if (d >= n - 2) val = 1.0;
            if (val > 1.0) val = 1.0;
            prune[d] = val;
        }
    }

    for (int k = 0; k < n; k++) {
        sigma[k][n] = 0.0;
        r_prop[k] = n - 1;
    }
    r_prop[n] = n - 1;

    rho[n] = 0.0;
    int j = n - 1;
    center[j] = u[j];
    int64_t r0 = (int64_t)llround(center[j]);
    z[j] = r0;
    w[j] = 0;
    dir[j] = (center[j] >= (double)r0) ? 1 : -1;

    double R2 = *R2_io;
    int improved = 0;
    uint64_t nodes = 0;

    while (nodes < node_cap) {
        nodes++;
        double diff = (double)z[j] - center[j];
        double new_rho = rho[j + 1] + diff * diff * B[j];
        int depth = n - j;

        if (new_rho < R2 * prune[depth] - 1e-11) {
            rho[j] = new_rho;
            if (j == 0) {
                R2 = new_rho;
                for (int i = 0; i < n; i++) z_best[i] = z[i];
                improved = 1;
                w[0]++;
                z[0] += (dir[0] > 0) ? w[0] : -w[0];
                dir[0] = -dir[0];
            } else {
                e[j] = u[j] - (double)z[j];
                int top = r_prop[j];
                if (top < j) top = j;
                int k = j - 1;
                if (r_prop[k] < top) r_prop[k] = top;
                r_prop[j] = k;
                const double *mk = mu_T[k];
                double *sk = sigma[k];
                double acc = sk[top + 1];
                for (int i = top; i >= j; i--) {
                    acc += mk[i] * e[i];
                    sk[i] = acc;
                }
                j = k;
                double c = u[k] + acc;
                center[k] = c;
                int64_t r = (int64_t)llround(c);
                z[k] = r;
                w[k] = 0;
                dir[k] = (c >= (double)r) ? 1 : -1;
            }
        } else {
            j++;
            if (j == n) break;
            w[j]++;
            z[j] += (dir[j] > 0) ? w[j] : -w[j];
            dir[j] = -dir[j];
        }
    }
    *R2_io = R2;
    return improved;
}

static inline void compute_ortho_vec(
    int n, const double mu[MAXN][MAXN], const double sqrtB[MAXN],
    const double *e, double *r_out
) {
    for (int j = 0; j < n; j++) {
        double s = e[j];
        for (int i = j + 1; i < n; i++) s += mu[i][j] * e[i];
        r_out[j] = sqrtB[j] * s;
    }
}

/* 1-opt + top-64 2-opt descent in orthonormalized coordinates */
static double local_shortvec_descent(
    int n, int n_bank,
    const int64_t *V_bank, const double *W_bank, const double *V_norm2,
    int do_2opt,
    double *r, int64_t *z
) {
    double d2 = 0.0;
    for (int j = 0; j < n; j++) d2 += r[j] * r[j];
    if (n_bank <= 0) return d2;

    for (int pass = 0; pass < 40; pass++) {
        int best_m = -1, best_sgn = 0;
        double best_gain = 1e-10;
        for (int m = 0; m < n_bank; m++) {
            const double *wm = W_bank + (size_t)m * n;
            double dot = 0.0;
            for (int j = 0; j < n; j++) dot += r[j] * wm[j];
            double gain = 2.0 * fabs(dot) - V_norm2[m];
            if (gain > best_gain) {
                best_gain = gain;
                best_m = m;
                best_sgn = (dot > 0.0) ? 1 : -1;
            }
        }
        if (best_m < 0) break;
        const double *wm = W_bank + (size_t)best_m * n;
        const int64_t *vm = V_bank + (size_t)best_m * n;
        for (int j = 0; j < n; j++) {
            r[j] -= (double)best_sgn * wm[j];
            z[j] += (int64_t)best_sgn * vm[j];
        }
        d2 -= best_gain;
    }

    if (!do_2opt || n_bank < 2) return d2;

    enum { TOPK = 64 };
    int top_idx[TOPK];
    int top_sgn[TOPK];
    double top_score[TOPK];

    for (int pass2 = 0; pass2 < 10; pass2++) {
        int k_fill = 0, min_pos = 0;
        double min_sc = 1e300;
        for (int m = 0; m < n_bank; m++) {
            const double *wm = W_bank + (size_t)m * n;
            double dot = 0.0;
            for (int j = 0; j < n; j++) dot += r[j] * wm[j];
            double sc = 2.0 * fabs(dot) - V_norm2[m];
            if (k_fill < TOPK) {
                top_idx[k_fill] = m;
                top_sgn[k_fill] = (dot >= 0.0) ? 1 : -1;
                top_score[k_fill] = sc;
                k_fill++;
                if (k_fill == TOPK) {
                    min_sc = top_score[0]; min_pos = 0;
                    for (int q = 1; q < TOPK; q++) if (top_score[q] < min_sc) { min_sc = top_score[q]; min_pos = q; }
                }
            } else if (sc > min_sc) {
                top_idx[min_pos] = m;
                top_sgn[min_pos] = (dot >= 0.0) ? 1 : -1;
                top_score[min_pos] = sc;
                min_sc = top_score[0]; min_pos = 0;
                for (int q = 1; q < TOPK; q++) if (top_score[q] < min_sc) { min_sc = top_score[q]; min_pos = q; }
            }
        }
        int best_a = -1, best_b = -1;
        double best_gain = 1e-10;
        for (int a = 0; a < k_fill; a++) {
            int ma = top_idx[a];
            const double *wa = W_bank + (size_t)ma * n;
            double sa = (double)top_sgn[a], ga = top_score[a];
            for (int b = a + 1; b < k_fill; b++) {
                int mb = top_idx[b];
                const double *wb = W_bank + (size_t)mb * n;
                double sb = (double)top_sgn[b];
                double ip = 0.0;
                for (int j = 0; j < n; j++) ip += wa[j] * wb[j];
                double gain = ga + top_score[b] - 2.0 * sa * sb * ip;
                if (gain > best_gain) { best_gain = gain; best_a = a; best_b = b; }
            }
        }
        if (best_a < 0) break;
        int ma = top_idx[best_a], mb = top_idx[best_b];
        int sa = top_sgn[best_a], sb = top_sgn[best_b];
        const double *wa = W_bank + (size_t)ma * n;
        const double *wb = W_bank + (size_t)mb * n;
        const int64_t *va = V_bank + (size_t)ma * n;
        const int64_t *vb = V_bank + (size_t)mb * n;
        for (int j = 0; j < n; j++) {
            r[j] -= (double)sa * wa[j] + (double)sb * wb[j];
            z[j] += (int64_t)sa * va[j] + (int64_t)sb * vb[j];
        }
        d2 -= best_gain;
    }
    return d2;
}

typedef struct {
    double mu[MAXN][MAXN];
    double mu_T[MAXN][MAXN];
    double B[MAXN];
} BasisGSO;

/*
 * Shared-R2 Multi-Basis Extreme-Pruned CVP + Klein + Isotropic 2-Opt.
 *
 * Inputs:
 *   G0[n*n]            : canonical exact integer Gram matrix (used for final exact scoring!)
 *   K_bases            : number of unimodularly equivalent BKZ-reduced bases
 *   G_all[K*n*n]       : G_k = U_k^T G0 U_k
 *   U_all[K*n*n]       : unimodular U_k (|det U_k| == 1), columns = new basis in G0 coords
 *   Uinv_all[K*n*n]    : exact integer inverse U_k^{-1} (U_k @ Uinv_k == I)
 *   n_bank, V_bank     : short vectors in canonical G0 coordinates (n_bank x n)
 *   N_pts, U_pts       : torus points u in [0,1)^n in canonical G0 coordinates
 *   n_klein_per_basis  : Klein samples on first 4 bases (for warm-start)
 *   klein_s0           : Klein temperature scale
 *   se_node_cap        : max SE nodes per basis
 *   prune_alpha        : GNR extreme-pruning exponent (e.g. 1.25)
 *   prune_cadd         : small additive floor (e.g. 0.015)
 *   do_2opt            : enable top-64 2-opt short-vector descent
 *   seed               : PRNG seed
 * Outputs:
 *   Z_out[N_pts*n]     : certified integer z_hat in canonical G0 coordinates
 *   d2_out[N_pts]      : EXACT (u - z_hat)^T G0 (u - z_hat)
 *   d2_stage1_out      : optional Babai-only (basis 0) exact d2
 *   d2_stage2_out      : optional Klein+1opt exact d2
 *   d2_stage3_out      : optional Multi-Basis SE (pre-2opt) exact d2
 */
void decode_multibasis_batch_64(
    int n, const int64_t *G0,
    int K_bases, const int64_t *G_all, const int64_t *U_all, const int64_t *Uinv_all,
    int n_bank, const int64_t *V_bank,
    int N_pts, const double *U_pts,
    int n_klein_per_basis, double klein_s0,
    uint64_t se_node_cap, double prune_alpha, double prune_cadd,
    int do_2opt, uint64_t seed,
    int64_t *Z_out, double *d2_out,
    double *d2_stage1_out, double *d2_stage2_out, double *d2_stage3_out
) {
    BasisGSO *gso = (BasisGSO *)malloc((size_t)K_bases * sizeof(BasisGSO));
    for (int k = 0; k < K_bases; k++) {
        if (compute_gso(n, G_all + (size_t)k * n * n, gso[k].mu, gso[k].B) != 0) {
            free(gso);
            return;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                gso[k].mu_T[j][i] = gso[k].mu[i][j];
    }

    /* Reference orthonormal frame for G0 (via basis 0 GSO + Uinv_0) for fast short-vector 1-opt/2-opt!
     * Notice: if e is in G0 coords, then e_0 = Uinv_0 * e is in basis 0 coords, and
     *   ||R_0 e_0||^2 = e_0^T G_0_red e_0 = e^T G0 e!
     * We map V_bank -> V_bank_b0 = Uinv_0 * V_bank -> W_bank = R_0 * V_bank_b0 once!
     */
    double sqrtB0[MAXN];
    for (int i = 0; i < n; i++) sqrtB0[i] = sqrt(gso[0].B[i]);
    const int64_t *Uinv0 = Uinv_all;

    double *W_bank = NULL;
    double *V_norm2 = NULL;
    if (n_bank > 0) {
        W_bank = (double *)malloc((size_t)n_bank * n * sizeof(double));
        V_norm2 = (double *)malloc((size_t)n_bank * sizeof(double));
        double ev0[MAXN];
        for (int m = 0; m < n_bank; m++) {
            const int64_t *vm = V_bank + (size_t)m * n;
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinv0[r * n + c] * (double)vm[c];
                ev0[r] = s;
            }
            compute_ortho_vec(n, gso[0].mu, sqrtB0, ev0, W_bank + (size_t)m * n);
            double n2 = 0.0;
            for (int j = 0; j < n; j++) { double wj = W_bank[(size_t)m * n + j]; n2 += wj * wj; }
            V_norm2[m] = n2;
        }
    }

    Rng rng;
    rng_seed(&rng, seed);
    double s_mults[3] = { 0.65, 1.0, 1.45 };

    for (int p = 0; p < N_pts; p++) {
        const double *u = U_pts + (size_t)p * n;
        int64_t z_global[MAXN];
        double R2_global = 1e300;

        /* Precompute (f_k, n_k) for basis 0 and run Babai + Klein warm-start across first min(4, K) bases */
        int k_warm = (K_bases < 4) ? K_bases : 4;
        for (int k = 0; k < k_warm; k++) {
            const int64_t *Uk = U_all + (size_t)k * n * n;
            const int64_t *Uinvk = Uinv_all + (size_t)k * n * n;
            double fk[MAXN];
            int64_t nk[MAXN];
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinvk[r * n + c] * u[c];
                double fl = floor(s);
                nk[r] = (int64_t)fl;
                fk[r] = s - fl;
            }
            int64_t zk[MAXN];
            double d2_b = babai_solve(n, gso[k].mu, gso[k].B, fk, zk);
            if (k == 0) {
                for (int r = 0; r < n; r++) {
                    int64_t s = 0;
                    for (int c = 0; c < n; c++) s += Uk[r * n + c] * (zk[c] + nk[c]);
                    z_global[r] = s;
                }
                R2_global = exact_gram_residual2(n, G0, u, z_global);
                if (d2_stage1_out) d2_stage1_out[p] = R2_global;
            } else if (d2_b < R2_global - 1e-11) {
                int64_t z_cand[MAXN];
                for (int r = 0; r < n; r++) {
                    int64_t s = 0;
                    for (int c = 0; c < n; c++) s += Uk[r * n + c] * (zk[c] + nk[c]);
                    z_cand[r] = s;
                }
                double ex = exact_gram_residual2(n, G0, u, z_cand);
                if (ex < R2_global) {
                    R2_global = ex;
                    for (int i = 0; i < n; i++) z_global[i] = z_cand[i];
                }
            }
            for (int ks = 0; ks < n_klein_per_basis; ks++) {
                double sc = klein_s0 * s_mults[ks % 3];
                double d2_k = klein_solve(n, gso[k].mu, gso[k].B, fk, 0.5 / (sc * sc), &rng, zk);
                if (d2_k < R2_global - 1e-11) {
                    int64_t z_cand[MAXN];
                    for (int r = 0; r < n; r++) {
                        int64_t s = 0;
                        for (int c = 0; c < n; c++) s += Uk[r * n + c] * (zk[c] + nk[c]);
                        z_cand[r] = s;
                    }
                    double ex = exact_gram_residual2(n, G0, u, z_cand);
                    if (ex < R2_global) {
                        R2_global = ex;
                        for (int i = 0; i < n; i++) z_global[i] = z_cand[i];
                    }
                }
            }
        }
        /* Quick 1-opt before multi-basis SE to tighten initial shared R2_global! */
        if (n_bank > 0) {
            double e0[MAXN], r0[MAXN];
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinv0[r * n + c] * (u[c] - (double)z_global[c]);
                e0[r] = s;
            }
            compute_ortho_vec(n, gso[0].mu, sqrtB0, e0, r0);
            local_shortvec_descent(n, n_bank, V_bank, W_bank, V_norm2, 0, r0, z_global);
            R2_global = exact_gram_residual2(n, G0, u, z_global);
        }
        if (d2_stage2_out) d2_stage2_out[p] = R2_global;

        /* Shared-R2 Multi-Basis Extreme-Pruned SE across all K_bases! */
        for (int k = 0; k < K_bases; k++) {
            const int64_t *Uk = U_all + (size_t)k * n * n;
            const int64_t *Uinvk = Uinv_all + (size_t)k * n * n;
            double fk[MAXN];
            int64_t nk[MAXN];
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinvk[r * n + c] * u[c];
                double fl = floor(s);
                nk[r] = (int64_t)fl;
                fk[r] = s - fl;
            }
            int64_t zk[MAXN];
            double R2_try = R2_global;
            /* First 1/3 of bases: tighter pass to collapse R2_global fast, then target curve! */
            double a_k = prune_alpha;
            if (k < K_bases / 3) {
                a_k = (prune_cadd >= 0.5) ? (prune_alpha - 0.25) : (prune_alpha + 0.15);
            }
            int imp = pruned_se_cvp_improve(
                n, gso[k].mu_T, gso[k].B, fk, &R2_try, se_node_cap, a_k, prune_cadd, zk
            );
            if (imp) {
                int64_t z_cand[MAXN];
                for (int r = 0; r < n; r++) {
                    int64_t s = 0;
                    for (int c = 0; c < n; c++) s += Uk[r * n + c] * (zk[c] + nk[c]);
                    z_cand[r] = s;
                }
                double ex = exact_gram_residual2(n, G0, u, z_cand);
                if (ex < R2_global) {
                    R2_global = ex;
                    for (int i = 0; i < n; i++) z_global[i] = z_cand[i];
                }
            }
        }
        if (d2_stage3_out) d2_stage3_out[p] = R2_global;

        /* Stage 4: Full 1-opt + top-64 2-opt short-vector local refinement */
        if (n_bank > 0) {
            double e0[MAXN], r0[MAXN];
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinv0[r * n + c] * (u[c] - (double)z_global[c]);
                e0[r] = s;
            }
            compute_ortho_vec(n, gso[0].mu, sqrtB0, e0, r0);
            local_shortvec_descent(n, n_bank, V_bank, W_bank, V_norm2, do_2opt, r0, z_global);
            R2_global = exact_gram_residual2(n, G0, u, z_global);
        }

        for (int i = 0; i < n; i++) Z_out[(size_t)p * n + i] = z_global[i];
        d2_out[p] = R2_global;
    }

    free(W_bank);
    free(V_norm2);
    free(gso);
}
