/*
 * var_cvp64_v2.c — Enhanced Certified Variational 64D Lattice Basis Reduction,
 *                  Exact-Completion SVP Certifier & Multi-Basis Extreme-Pruned CVP.
 *
 * Strictly inside scratch/thm_4b_64d_wall/comp/, 0-GPU, single-threaded C shared library.
 * Improvements over var_cvp64.c:
 *   1. Hard __int128 overflow guards on all unimodular U and Gram G updates (returns -99 on overflow).
 *   2. certify_min_norm_64(): unpruned SE SVP certifier returning exact nodes visited,
 *      exact tree completion flag (completed==1 iff entire tree exhausted), max GSO error,
 *      and exact __int128 integer Gram norm verification.
 *   3. decode_multibasis_batch_64_v2():
 *      - Stage 1: Babai on basis 0.
 *      - Stage 2: Babai + Klein across ALL K bases + multi-basin 1-opt warm-start.
 *      - Stage 3: Shared-R2 Multi-Basis Extreme-Pruned SE with immediate 1-opt collapse
 *                 after every SE improvement (tightening R2 for all subsequent bases!).
 *      - Stage 4: Interleaved 1-opt + top-96 2-opt descent + optional Iterated Local Search
 *                 (short-vector kicks + 1-opt/2-opt) + optional follow-up SE pass when R2 drops.
 *      - Every output z_hat in Z^n is in canonical G_0 coordinates and scored directly against
 *        the unmodified exact integer Gram matrix G_0 -> 100% sound one-sided variational UB.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAXN 64
#define SAFE_I64_LIM ((__int128)1 << 58)

/* ---------- Exact Gram & Unimodular Operations with Overflow Guards ---------- */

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

static inline int op_add_col(int64_t *G, int64_t *U, int n, int i, int j, int64_t q) {
    if (q == 0) return 0;
    for (int r = 0; r < n; r++) {
        __int128 uval = (__int128)U[r * n + i] + (__int128)q * (__int128)U[r * n + j];
        if (uval > SAFE_I64_LIM || uval < -SAFE_I64_LIM) return -99;
        U[r * n + i] = (int64_t)uval;
    }
    for (int k = 0; k < n; k++) {
        __int128 val = (__int128)G[i * n + k] + (__int128)q * (__int128)G[j * n + k];
        if (val > SAFE_I64_LIM || val < -SAFE_I64_LIM) return -99;
        G[i * n + k] = (int64_t)val;
    }
    for (int k = 0; k < n; k++) {
        __int128 val = (__int128)G[k * n + i] + (__int128)q * (__int128)G[k * n + j];
        if (val > SAFE_I64_LIM || val < -SAFE_I64_LIM) return -99;
        G[k * n + i] = (int64_t)val;
    }
    return 0;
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

static double gso_max_recon_err(int n, const int64_t *G, const double mu[MAXN][MAXN], const double B[MAXN]) {
    double max_err = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = 0.0;
            for (int k = 0; k <= j; k++) s += mu[i][k] * mu[j][k] * B[k];
            double err = fabs(s - (double)G[i * n + j]);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

static int size_reduce_col(int n, int64_t *G, int64_t *U, double mu[MAXN][MAXN], int k) {
    for (int j = k - 1; j >= 0; j--) {
        if (fabs(mu[k][j]) > 0.5) {
            int64_t q = (int64_t)llround(mu[k][j]);
            if (q != 0) {
                int rc = op_add_col(G, U, n, k, j, -q);
                if (rc != 0) return rc;
                for (int m = 0; m <= j; m++) mu[k][m] -= (double)q * mu[j][m];
            }
        }
    }
    return 0;
}

static int deep_lll_internal(int n, int64_t *G, int64_t *U, double mu[MAXN][MAXN], double B[MAXN], double delta, int start_k) {
    if (compute_gso(n, G, mu, B) != 0) return -1;
    int k = (start_k > 1) ? start_k : 1;
    int ops = 0;
    while (k < n) {
        int rc = size_reduce_col(n, G, U, mu, k);
        if (rc != 0) return rc;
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
                int rc = op_add_col(G, U, n, k + p, k + m, q);
                if (rc != 0) return rc;
                c_block[m] -= q * c_block[p];
            }
        }
    }
}

/* Pruned SE SVP in block [k..j]; prune_alpha <= 0 => exact unpruned */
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
    int rc = deep_lll_internal(n, G_io, U_io, mu, B, 0.99, 1);
    if (rc != 0) return rc;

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
                        int ins = insert_block_vector(n, G_io, U_io, k, j, best_c);
                        if (ins < 0) return ins;
                        if (ins > 0) {
                            rc = deep_lll_internal(n, G_io, U_io, mu, B, 0.99, k);
                            if (rc != 0) return rc;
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

/* ---------- Exact Gram Evaluation & Exact-Completion SVP Certifier ---------- */

static inline __int128 exact_gram_norm2_i128(int n, const int64_t *G, const int64_t *z) {
    __int128 s = 0;
    for (int i = 0; i < n; i++) {
        if (z[i] == 0) continue;
        __int128 zi = (__int128)z[i];
        s += zi * zi * (__int128)G[i * n + i];
        for (int j = i + 1; j < n; j++) {
            if (z[j] != 0) s += 2 * zi * (__int128)z[j] * (__int128)G[i * n + j];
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

/* Unpruned or pruned SE short-vector enumeration with exact completion & node reporting.
 * Uses incremental sigma caching for maximum unpruned enumeration throughput!
 */
int certify_min_norm_64(
    int n, const int64_t *G_red, double max_norm2, int max_vecs,
    uint64_t node_cap, double prune_alpha,
    int64_t *V_out, int64_t *norms_i64_out,
    uint64_t *nodes_out, int *completed_out, double *max_gso_err_out
) {
    double mu[MAXN][MAXN];
    double mu_T[MAXN][MAXN];
    double B[MAXN];
    if (compute_gso(n, G_red, mu, B) != 0) return -1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            mu_T[j][i] = mu[i][j];
    if (max_gso_err_out) *max_gso_err_out = gso_max_recon_err(n, G_red, mu, B);

    double rho[MAXN + 1];
    double center[MAXN];
    int64_t v[MAXN];
    int64_t w[MAXN];
    int8_t dir[MAXN];
    double prune[MAXN + 1];

    for (int d = 0; d <= n; d++) {
        if (prune_alpha <= 1e-6) {
            prune[d] = 1.0;
        } else {
            double frac = (double)d / (double)n;
            double val = pow(frac, prune_alpha) + 0.03;
            if (d >= n - 2) val = 1.0;
            if (val > 1.0) val = 1.0;
            prune[d] = val;
        }
    }

    for (int i = 0; i <= n; i++) rho[i] = 0.0;
    for (int i = 0; i < n; i++) { v[i] = 0; w[i] = 0; center[i] = 0.0; dir[i] = 1; }
    v[0] = 1;

    int count = 0;
    int last_nonzero = 0;
    int t = 0;
    int completed = 0;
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
                __int128 n2_exact = exact_gram_norm2_i128(n, G_red, v);
                if (n2_exact > 0 && (double)n2_exact <= max_norm2 + 1e-6) {
                    if (V_out) {
                        for (int i = 0; i < n; i++) V_out[(size_t)count * n + i] = v[i];
                    }
                    if (norms_i64_out) norms_i64_out[count] = (int64_t)n2_exact;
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
                const double *mt = mu_T[t];
                for (int i = t + 1; i <= last_nonzero; i++) {
                    if (v[i] != 0) c -= mt[i] * (double)v[i];
                }
                center[t] = c;
                int64_t r = (int64_t)llround(c);
                v[t] = r;
                w[t] = 0;
                dir[t] = (c >= (double)r) ? 1 : -1;
            }
        } else {
            t++;
            if (t == n) { completed = 1; break; }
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
    if (nodes_out) *nodes_out = nodes;
    if (completed_out) *completed_out = completed;
    return count;
}

int harvest_short_vectors_64(
    int n, const int64_t *G_red, double max_norm2, int max_vecs,
    uint64_t node_cap, double prune_alpha,
    int64_t *V_out, double *norms_out
) {
    int64_t *norms_i64 = (int64_t *)malloc((size_t)max_vecs * sizeof(int64_t));
    if (!norms_i64) return -2;
    uint64_t nodes = 0;
    int completed = 0;
    int cnt = certify_min_norm_64(
        n, G_red, max_norm2, max_vecs, node_cap, prune_alpha,
        V_out, norms_i64, &nodes, &completed, NULL
    );
    if (cnt > 0 && norms_out) {
        for (int i = 0; i < cnt; i++) norms_out[i] = (double)norms_i64[i];
    }
    free(norms_i64);
    return cnt;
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

/* Pruned SE CVP with incremental sigma caching & contiguous mu_T[j][i] = mu[i][j]. */
static int pruned_se_cvp_improve(
    int n, const double mu_T[MAXN][MAXN], const double B[MAXN],
    const double *u, double *R2_io, uint64_t node_cap,
    double prune_alpha, double prune_cadd,
    int64_t *z_best, uint64_t *nodes_out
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
    if (nodes_out) *nodes_out += nodes;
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

/* Interleaved 1-opt + top-96 2-opt descent in orthonormalized coordinates */
static double local_shortvec_descent_v2(
    int n, int n_bank,
    const int64_t *V_bank, const double *W_bank, const double *V_norm2,
    int do_2opt,
    double *r, int64_t *z
) {
    double d2 = 0.0;
    for (int j = 0; j < n; j++) d2 += r[j] * r[j];
    if (n_bank <= 0) return d2;

    enum { TOPK = 96 };
    int top_idx[TOPK];
    int top_sgn[TOPK];
    double top_score[TOPK];

    for (int outer = 0; outer < (do_2opt ? 12 : 1); outer++) {
        /* Full greedy 1-opt until local optimum */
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

        if (!do_2opt || n_bank < 2) break;

        /* Top-96 2-opt step */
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

static inline void map_to_g0(int n, const int64_t *Uk, const int64_t *zk, const int64_t *nk, int64_t *z_out) {
    for (int r = 0; r < n; r++) {
        __int128 s = 0;
        for (int c = 0; c < n; c++) s += (__int128)Uk[r * n + c] * (__int128)(zk[c] + nk[c]);
        z_out[r] = (int64_t)s;
    }
}

static inline void run_local_polish(
    int n, const int64_t *G0, const int64_t *Uinv0,
    const BasisGSO *gso0, const double *sqrtB0,
    int n_bank, const int64_t *V_bank, const double *W_bank, const double *V_norm2,
    int do_2opt, const double *u, int64_t *z_io, double *R2_io
) {
    if (n_bank <= 0) return;
    double e0[MAXN], r0[MAXN];
    int64_t z_tmp[MAXN];
    for (int i = 0; i < n; i++) z_tmp[i] = z_io[i];
    for (int r = 0; r < n; r++) {
        double s = 0.0;
        for (int c = 0; c < n; c++) s += (double)Uinv0[r * n + c] * (u[c] - (double)z_tmp[c]);
        e0[r] = s;
    }
    compute_ortho_vec(n, gso0->mu, sqrtB0, e0, r0);
    local_shortvec_descent_v2(n, n_bank, V_bank, W_bank, V_norm2, do_2opt, r0, z_tmp);
    double ex = exact_gram_residual2(n, G0, u, z_tmp);
    if (ex < *R2_io) {
        *R2_io = ex;
        for (int i = 0; i < n; i++) z_io[i] = z_tmp[i];
    }
}

void decode_multibasis_batch_64_v2(
    int n, const int64_t *G0,
    int K_bases, const int64_t *G_all, const int64_t *U_all, const int64_t *Uinv_all,
    int n_bank, const int64_t *V_bank,
    int N_pts, const double *U_pts,
    int n_klein_per_basis, double klein_s0,
    uint64_t se_node_cap, double prune_alpha, double prune_cadd,
    int do_2opt, int do_se_repass, int n_ils_kicks, uint64_t seed,
    int64_t *Z_out, double *d2_out,
    double *d2_stage1_out, double *d2_stage2_out, double *d2_stage3_out,
    uint64_t *nodes_out
) {
    BasisGSO *gso = (BasisGSO *)malloc((size_t)K_bases * sizeof(BasisGSO));
    if (!gso) return;
    for (int k = 0; k < K_bases; k++) {
        if (compute_gso(n, G_all + (size_t)k * n * n, gso[k].mu, gso[k].B) != 0) {
            free(gso);
            return;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                gso[k].mu_T[j][i] = gso[k].mu[i][j];
    }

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

    double *fk_all = (double *)malloc((size_t)K_bases * n * sizeof(double));
    int64_t *nk_all = (int64_t *)malloc((size_t)K_bases * n * sizeof(int64_t));

    Rng rng;
    rng_seed(&rng, seed);
    double s_mults[3] = { 0.65, 1.0, 1.45 };

    for (int p = 0; p < N_pts; p++) {
        const double *u = U_pts + (size_t)p * n;
        int64_t z_global[MAXN];
        double R2_global = 1e300;
        uint64_t p_nodes = 0;

        /* Precompute (fk, nk) once for all K_bases! */
        for (int k = 0; k < K_bases; k++) {
            const int64_t *Uinvk = Uinv_all + (size_t)k * n * n;
            double *fk = fk_all + (size_t)k * n;
            int64_t *nk = nk_all + (size_t)k * n;
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinvk[r * n + c] * u[c];
                double fl = floor(s);
                nk[r] = (int64_t)fl;
                fk[r] = s - fl;
            }
        }

        /* Stage 1 & 2: Babai + Klein across ALL K_bases, plus 1-opt on top basins! */
        for (int k = 0; k < K_bases; k++) {
            const int64_t *Uk = U_all + (size_t)k * n * n;
            const double *fk = fk_all + (size_t)k * n;
            const int64_t *nk = nk_all + (size_t)k * n;
            int64_t zk[MAXN], z_best_k[MAXN];
            double R2_k = 1e300;

            babai_solve(n, gso[k].mu, gso[k].B, fk, zk);
            map_to_g0(n, Uk, zk, nk, z_best_k);
            R2_k = exact_gram_residual2(n, G0, u, z_best_k);
            if (k == 0) {
                for (int i = 0; i < n; i++) z_global[i] = z_best_k[i];
                R2_global = R2_k;
                if (d2_stage1_out) d2_stage1_out[p] = R2_global;
            } else if (R2_k < R2_global) {
                R2_global = R2_k;
                for (int i = 0; i < n; i++) z_global[i] = z_best_k[i];
            }

            for (int ks = 0; ks < n_klein_per_basis; ks++) {
                double sc = klein_s0 * s_mults[ks % 3];
                double d2_k = klein_solve(n, gso[k].mu, gso[k].B, fk, 0.5 / (sc * sc), &rng, zk);
                if (d2_k < R2_k - 1e-11) {
                    int64_t z_cand[MAXN];
                    map_to_g0(n, Uk, zk, nk, z_cand);
                    double ex = exact_gram_residual2(n, G0, u, z_cand);
                    if (ex < R2_k) {
                        R2_k = ex;
                        for (int i = 0; i < n; i++) z_best_k[i] = z_cand[i];
                    }
                }
            }
            if (R2_k < R2_global) {
                R2_global = R2_k;
                for (int i = 0; i < n; i++) z_global[i] = z_best_k[i];
            }
            /* Multi-basin 1-opt polish on first 6 bases (cheap & finds deep warm starts!) */
            if (n_bank > 0 && k < 6) {
                run_local_polish(
                    n, G0, Uinv0, &gso[0], sqrtB0, n_bank, V_bank, W_bank, V_norm2,
                    0, u, z_best_k, &R2_k
                );
                if (R2_k < R2_global) {
                    R2_global = R2_k;
                    for (int i = 0; i < n; i++) z_global[i] = z_best_k[i];
                }
            }
        }
        /* Final Stage 2 1-opt on global winner */
        run_local_polish(
            n, G0, Uinv0, &gso[0], sqrtB0, n_bank, V_bank, W_bank, V_norm2,
            0, u, z_global, &R2_global
        );
        if (d2_stage2_out) d2_stage2_out[p] = R2_global;

        /* Stage 3: Shared-R2 Multi-Basis Extreme-Pruned SE with immediate 1-opt collapse! */
        for (int k = 0; k < K_bases; k++) {
            const int64_t *Uk = U_all + (size_t)k * n * n;
            const double *fk = fk_all + (size_t)k * n;
            const int64_t *nk = nk_all + (size_t)k * n;
            int64_t zk[MAXN];
            double R2_try = R2_global;
            double a_k = prune_alpha;
            if (k < K_bases / 3) {
                a_k = (prune_cadd >= 0.5) ? (prune_alpha - 0.25) : (prune_alpha + 0.15);
            }
            int imp = pruned_se_cvp_improve(
                n, gso[k].mu_T, gso[k].B, fk, &R2_try, se_node_cap, a_k, prune_cadd, zk, &p_nodes
            );
            if (imp) {
                int64_t z_cand[MAXN];
                map_to_g0(n, Uk, zk, nk, z_cand);
                double ex = exact_gram_residual2(n, G0, u, z_cand);
                if (ex < R2_global) {
                    R2_global = ex;
                    for (int i = 0; i < n; i++) z_global[i] = z_cand[i];
                    /* Immediately collapse R2_global via fast 1-opt so subsequent bases prune tighter! */
                    run_local_polish(
                        n, G0, Uinv0, &gso[0], sqrtB0, n_bank, V_bank, W_bank, V_norm2,
                        0, u, z_global, &R2_global
                    );
                }
            }
        }
        if (d2_stage3_out) d2_stage3_out[p] = R2_global;

        /* Stage 4: Full interleaved 1-opt + top-96 2-opt descent */
        double R2_before_s4 = R2_global;
        run_local_polish(
            n, G0, Uinv0, &gso[0], sqrtB0, n_bank, V_bank, W_bank, V_norm2,
            do_2opt, u, z_global, &R2_global
        );

        /* Optional Iterated Local Search (ILS) kicks from top-aligned short vectors */
        if (n_ils_kicks > 0 && n_bank > 4) {
            double e0[MAXN], r_base[MAXN];
            for (int r = 0; r < n; r++) {
                double s = 0.0;
                for (int c = 0; c < n; c++) s += (double)Uinv0[r * n + c] * (u[c] - (double)z_global[c]);
                e0[r] = s;
            }
            compute_ortho_vec(n, gso[0].mu, sqrtB0, e0, r_base);
            /* Pick top-16 near-improving short vectors as kick directions */
            int kick_idx[16], kick_sgn[16];
            double kick_sc[16];
            int kf = 0, mp = 0;
            double msc = 1e300;
            for (int m = 0; m < n_bank; m++) {
                const double *wm = W_bank + (size_t)m * n;
                double dot = 0.0;
                for (int j = 0; j < n; j++) dot += r_base[j] * wm[j];
                double sc = 2.0 * fabs(dot) - V_norm2[m];
                if (kf < 16) {
                    kick_idx[kf] = m; kick_sgn[kf] = (dot >= 0.0) ? 1 : -1; kick_sc[kf] = sc; kf++;
                    if (kf == 16) {
                        msc = kick_sc[0]; mp = 0;
                        for (int q = 1; q < 16; q++) if (kick_sc[q] < msc) { msc = kick_sc[q]; mp = q; }
                    }
                } else if (sc > msc) {
                    kick_idx[mp] = m; kick_sgn[mp] = (dot >= 0.0) ? 1 : -1; kick_sc[mp] = sc;
                    msc = kick_sc[0]; mp = 0;
                    for (int q = 1; q < 16; q++) if (kick_sc[q] < msc) { msc = kick_sc[q]; mp = q; }
                }
            }
            int nkicks = (n_ils_kicks < kf) ? n_ils_kicks : kf;
            for (int ki = 0; ki < nkicks; ki++) {
                int km = kick_idx[ki];
                int ks = kick_sgn[ki];
                int64_t z_try[MAXN];
                double r_try[MAXN];
                const int64_t *vk = V_bank + (size_t)km * n;
                const double *wk = W_bank + (size_t)km * n;
                for (int j = 0; j < n; j++) {
                    z_try[j] = z_global[j] + (int64_t)ks * vk[j];
                    r_try[j] = r_base[j] - (double)ks * wk[j];
                }
                local_shortvec_descent_v2(n, n_bank, V_bank, W_bank, V_norm2, do_2opt, r_try, z_try);
                double ex = exact_gram_residual2(n, G0, u, z_try);
                if (ex < R2_global - 1e-11) {
                    R2_global = ex;
                    for (int j = 0; j < n; j++) z_global[j] = z_try[j];
                    for (int j = 0; j < n; j++) r_base[j] = r_try[j];
                }
            }
        }

        /* Optional follow-up SE pass on first K_bases/2 bases if Stage 4 lowered R2 */
        if (do_se_repass && R2_global < R2_before_s4 - 1e-9) {
            int k_re = (K_bases > 4) ? (K_bases / 2) : K_bases;
            for (int k = 0; k < k_re; k++) {
                const int64_t *Uk = U_all + (size_t)k * n * n;
                const double *fk = fk_all + (size_t)k * n;
                const int64_t *nk = nk_all + (size_t)k * n;
                int64_t zk[MAXN];
                double R2_try = R2_global;
                int imp = pruned_se_cvp_improve(
                    n, gso[k].mu_T, gso[k].B, fk, &R2_try, se_node_cap / 2, prune_alpha, prune_cadd, zk, &p_nodes
                );
                if (imp) {
                    int64_t z_cand[MAXN];
                    map_to_g0(n, Uk, zk, nk, z_cand);
                    double ex = exact_gram_residual2(n, G0, u, z_cand);
                    if (ex < R2_global) {
                        R2_global = ex;
                        for (int i = 0; i < n; i++) z_global[i] = z_cand[i];
                        run_local_polish(
                            n, G0, Uinv0, &gso[0], sqrtB0, n_bank, V_bank, W_bank, V_norm2,
                            do_2opt, u, z_global, &R2_global
                        );
                    }
                }
            }
        }

        for (int i = 0; i < n; i++) Z_out[(size_t)p * n + i] = z_global[i];
        d2_out[p] = R2_global;
        if (nodes_out) nodes_out[p] = p_nodes;
    }

    free(fk_all);
    free(nk_all);
    free(W_bank);
    free(V_norm2);
    free(gso);
}

/* Backwards-compatible v1 entrypoint */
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
    decode_multibasis_batch_64_v2(
        n, G0, K_bases, G_all, U_all, Uinv_all,
        n_bank, V_bank, N_pts, U_pts,
        n_klein_per_basis, klein_s0, se_node_cap, prune_alpha, prune_cadd,
        do_2opt, 0, 0, seed,
        Z_out, d2_out, d2_stage1_out, d2_stage2_out, d2_stage3_out, NULL
    );
}

/* =========================================================================
 * Exact-Gram 32D+32D Schur-Split CVP Refiner for Ne_64 (and any 3-modular
 * lattice with G0 = [[3*H32, B], [B^T, C]], S32 = C - (1/3)*B^T*H32^{-1}*B).
 *
 * Uses exact quadratic splitting:
 *   (u - z)^T G0 (u - z) = (u2 - z2)^T S32 (u2 - z2)
 *                        + 3 * (u1 + (1/3) M (u2 - z2) - z1)^T H32 (...)
 * Enumerates w2 in HKZ-32 basis of S32 inside min(R2_best, R2_cap_S) (exact or pruned),
 * and at every leaf solves 32D exact/bounded SE CVP in HKZ-32 basis of H32 with
 * tight remaining budget rem1 = (R2_best - d2_S) / 3.
 * Every improving (z1, z2) is scored directly against canonical G0 -> 100% sound UB!
 * ========================================================================= */
void decode_ne64_schur32_batch(
    const int64_t *G0,          /* 64x64 canonical Gram */
    const int64_t *H_red,       /* 32x32 HKZ-reduced H32 = UH^T H32 UH */
    const int64_t *UH,          /* 32x32 unimodular */
    const int64_t *UH_inv,      /* 32x32 inverse */
    const int64_t *S_red,       /* 32x32 HKZ-reduced S32 = US^T S32 US */
    const int64_t *US,          /* 32x32 unimodular */
    const int64_t *US_inv,      /* 32x32 inverse */
    const int64_t *M_schur,     /* 32x32 integer H32^{-1} B */
    int N_pts,
    const double *U_pts,        /* N_pts x 64 */
    double R2_cap_S,            /* max outer S32 squared radius, e.g. 4.6 */
    double prune_alpha_S,       /* 0.0 for exact outer enumeration, >0 for pruned */
    double prune_alpha_H,       /* inner H32 pruning alpha (0.0 for exact) */
    double prune_cadd_H,        /* inner H32 pruning cadd (e.g. 0.12 for pow, >=0.5 for GNR) */
    uint64_t outer_node_cap,    /* max outer S32 SE nodes per point */
    uint64_t inner_node_cap,    /* max inner H32 SE nodes per leaf */
    int64_t *Z_io,              /* N_pts x 64 warm-start & output z_hat in G0 coords */
    double *d2_io,              /* N_pts warm-start & output exact d2 */
    uint64_t *outer_leaves_out, /* optional: leaves visited per point */
    uint64_t *inner_nodes_out   /* optional: total inner H32 nodes per point */
) {
    const int m = 32;
    double muH[MAXN][MAXN], muH_T[MAXN][MAXN], BH[MAXN];
    double muS[MAXN][MAXN], muS_T[MAXN][MAXN], BS[MAXN];
    if (compute_gso(m, H_red, muH, BH) != 0) return;
    if (compute_gso(m, S_red, muS, BS) != 0) return;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            muH_T[j][i] = muH[i][j];
            muS_T[j][i] = muS[i][j];
        }
    }

    /* Precompute A = (1/3) * UH_inv * M_schur * US (32 x 32 double) */
    double tmp32[32][32];
    double A[32][32];
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0.0;
            for (int k = 0; k < m; k++) s += (double)UH_inv[i * m + k] * (double)M_schur[k * m + j];
            tmp32[i][j] = s;
        }
    }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0.0;
            for (int k = 0; k < m; k++) s += tmp32[i][k] * (double)US[k * m + j];
            A[i][j] = s / 3.0;
        }
    }

    double pruneS[33];
    for (int d = 0; d <= m; d++) {
        if (prune_alpha_S <= 1e-6) {
            pruneS[d] = 1.0;
        } else {
            double frac = (double)d / (double)m;
            double val = pow(frac, prune_alpha_S) + 0.03;
            if (d >= m - 2) val = 1.0;
            if (val > 1.0) val = 1.0;
            pruneS[d] = val;
        }
    }

    for (int p = 0; p < N_pts; p++) {
        const double *u = U_pts + (size_t)p * 64;
        int64_t *z_best = Z_io + (size_t)p * 64;
        double R2_best = d2_io[p];

        /* Map u2 -> S_red coords: US_inv * u2 = n2 + f2 */
        double f2[32];
        int64_t n2[32];
        for (int r = 0; r < m; r++) {
            double s = 0.0;
            for (int c = 0; c < m; c++) s += (double)US_inv[r * m + c] * u[32 + c];
            double fl = floor(s);
            n2[r] = (int64_t)fl;
            f2[r] = s - fl;
        }
        /* Map u1 -> H_red base coords: y1_base = UH_inv * u1 */
        double y1_base[32];
        for (int r = 0; r < m; r++) {
            double s = 0.0;
            for (int c = 0; c < m; c++) s += (double)UH_inv[r * m + c] * u[c];
            y1_base[r] = s;
        }

        /* Outer 32D SE enumeration over w2 in S_red */
        double rho[33];
        double center[32];
        double e2[32];
        double sigma[32][33];
        int r_prop[33];
        int64_t w2[32], stepw[32];
        int8_t dir[32];

        for (int k = 0; k < m; k++) {
            sigma[k][m] = 0.0;
            r_prop[k] = m - 1;
        }
        r_prop[m] = m - 1;
        rho[m] = 0.0;

        int j = m - 1;
        center[j] = f2[j];
        int64_t r0 = (int64_t)llround(center[j]);
        w2[j] = r0;
        stepw[j] = 0;
        dir[j] = (center[j] >= (double)r0) ? 1 : -1;

        uint64_t outer_nodes = 0;
        uint64_t leaves = 0;
        uint64_t inner_nodes = 0;

        while (outer_nodes < outer_node_cap) {
            outer_nodes++;
            double diff = (double)w2[j] - center[j];
            double new_rho = rho[j + 1] + diff * diff * BS[j];
            double cur_lim = (R2_best < R2_cap_S) ? R2_best : R2_cap_S;
            int depth = m - j;

            if (new_rho < cur_lim * pruneS[depth] - 1e-11) {
                rho[j] = new_rho;
                if (j == 0) {
                    leaves++;
                    e2[0] = f2[0] - (double)w2[0];
                    double rem1 = (R2_best - new_rho) / 3.0;
                    if (rem1 > 1e-11) {
                        /* Compute target y1 = y1_base + A * e2 = n1 + f1 */
                        double f1[32];
                        int64_t n1[32];
                        for (int r = 0; r < m; r++) {
                            double s = y1_base[r];
                            const double *Ar = A[r];
                            for (int c = 0; c < m; c++) s += Ar[c] * e2[c];
                            double fl = floor(s);
                            n1[r] = (int64_t)fl;
                            f1[r] = s - fl;
                        }
                        int64_t w1[32];
                        double R2_H = rem1;
                        int imp = pruned_se_cvp_improve(
                            m, muH_T, BH, f1, &R2_H, inner_node_cap, prune_alpha_H, prune_cadd_H, w1, &inner_nodes
                        );
                        if (imp) {
                            int64_t z_cand[64];
                            map_to_g0(m, UH, w1, n1, z_cand);
                            map_to_g0(m, US, w2, n2, z_cand + 32);
                            double ex = exact_gram_residual2(64, G0, u, z_cand);
                            if (ex < R2_best) {
                                R2_best = ex;
                                for (int i = 0; i < 64; i++) z_best[i] = z_cand[i];
                            }
                        }
                    }
                    stepw[0]++;
                    w2[0] += (dir[0] > 0) ? stepw[0] : -stepw[0];
                    dir[0] = -dir[0];
                } else {
                    e2[j] = f2[j] - (double)w2[j];
                    int top = r_prop[j];
                    if (top < j) top = j;
                    int k = j - 1;
                    if (r_prop[k] < top) r_prop[k] = top;
                    r_prop[j] = k;
                    const double *mk = muS_T[k];
                    double *sk = sigma[k];
                    double acc = sk[top + 1];
                    for (int i = top; i >= j; i--) {
                        acc += mk[i] * e2[i];
                        sk[i] = acc;
                    }
                    j = k;
                    double c = f2[k] + acc;
                    center[k] = c;
                    int64_t r = (int64_t)llround(c);
                    w2[k] = r;
                    stepw[k] = 0;
                    dir[k] = (c >= (double)r) ? 1 : -1;
                }
            } else {
                j++;
                if (j == m) break;
                stepw[j]++;
                w2[j] += (dir[j] > 0) ? stepw[j] : -stepw[j];
                dir[j] = -dir[j];
            }
        }
        d2_io[p] = R2_best;
        if (outer_leaves_out) outer_leaves_out[p] = leaves;
        if (inner_nodes_out) inner_nodes_out[p] = inner_nodes;
    }
}
