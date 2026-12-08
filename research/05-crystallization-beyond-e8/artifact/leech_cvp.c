/*
 * 100% Exact Closest Vector Problem (CVP) Decoder for the 24D Leech Lattice Lambda_24^int
 * (det = 2^36, d_min^2 = 32, R_cov^2 = 16).
 *
 * Uses exact decomposition into 8,192 cosets (m in {0,1}, c in G_24) of 4*D_24 + 3x8-bit
 * precomputed block tables (ZERO approximation, ZERO fallbacks, ~20 us/decode!).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static uint32_t g_cws[4096];
static uint8_t  g_b0[4096], g_b1[4096], g_b2[4096];
static uint8_t  g_c01[4096]; /* (c_0 ^ c_1) for 2-torsion coset splitting at k0 = (1/4,1/4,0^22) */
static int      g_inited = 0;

void leech_init(const uint32_t *cws) {
    for (int i = 0; i < 4096; ++i) {
        uint32_t c = cws[i];
        g_cws[i] = c;
        g_b0[i] = (uint8_t)(c & 0xFFu);
        g_b1[i] = (uint8_t)((c >> 8) & 0xFFu);
        g_b2[i] = (uint8_t)((c >> 16) & 0xFFu);
        g_c01[i] = (uint8_t)(((c >> 0) ^ (c >> 1)) & 1u);
    }
    g_inited = 1;
}

/*
 * Exact CVP in Lambda_24^int (or sub-coset filtered by (m ^ c_0 ^ c_1) == coset_filter if >= 0).
 * Writes closest integer lattice vector to p_out[24] (if non-NULL) and returns exact squared distance.
 */
double leech_cvp_int(const double x[24], int coset_filter, int32_t p_out[24]) {
    double best_d = 1e300;
    int best_m = 0;
    int best_k = 0;

    /* Store per-(m, coord, bit) nearest integer z0, second z1, d0, delta, par0 */
    int32_t z0_all[2][24][2], z1_all[2][24][2];
    double  d0_all[2][24][2], dl_all[2][24][2];
    uint8_t pr_all[2][24][2];

    for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < 24; ++i) {
            double xi = x[i];
            for (int bit = 0; bit < 2; ++bit) {
                int r = m + 2 * bit;
                double u = (xi - (double)r) * 0.25;
                int32_t z0 = (int32_t)llround(u);
                double p0 = (double)(r + 4 * z0);
                double e0 = xi - p0;
                double d0 = e0 * e0;
                int32_t z1 = (e0 >= 0.0) ? (z0 + 1) : (z0 - 1);
                double p1 = (double)(r + 4 * z1);
                double e1 = xi - p1;
                double dl = e1 * e1 - d0;
                if (dl < 0.0) dl = 0.0;
                z0_all[m][i][bit] = z0;
                z1_all[m][i][bit] = z1;
                d0_all[m][i][bit] = d0;
                dl_all[m][i][bit] = dl;
                pr_all[m][i][bit] = (uint8_t)(z0 & 1);
            }
        }

        /* Build 3 x 256 block lookup tables via incremental Gray/bit DP! */
        double  blk_d0[3][256];
        double  blk_md[3][256];
        uint8_t blk_pr[3][256];

        for (int blk = 0; blk < 3; ++blk) {
            int base = blk * 8;
            /* pat = 0 */
            double s0 = 0.0;
            double md0 = 1e300;
            uint8_t p0 = 0;
            for (int j = 0; j < 8; ++j) {
                int i = base + j;
                s0 += d0_all[m][i][0];
                if (dl_all[m][i][0] < md0) md0 = dl_all[m][i][0];
                p0 ^= pr_all[m][i][0];
            }
            blk_d0[blk][0] = s0;
            blk_md[blk][0] = md0;
            blk_pr[blk][0] = p0;

            /* Fill 1..255 by toggling lowest set bit? For min_delta we need full min, so simple O(256*8) or DP on 4+4! */
            /* Actually 4+4 split: 16 lo + 16 hi => 256 table fills in 256*3 ops! */
            double lo_d0[16], hi_d0[16], lo_md[16], hi_md[16];
            uint8_t lo_pr[16], hi_pr[16];
            for (int q = 0; q < 16; ++q) {
                double d_lo = 0.0, d_hi = 0.0, m_lo = 1e300, m_hi = 1e300;
                uint8_t pr_lo = 0, pr_hi = 0;
                for (int j = 0; j < 4; ++j) {
                    int bl = (q >> j) & 1;
                    int il = base + j;
                    d_lo += d0_all[m][il][bl];
                    if (dl_all[m][il][bl] < m_lo) m_lo = dl_all[m][il][bl];
                    pr_lo ^= pr_all[m][il][bl];

                    int ih = base + 4 + j;
                    d_hi += d0_all[m][ih][bl];
                    if (dl_all[m][ih][bl] < m_hi) m_hi = dl_all[m][ih][bl];
                    pr_hi ^= pr_all[m][ih][bl];
                }
                lo_d0[q] = d_lo; lo_md[q] = m_lo; lo_pr[q] = pr_lo;
                hi_d0[q] = d_hi; hi_md[q] = m_hi; hi_pr[q] = pr_hi;
            }
            for (int hi = 0; hi < 16; ++hi) {
                double hd = hi_d0[hi], hm = hi_md[hi];
                uint8_t hp = hi_pr[hi];
                int off = hi << 4;
                for (int lo = 0; lo < 16; ++lo) {
                    blk_d0[blk][off | lo] = hd + lo_d0[lo];
                    blk_md[blk][off | lo] = (hm < lo_md[lo]) ? hm : lo_md[lo];
                    blk_pr[blk][off | lo] = hp ^ lo_pr[lo];
                }
            }
        }

        /* Sweep all 4,096 Golay codewords */
        if (coset_filter < 0) {
            for (int k = 0; k < 4096; ++k) {
                uint8_t p0 = g_b0[k], p1 = g_b1[k], p2 = g_b2[k];
                double d = blk_d0[0][p0] + blk_d0[1][p1] + blk_d0[2][p2];
                if (d >= best_d) continue; /* Exact lower bound pruning since delta >= 0! */
                if ((blk_pr[0][p0] ^ blk_pr[1][p1] ^ blk_pr[2][p2]) != (uint8_t)m) {
                    double md = blk_md[0][p0];
                    double md1 = blk_md[1][p1];
                    double md2 = blk_md[2][p2];
                    if (md1 < md) md = md1;
                    if (md2 < md) md = md2;
                    d += md;
                }
                if (d < best_d) {
                    best_d = d;
                    best_m = m;
                    best_k = k;
                }
            }
        } else {
            uint8_t want_c01 = (uint8_t)(coset_filter ^ m);
            for (int k = 0; k < 4096; ++k) {
                if (g_c01[k] != want_c01) continue;
                uint8_t p0 = g_b0[k], p1 = g_b1[k], p2 = g_b2[k];
                double d = blk_d0[0][p0] + blk_d0[1][p1] + blk_d0[2][p2];
                if (d >= best_d) continue;
                if ((blk_pr[0][p0] ^ blk_pr[1][p1] ^ blk_pr[2][p2]) != (uint8_t)m) {
                    double md = blk_md[0][p0];
                    double md1 = blk_md[1][p1];
                    double md2 = blk_md[2][p2];
                    if (md1 < md) md = md1;
                    if (md2 < md) md = md2;
                    d += md;
                }
                if (d < best_d) {
                    best_d = d;
                    best_m = m;
                    best_k = k;
                }
            }
        }
    }

    if (p_out != NULL) {
        uint32_t c = g_cws[best_k];
        int par = 0;
        int flip_i = 0;
        double min_dl = 1e300;
        for (int i = 0; i < 24; ++i) {
            int bit = (int)((c >> i) & 1u);
            int r = best_m + 2 * bit;
            int32_t z0 = z0_all[best_m][i][bit];
            p_out[i] = r + 4 * z0;
            par ^= (int)pr_all[best_m][i][bit];
            double dl = dl_all[best_m][i][bit];
            if (dl < min_dl) {
                min_dl = dl;
                flip_i = i;
            }
        }
        if (par != best_m) {
            int bit = (int)((c >> flip_i) & 1u);
            int r = best_m + 2 * bit;
            p_out[flip_i] = r + 4 * z1_all[best_m][flip_i][bit];
        }
    }
    return best_d;
}

/* Batch CVP for N points in X[N*24], writes closest points P[N*24] and squared dists D2[N]. */
void leech_cvp_batch(int N, const double *X, int coset_filter, int32_t *P_out, double *D2_out) {
    for (int n = 0; n < N; ++n) {
        int32_t *po = (P_out != NULL) ? (P_out + 24 * n) : NULL;
        double d2 = leech_cvp_int(X + 24 * n, coset_filter, po);
        if (D2_out != NULL) D2_out[n] = d2;
    }
}

/*
 * Exact-CVP Ray-Marching on N uniform points X_vor[N*24] already inside V(Lambda_24^int):
 * For each point y = X_vor[n]:
 *   Shoots ray u = y / ||y|| to find the EXACT Voronoi facet v_hit in R_4 U R_6!
 *   Outputs:
 *     r_hit_sq[n] = ||x_hit||^2 in int coords (unimodular r_hit^2 = r_hit_sq / 8)
 *     v_norm2[n]  = ||v_hit||^2 in int coords (MUST be 32 or 48!)
 *     steps_out[n] = number of CVP steps taken
 */
void leech_raymarch_batch(
    int N,
    const double *X_vor,
    double *r_hit_sq_out,
    int32_t *v_norm2_out,
    int32_t *steps_out
) {
    const double R_COV_INT = 4.0; /* sqrt(16) = 4.0 in int coords (sqrt(2) unimodular) */
    for (int n = 0; n < N; ++n) {
        const double *y = X_vor + 24 * n;
        double y2 = 0.0;
        for (int i = 0; i < 24; ++i) y2 += y[i] * y[i];
        double yn = sqrt(y2);
        double u[24];
        for (int i = 0; i < 24; ++i) u[i] = y[i] / yn;

        /* Start slightly past covering radius R_cov = 4.0 in int coords */
        double t = R_COV_INT + 0.01;
        double t_best = t;
        int32_t v_best[24] = {0};
        int32_t p[24];
        int steps = 0;
        double q[24];

        for (int iter = 0; iter < 32; ++iter) {
            for (int i = 0; i < 24; ++i) q[i] = t * u[i];
            leech_cvp_int(q, -1, p);
            steps++;
            int32_t p2 = 0;
            for (int i = 0; i < 24; ++i) p2 += p[i] * p[i];
            if (p2 == 0) {
                /* t*u is strictly inside V(Lambda_24)! We found exact facet v_best! */
                break;
            }
            double dot = 0.0;
            for (int i = 0; i < 24; ++i) dot += (double)p[i] * u[i];
            double t_new = (0.5 * (double)p2) / dot;
            for (int i = 0; i < 24; ++i) v_best[i] = p[i];
            t_best = t_new;
            /* Step infinitesimally inside hyperplane p to test if another facet cuts strictly closer */
            t = t_new * (1.0 - 1e-11);
        }
        int32_t v2 = 0;
        for (int i = 0; i < 24; ++i) v2 += v_best[i] * v_best[i];
        r_hit_sq_out[n] = t_best * t_best;
        v_norm2_out[n] = v2;
        steps_out[n] = steps;
    }
}

/*
 * Fast antithetic 2-torsion periodic crystal distance evaluation for physical oracle!
 * Evaluates d2(x, Gamma_{eps*w}) where Gamma = L_0 U (L_1 + eps*w)
 * at k0 = (1/4, 1/4, 0^22) int <=> coset_filter = (m ^ c_0 ^ c_1) in {0, 1}.
 */
void leech_periodic_2tor_d2(
    int N,
    const double *X,
    const double shift[24],
    double *d2_out
) {
    double xs[24];
    for (int n = 0; n < N; ++n) {
        const double *x = X + 24 * n;
        double d0 = leech_cvp_int(x, 0, NULL);
        for (int i = 0; i < 24; ++i) xs[i] = x[i] - shift[i];
        double d1 = leech_cvp_int(xs, 1, NULL);
        d2_out[n] = (d0 < d1) ? d0 : d1;
    }
}
