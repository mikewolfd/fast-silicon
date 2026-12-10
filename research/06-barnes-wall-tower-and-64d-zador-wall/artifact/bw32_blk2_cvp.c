/*
 * bw32_blk2_cvp.c — 100%-Exact CVP Engine for Arbitrary 16x(2x2) SPD Block Metric M on BW_32 (Lambda_5).
 *
 * BW_32 = (2*RM(2,5) + 4*D_32) U (1 + 2*RM(2,5) + 4*D_32), covolume = 2^48, V^{2/32} = 8.
 * Decomposes RM(2,5) = U_{g in RM(1,4)} (g*x_0 + RM(2,4)) and uses exact 2D Schur-complement CVP
 * per (2k, 2k+1) pair + exact 16-pt double FWHT over RM(2,4) + exact D_32 parity fix.
 *
 * ZERO approximations, ZERO uncertified fallbacks!
 * Compile:
 *   cc -O3 -march=native -shared -fPIC bw32_blk2_cvp.c -o libbw32_blk2_cvp.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint16_t RM14_MASKS[32];
static uint16_t QUAD16_MASKS[64];
static uint16_t LIN16_MASKS[16];
static double   QUAD16_SIGNS[64][16];
static int      TABLES_READY = 0;

static void init_bw32_tables(void) {
    if (TABLES_READY) return;
    for (uint16_t l = 0; l < 16; l++) {
        uint16_t m = 0;
        for (uint16_t xp = 0; xp < 16; xp++)
            if (__builtin_popcount(l & xp) & 1) m |= (uint16_t)(1u << xp);
        LIN16_MASKS[l] = m;
        RM14_MASKS[l] = m;
        RM14_MASKS[16 + l] = (uint16_t)(m ^ 0xFFFFu);
    }
    uint16_t q16gen[6];
    int qi = 0;
    for (int a = 0; a < 4; a++)
        for (int b = a + 1; b < 4; b++) {
            uint16_t m = 0;
            for (uint16_t xp = 0; xp < 16; xp++)
                if (((xp >> a) & 1) && ((xp >> b) & 1)) m |= (uint16_t)(1u << xp);
            q16gen[qi++] = m;
        }
    for (int q = 0; q < 64; q++) {
        uint16_t m = 0;
        for (int bit = 0; bit < 6; bit++) if ((q >> bit) & 1) m ^= q16gen[bit];
        QUAD16_MASKS[q] = m;
        for (int xp = 0; xp < 16; xp++) QUAD16_SIGNS[q][xp] = ((m >> xp) & 1u) ? -1.0 : 1.0;
    }
    TABLES_READY = 1;
}

typedef struct {
    double e_best;
    double delta;
    int    p_best;
    int64_t z0_ev, z1_ev;
    int64_t z0_od, z1_od;
} pair2d_gen_t;

/* Exact 2D CVP for general SPD metric 16 * (a*r0^2 + 2*b*r0*r1 + c*r1^2), separating even/odd z0+z1 */
static inline void solve_2d_pair_gen_exact(
    double u0, double u1, double a, double b, double c, pair2d_gen_t *out
) {
    int64_t c0 = (int64_t)floor(u0), c1 = (int64_t)floor(u1);
    double best_ev = 1e300, best_od = 1e300;
    int64_t ev0 = 0, ev1 = 0, od0 = 0, od1 = 0;

    for (int d0 = 0; d0 <= 1; d0++) {
        for (int d1 = 0; d1 <= 1; d1++) {
            int64_t z0 = c0 + d0, z1 = c1 + d1;
            double r0 = u0 - (double)z0, r1 = u1 - (double)z1;
            double val = 16.0 * (a * r0 * r0 + 2.0 * b * r0 * r1 + c * r1 * r1);
            if (((z0 + z1) & 1) == 0) {
                if (val < best_ev) { best_ev = val; ev0 = z0; ev1 = z1; }
            } else {
                if (val < best_od) { best_od = val; od0 = z0; od1 = z1; }
            }
        }
    }

    /* q(r0,r1)/16 = a*(r0 + (b/a)*r1)^2 + schur*r1^2, schur = (a*c - b*b)/a */
    double schur = (a * c - b * b) / a;
    double ub_max = (best_ev > best_od ? best_ev : best_od) * (1.0 + 1e-12);
    double R1 = sqrt(ub_max / (16.0 * schur)) + 1e-9;
    int64_t z1_lo = (int64_t)ceil(u1 - R1);
    int64_t z1_hi = (int64_t)floor(u1 + R1);
    double ba = b / a;

    for (int64_t z1 = z1_lo; z1 <= z1_hi; z1++) {
        double r1 = u1 - (double)z1;
        double z0_opt = u0 + ba * r1;
        int64_t z0_near = (int64_t)rint(z0_opt);
        for (int dz = -1; dz <= 1; dz++) {
            int64_t z0 = z0_near + dz;
            double r0 = u0 - (double)z0;
            double val = 16.0 * (a * r0 * r0 + 2.0 * b * r0 * r1 + c * r1 * r1);
            if (((z0 + z1) & 1) == 0) {
                if (val < best_ev) { best_ev = val; ev0 = z0; ev1 = z1; }
            } else {
                if (val < best_od) { best_od = val; od0 = z0; od1 = z1; }
            }
        }
    }

    out->z0_ev = ev0; out->z1_ev = ev1;
    out->z0_od = od0; out->z1_od = od1;
    if (best_ev <= best_od) {
        out->e_best = best_ev;
        out->delta = best_od - best_ev;
        out->p_best = 0;
    } else {
        out->e_best = best_od;
        out->delta = best_ev - best_od;
        out->p_best = 1;
    }
}

static void decode_half_bw32_blk2(
    const double y[32],
    const double M_blk[48], /* 16 * (a, b, c) */
    int64_t shift_bit,      /* 0 or 1 */
    double *best_d2,
    int32_t best_pt[32]
) {
    pair2d_gen_t tbl[16][4];
    for (int k = 0; k < 16; k++) {
        double a = M_blk[3 * k], b = M_blk[3 * k + 1], c = M_blk[3 * k + 2];
        double y0 = y[2 * k], y1 = y[2 * k + 1];
        for (int ab = 0; ab < 4; ab++) {
            int b0 = ab & 1, b1 = (ab >> 1) & 1;
            solve_2d_pair_gen_exact(0.25 * (y0 - 2 * b0), 0.25 * (y1 - 2 * b1), a, b, c, &tbl[k][ab]);
        }
    }

    double cur_best = *best_d2;

    for (int gi = 0; gi < 32; gi++) {
        uint16_t gm = RM14_MASKS[gi];
        double u0[16], u1[16], a_vec[16];
        double d0[16], d1[16];
        int ab0[16], ab1[16];
        uint16_t p0_mask = 0, p1_mask = 0;
        double base = 0.0, min_lb = 0.0;

        for (int k = 0; k < 16; k++) {
            int gk = (gm >> k) & 1u;
            int idx0 = (gk << 1);
            int idx1 = 1 | ((gk ^ 1) << 1);
            ab0[k] = idx0;
            ab1[k] = idx1;
            double e0 = tbl[k][idx0].e_best;
            double e1 = tbl[k][idx1].e_best;
            u0[k] = e0; u1[k] = e1;
            d0[k] = tbl[k][idx0].delta;
            d1[k] = tbl[k][idx1].delta;
            if (tbl[k][idx0].p_best) p0_mask |= (uint16_t)(1u << k);
            if (tbl[k][idx1].p_best) p1_mask |= (uint16_t)(1u << k);
            base += 0.5 * (e0 + e1);
            min_lb += (e0 < e1 ? e0 : e1);
            a_vec[k] = 0.5 * (e0 - e1);
        }

        double cush = 1e-9 * base + 1e-9;
        if (min_lb >= cur_best + cush) continue;
        double thresh = base - cur_best - cush;

        for (int q = 0; q < 64; q++) {
            double x[16];
            for (int k = 0; k < 16; k++) x[k] = a_vec[k] * QUAD16_SIGNS[q][k];

            for (int len = 1; len < 16; len <<= 1) {
                int step = len << 1;
                for (int i = 0; i < 16; i += step)
                    for (int j = 0; j < len; j++) {
                        double uu = x[i + j], vv = x[i + j + len];
                        x[i + j] = uu + vv;
                        x[i + j + len] = uu - vv;
                    }
            }

            for (int l = 0; l < 16; l++) {
                double h = x[l];
                if (fabs(h) <= thresh) continue;
                uint16_t bf = QUAD16_MASKS[q] ^ LIN16_MASKS[l];
                for (int b = 0; b < 2; b++) {
                    double lb_est = base + (b == 0 ? h : -h);
                    if (lb_est >= cur_best + cush) continue;
                    uint16_t fm = b ? (uint16_t)(bf ^ 0xFFFFu) : bf;
                    double sc = 0.0;
                    int par = __builtin_popcount((uint32_t)((fm & p1_mask) | ((~fm) & p0_mask))) & 1;
                    double md = 1e300;
                    int kf = 0;
                    for (int k = 0; k < 16; k++) {
                        int fk = (fm >> k) & 1u;
                        sc += fk ? u1[k] : u0[k];
                        if (par) {
                            double dk = fk ? d1[k] : d0[k];
                            if (dk < md) { md = dk; kf = k; }
                        }
                    }
                    double tot = par ? (sc + md) : sc;
                    if (tot < cur_best) {
                        cur_best = tot;
                        thresh = base - cur_best - cush;
                        for (int k = 0; k < 16; k++) {
                            int fk = (fm >> k) & 1u;
                            int idx = fk ? ab1[k] : ab0[k];
                            int want_par = tbl[k][idx].p_best ^ ((par && k == kf) ? 1 : 0);
                            int64_t z0 = want_par ? tbl[k][idx].z0_od : tbl[k][idx].z0_ev;
                            int64_t z1 = want_par ? tbl[k][idx].z1_od : tbl[k][idx].z1_ev;
                            int b0 = idx & 1, b1 = (idx >> 1) & 1;
                            best_pt[2 * k]     = (int32_t)(shift_bit + 2 * b0 + 4 * z0);
                            best_pt[2 * k + 1] = (int32_t)(shift_bit + 2 * b1 + 4 * z1);
                        }
                    }
                }
            }
        }
    }
    *best_d2 = cur_best;
}

int decode_batch_bw32_blk2(
    int N,
    const double *X_all,     /* N x 32 */
    const double *M_blk,     /* 16 x 3 = 48 doubles (a, b, c) */
    double *d2_out,          /* N */
    int32_t *V_out           /* N x 32 (may be NULL) */
) {
    init_bw32_tables();
    for (int n = 0; n < N; n++) {
        const double *x = X_all + (size_t)n * 32;
        double y_od[32];
        for (int i = 0; i < 32; i++) y_od[i] = x[i] - 1.0;
        double best_d2 = 1e300;
        int32_t best_pt[32];
        memset(best_pt, 0, sizeof(best_pt));
        decode_half_bw32_blk2(x, M_blk, 0, &best_d2, best_pt);
        decode_half_bw32_blk2(y_od, M_blk, 1, &best_d2, best_pt);
        /* Recompute exact float64 quadratic form to avoid any tiny drift */
        double exact_d2 = 0.0;
        for (int k = 0; k < 16; k++) {
            double r0 = x[2 * k] - (double)best_pt[2 * k];
            double r1 = x[2 * k + 1] - (double)best_pt[2 * k + 1];
            exact_d2 += M_blk[3 * k] * r0 * r0 + 2.0 * M_blk[3 * k + 1] * r0 * r1 + M_blk[3 * k + 2] * r1 * r1;
        }
        d2_out[n] = exact_d2;
        if (V_out) memcpy(V_out + (size_t)n * 32, best_pt, 32 * sizeof(int32_t));
    }
    return 0;
}
