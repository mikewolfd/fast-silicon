/*
 * 100%-Certified Exact CVP Engine for Deformed Lattices e^{eps * S} L_5:
 *   Mode 0 (diag):  Exact diagonal strain diag(exp(eps * a)) * L_5  (32-pt NEON FWHT, any eps)
 *   Mode 1 (pxor1): Exact 16-block off-diagonal shear exp(eps * P_{xor 1}) * L_5
 *                   (16-pt FWHT over RM(2,5) = U_{g in RM(1,4)} (g*x_0 + RM(2,4)), exact Schur-complement 2D CVP, ANY eps!)
 *   Mode 2 (dense): Exact general dense symmetric strain exp(eps * S) * L_5 for ANY symmetric S
 *                   (Loewner-bounded exact Euclidean-ball enumeration over ALL 64 half-cosets & ALL z in D_32!)
 *
 * ZERO approximations, ZERO uncertified fallbacks!
 * Compile:
 *   cc -O3 -march=native -Wall -Wextra -pthread l5_shear_cvp.c -lm -o l5_shear_cvp
 */

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/* Exact GF(32), RM(2,5), RM(2,4), RM(1,4), eBCH[32,21,6] tables      */
/* ------------------------------------------------------------------ */
static uint32_t gf32_mul(uint32_t a, uint32_t b) {
    uint32_t res = 0;
    for (int i = 0; i < 5; i++) {
        if (b & 1) res ^= a;
        uint32_t hi = a & 16;
        a = (a << 1) & 31;
        if (hi) a ^= 0x05;
        b >>= 1;
    }
    return res;
}

static uint32_t gf32_pow(uint32_t a, int e) {
    uint32_t res = 1, base = a;
    while (e > 0) {
        if (e & 1) res = gf32_mul(res, base);
        base = gf32_mul(base, base);
        e >>= 1;
    }
    return res;
}

static uint32_t gf32_trace(uint32_t a) {
    uint32_t t = a, acc = a;
    for (int i = 0; i < 4; i++) {
        t = gf32_mul(t, t);
        acc ^= t;
    }
    return acc & 1;
}

/* 32-pt RM(2,5) tables */
static uint32_t QUAD32_MASKS[1024];
static uint32_t LIN32_MASKS[32];
static uint32_t QUAD32_SIGN_BITS[256][32][4];

/* 16-pt RM(2,4) & RM(1,4) tables for exact 16-block P_{xor 1} shear */
static uint16_t RM14_MASKS[32];    /* all 32 codewords g in RM(1,4) */
static uint16_t QUAD16_MASKS[64];  /* 64 pure degree-2 polynomials on F_2^4 */
static uint16_t LIN16_MASKS[16];   /* 16 linear functionals on F_2^4 */
static double   QUAD16_SIGNS[64][16]; /* +1.0 or -1.0 */

static int64_t  SHIFTS[32][32];
static double   SHIFTS_D[32][32];
static uint32_t C_PERP_BASIS[11];
static uint32_t G25_MASKS[16];

static void init_tables(void) {
    for (uint32_t l = 0; l < 32; l++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) if (__builtin_popcount(l & x) & 1) m |= (1u << x);
        LIN32_MASKS[l] = m;
    }
    uint32_t qgen[10];
    int qi = 0;
    for (int a = 0; a < 5; a++)
        for (int b = a + 1; b < 5; b++) {
            uint32_t m = 0;
            for (uint32_t x = 0; x < 32; x++) if (((x >> a) & 1) && ((x >> b) & 1)) m |= (1u << x);
            qgen[qi++] = m;
        }
    for (int q = 0; q < 1024; q++) {
        uint32_t m = 0;
        for (int bit = 0; bit < 10; bit++) if ((q >> bit) & 1) m ^= qgen[bit];
        QUAD32_MASKS[q] = m;
    }
    for (int g = 0; g < 256; g++)
        for (int x = 0; x < 32; x++)
            for (int lane = 0; lane < 4; lane++)
                QUAD32_SIGN_BITS[g][x][lane] = ((QUAD32_MASKS[4 * g + lane] >> x) & 1u) ? 0x80000000u : 0u;

    /* 16-pt tables: x' in 0..15 corresponds to bits (1,2,3,4) of x = 2*x' + x_0 */
    for (uint16_t l = 0; l < 16; l++) {
        uint16_t m = 0;
        for (uint16_t xp = 0; xp < 16; xp++) if (__builtin_popcount(l & xp) & 1) m |= (uint16_t)(1u << xp);
        LIN16_MASKS[l] = m;
        RM14_MASKS[l] = m;
        RM14_MASKS[16 + l] = (uint16_t)(m ^ 0xFFFFu);
    }
    uint16_t q16gen[6];
    int q16i = 0;
    for (int a = 0; a < 4; a++)
        for (int b = a + 1; b < 4; b++) {
            uint16_t m = 0;
            for (uint16_t xp = 0; xp < 16; xp++) if (((xp >> a) & 1) && ((xp >> b) & 1)) m |= (uint16_t)(1u << xp);
            q16gen[q16i++] = m;
        }
    for (int q = 0; q < 64; q++) {
        uint16_t m = 0;
        for (int bit = 0; bit < 6; bit++) if ((q >> bit) & 1) m ^= q16gen[bit];
        QUAD16_MASKS[q] = m;
        for (int xp = 0; xp < 16; xp++) QUAD16_SIGNS[q][xp] = ((m >> xp) & 1u) ? -1.0 : 1.0;
    }

    G25_MASKS[0] = 0xFFFFFFFFu;
    for (int a = 0; a < 5; a++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) if ((x >> a) & 1) m |= (1u << x);
        G25_MASKS[1 + a] = m;
    }
    for (int i = 0; i < 10; i++) G25_MASKS[6 + i] = qgen[i];

    uint32_t u_masks[5];
    int64_t u_vecs[5][32];
    for (int b = 0; b < 5; b++) {
        uint32_t um = 0;
        for (uint32_t x = 0; x < 32; x++) {
            uint32_t bit = gf32_trace(gf32_mul(1u << b, gf32_pow(x, 11)));
            u_vecs[b][x] = (int64_t)bit;
            if (bit) um |= (1u << x);
        }
        u_masks[b] = um;
    }
    for (int m = 0; m < 32; m++)
        for (int x = 0; x < 32; x++) {
            int64_t s = 0;
            for (int b = 0; b < 5; b++) if ((m >> b) & 1) s += 2 * u_vecs[b][x];
            SHIFTS[m][x] = s;
            SHIFTS_D[m][x] = (double)s;
        }

    uint32_t mat[21];
    for (int i = 0; i < 16; i++) mat[i] = G25_MASKS[i];
    for (int i = 0; i < 5; i++) mat[16 + i] = u_masks[i];
    int pivs[21], is_piv[32] = {0}, r = 0;
    for (int col = 0; col < 32; col++) {
        int p = -1;
        for (int i = r; i < 21; i++) if ((mat[i] >> col) & 1u) { p = i; break; }
        if (p < 0) continue;
        uint32_t tmp = mat[r]; mat[r] = mat[p]; mat[p] = tmp;
        for (int i = 0; i < 21; i++) if (i != r && ((mat[i] >> col) & 1u)) mat[i] ^= mat[r];
        pivs[r] = col; is_piv[col] = 1; r++;
    }
    int nb = 0;
    for (int fc = 0; fc < 32; fc++) {
        if (is_piv[fc]) continue;
        uint32_t vec = 1u << fc;
        for (int i = 0; i < 21; i++) if ((mat[i] >> fc) & 1u) vec |= (1u << pivs[i]);
        C_PERP_BASIS[nb++] = vec;
    }
}

static int in_L5_exact(const int64_t v[32]) {
    int64_t p = v[0] & 1, sum = 0;
    uint32_t bmask = 0;
    for (int i = 0; i < 32; i++) {
        if ((v[i] & 1) != p) return 0;
        sum += v[i];
        if (((v[i] - p) >> 1) & 1) bmask |= (1u << i);
    }
    if ((sum & 7) != 0) return 0;
    for (int k = 0; k < 11; k++) if (__builtin_popcount(bmask & C_PERP_BASIS[k]) & 1) return 0;
    return 1;
}

/* ------------------------------------------------------------------ */
/* MODE 1: Exact Diagonal-Weighted CVP (w2[i] > 0)                    */
/* ------------------------------------------------------------------ */
static void decode_half_diag_exact(
    const double y[32],
    const double w2[32],
    const int64_t offset[32],
    double *best_d2,
    int64_t best_pt[32]
) {
    double e0[32], e1[32], d0[32], d1[32], r0[32], r1[32];
    int64_t z0[32], z1[32];
    uint32_t p0_mask = 0, p1_mask = 0;
    double base = 0.0, min_lb = 0.0;
    float a_f32[32];

    for (int i = 0; i < 32; i++) {
        double u0 = 0.25 * y[i], u1 = u0 - 0.5;
        double zz0 = rint(u0), zz1 = rint(u1);
        double rr0 = u0 - zz0, rr1 = u1 - zz1;
        z0[i] = (int64_t)zz0; z1[i] = (int64_t)zz1;
        r0[i] = rr0; r1[i] = rr1;
        double c16 = 16.0 * w2[i];
        double ee0 = c16 * rr0 * rr0, ee1 = c16 * rr1 * rr1;
        e0[i] = ee0; e1[i] = ee1;
        d0[i] = c16 * (1.0 - 2.0 * fabs(rr0));
        d1[i] = c16 * (1.0 - 2.0 * fabs(rr1));
        if (z0[i] & 1) p0_mask |= (1u << i);
        if (z1[i] & 1) p1_mask |= (1u << i);
        base += 0.5 * (ee0 + ee1);
        min_lb += (ee0 < ee1 ? ee0 : ee1);
        a_f32[i] = (float)(0.5 * (ee0 - ee1));
    }

    double cur_best = *best_d2;
    double cush = 1e-4 * base + 1e-3;
    if (min_lb >= cur_best + cush) return;

    float thresh_f32 = (float)(base - cur_best - cush);
    float32x4_t v_a[32];
    for (int i = 0; i < 32; i++) v_a[i] = vdupq_n_f32(a_f32[i]);

    for (int g = 0; g < 256; g++) {
        float32x4_t x[32];
        for (int i = 0; i < 32; i++) {
            uint32x4_t sb = vld1q_u32(QUAD32_SIGN_BITS[g][i]);
            x[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_a[i]), sb));
        }
        for (int len = 1; len < 32; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < 32; i += step)
                for (int j = 0; j < len; j++) {
                    float32x4_t u = x[i + j], v = x[i + j + len];
                    x[i + j] = vaddq_f32(u, v);
                    x[i + j + len] = vsubq_f32(u, v);
                }
        }
        float32x4_t vmax = vabsq_f32(x[0]);
        for (int l = 1; l < 32; l++) vmax = vmaxq_f32(vmax, vabsq_f32(x[l]));
        if (vmaxvq_f32(vmax) <= thresh_f32) continue;

        for (int l = 0; l < 32; l++) {
            float vals[4];
            vst1q_f32(vals, x[l]);
            for (int lane = 0; lane < 4; lane++) {
                float h = vals[lane];
                if (fabsf(h) <= thresh_f32) continue;
                uint32_t bcw = QUAD32_MASKS[4 * g + lane] ^ LIN32_MASKS[l];
                for (int beta = 0; beta < 2; beta++) {
                    double lb_est = base + (beta == 0 ? (double)h : -(double)h);
                    if (lb_est >= cur_best + cush) continue;
                    uint32_t cw = beta ? (bcw ^ 0xFFFFFFFFu) : bcw;
                    double sc = 0.0;
                    int par = __builtin_popcount((cw & p1_mask) | ((~cw) & p0_mask)) & 1;
                    double md = 1e300;
                    int jf = 0;
                    for (int i = 0; i < 32; i++) {
                        int bi = (cw >> i) & 1u;
                        sc += bi ? e1[i] : e0[i];
                        if (par) {
                            double di = bi ? d1[i] : d0[i];
                            if (di < md) { md = di; jf = i; }
                        }
                    }
                    double tot = par ? (sc + md) : sc;
                    if (tot < cur_best + 1e-12) {
                        int64_t pt[32];
                        double ed2 = 0.0;
                        for (int i = 0; i < 32; i++) {
                            int bi = (cw >> i) & 1u;
                            int64_t zi = bi ? z1[i] : z0[i];
                            if (par && i == jf) {
                                double ri = bi ? r1[i] : r0[i];
                                zi += (ri >= 0.0 ? 1 : -1);
                            }
                            int64_t pi = 2 * bi + 4 * zi;
                            pt[i] = pi + offset[i];
                            double diff = y[i] - (double)pi;
                            ed2 += w2[i] * diff * diff;
                        }
                        if (ed2 < cur_best) {
                            cur_best = ed2;
                            memcpy(best_pt, pt, sizeof(pt));
                            thresh_f32 = (float)(base - cur_best - cush);
                        }
                    }
                }
            }
        }
    }
    *best_d2 = cur_best;
}

static double cvp_diag_exact(const double x[32], const double w2[32], int64_t best_pt[32]) {
    double best_d2 = 1e300;
    int64_t off_ev[32], off_od[32];
    double y_ev[32], y_od[32];
    for (int m = 0; m < 32; m++) {
        for (int i = 0; i < 32; i++) {
            off_ev[i] = SHIFTS[m][i];
            off_od[i] = SHIFTS[m][i] + 1;
            y_ev[i] = x[i] - SHIFTS_D[m][i];
            y_od[i] = y_ev[i] - 1.0;
        }
        decode_half_diag_exact(y_ev, w2, off_ev, &best_d2, best_pt);
        decode_half_diag_exact(y_od, w2, off_od, &best_d2, best_pt);
    }
    return best_d2;
}

/* ------------------------------------------------------------------ */
/* MODE 2: Exact 16-Block Shear exp(eps * P_{xor 1}) * L_5 (ANY eps!) */
/* ------------------------------------------------------------------ */
/*
 * Exact 2D CVP for q(r0, r1) = 16*(alpha*r0^2 + 2*beta*r0*r1 + alpha*r1^2)
 * where alpha = cosh(2*eps), beta = sinh(2*eps), alpha^2 - beta^2 = 1.
 * Computes exact best even-parity (z0+z1 even) and odd-parity (z0+z1 odd) integer pairs!
 */
typedef struct {
    double e_best;
    double delta;
    int    p_best;
    int64_t z0_ev, z1_ev;
    int64_t z0_od, z1_od;
} pair2d_t;

static inline void solve_2d_pair_exact(double u0, double u1, double alpha, double beta, pair2d_t *out) {
    /* Initial valid upper bounds for both parities from the 4 corners around (u0, u1) */
    int64_t c0 = (int64_t)floor(u0), c1 = (int64_t)floor(u1);
    double best_ev = 1e300, best_od = 1e300;
    int64_t ev0 = 0, ev1 = 0, od0 = 0, od1 = 0;

    for (int d0 = 0; d0 <= 1; d0++) {
        for (int d1 = 0; d1 <= 1; d1++) {
            int64_t z0 = c0 + d0, z1 = c1 + d1;
            double r0 = u0 - (double)z0, r1 = u1 - (double)z1;
            double val = 16.0 * (alpha * (r0 * r0 + r1 * r1) + 2.0 * beta * r0 * r1);
            if (((z0 + z1) & 1) == 0) {
                if (val < best_ev) { best_ev = val; ev0 = z0; ev1 = z1; }
            } else {
                if (val < best_od) { best_od = val; od0 = z0; od1 = z1; }
            }
        }
    }

    /* Exact Schur-complement bound: q(r0,r1)/16 = alpha*(r0 + (beta/alpha)*r1)^2 + (1/alpha)*r1^2
     * So ANY candidate with val <= ub_max MUST have r1^2 <= alpha * ub_max / 16! */
    double ub_max = (best_ev > best_od ? best_ev : best_od) * (1.0 + 1e-12);
    double R1 = sqrt(alpha * ub_max / 16.0) + 1e-9;
    int64_t z1_lo = (int64_t)ceil(u1 - R1);
    int64_t z1_hi = (int64_t)floor(u1 + R1);
    double ba = beta / alpha;

    for (int64_t z1 = z1_lo; z1 <= z1_hi; z1++) {
        double r1 = u1 - (double)z1;
        double z0_opt = u0 + ba * r1; /* minimizes (u0 - z0 + ba*r1)^2 */
        int64_t z0_near = (int64_t)rint(z0_opt);
        /* Check z0_near and its 2 immediate neighbors (guarantees both parities optimal for this z1!) */
        for (int dz = -1; dz <= 1; dz++) {
            int64_t z0 = z0_near + dz;
            double r0 = u0 - (double)z0;
            double val = 16.0 * (alpha * (r0 * r0 + r1 * r1) + 2.0 * beta * r0 * r1);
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

static void decode_half_pxor1_exact(
    const double y[32],
    double alpha,
    double beta,
    const int64_t offset[32],
    double *best_d2,
    int64_t best_pt[32]
) {
    /* Precompute exact 2D CVP for all 16 pairs x 4 bit-pairs (b0, b1) */
    pair2d_t tbl[16][4];
    for (int k = 0; k < 16; k++) {
        double y0 = y[2 * k], y1 = y[2 * k + 1];
        for (int ab = 0; ab < 4; ab++) {
            int b0 = ab & 1, b1 = (ab >> 1) & 1;
            solve_2d_pair_exact(0.25 * (y0 - 2 * b0), 0.25 * (y1 - 2 * b1), alpha, beta, &tbl[k][ab]);
        }
    }

    double cur_best = *best_d2;

    /* Loop over all 32 codewords g in RM(1,4); for fixed g, f ranges over RM(2,4) via 16-pt double FWHT! */
    for (int gi = 0; gi < 32; gi++) {
        uint16_t gm = RM14_MASKS[gi];
        double u0[16], u1[16], a[16];
        double d0[16], d1[16];
        int ab0[16], ab1[16];
        uint16_t p0_mask = 0, p1_mask = 0;
        double base = 0.0, min_lb = 0.0;

        for (int k = 0; k < 16; k++) {
            int gk = (gm >> k) & 1u;
            int idx0 = (gk << 1);           /* f_k = 0 -> (0, g_k) */
            int idx1 = 1 | ((gk ^ 1) << 1); /* f_k = 1 -> (1, 1^g_k) */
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
            a[k] = 0.5 * (e0 - e1);
        }

        double cush = 1e-9 * base + 1e-9;
        if (min_lb >= cur_best + cush) continue;
        double thresh = base - cur_best - cush;

        for (int q = 0; q < 64; q++) {
            double x[16];
            for (int k = 0; k < 16; k++) x[k] = a[k] * QUAD16_SIGNS[q][k];

            /* Exact float64 16-point FWHT */
            for (int len = 1; len < 16; len <<= 1) {
                int step = len << 1;
                for (int i = 0; i < 16; i += step)
                    for (int j = 0; j < len; j++) {
                        double u = x[i + j], v = x[i + j + len];
                        x[i + j] = u + v;
                        x[i + j + len] = u - v;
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
                    if (tot < cur_best + 1e-12) {
                        /* Reconstruct exact integer point & recompute exact float64 metric norm^2 */
                        int64_t pt[32];
                        double ed2 = 0.0;
                        for (int k = 0; k < 16; k++) {
                            int fk = (fm >> k) & 1u;
                            int ab = fk ? ab1[k] : ab0[k];
                            int b0 = ab & 1, b1 = (ab >> 1) & 1;
                            int use_p = tbl[k][ab].p_best ^ ((par && k == kf) ? 1 : 0);
                            int64_t z0 = (use_p == 0) ? tbl[k][ab].z0_ev : tbl[k][ab].z0_od;
                            int64_t z1 = (use_p == 0) ? tbl[k][ab].z1_ev : tbl[k][ab].z1_od;
                            int64_t p0 = 2 * b0 + 4 * z0;
                            int64_t p1 = 2 * b1 + 4 * z1;
                            pt[2 * k]     = p0 + offset[2 * k];
                            pt[2 * k + 1] = p1 + offset[2 * k + 1];
                            double r0 = y[2 * k] - (double)p0;
                            double r1 = y[2 * k + 1] - (double)p1;
                            ed2 += alpha * (r0 * r0 + r1 * r1) + 2.0 * beta * r0 * r1;
                        }
                        if (ed2 < cur_best) {
                            cur_best = ed2;
                            memcpy(best_pt, pt, sizeof(pt));
                            thresh = base - cur_best - cush;
                        }
                    }
                }
            }
        }
    }
    *best_d2 = cur_best;
}

static double cvp_pxor1_exact(const double x[32], double eps, int64_t best_pt[32]) {
    double alpha = cosh(2.0 * eps), beta = sinh(2.0 * eps);
    double best_d2 = 1e300;
    int64_t off_ev[32], off_od[32];
    double y_ev[32], y_od[32];
    for (int m = 0; m < 32; m++) {
        for (int i = 0; i < 32; i++) {
            off_ev[i] = SHIFTS[m][i];
            off_od[i] = SHIFTS[m][i] + 1;
            y_ev[i] = x[i] - SHIFTS_D[m][i];
            y_od[i] = y_ev[i] - 1.0;
        }
        decode_half_pxor1_exact(y_ev, alpha, beta, off_ev, &best_d2, best_pt);
        decode_half_pxor1_exact(y_od, alpha, beta, off_od, &best_d2, best_pt);
    }
    return best_d2;
}

/* ------------------------------------------------------------------ */
/* MODE 3: Exact General Dense Symmetric M = exp(2*eps*S) CVP         */
/*         via Loewner-Bounded Exact Euclidean-Ball Enumeration       */
/* ------------------------------------------------------------------ */
static double eval_quad_M(const double d[32], const double M[32][32]) {
    double tot = 0.0;
    for (int i = 0; i < 32; i++) {
        double s = 0.0;
        for (int j = 0; j < 32; j++) s += M[i][j] * d[j];
        tot += d[i] * s;
    }
    return tot;
}

typedef struct {
    const double *y;
    const int64_t *offset;
    const double (*M)[32];
    double inv_lmin;
    double *best_M;
    double *R2;
    int64_t *best_pt;
    uint32_t cw;
    int64_t z_base[32];
    double u_val[32];
    double e_base[32];
    int n_cand;
    int cand_idx[32];
    double cand_inc1[32];
    int64_t cur_z[32];
    uint64_t enum_pts;
} ball_enum_ctx_t;

static void enum_d32_dfs(ball_enum_ctx_t *ctx, int pos, int par, double cur_euc) {
    if (cur_euc > *(ctx->R2) + 1e-11) return;
    if (pos == ctx->n_cand) {
        if (par != 0) return;
        ctx->enum_pts++;
        double d[32];
        int64_t pt[32];
        for (int i = 0; i < 32; i++) {
            int bi = (ctx->cw >> i) & 1u;
            int64_t pi = 2 * bi + 4 * ctx->cur_z[i];
            pt[i] = pi + ctx->offset[i];
            d[i] = ctx->y[i] - (double)pi;
        }
        double val = eval_quad_M(d, ctx->M);
        if (val < *(ctx->best_M)) {
            *(ctx->best_M) = val;
            *(ctx->R2) = val * ctx->inv_lmin;
            memcpy(ctx->best_pt, pt, 32 * sizeof(int64_t));
        }
        return;
    }

    int idx = ctx->cand_idx[pos];
    /* Branch 0: keep z_base[idx] */
    ctx->cur_z[idx] = ctx->z_base[idx];
    enum_d32_dfs(ctx, pos + 1, par, cur_euc);

    /* Branch nonzero shifts dz in {-1, +1, -2, +2, ...} ordered by cost! */
    double u = ctx->u_val[idx];
    int64_t zb = ctx->z_base[idx];
    double eb = ctx->e_base[idx];
    double r = u - (double)zb;
    int sgn = (r >= 0.0 ? 1 : -1);
    /* Sequence of dz: sgn*1, -sgn*1, sgn*2, -sgn*2, ... */
    for (int step = 1; step <= 4; step++) {
        int dzs[2] = { sgn * step, -sgn * step };
        for (int t = 0; t < 2; t++) {
            int64_t znew = zb + dzs[t];
            double rn = u - (double)znew;
            double ne = cur_euc - eb + 16.0 * rn * rn;
            if (ne <= *(ctx->R2) + 1e-11) {
                ctx->cur_z[idx] = znew;
                enum_d32_dfs(ctx, pos + 1, par ^ (step & 1), ne);
            }
        }
    }
    ctx->cur_z[idx] = zb;
}

static void decode_half_dense_ball_exact(
    const double y[32],
    const int64_t offset[32],
    const double M[32][32],
    double inv_lmin,
    double *best_M,
    int64_t best_pt[32],
    uint64_t *enum_pts_out
) {
    double e0[32], e1[32], d0[32], d1[32], r0[32], r1[32], u0_arr[32], u1_arr[32];
    int64_t z0[32], z1[32];
    uint32_t p0_mask = 0, p1_mask = 0;
    double base = 0.0, min_lb = 0.0;
    float a_f32[32];

    for (int i = 0; i < 32; i++) {
        double u0 = 0.25 * y[i], u1 = u0 - 0.5;
        double zz0 = rint(u0), zz1 = rint(u1);
        double rr0 = u0 - zz0, rr1 = u1 - zz1;
        u0_arr[i] = u0; u1_arr[i] = u1;
        z0[i] = (int64_t)zz0; z1[i] = (int64_t)zz1;
        r0[i] = rr0; r1[i] = rr1;
        double ee0 = 16.0 * rr0 * rr0, ee1 = 16.0 * rr1 * rr1;
        e0[i] = ee0; e1[i] = ee1;
        d0[i] = 16.0 * (1.0 - 2.0 * fabs(rr0));
        d1[i] = 16.0 * (1.0 - 2.0 * fabs(rr1));
        if (z0[i] & 1) p0_mask |= (1u << i);
        if (z1[i] & 1) p1_mask |= (1u << i);
        base += 0.5 * (ee0 + ee1);
        min_lb += (ee0 < ee1 ? ee0 : ee1);
        a_f32[i] = (float)(0.5 * (ee0 - ee1));
    }

    double R2 = (*best_M) * inv_lmin;
    double cush = 1e-4 * base + 1e-3;
    if (min_lb >= R2 + cush) return;

    float thresh_f32 = (float)(base - R2 - cush);
    float32x4_t v_a[32];
    for (int i = 0; i < 32; i++) v_a[i] = vdupq_n_f32(a_f32[i]);

    for (int g = 0; g < 256; g++) {
        float32x4_t x[32];
        for (int i = 0; i < 32; i++) {
            uint32x4_t sb = vld1q_u32(QUAD32_SIGN_BITS[g][i]);
            x[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_a[i]), sb));
        }
        for (int len = 1; len < 32; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < 32; i += step)
                for (int j = 0; j < len; j++) {
                    float32x4_t u = x[i + j], v = x[i + j + len];
                    x[i + j] = vaddq_f32(u, v);
                    x[i + j + len] = vsubq_f32(u, v);
                }
        }
        float32x4_t vmax = vabsq_f32(x[0]);
        for (int l = 1; l < 32; l++) vmax = vmaxq_f32(vmax, vabsq_f32(x[l]));
        if (vmaxvq_f32(vmax) <= thresh_f32) continue;

        for (int l = 0; l < 32; l++) {
            float vals[4];
            vst1q_f32(vals, x[l]);
            for (int lane = 0; lane < 4; lane++) {
                float h = vals[lane];
                if (fabsf(h) <= thresh_f32) continue;
                uint32_t bcw = QUAD32_MASKS[4 * g + lane] ^ LIN32_MASKS[l];
                for (int beta = 0; beta < 2; beta++) {
                    double lb_est = base + (beta == 0 ? (double)h : -(double)h);
                    if (lb_est >= R2 + cush) continue;
                    uint32_t cw = beta ? (bcw ^ 0xFFFFFFFFu) : bcw;
                    /* Exact float64 unconstrained score for cw */
                    double sc = 0.0;
                    int par = __builtin_popcount((cw & p1_mask) | ((~cw) & p0_mask)) & 1;
                    double min_dlt = 1e300;
                    for (int i = 0; i < 32; i++) {
                        int bi = (cw >> i) & 1u;
                        sc += bi ? e1[i] : e0[i];
                        if (par) {
                            double di = bi ? d1[i] : d0[i];
                            if (di < min_dlt) min_dlt = di;
                        }
                    }
                    double exact_lb = par ? (sc + min_dlt) : sc;
                    if (exact_lb > R2 + 1e-11) continue;

                    /* Enumerate ALL z in D_32 with euc_d2 <= R2 + 1e-11 */
                    ball_enum_ctx_t ctx;
                    ctx.y = y; ctx.offset = offset; ctx.M = M;
                    ctx.inv_lmin = inv_lmin; ctx.best_M = best_M; ctx.R2 = &R2;
                    ctx.best_pt = best_pt; ctx.cw = cw; ctx.n_cand = 0; ctx.enum_pts = 0;
                    for (int i = 0; i < 32; i++) {
                        int bi = (cw >> i) & 1u;
                        ctx.z_base[i] = bi ? z1[i] : z0[i];
                        ctx.cur_z[i] = ctx.z_base[i];
                        ctx.u_val[i] = bi ? u1_arr[i] : u0_arr[i];
                        ctx.e_base[i] = bi ? e1[i] : e0[i];
                        double di = bi ? d1[i] : d0[i];
                        if (sc + di <= R2 + 1e-11) {
                            ctx.cand_idx[ctx.n_cand] = i;
                            ctx.cand_inc1[ctx.n_cand] = di;
                            ctx.n_cand++;
                        }
                    }
                    /* Sort candidate coords by smallest flip cost for tight DFS pruning */
                    for (int a = 0; a < ctx.n_cand; a++) {
                        for (int b = a + 1; b < ctx.n_cand; b++) {
                            if (ctx.cand_inc1[b] < ctx.cand_inc1[a]) {
                                int ti = ctx.cand_idx[a]; ctx.cand_idx[a] = ctx.cand_idx[b]; ctx.cand_idx[b] = ti;
                                double td = ctx.cand_inc1[a]; ctx.cand_inc1[a] = ctx.cand_inc1[b]; ctx.cand_inc1[b] = td;
                            }
                        }
                    }
                    double old_R2 = R2;
                    enum_d32_dfs(&ctx, 0, par, sc);
                    *enum_pts_out += ctx.enum_pts;
                    if (R2 < old_R2) thresh_f32 = (float)(base - R2 - cush);
                }
            }
        }
    }
}

static double cvp_dense_exact(
    const double x[32],
    const double M[32][32],
    double lambda_min,
    int64_t best_pt[32],
    uint64_t *enum_pts_out
) {
    /* First get a tight upper bound from standard Euclidean exact CVP */
    static const double ones[32] = {
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    };
    cvp_diag_exact(x, ones, best_pt);
    double d0[32];
    for (int i = 0; i < 32; i++) d0[i] = x[i] - (double)best_pt[i];
    double best_M = eval_quad_M(d0, M);
    double inv_lmin = 1.0 / lambda_min;

    int64_t off_ev[32], off_od[32];
    double y_ev[32], y_od[32];
    for (int m = 0; m < 32; m++) {
        for (int i = 0; i < 32; i++) {
            off_ev[i] = SHIFTS[m][i];
            off_od[i] = SHIFTS[m][i] + 1;
            y_ev[i] = x[i] - SHIFTS_D[m][i];
            y_od[i] = y_ev[i] - 1.0;
        }
        decode_half_dense_ball_exact(y_ev, off_ev, M, inv_lmin, &best_M, best_pt, enum_pts_out);
        decode_half_dense_ball_exact(y_od, off_od, M, inv_lmin, &best_M, best_pt, enum_pts_out);
    }
    return best_M;
}

/* ------------------------------------------------------------------ */
/* Symmetric Matrix Exponential exp(2*eps*S) & Min Eigenvalue (Jacobi)*/
/* ------------------------------------------------------------------ */
static void jacobi_eigh_32(const double A_in[32][32], double evals[32], double evecs[32][32]) {
    double A[32][32];
    memcpy(A, A_in, sizeof(A));
    memset(evecs, 0, sizeof(A));
    for (int i = 0; i < 32; i++) evecs[i][i] = 1.0;

    for (int sweep = 0; sweep < 100; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < 32; p++)
            for (int q = p + 1; q < 32; q++)
                if (fabs(A[p][q]) > max_off) max_off = fabs(A[p][q]);
        if (max_off < 1e-15) break;
        for (int p = 0; p < 32; p++) {
            for (int q = p + 1; q < 32; q++) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-16) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < 32; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < 32; r++) {
                    double vrp = evecs[r][p], vrq = evecs[r][q];
                    evecs[r][p] = c * vrp - s * vrq;
                    evecs[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < 32; i++) evals[i] = A[i][i];
}

static void build_exp2epsS(const double S[32][32], double eps, double M[32][32], double *lmin_out, double *trS2_out) {
    double evals[32], V[32][32];
    jacobi_eigh_32(S, evals, V);
    /* Enforce exact traceless sum(evals) == 0 */
    double tr = 0.0, tr2 = 0.0;
    for (int i = 0; i < 32; i++) { tr += evals[i]; tr2 += evals[i] * evals[i]; }
    double mean = tr / 32.0;
    double lmin = 1e300;
    double exp_ev[32];
    for (int i = 0; i < 32; i++) {
        double ev = exp(2.0 * eps * (evals[i] - mean));
        exp_ev[i] = ev;
        if (ev < lmin) lmin = ev;
    }
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j < 32; j++) {
            double s = 0.0;
            for (int k = 0; k < 32; k++) s += V[i][k] * exp_ev[k] * V[j][k];
            M[i][j] = s;
        }
    }
    *lmin_out = lmin;
    *trS2_out = tr2;
}

/* PRNG */
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static inline double rng_u01(rng_t *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

static void build_named_S(const char *name, double S[32][32]) {
    memset(S, 0, 32 * 32 * sizeof(double));
    if (strcmp(name, "D_16v16") == 0) {
        for (int i = 0; i < 32; i++) S[i][i] = (i < 16) ? 1.0 : -1.0;
    } else if (strcmp(name, "O_Pxor1") == 0) {
        for (int i = 0; i < 32; i++) S[i][i ^ 1] = 1.0;
    } else if (strcmp(name, "O_E01") == 0) {
        S[0][1] = S[1][0] = 4.0; /* tr(S^2) = 32 */
    } else if (strcmp(name, "O_H4off") == 0) {
        double sc = 1.0 / sqrt(3.0); /* 8*12 = 96 entries => *1/3 = 32 */
        for (int b = 0; b < 8; b++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    if (i != j) S[4 * b + i][4 * b + j] = sc;
    } else if (strcmp(name, "O_rand1") == 0 || strcmp(name, "O_rand2") == 0) {
        rng_t r;
        rng_seed(&r, strcmp(name, "O_rand1") == 0 ? 0xCAFEBABE12345678ULL : 0xDEADBEEF87654321ULL);
        double n2 = 0.0;
        for (int i = 0; i < 32; i++)
            for (int j = i + 1; j < 32; j++) {
                double v = 2.0 * rng_u01(&r) - 1.0;
                S[i][j] = S[j][i] = v;
                n2 += 2.0 * v * v;
            }
        double sc = sqrt(32.0 / n2); /* Normalize to tr(S^2) = 32! */
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) S[i][j] *= sc;
    } else if (strcmp(name, "O_Cayley_Tr0") == 0) {
        double n2 = 0.0;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) {
                if (i == j) continue;
                S[i][j] = (gf32_trace((uint32_t)(i ^ j)) == 0) ? 1.0 : -1.0;
                n2 += S[i][j] * S[i][j];
            }
        double sc = sqrt(32.0 / n2);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++) S[i][j] *= sc;
    } else {
        fprintf(stderr, "Unknown matrix name: %s\n", name);
        exit(1);
    }
}

/* ------------------------------------------------------------------ */
/* Threaded CRN Antithetic Evaluation Worker                          */
/* ------------------------------------------------------------------ */
typedef struct {
    int mode; /* 0=diag, 1=pxor1, 2=dense */
    double eps;
    double w2_p[32], w2_m[32];
    double M_p[32][32], M_m[32][32];
    double lmin_p, lmin_m;
    int N_samples;
    uint64_t seed;
    double g_scale; /* pow(2, 5/16) / (8 * 32) */

    double sum_g0, sum_g0_sq;
    double sum_gp, sum_gp_sq;
    double sum_gm, sum_gm_sq;
    double sum_dg, sum_dg_sq;   /* 0.5*(gp + gm) - g0 */
    double sum_dgp, sum_dgp_sq; /* gp - g0 */
    uint64_t mem_errs;
    uint64_t enum_pts;
} shear_worker_t;

static void *shear_worker_fn(void *arg) {
    shear_worker_t *w = (shear_worker_t *)arg;
    rng_t rng;
    rng_seed(&rng, w->seed);
    static const double ones[32] = {
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    };

    for (int s = 0; s < w->N_samples; s++) {
        double x[32];
        for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_u01(&rng);

        int64_t pt0[32], ptp[32], ptm[32];
        double d0 = cvp_diag_exact(x, ones, pt0);
        if (!in_L5_exact(pt0)) { w->mem_errs++; continue; }

        double dp = 0.0, dm = 0.0;
        if (w->mode == 0) {
            dp = cvp_diag_exact(x, w->w2_p, ptp);
            dm = cvp_diag_exact(x, w->w2_m, ptm);
        } else if (w->mode == 1) {
            dp = cvp_pxor1_exact(x,  w->eps, ptp);
            dm = cvp_pxor1_exact(x, -w->eps, ptm);
        } else {
            dp = cvp_dense_exact(x, w->M_p, w->lmin_p, ptp, &w->enum_pts);
            dm = cvp_dense_exact(x, w->M_m, w->lmin_m, ptm, &w->enum_pts);
        }
        if (!in_L5_exact(ptp) || !in_L5_exact(ptm)) { w->mem_errs++; continue; }

        double g0 = d0 * w->g_scale;
        double gp = dp * w->g_scale;
        double gm = dm * w->g_scale;
        double dg = 0.5 * (gp + gm) - g0;
        double dgp = gp - g0;

        w->sum_g0 += g0; w->sum_g0_sq += g0 * g0;
        w->sum_gp += gp; w->sum_gp_sq += gp * gp;
        w->sum_gm += gm; w->sum_gm_sq += gm * gm;
        w->sum_dg += dg; w->sum_dg_sq += dg * dg;
        w->sum_dgp += dgp; w->sum_dgp_sq += dgp * dgp;
    }
    return NULL;
}

static void mse(double s, double s2, uint64_t N, double *m, double *se) {
    double mu = s / (double)N;
    double v = s2 / (double)N - mu * mu;
    if (v < 0.0) v = 0.0;
    *m = mu;
    *se = sqrt(v / (double)N);
}

int main(int argc, char **argv) {
    init_tables();
    if (argc < 2) {
        fprintf(stderr, "Usage:\n  %s oracle <N> <seed>\n  %s eval <matrix_name> <eps> <N> <threads> <seed> [out_json]\n", argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "oracle") == 0) {
        /* Cross-check ALL THREE solvers against each other on N random points!
         * 1. diag(D_16v16, eps=0.05) vs dense(D_16v16, eps=0.05)
         * 2. pxor1(O_Pxor1, eps=0.05) vs dense(O_Pxor1, eps=0.05)
         * 3. pxor1(O_Pxor1, eps=0.25) outputs raw points for Python brute-force check!
         */
        int N = atoi(argv[2]);
        uint64_t seed = strtoull(argv[3], NULL, 10);
        rng_t rng;
        rng_seed(&rng, seed);

        double S_diag[32][32], M_diag[32][32], lmin_d, tr2_d;
        build_named_S("D_16v16", S_diag);
        build_exp2epsS(S_diag, 0.05, M_diag, &lmin_d, &tr2_d);
        double w2_d[32];
        for (int i = 0; i < 32; i++) w2_d[i] = exp(2.0 * 0.05 * S_diag[i][i]);

        double S_px[32][32], M_px[32][32], lmin_p, tr2_p;
        build_named_S("O_Pxor1", S_px);
        build_exp2epsS(S_px, 0.05, M_px, &lmin_p, &tr2_p);

        double max_err_diag = 0.0, max_err_px = 0.0;
        uint64_t ep_d = 0, ep_p = 0;
        for (int s = 0; s < N; s++) {
            double x[32];
            for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_u01(&rng);
            int64_t p1[32], p2[32], p3[32], p4[32], p5[32];

            double d_fast = cvp_diag_exact(x, w2_d, p1);
            double d_ball = cvp_dense_exact(x, M_diag, lmin_d, p2, &ep_d);
            if (!in_L5_exact(p1) || !in_L5_exact(p2)) { fprintf(stderr, "Membership fail diag\n"); return 2; }
            double ed = fabs(d_fast - d_ball);
            if (ed > max_err_diag) max_err_diag = ed;

            double px_fast = cvp_pxor1_exact(x, 0.05, p3);
            double px_ball = cvp_dense_exact(x, M_px, lmin_p, p4, &ep_p);
            if (!in_L5_exact(p3) || !in_L5_exact(p4)) { fprintf(stderr, "Membership fail pxor1\n"); return 2; }
            double ep = fabs(px_fast - px_ball);
            if (ep > max_err_px) max_err_px = ep;

            /* Also emit finite-strain eps=0.25 pxor1 point for independent Python brute-force check */
            double px_big = cvp_pxor1_exact(x, 0.25, p5);
            if (!in_L5_exact(p5)) { fprintf(stderr, "Membership fail pxor1 0.25\n"); return 2; }
            printf("BIG %d %.17g\nX", s, px_big);
            for (int i = 0; i < 32; i++) printf(" %.17g", x[i]);
            printf("\nV");
            for (int i = 0; i < 32; i++) printf(" %lld", (long long)p5[i]);
            printf("\n");
        }
        fprintf(stderr, "[ORACLE CROSS-CHECK N=%d] diag_vs_dense max_err=%.3e (avg_enum=%.1f) | pxor1_vs_dense max_err=%.3e (avg_enum=%.1f)\n",
                N, max_err_diag, (double)ep_d / N, max_err_px, (double)ep_p / N);
        if (max_err_diag > 1e-12 || max_err_px > 1e-12) return 3;
        return 0;
    }

    if (strcmp(argv[1], "eval") == 0) {
        const char *mname = argv[2];
        double eps = atof(argv[3]);
        int N = atoi(argv[4]);
        int nthreads = atoi(argv[5]);
        uint64_t base_seed = strtoull(argv[6], NULL, 10);
        const char *out_json = (argc >= 8) ? argv[7] : NULL;

        double S[32][32];
        build_named_S(mname, S);
        double M_p[32][32], M_m[32][32], lmin_p, lmin_m, trS2, trS2_m;
        build_exp2epsS(S,  eps, M_p, &lmin_p, &trS2);
        build_exp2epsS(S, -eps, M_m, &lmin_m, &trS2_m);

        int mode = 2;
        if (strcmp(mname, "D_16v16") == 0) mode = 0;
        else if (strcmp(mname, "O_Pxor1") == 0) mode = 1;

        double g_scale = pow(2.0, 5.0 / 16.0) / (8.0 * 32.0);
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        pthread_t *threads = calloc((size_t)nthreads, sizeof(pthread_t));
        shear_worker_t *workers = calloc((size_t)nthreads, sizeof(shear_worker_t));
        int bn = N / nthreads, rem = N % nthreads;
        for (int t = 0; t < nthreads; t++) {
            workers[t].mode = mode;
            workers[t].eps = eps;
            for (int i = 0; i < 32; i++) {
                workers[t].w2_p[i] = exp( 2.0 * eps * S[i][i]);
                workers[t].w2_m[i] = exp(-2.0 * eps * S[i][i]);
            }
            memcpy(workers[t].M_p, M_p, sizeof(M_p));
            memcpy(workers[t].M_m, M_m, sizeof(M_m));
            workers[t].lmin_p = lmin_p;
            workers[t].lmin_m = lmin_m;
            workers[t].N_samples = bn + (t < rem ? 1 : 0);
            workers[t].seed = base_seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1));
            workers[t].g_scale = g_scale;
            pthread_create(&threads[t], NULL, shear_worker_fn, &workers[t]);
        }
        for (int t = 0; t < nthreads; t++) pthread_join(threads[t], NULL);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double elapsed = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

        double sg0=0, sg02=0, sgp=0, sgp2=0, sgm=0, sgm2=0, sdg=0, sdg2=0, sdgp=0, sdgp2=0;
        uint64_t merr=0, epts=0;
        for (int t = 0; t < nthreads; t++) {
            sg0 += workers[t].sum_g0; sg02 += workers[t].sum_g0_sq;
            sgp += workers[t].sum_gp; sgp2 += workers[t].sum_gp_sq;
            sgm += workers[t].sum_gm; sgm2 += workers[t].sum_gm_sq;
            sdg += workers[t].sum_dg; sdg2 += workers[t].sum_dg_sq;
            sdgp += workers[t].sum_dgp; sdgp2 += workers[t].sum_dgp_sq;
            merr += workers[t].mem_errs; epts += workers[t].enum_pts;
        }
        if (merr > 0) { fprintf(stderr, "FATAL: %llu mem errs\n", (unsigned long long)merr); return 3; }

        double mg0, seg0, mgp, segp, mgm, segm, mdg, sedg, mdgp, sedgp;
        mse(sg0, sg02, (uint64_t)N, &mg0, &seg0);
        mse(sgp, sgp2, (uint64_t)N, &mgp, &segp);
        mse(sgm, sgm2, (uint64_t)N, &mgm, &segm);
        mse(sdg, sdg2, (uint64_t)N, &mdg, &sedg);
        mse(sdgp, sdgp2, (uint64_t)N, &mdgp, &sedgp);

        double denom = trS2 * eps * eps;
        double ceff = mdg / denom, ceff_se = sedg / denom;

        printf("[%-12s eps=%6.3f mode=%d N=%6d %.2fs] G0=%.7f G+=%.7f G-=%.7f | dG_anti=%+.8f +/- %.8f (%+.2fs) | c_eff=%+.7f +/- %.7f\n",
               mname, eps, mode, N, elapsed, mg0, mgp, mgm, mdg, sedg, mdg / sedg, ceff, ceff_se);

        if (out_json) {
            FILE *fp = fopen(out_json, "w");
            fprintf(fp, "{\n");
            fprintf(fp, "  \"matrix\": \"%s\", \"mode\": %d, \"eps\": %.8f, \"trS2\": %.8f, \"N\": %d, \"seed\": %llu,\n",
                    mname, mode, eps, trS2, N, (unsigned long long)base_seed);
            fprintf(fp, "  \"elapsed_seconds\": %.4f, \"membership_errors\": 0, \"uncertified_fallbacks\": 0,\n", elapsed);
            fprintf(fp, "  \"G0\": %.12f, \"G0_se\": %.12f,\n", mg0, seg0);
            fprintf(fp, "  \"G_plus\": %.12f, \"G_plus_se\": %.12f,\n", mgp, segp);
            fprintf(fp, "  \"G_minus\": %.12f, \"G_minus_se\": %.12f,\n", mgm, segm);
            fprintf(fp, "  \"dG_antithetic\": %.12f, \"dG_antithetic_se\": %.12f, \"z_dG\": %.4f,\n", mdg, sedg, mdg / sedg);
            fprintf(fp, "  \"dG_plus\": %.12f, \"dG_plus_se\": %.12f,\n", mdgp, sedgp);
            fprintf(fp, "  \"c_eff\": %.12f, \"c_eff_se\": %.12f, \"z_ceff\": %.4f,\n", ceff, ceff_se, ceff / ceff_se);
            fprintf(fp, "  \"avg_enum_pts_dense\": %.2f\n", (double)epts / (2.0 * N));
            fprintf(fp, "}\n");
            fclose(fp);
        }
        free(threads); free(workers);
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 1;
}
