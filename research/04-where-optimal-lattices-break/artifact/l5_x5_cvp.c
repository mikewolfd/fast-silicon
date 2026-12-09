/*
 * 100%-Certified Exact CVP & Paired CRN Ray-Marching Engine comparing:
 *   - Narrow-sense x^5 sister lattice:
 *       L_5^(x^5) = sqrt(8)*Lambda_{B+}(eBCH_ns[32,11,12])^*
 *                 = L_0 + sum_{j=1}^5 Z * (2 v_j),  v_j(x) = Tr(t^{j-1} x^7)
 *   - Paper 04's Gold-x^3 lattice:
 *       L_5       = sqrt(8)*Lambda_{B+}(eBCH[32,21,6]^perp)^*
 *                 = L_0 + sum_{j=1}^5 Z * (2 u_j),  u_j(x) = Tr(t^{j-1} x^{11})
 *   - Baseline Barnes-Wall lattice:
 *       L_0       = sqrt(8)*BW_32 = Lambda_{B+}(RM(2,5))
 *
 * Architecture: 4-way parallel NEON float32 32-point FWHT over all 1,024 quadratic
 * cosets of RM(1,5) in RM(2,5) with conservative dynamic upper-bound pruning
 * (CUSH = 1e-4 * base + 1e-3), followed by 100%-EXACT float64 evaluation and exact
 * D_32 parity correction for EVERY candidate passing the lower bound.
 * ZERO approximations, ZERO uncertified fallbacks, Welford/Chan exact online variance!
 *
 * Compile:
 *   cc -O3 -march=native -pthread l5_x5_cvp.c -lm -o l5_x5_cvp
 */

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAT_BW32 0
#define LAT_GOLD 1
#define LAT_X5   2

/* Zador upper bound at n = 32: (1/(32*pi)) * (16!)^{1/16} * Gamma(17/16) */
static const double G_ZADOR_32 = 0.06545243179499843;

/* ------------------------------------------------------------------ */
/* Exact GF(32) = F_2[t]/(t^5 + t^2 + 1), RM(2,5), Gold-x^3 & NS-x^5  */
/* ------------------------------------------------------------------ */
static uint32_t gf32_mul(uint32_t a, uint32_t b) {
    uint32_t res = 0;
    for (int i = 0; i < 5; i++) {
        if (b & 1u) res ^= a;
        uint32_t hi = a & 16u;
        a = (a << 1) & 31u;
        if (hi) a ^= 0x05u; /* t^5 = t^2 + 1 */
        b >>= 1;
    }
    return res;
}

static uint32_t gf32_pow(uint32_t a, int e) {
    uint32_t res = 1u, base = a;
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
    return acc & 1u;
}

static int gf2_rref(uint32_t *mat, int nrows) {
    int r = 0;
    for (int col = 0; col < 32 && r < nrows; col++) {
        int p = -1;
        for (int i = r; i < nrows; i++) {
            if ((mat[i] >> col) & 1u) { p = i; break; }
        }
        if (p < 0) continue;
        uint32_t tmp = mat[r]; mat[r] = mat[p]; mat[p] = tmp;
        for (int i = 0; i < nrows; i++) {
            if (i != r && ((mat[i] >> col) & 1u)) mat[i] ^= mat[r];
        }
        r++;
    }
    return r;
}

/* Global precomputed tables */
static uint32_t QUAD_MASKS[1024];
static uint32_t LIN_MASKS[32];
static uint32_t QUAD_SIGN_BITS[256][32][4];
static int64_t  SHIFTS_GOLD[32][32];
static double   SHIFTS_GOLD_D[32][32];
static int64_t  SHIFTS_X5[32][32];
static double   SHIFTS_X5_D[32][32];
static uint32_t C_GOLD_PERP_BASIS[11]; /* Primary def: span{1, Tr(ax), Tr(bx^3)} */
static uint32_t C_NS_PERP_BASIS[11];   /* Primary def: span{1, Tr(ax), Tr(bx^5)} */
static uint32_t G25_MASKS[16];

static void init_tables(void) {
    /* 1. Linear masks */
    for (uint32_t l = 0; l < 32; l++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) {
            if (__builtin_popcount(l & x) & 1) m |= (1u << x);
        }
        LIN_MASKS[l] = m;
    }

    /* 2. Quadratic generators: 10 pairs (a, b) with 0 <= a < b < 5 */
    uint32_t qgen[10];
    int qidx = 0;
    for (int a = 0; a < 5; a++) {
        for (int b = a + 1; b < 5; b++) {
            uint32_t m = 0;
            for (uint32_t x = 0; x < 32; x++) {
                if (((x >> a) & 1u) && ((x >> b) & 1u)) m |= (1u << x);
            }
            qgen[qidx++] = m;
        }
    }
    for (int q = 0; q < 1024; q++) {
        uint32_t m = 0;
        for (int bit = 0; bit < 10; bit++) {
            if ((q >> bit) & 1) m ^= qgen[bit];
        }
        QUAD_MASKS[q] = m;
    }
    for (int g = 0; g < 256; g++) {
        for (int x = 0; x < 32; x++) {
            for (int lane = 0; lane < 4; lane++) {
                uint32_t bit = (QUAD_MASKS[4 * g + lane] >> x) & 1u;
                QUAD_SIGN_BITS[g][x][lane] = bit ? 0x80000000u : 0x00000000u;
            }
        }
    }

    /* 3. RM(2,5) generator masks (1 + 5 + 10 = 16) */
    G25_MASKS[0] = 0xFFFFFFFFu;
    for (int a = 0; a < 5; a++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) if ((x >> a) & 1u) m |= (1u << x);
        G25_MASKS[1 + a] = m;
    }
    for (int i = 0; i < 10; i++) G25_MASKS[6 + i] = qgen[i];

    /* 4. Coset shift generators:
     *    Gold-x^3: u_b(x) = Tr(t^b * x^{11})
     *    NS-x^5:   v_b(x) = Tr(t^b * x^7) */
    uint32_t u11_masks[5], v7_masks[5];
    int64_t u11_vecs[5][32], v7_vecs[5][32];
    for (int b = 0; b < 5; b++) {
        uint32_t um = 0, vm = 0;
        for (uint32_t x = 0; x < 32; x++) {
            uint32_t bu = gf32_trace(gf32_mul(1u << b, gf32_pow(x, 11)));
            uint32_t bv = gf32_trace(gf32_mul(1u << b, gf32_pow(x, 7)));
            u11_vecs[b][x] = (int64_t)bu;
            v7_vecs[b][x]  = (int64_t)bv;
            if (bu) um |= (1u << x);
            if (bv) vm |= (1u << x);
        }
        u11_masks[b] = um;
        v7_masks[b]  = vm;
    }
    for (int m = 0; m < 32; m++) {
        for (int x = 0; x < 32; x++) {
            int64_t sg = 0, sx = 0;
            for (int b = 0; b < 5; b++) {
                if ((m >> b) & 1) {
                    sg += 2 * u11_vecs[b][x];
                    sx += 2 * v7_vecs[b][x];
                }
            }
            SHIFTS_GOLD[m][x]   = sg;
            SHIFTS_GOLD_D[m][x] = (double)sg;
            SHIFTS_X5[m][x]     = sx;
            SHIFTS_X5_D[m][x]   = (double)sx;
        }
    }

    /* 5. Independent PRIMARY definitions of C_gold^perp and C_ns^perp:
     *    C_gold^perp = span{1, Tr(ax), Tr(bx^3)}
     *    C_ns^perp   = span{1, Tr(ax), Tr(bx^5)} */
    uint32_t g_mat[11], n_mat[11];
    g_mat[0] = 0xFFFFFFFFu;
    n_mat[0] = 0xFFFFFFFFu;
    for (int b = 0; b < 5; b++) {
        uint32_t ml = 0, m3 = 0, m5 = 0;
        for (uint32_t x = 0; x < 32; x++) {
            if (gf32_trace(gf32_mul(1u << b, x))) ml |= (1u << x);
            if (gf32_trace(gf32_mul(1u << b, gf32_pow(x, 3)))) m3 |= (1u << x);
            if (gf32_trace(gf32_mul(1u << b, gf32_pow(x, 5)))) m5 |= (1u << x);
        }
        g_mat[1 + b] = ml; g_mat[6 + b] = m3;
        n_mat[1 + b] = ml; n_mat[6 + b] = m5;
    }
    if (gf2_rref(g_mat, 11) != 11) { fprintf(stderr, "FATAL: rank(C_gold^perp) != 11\n"); exit(1); }
    if (gf2_rref(n_mat, 11) != 11) { fprintf(stderr, "FATAL: rank(C_ns^perp) != 11\n"); exit(1); }
    int differ = 0;
    for (int k = 0; k < 11; k++) {
        C_GOLD_PERP_BASIS[k] = g_mat[k];
        C_NS_PERP_BASIS[k]   = n_mat[k];
        if (g_mat[k] != n_mat[k]) differ = 1;
    }
    if (!differ) { fprintf(stderr, "FATAL: C_ns^perp == C_gold^perp!\n"); exit(1); }

    /* Cross-verify exact orthogonality between shift generators and primary parity-check bases! */
    for (int k = 0; k < 11; k++) {
        for (int i = 0; i < 16; i++) {
            if (__builtin_popcount(C_GOLD_PERP_BASIS[k] & G25_MASKS[i]) & 1) {
                fprintf(stderr, "FATAL: C_gold^perp not orthogonal to RM(2,5)!\n"); exit(1);
            }
            if (__builtin_popcount(C_NS_PERP_BASIS[k] & G25_MASKS[i]) & 1) {
                fprintf(stderr, "FATAL: C_ns^perp not orthogonal to RM(2,5)!\n"); exit(1);
            }
        }
        for (int b = 0; b < 5; b++) {
            if (__builtin_popcount(C_GOLD_PERP_BASIS[k] & u11_masks[b]) & 1) {
                fprintf(stderr, "FATAL: C_gold^perp not orthogonal to u11!\n"); exit(1);
            }
            if (__builtin_popcount(C_NS_PERP_BASIS[k] & v7_masks[b]) & 1) {
                fprintf(stderr, "FATAL: C_ns^perp not orthogonal to v7!\n"); exit(1);
            }
        }
    }
}

static int in_L_exact(const int64_t v[32], int lat_id) {
    int64_t p = v[0] & 1;
    int64_t sum = 0;
    uint32_t bmask = 0;
    for (int i = 0; i < 32; i++) {
        if ((v[i] & 1) != p) return 0;
        sum += v[i];
        int64_t w = v[i] - p;
        if ((w >> 1) & 1) bmask |= (1u << i);
    }
    if ((sum & 7) != 0) return 0;
    if (lat_id == LAT_X5) {
        for (int k = 0; k < 11; k++) {
            if (__builtin_popcount(bmask & C_NS_PERP_BASIS[k]) & 1) return 0;
        }
    } else if (lat_id == LAT_GOLD) {
        for (int k = 0; k < 11; k++) {
            if (__builtin_popcount(bmask & C_GOLD_PERP_BASIS[k]) & 1) return 0;
        }
    } else {
        for (int k = 0; k < 16; k++) {
            if (__builtin_popcount(bmask & G25_MASKS[k]) & 1) return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Exact 4-way NEON FWHT Decoder for 2*RM(2,5) + 4*D_32               */
/* ------------------------------------------------------------------ */
typedef struct {
    int m;
    int odd;
    double y[32];
    int64_t offset[32];
    double e0[32], e1[32], d0[32], d1[32], r0[32], r1[32];
    int64_t z0[32], z1[32];
    uint32_t p0_mask, p1_mask;
    double base, min_lb, cush;
    float a_f32[32];
} half_coset_prep_t;

static void prep_half_coset(
    half_coset_prep_t *hc,
    const double x[32],
    const int64_t shift[32],
    const double shift_d[32],
    int m,
    int odd
) {
    hc->m = m;
    hc->odd = odd;
    uint32_t p0_mask = 0, p1_mask = 0;
    double base = 0.0, min_lb = 0.0;
    double odd_d = (double)odd;

    for (int i = 0; i < 32; i++) {
        hc->offset[i] = shift[i] + odd;
        double yi = x[i] - shift_d[i] - odd_d;
        hc->y[i] = yi;
        double u0 = 0.25 * yi;
        double u1 = u0 - 0.5;
        double zz0 = rint(u0);
        double zz1 = rint(u1);
        double rr0 = u0 - zz0;
        double rr1 = u1 - zz1;
        hc->z0[i] = (int64_t)zz0;
        hc->z1[i] = (int64_t)zz1;
        hc->r0[i] = rr0;
        hc->r1[i] = rr1;
        double ee0 = 16.0 * rr0 * rr0;
        double ee1 = 16.0 * rr1 * rr1;
        hc->e0[i] = ee0;
        hc->e1[i] = ee1;
        hc->d0[i] = 16.0 * (1.0 - 2.0 * fabs(rr0));
        hc->d1[i] = 16.0 * (1.0 - 2.0 * fabs(rr1));
        if (hc->z0[i] & 1) p0_mask |= (1u << i);
        if (hc->z1[i] & 1) p1_mask |= (1u << i);
        base += 0.5 * (ee0 + ee1);
        min_lb += (ee0 < ee1 ? ee0 : ee1);
        hc->a_f32[i] = (float)(0.5 * (ee0 - ee1));
    }
    hc->p0_mask = p0_mask;
    hc->p1_mask = p1_mask;
    hc->base = base;
    hc->min_lb = min_lb;
    /* Conservative float32 FWHT error cushion (worst-case 5-stage error < 4e-5 << 1e-3 <= cush) */
    hc->cush = 1e-4 * base + 1e-3;
}

static inline void check_exact_cw(
    const half_coset_prep_t *hc,
    uint32_t cw,
    double *cur_best,
    int64_t best_pt[32],
    int forbid_zero,
    int *improved
) {
    double sc = 0.0;
    uint32_t pmask = (cw & hc->p1_mask) | ((~cw) & hc->p0_mask);
    int par = __builtin_popcount(pmask) & 1;
    double min_dlt = 1e300;
    int jf = 0;
    for (int i = 0; i < 32; i++) {
        int bi = (cw >> i) & 1u;
        sc += bi ? hc->e1[i] : hc->e0[i];
        if (par) {
            double di = bi ? hc->d1[i] : hc->d0[i];
            if (di < min_dlt) { min_dlt = di; jf = i; }
        }
    }
    double tot = par ? (sc + min_dlt) : sc;
    if (tot >= *cur_best + 1e-12) return;

    int64_t pt[32];
    int is_zero = 1;
    double exact_d2 = 0.0;
    for (int i = 0; i < 32; i++) {
        int bi = (cw >> i) & 1u;
        int64_t zi = bi ? hc->z1[i] : hc->z0[i];
        if (par && i == jf) {
            double ri = bi ? hc->r1[i] : hc->r0[i];
            zi += (ri >= 0.0 ? 1 : -1);
        }
        int64_t pi = 2 * bi + 4 * zi;
        pt[i] = pi + hc->offset[i];
        if (pt[i] != 0) is_zero = 0;
        double diff = hc->y[i] - (double)pi;
        exact_d2 += diff * diff;
    }
    if (forbid_zero && is_zero) {
        double best_alt_inc = 1e300;
        int alt_type = 0, alt_i = -1, alt_j = -1;
        double f1 = 1e300, f2 = 1e300;
        int i1 = -1, i2 = -1;
        for (int i = 0; i < 32; i++) {
            int bi = (cw >> i) & 1u;
            double u = 0.25 * hc->y[i] - 0.5 * bi;
            int64_t zw = (pt[i] - hc->offset[i] - 2 * bi) / 4;
            double r = u - (double)zw;
            int step1 = (r >= 0.0 ? 1 : -1);
            double inc1 = 16.0 * ((r - step1) * (r - step1) - r * r);
            if (inc1 < f1) { f2 = f1; i2 = i1; f1 = inc1; i1 = i; }
            else if (inc1 < f2) { f2 = inc1; i2 = i; }
            int step2 = (r >= 0.0 ? 2 : -2);
            double inc2 = 16.0 * ((r - step2) * (r - step2) - r * r);
            if (inc2 < best_alt_inc) { best_alt_inc = inc2; alt_type = 2; alt_i = i; }
        }
        if (f1 + f2 < best_alt_inc) {
            best_alt_inc = f1 + f2; alt_type = 1; alt_i = i1; alt_j = i2;
        }
        if (exact_d2 + best_alt_inc < *cur_best) {
            double alt_d2 = 0.0;
            for (int i = 0; i < 32; i++) {
                int bi = (cw >> i) & 1u;
                double u = 0.25 * hc->y[i] - 0.5 * bi;
                int64_t zw = (pt[i] - hc->offset[i] - 2 * bi) / 4;
                double r = u - (double)zw;
                if (alt_type == 2 && i == alt_i) {
                    zw += (r >= 0.0 ? 2 : -2);
                } else if (alt_type == 1 && (i == alt_i || i == alt_j)) {
                    zw += (r >= 0.0 ? 1 : -1);
                }
                int64_t pi = 2 * bi + 4 * zw;
                pt[i] = pi + hc->offset[i];
                double diff = hc->y[i] - (double)pi;
                alt_d2 += diff * diff;
            }
            if (alt_d2 < *cur_best) {
                *cur_best = alt_d2;
                memcpy(best_pt, pt, sizeof(pt));
                *improved = 1;
            }
        }
        return;
    }
    if (exact_d2 < *cur_best) {
        *cur_best = exact_d2;
        memcpy(best_pt, pt, sizeof(pt));
        *improved = 1;
    }
}

#define WHT_PAIR(a, b) do { float32x4_t _u = (a), _v = (b); (a) = vaddq_f32(_u, _v); (b) = vsubq_f32(_u, _v); } while (0)

static int decode_half_fwht_exact(
    const half_coset_prep_t *hc,
    double *best_d2,
    int64_t best_pt[32],
    int forbid_zero
) {
    double cur_best = *best_d2;
    const double base = hc->base;
    const double cush = hc->cush;
    if (hc->min_lb >= cur_best + cush) return 0;

    int improved = 0;
    float thresh_f32 = (float)(base - cur_best - cush);
    float32x4_t v_a[32];
    for (int i = 0; i < 32; i++) v_a[i] = vdupq_n_f32(hc->a_f32[i]);

    for (int g = 0; g < 256; g++) {
        float32x4_t x[32];
        for (int i = 0; i < 32; i++) {
            uint32x4_t sb = vld1q_u32(QUAD_SIGN_BITS[g][i]);
            x[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_a[i]), sb));
        }

        /* Unrolled 5-stage 32-point Walsh-Hadamard Transform across 4 quadratic cosets */
        for (int i = 0; i < 32; i += 2)  WHT_PAIR(x[i], x[i + 1]);
        for (int i = 0; i < 32; i += 4)  { WHT_PAIR(x[i], x[i + 2]); WHT_PAIR(x[i + 1], x[i + 3]); }
        for (int i = 0; i < 32; i += 8)  for (int j = 0; j < 4; j++) WHT_PAIR(x[i + j], x[i + j + 4]);
        for (int i = 0; i < 32; i += 16) for (int j = 0; j < 8; j++) WHT_PAIR(x[i + j], x[i + j + 8]);
        for (int j = 0; j < 16; j++)     WHT_PAIR(x[j], x[j + 16]);

        float32x4_t vmax0 = vmaxq_f32(vabsq_f32(x[0]), vabsq_f32(x[1]));
        float32x4_t vmax1 = vmaxq_f32(vabsq_f32(x[2]), vabsq_f32(x[3]));
        for (int l = 4; l < 32; l += 4) {
            vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vabsq_f32(x[l]), vabsq_f32(x[l + 1])));
            vmax1 = vmaxq_f32(vmax1, vmaxq_f32(vabsq_f32(x[l + 2]), vabsq_f32(x[l + 3])));
        }
        float max_scalar = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if (max_scalar <= thresh_f32) continue;

        for (int l = 0; l < 32; l++) {
            if (vmaxvq_f32(vabsq_f32(x[l])) <= thresh_f32) continue;
            float vals[4];
            vst1q_f32(vals, x[l]);
            for (int lane = 0; lane < 4; lane++) {
                float h = vals[lane];
                if (fabsf(h) <= thresh_f32) continue;

                uint32_t base_cw = QUAD_MASKS[4 * g + lane] ^ LIN_MASKS[l];
                for (int beta = 0; beta < 2; beta++) {
                    double lb_est = base + (beta == 0 ? (double)h : -(double)h);
                    if (lb_est >= cur_best + cush) continue;

                    uint32_t cw = beta ? (base_cw ^ 0xFFFFFFFFu) : base_cw;
                    int imp_here = 0;
                    check_exact_cw(hc, cw, &cur_best, best_pt, forbid_zero, &imp_here);
                    if (imp_here) {
                        thresh_f32 = (float)(base - cur_best - cush);
                        improved = 1;
                    }
                }
            }
        }
    }

    *best_d2 = cur_best;
    return improved;
}

static double cvp_exact(
    const double x[32],
    int lat_id,
    int64_t best_pt[32],
    int *best_coset,
    double init_ub,
    int forbid_zero,
    int early_exit_on_improve
) {
    int num_cosets = (lat_id == LAT_BW32) ? 1 : 32;
    int M = 2 * num_cosets;
    const int64_t (*shifts)[32]   = (lat_id == LAT_X5) ? SHIFTS_X5   : SHIFTS_GOLD;
    const double  (*shifts_d)[32] = (lat_id == LAT_X5) ? SHIFTS_X5_D : SHIFTS_GOLD_D;

    half_coset_prep_t hcs[64];
    int order[64];
    double best_d2 = init_ub;
    int win_m = -1;

    /* Precompute all M half-cosets and seed valid upper bound from cw=0 and cw=all-1s */
    for (int m = 0; m < num_cosets; m++) {
        for (int odd = 0; odd < 2; odd++) {
            int h = 2 * m + odd;
            prep_half_coset(&hcs[h], x, shifts[m], shifts_d[m], m, odd);
            order[h] = h;
            int imp = 0;
            check_exact_cw(&hcs[h], 0u, &best_d2, best_pt, forbid_zero, &imp);
            if (imp) {
                win_m = m;
                if (early_exit_on_improve) { if (best_coset) *best_coset = win_m; return best_d2; }
            }
            check_exact_cw(&hcs[h], 0xFFFFFFFFu, &best_d2, best_pt, forbid_zero, &imp);
            if (imp) {
                win_m = m;
                if (early_exit_on_improve) { if (best_coset) *best_coset = win_m; return best_d2; }
            }
        }
    }

    /* Lossless ascending sort of half-cosets by exact min_lb so tightest UB is found first! */
    for (int i = 1; i < M; i++) {
        int key = order[i];
        double klb = hcs[key].min_lb;
        int j = i - 1;
        while (j >= 0 && hcs[order[j]].min_lb > klb) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    for (int idx = 0; idx < M; idx++) {
        int h = order[idx];
        if (hcs[h].min_lb >= best_d2 + hcs[h].cush) continue;
        int imp = decode_half_fwht_exact(&hcs[h], &best_d2, best_pt, forbid_zero);
        if (imp) {
            win_m = hcs[h].m;
            if (early_exit_on_improve) { if (best_coset) *best_coset = win_m; return best_d2; }
        }
    }
    if (best_coset) *best_coset = win_m;
    return best_d2;
}

/* ------------------------------------------------------------------ */
/* Exact Welford / Chan parallel variance & deterministic xoshiro256** */
/* ------------------------------------------------------------------ */
typedef struct {
    uint64_t n;
    double mean;
    double m2;
} welford_t;

static inline void welford_add(welford_t *w, double x) {
    w->n++;
    double d = x - w->mean;
    w->mean += d / (double)w->n;
    double d2 = x - w->mean;
    w->m2 += d * d2;
}

static void welford_merge(welford_t *dst, const welford_t *src) {
    if (src->n == 0) return;
    if (dst->n == 0) { *dst = *src; return; }
    uint64_t n = dst->n + src->n;
    double delta = src->mean - dst->mean;
    dst->mean += delta * ((double)src->n / (double)n);
    dst->m2 += src->m2 + delta * delta * ((double)dst->n * (double)src->n / (double)n);
    dst->n = n;
}

static double welford_var(const welford_t *w) {
    return (w->n > 1) ? (w->m2 / (double)(w->n - 1)) : 0.0;
}

static double welford_se(const welford_t *w) {
    return (w->n > 1) ? sqrt(welford_var(w) / (double)w->n) : 0.0;
}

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

static inline double rng_uniform01(rng_t *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------ */
/* Test matrices S in Sym^2_0(R^32) for empirical 2-irrep verification*/
/* ------------------------------------------------------------------ */
#define N_TEST_MATS 8
static double TEST_S[N_TEST_MATS][32][32];
static double TEST_S_NORM2[N_TEST_MATS];
static const char *TEST_S_NAMES[N_TEST_MATS] = {
    "D_16v16", "D_1v31", "O_E01", "O_Pxor1", "O_H4off", "O_Cayley_Tr0", "O_rand1", "O_rand2"
};

static void init_test_matrices(void) {
    memset(TEST_S, 0, sizeof(TEST_S));
    for (int i = 0; i < 32; i++) TEST_S[0][i][i] = (i < 16) ? 1.0 : -1.0;
    TEST_S[1][0][0] = 31.0;
    for (int i = 1; i < 32; i++) TEST_S[1][i][i] = -1.0;
    TEST_S[2][0][1] = TEST_S[2][1][0] = 1.0;
    for (int i = 0; i < 32; i++) TEST_S[3][i][i ^ 1] = 1.0;
    for (int b = 0; b < 8; b++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                if (i != j) TEST_S[4][4 * b + i][4 * b + j] = 1.0;
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j < 32; j++) {
            if (i == j) continue;
            TEST_S[5][i][j] = (gf32_trace((uint32_t)(i ^ j)) == 0) ? 1.0 : -1.0;
        }
    }
    rng_t r;
    rng_seed(&r, 0xCAFEBABE12345678ULL);
    for (int m = 6; m < 8; m++) {
        for (int i = 0; i < 32; i++) {
            for (int j = i + 1; j < 32; j++) {
                double val = 2.0 * rng_uniform01(&r) - 1.0;
                TEST_S[m][i][j] = TEST_S[m][j][i] = val;
            }
        }
    }
    for (int m = 0; m < N_TEST_MATS; m++) {
        double n2 = 0.0;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++)
                n2 += TEST_S[m][i][j] * TEST_S[m][i][j];
        TEST_S_NORM2[m] = n2;
    }
}

/* ------------------------------------------------------------------ */
/* Mode 2: Fast Paired CRN Exact-CVP (L_5^(x^5) vs Gold-x^3 L_5)      */
/* ------------------------------------------------------------------ */
typedef struct {
    int tid;
    int N_samples;
    uint64_t seed;
    double scale_inv;

    welford_t g_x5, g_gold, dg;
    welford_t x2_x5, x2_gold;
    double max_x2_x5, max_x2_gold;
    uint64_t both_in_L0, x5_wins, gold_wins, exact_ties;
    uint64_t membership_errors;
} paired_cvp_worker_t;

static void *paired_cvp_worker(void *arg) {
    paired_cvp_worker_t *w = (paired_cvp_worker_t *)arg;
    rng_t rng;
    rng_seed(&rng, w->seed);
    const double sinv = w->scale_inv;

    for (int s = 0; s < w->N_samples; s++) {
        double x[32];
        for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_uniform01(&rng);

        int64_t pt_x5[32], pt_gold[32];
        int c_x5 = -1, c_gold = -1;
        double d2_x5   = cvp_exact(x, LAT_X5,   pt_x5,   &c_x5,   1e300, 0, 0);
        double d2_gold = cvp_exact(x, LAT_GOLD, pt_gold, &c_gold, 1e300, 0, 0);

        if (!in_L_exact(pt_x5, LAT_X5) || !in_L_exact(pt_gold, LAT_GOLD)) {
            w->membership_errors++;
            continue;
        }

        double x2_x = d2_x5 * sinv;
        double x2_g = d2_gold * sinv;
        double gx = x2_x / 32.0;
        double gg = x2_g / 32.0;
        welford_add(&w->g_x5, gx);
        welford_add(&w->g_gold, gg);
        welford_add(&w->dg, gx - gg);
        welford_add(&w->x2_x5, x2_x);
        welford_add(&w->x2_gold, x2_g);

        if (x2_x > w->max_x2_x5) w->max_x2_x5 = x2_x;
        if (x2_g > w->max_x2_gold) w->max_x2_gold = x2_g;
        if (c_x5 == 0 && c_gold == 0) w->both_in_L0++;
        if (fabs(d2_x5 - d2_gold) < 1e-12) w->exact_ties++;
        else if (d2_x5 < d2_gold) w->x5_wins++;
        else w->gold_wins++;
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Mode 3: Full Paired CRN Ray-Marching (L_5^(x^5) vs Gold-x^3 L_5)   */
/* ------------------------------------------------------------------ */
#define MAX_SHELL_NORM2 256

typedef struct {
    welford_t x2, p2, rho2, y2, qdiag;
    welford_t cdiag_rb, coff_rb, cavg_rb;
    welford_t cdiag_dir, coff_dir, cavg_dir;
    welford_t cS[N_TEST_MATS];
    uint64_t shell_hits[MAX_SHELL_NORM2];
    double   shell_sum_y2[MAX_SHELL_NORM2];
    double   shell_sum_qdiag[MAX_SHELL_NORM2];
    double   shell_sum_cdiag[MAX_SHELL_NORM2];
    double   shell_sum_coff[MAX_SHELL_NORM2];
    double max_x2, max_p2;
    uint64_t total_cvp_calls;
} lat_rm_stats_t;

typedef struct {
    double x2, p2, rho2, y2, qdiag;
    double g_dir, g_pyr;
    double cdiag_rb, coff_rb, cavg_rb;
    double cdiag_dir, coff_dir, cavg_dir;
    int64_t v2_int;
} ray_sample_t;

static int raymarch_one(
    const double x[32],
    int lat_id,
    double sinv,
    lat_rm_stats_t *st,
    ray_sample_t *out,
    uint64_t *mem_errs
) {
    const double eps = 1e-8;
    int64_t pt[32];
    double d2_orig = cvp_exact(x, lat_id, pt, NULL, 1e300, 0, 0);
    st->total_cvp_calls++;
    if (!in_L_exact(pt, lat_id)) { (*mem_errs)++; return 0; }

    double V[32];
    for (int i = 0; i < 32; i++) V[i] = x[i] - (double)pt[i];

    double t_probe = 1.30;
    double t_ub = 1e300;
    int64_t win_v[32];
    memset(win_v, 0, sizeof(win_v));

    int hit = 0;
    for (int iter = 0; iter < 15; iter++) {
        double Y[32], y_norm2 = 0.0;
        for (int i = 0; i < 32; i++) {
            Y[i] = t_probe * V[i];
            y_norm2 += Y[i] * Y[i];
        }
        int64_t cand[32];
        double cd2 = cvp_exact(Y, lat_id, cand, NULL, y_norm2 * (1.0 - 1e-13), 1, 1);
        st->total_cvp_calls++;
        if (cd2 < y_norm2 * (1.0 - 1e-13)) {
            if (!in_L_exact(cand, lat_id)) { (*mem_errs)++; return 0; }
            double v2 = 0.0, vx = 0.0;
            for (int i = 0; i < 32; i++) {
                v2 += (double)cand[i] * (double)cand[i];
                vx += (double)cand[i] * V[i];
            }
            t_ub = v2 / (2.0 * vx);
            memcpy(win_v, cand, sizeof(win_v));
            hit = 1;
            break;
        }
        t_probe *= 1.45;
    }
    if (!hit) { fprintf(stderr, "FATAL: ray did not hit boundary (lat=%d)!\n", lat_id); exit(1); }

    int certified = 0;
    for (int iter = 0; iter < 40; iter++) {
        double t_test = (1.0 - eps) * t_ub;
        double Y[32], y_norm2 = 0.0;
        for (int i = 0; i < 32; i++) {
            Y[i] = t_test * V[i];
            y_norm2 += Y[i] * Y[i];
        }
        int64_t cand[32];
        double cd2 = cvp_exact(Y, lat_id, cand, NULL, y_norm2 * (1.0 - 1e-13), 1, 1);
        st->total_cvp_calls++;
        if (cd2 < y_norm2 * (1.0 - 1e-13)) {
            if (!in_L_exact(cand, lat_id)) { (*mem_errs)++; return 0; }
            double v2 = 0.0, vx = 0.0;
            for (int i = 0; i < 32; i++) {
                v2 += (double)cand[i] * (double)cand[i];
                vx += (double)cand[i] * V[i];
            }
            double tv = v2 / (2.0 * vx);
            if (tv < t_ub - 1e-12) {
                t_ub = tv;
                memcpy(win_v, cand, sizeof(win_v));
            } else {
                certified = 1;
                break;
            }
        } else {
            certified = 1;
            break;
        }
    }
    if (!certified || t_ub < 1.0 - 1e-6) {
        fprintf(stderr, "FATAL: ray not certified (lat=%d)! cert=%d t_ub=%.12f\n", lat_id, certified, t_ub);
        exit(1);
    }

    int64_t v2_int = 0;
    for (int i = 0; i < 32; i++) v2_int += win_v[i] * win_v[i];

    double x2 = d2_orig * sinv;
    double p2 = x2 * t_ub * t_ub;
    double v2_det1 = (double)v2_int * sinv;
    double rho2 = 0.25 * v2_det1;
    double y_vec[32], y2 = 0.0, sum_v2y2 = 0.0;
    for (int i = 0; i < 32; i++) {
        double yi = t_ub * V[i] - 0.5 * (double)win_v[i];
        y_vec[i] = yi;
        y2 += yi * yi;
        sum_v2y2 += ((double)win_v[i] * (double)win_v[i]) * (yi * yi);
    }
    y2 *= sinv;
    double qdiag = (sum_v2y2 / (double)v2_int) * sinv;

    double cdiag_rb = (31.0 * rho2 + 31.0 * y2 - 2176.0 * qdiag) / 16864.0;
    double coff_rb  = (31.0 * rho2 - 37.0 * y2 + 136.0 * qdiag)  / 16864.0;
    double cavg_rb  = (31.0 * rho2 - 33.0 * y2)                  / 16864.0;

    double g_dir = x2 / 32.0;
    double g_pyr = (rho2 + y2) / 34.0;
    double cdiag_dir = (2.0 / 32.0) * g_dir - (4.0 / 31.0) * qdiag;
    double coff_dir  = (2.0 / 32.0) * g_dir - (4.0 / 992.0) * (y2 - 2.0 * qdiag);
    double cavg_dir  = (33.0 / 496.0) * ((32.0 / 561.0) * rho2 - g_dir);

    welford_add(&st->x2, x2);
    welford_add(&st->p2, p2);
    welford_add(&st->rho2, rho2);
    welford_add(&st->y2, y2);
    welford_add(&st->qdiag, qdiag);
    welford_add(&st->cdiag_rb, cdiag_rb);
    welford_add(&st->coff_rb, coff_rb);
    welford_add(&st->cavg_rb, cavg_rb);
    welford_add(&st->cdiag_dir, cdiag_dir);
    welford_add(&st->coff_dir, coff_dir);
    welford_add(&st->cavg_dir, cavg_dir);

    if (x2 > st->max_x2) st->max_x2 = x2;
    if (p2 > st->max_p2) st->max_p2 = p2;

    for (int m = 0; m < N_TEST_MATS; m++) {
        double ySv = 0.0;
        if (m < 2) {
            for (int i = 0; i < 32; i++) ySv += y_vec[i] * TEST_S[m][i][i] * (double)win_v[i];
        } else if (m == 2) {
            ySv = y_vec[0] * (double)win_v[1] + y_vec[1] * (double)win_v[0];
        } else if (m == 3) {
            for (int i = 0; i < 32; i++) ySv += y_vec[i] * (double)win_v[i ^ 1];
        } else {
            for (int i = 0; i < 32; i++) {
                double sv = 0.0;
                for (int j = 0; j < 32; j++) sv += TEST_S[m][i][j] * (double)win_v[j];
                ySv += y_vec[i] * sv;
            }
        }
        double qS = ((ySv * ySv) / (double)v2_int) * sinv;
        double cS = (2.0 / 32.0) * g_pyr - (4.0 / TEST_S_NORM2[m]) * qS;
        welford_add(&st->cS[m], cS);
    }

    int sh_idx = (int)(v2_int / 2);
    if (sh_idx >= 0 && sh_idx < MAX_SHELL_NORM2) {
        st->shell_hits[sh_idx]++;
        st->shell_sum_y2[sh_idx] += y2;
        st->shell_sum_qdiag[sh_idx] += qdiag;
        st->shell_sum_cdiag[sh_idx] += cdiag_rb;
        st->shell_sum_coff[sh_idx] += coff_rb;
    }

    out->x2 = x2; out->p2 = p2; out->rho2 = rho2; out->y2 = y2; out->qdiag = qdiag;
    out->g_dir = g_dir; out->g_pyr = g_pyr;
    out->cdiag_rb = cdiag_rb; out->coff_rb = coff_rb; out->cavg_rb = cavg_rb;
    out->cdiag_dir = cdiag_dir; out->coff_dir = coff_dir; out->cavg_dir = cavg_dir;
    out->v2_int = v2_int;
    return 1;
}

static void merge_lat_rm_stats(lat_rm_stats_t *dst, const lat_rm_stats_t *src) {
    welford_merge(&dst->x2, &src->x2);
    welford_merge(&dst->p2, &src->p2);
    welford_merge(&dst->rho2, &src->rho2);
    welford_merge(&dst->y2, &src->y2);
    welford_merge(&dst->qdiag, &src->qdiag);
    welford_merge(&dst->cdiag_rb, &src->cdiag_rb);
    welford_merge(&dst->coff_rb, &src->coff_rb);
    welford_merge(&dst->cavg_rb, &src->cavg_rb);
    welford_merge(&dst->cdiag_dir, &src->cdiag_dir);
    welford_merge(&dst->coff_dir, &src->coff_dir);
    welford_merge(&dst->cavg_dir, &src->cavg_dir);
    for (int m = 0; m < N_TEST_MATS; m++) welford_merge(&dst->cS[m], &src->cS[m]);
    for (int k = 0; k < MAX_SHELL_NORM2; k++) {
        dst->shell_hits[k] += src->shell_hits[k];
        dst->shell_sum_y2[k] += src->shell_sum_y2[k];
        dst->shell_sum_qdiag[k] += src->shell_sum_qdiag[k];
        dst->shell_sum_cdiag[k] += src->shell_sum_cdiag[k];
        dst->shell_sum_coff[k] += src->shell_sum_coff[k];
    }
    if (src->max_x2 > dst->max_x2) dst->max_x2 = src->max_x2;
    if (src->max_p2 > dst->max_p2) dst->max_p2 = src->max_p2;
    dst->total_cvp_calls += src->total_cvp_calls;
}

typedef struct {
    int tid;
    int N_samples;
    uint64_t seed;
    double scale_inv;

    lat_rm_stats_t x5, gold;
    /* Paired differences (X5 - Gold) */
    welford_t dg_dir, dg_pyr, drho2, dy2, dqdiag, dcdiag, dcoff, dcavg;
    welford_t dth24, dth32, dth40, dth48;
    uint64_t membership_errors;
} paired_rm_worker_t;

static void *paired_rm_worker(void *arg) {
    paired_rm_worker_t *w = (paired_rm_worker_t *)arg;
    rng_t rng;
    rng_seed(&rng, w->seed);
    const double sinv = w->scale_inv;

    for (int s = 0; s < w->N_samples; s++) {
        double x[32];
        for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_uniform01(&rng);

        ray_sample_t sx, sg;
        if (!raymarch_one(x, LAT_X5, sinv, &w->x5, &sx, &w->membership_errors)) continue;
        if (!raymarch_one(x, LAT_GOLD, sinv, &w->gold, &sg, &w->membership_errors)) continue;

        welford_add(&w->dg_dir, sx.g_dir - sg.g_dir);
        welford_add(&w->dg_pyr, sx.g_pyr - sg.g_pyr);
        welford_add(&w->drho2,  sx.rho2  - sg.rho2);
        welford_add(&w->dy2,    sx.y2    - sg.y2);
        welford_add(&w->dqdiag, sx.qdiag - sg.qdiag);
        welford_add(&w->dcdiag, sx.cdiag_rb - sg.cdiag_rb);
        welford_add(&w->dcoff,  sx.coff_rb  - sg.coff_rb);
        welford_add(&w->dcavg,  sx.cavg_rb  - sg.cavg_rb);
        welford_add(&w->dth24, (double)(sx.v2_int == 24) - (double)(sg.v2_int == 24));
        welford_add(&w->dth32, (double)(sx.v2_int == 32) - (double)(sg.v2_int == 32));
        welford_add(&w->dth40, (double)(sx.v2_int == 40) - (double)(sg.v2_int == 40));
        welford_add(&w->dth48, (double)(sx.v2_int == 48) - (double)(sg.v2_int == 48));
    }
    return NULL;
}

static void write_lat_rm_json(FILE *fp, const char *name, const lat_rm_stats_t *st, double scale_inv) {
    uint64_t N = st->x2.n;
    double g_dir = st->x2.mean / 32.0, se_g_dir = welford_se(&st->x2) / 32.0;
    double g_pyr = st->p2.mean / 34.0, se_g_pyr = welford_se(&st->p2) / 34.0;
    fprintf(fp, "  \"%s\": {\n", name);
    fprintf(fp, "    \"N\": %llu,\n", (unsigned long long)N);
    fprintf(fp, "    \"avg_cvp_calls_per_ray\": %.4f,\n", (double)st->total_cvp_calls / (double)N);
    fprintf(fp, "    \"G_direct\": %.12f, \"G_direct_se\": %.12f, \"z_direct_vs_zador\": %.4f,\n",
            g_dir, se_g_dir, (g_dir - G_ZADOR_32) / se_g_dir);
    fprintf(fp, "    \"G_pyramid\": %.12f, \"G_pyramid_se\": %.12f, \"z_pyramid_vs_zador\": %.4f,\n",
            g_pyr, se_g_pyr, (g_pyr - G_ZADOR_32) / se_g_pyr);
    fprintf(fp, "    \"rho_bar_sq\": %.12f, \"rho_bar_sq_se\": %.12f,\n", st->rho2.mean, welford_se(&st->rho2));
    fprintf(fp, "    \"mu_y\": %.12f, \"mu_y_se\": %.12f,\n", st->y2.mean, welford_se(&st->y2));
    fprintf(fp, "    \"mu_diag\": %.12f, \"mu_diag_se\": %.12f,\n", st->qdiag.mean, welford_se(&st->qdiag));
    fprintf(fp, "    \"max_x2_det1\": %.10f, \"max_p2_det1\": %.10f,\n", st->max_x2, st->max_p2);
    fprintf(fp, "    \"c_diag_rb\": %.12f, \"c_diag_rb_se\": %.12f, \"z_cdiag_rb\": %.4f,\n",
            st->cdiag_rb.mean, welford_se(&st->cdiag_rb), st->cdiag_rb.mean / welford_se(&st->cdiag_rb));
    fprintf(fp, "    \"c_off_rb\": %.12f, \"c_off_rb_se\": %.12f, \"z_coff_rb\": %.4f,\n",
            st->coff_rb.mean, welford_se(&st->coff_rb), st->coff_rb.mean / welford_se(&st->coff_rb));
    fprintf(fp, "    \"c_avg_rb\": %.12f, \"c_avg_rb_se\": %.12f, \"z_cavg_rb\": %.4f,\n",
            st->cavg_rb.mean, welford_se(&st->cavg_rb), st->cavg_rb.mean / welford_se(&st->cavg_rb));
    fprintf(fp, "    \"c_diag_dir\": %.12f, \"c_diag_dir_se\": %.12f,\n", st->cdiag_dir.mean, welford_se(&st->cdiag_dir));
    fprintf(fp, "    \"c_off_dir\": %.12f, \"c_off_dir_se\": %.12f,\n", st->coff_dir.mean, welford_se(&st->coff_dir));
    fprintf(fp, "    \"c_avg_dir\": %.12f, \"c_avg_dir_se\": %.12f,\n", st->cavg_dir.mean, welford_se(&st->cavg_dir));
    fprintf(fp, "    \"test_matrices\": [\n");
    for (int m = 0; m < N_TEST_MATS; m++) {
        double ms = st->cS[m].mean, ses = welford_se(&st->cS[m]);
        fprintf(fp, "      {\"name\": \"%s\", \"irrep\": \"%s\", \"c\": %.12f, \"se\": %.12f, \"z0\": %.4f}%s\n",
                TEST_S_NAMES[m], (m < 2 ? "D_0" : "O"), ms, ses, ms / ses, (m + 1 < N_TEST_MATS ? "," : ""));
    }
    fprintf(fp, "    ],\n");
    fprintf(fp, "    \"shells\": [\n");
    int first = 1;
    for (int k = 0; k < MAX_SHELL_NORM2; k++) {
        if (st->shell_hits[k] == 0) continue;
        uint64_t h = st->shell_hits[k];
        if (!first) fprintf(fp, ",\n");
        first = 0;
        fprintf(fp, "      {\"v2_int\": %d, \"v2_det1\": %.10f, \"hits\": %llu, \"theta\": %.10f, \"Ey2\": %.10f, \"EQdiag\": %.10f, \"contrib_cdiag\": %.12f, \"contrib_coff\": %.12f}",
                2 * k, (2 * k) * scale_inv, (unsigned long long)h, (double)h / (double)N,
                st->shell_sum_y2[k] / (double)h, st->shell_sum_qdiag[k] / (double)h,
                st->shell_sum_cdiag[k] / (double)N, st->shell_sum_coff[k] / (double)N);
    }
    fprintf(fp, "\n    ]\n  }");
}

int main(int argc, char **argv) {
    init_tables();
    init_test_matrices();

    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  %s oracle <x5|gold|bw32> <N_pts> <seed>\n"
                "  %s ray_oracle <x5|gold> <N_rays> <seed>\n"
                "  %s paired_cvp <N> <threads> <seed> [out_json]\n"
                "  %s paired_raymarch <N> <threads> <seed> [out_json]\n",
                argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "ray_oracle") == 0) {
        if (argc < 5) { fprintf(stderr, "ray_oracle requires <x5|gold> <N_rays> <seed>\n"); return 1; }
        int lat_id = -1;
        if (strcmp(argv[2], "x5") == 0) lat_id = LAT_X5;
        else if (strcmp(argv[2], "gold") == 0) lat_id = LAT_GOLD;
        else { fprintf(stderr, "Unknown lattice: %s\n", argv[2]); return 1; }
        int N = atoi(argv[3]);
        uint64_t seed = strtoull(argv[4], NULL, 10);
        rng_t rng;
        rng_seed(&rng, seed);
        const double eps = 1e-8;
        for (int s = 0; s < N; s++) {
            double x[32];
            for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_uniform01(&rng);
            int64_t pt[32];
            cvp_exact(x, lat_id, pt, NULL, 1e300, 0, 0);
            if (!in_L_exact(pt, lat_id)) return 2;
            double V[32];
            for (int i = 0; i < 32; i++) V[i] = x[i] - (double)pt[i];

            double t_probe = 1.30, t_ub = 1e300;
            int64_t win_v[32];
            memset(win_v, 0, sizeof(win_v));
            int hit = 0;
            for (int iter = 0; iter < 15; iter++) {
                double Y[32], y_norm2 = 0.0;
                for (int i = 0; i < 32; i++) { Y[i] = t_probe * V[i]; y_norm2 += Y[i] * Y[i]; }
                int64_t cand[32];
                double cd2 = cvp_exact(Y, lat_id, cand, NULL, y_norm2 * (1.0 - 1e-13), 1, 1);
                if (cd2 < y_norm2 * (1.0 - 1e-13)) {
                    if (!in_L_exact(cand, lat_id)) return 2;
                    double v2 = 0.0, vx = 0.0;
                    for (int i = 0; i < 32; i++) { v2 += (double)cand[i] * (double)cand[i]; vx += (double)cand[i] * V[i]; }
                    t_ub = v2 / (2.0 * vx);
                    memcpy(win_v, cand, sizeof(win_v));
                    hit = 1;
                    break;
                }
                t_probe *= 1.45;
            }
            if (!hit) return 3;
            for (int iter = 0; iter < 40; iter++) {
                double t_test = (1.0 - eps) * t_ub;
                double Y[32], y_norm2 = 0.0;
                for (int i = 0; i < 32; i++) { Y[i] = t_test * V[i]; y_norm2 += Y[i] * Y[i]; }
                int64_t cand[32];
                double cd2 = cvp_exact(Y, lat_id, cand, NULL, y_norm2 * (1.0 - 1e-13), 1, 1);
                if (cd2 < y_norm2 * (1.0 - 1e-13)) {
                    if (!in_L_exact(cand, lat_id)) return 2;
                    double v2 = 0.0, vx = 0.0;
                    for (int i = 0; i < 32; i++) { v2 += (double)cand[i] * (double)cand[i]; vx += (double)cand[i] * V[i]; }
                    double tv = v2 / (2.0 * vx);
                    if (tv < t_ub - 1e-12) { t_ub = tv; memcpy(win_v, cand, sizeof(win_v)); }
                    else break;
                } else break;
            }
            printf("RAY %d %.17g\n", s, t_ub);
            printf("V");
            for (int i = 0; i < 32; i++) printf(" %.17g", V[i]);
            printf("\nW");
            for (int i = 0; i < 32; i++) printf(" %lld", (long long)win_v[i]);
            printf("\n");
        }
        return 0;
    }

    if (strcmp(argv[1], "oracle") == 0) {
        if (argc < 5) { fprintf(stderr, "oracle requires <x5|gold|bw32> <N_pts> <seed>\n"); return 1; }
        int lat_id = -1;
        if (strcmp(argv[2], "x5") == 0) lat_id = LAT_X5;
        else if (strcmp(argv[2], "gold") == 0) lat_id = LAT_GOLD;
        else if (strcmp(argv[2], "bw32") == 0) lat_id = LAT_BW32;
        else { fprintf(stderr, "Unknown lattice: %s\n", argv[2]); return 1; }

        int N = atoi(argv[3]);
        uint64_t seed = strtoull(argv[4], NULL, 10);
        rng_t rng;
        rng_seed(&rng, seed);
        for (int s = 0; s < N; s++) {
            double x[32];
            for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_uniform01(&rng);
            int64_t pt[32];
            double d2 = cvp_exact(x, lat_id, pt, NULL, 1e300, 0, 0);
            if (!in_L_exact(pt, lat_id)) {
                fprintf(stderr, "FATAL: oracle point %d not in lattice %s!\n", s, argv[2]);
                return 2;
            }
            printf("PT %d %.17g\n", s, d2);
            printf("X");
            for (int i = 0; i < 32; i++) printf(" %.17g", x[i]);
            printf("\nV");
            for (int i = 0; i < 32; i++) printf(" %lld", (long long)pt[i]);
            printf("\n");
        }
        return 0;
    }

    /* det(L_5) = det(L_5^(x^5)) = 2^43 => det^{2/32} = 2^{43/16} = 8.0 / 2^{5/16} */
    const double scale_inv = pow(2.0, 5.0 / 16.0) / 8.0;

    if (strcmp(argv[1], "paired_cvp") == 0) {
        if (argc < 5) { fprintf(stderr, "paired_cvp requires <N> <threads> <seed> [out_json]\n"); return 1; }
        int N = atoi(argv[2]);
        int nthreads = atoi(argv[3]);
        uint64_t base_seed = strtoull(argv[4], NULL, 10);
        const char *out_json = (argc >= 6) ? argv[5] : NULL;

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        pthread_t *threads = calloc((size_t)nthreads, sizeof(pthread_t));
        paired_cvp_worker_t *workers = calloc((size_t)nthreads, sizeof(paired_cvp_worker_t));
        int base_n = N / nthreads, rem = N % nthreads;
        for (int t = 0; t < nthreads; t++) {
            workers[t].tid = t;
            workers[t].N_samples = base_n + (t < rem ? 1 : 0);
            workers[t].seed = base_seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1));
            workers[t].scale_inv = scale_inv;
            pthread_create(&threads[t], NULL, paired_cvp_worker, &workers[t]);
        }
        for (int t = 0; t < nthreads; t++) pthread_join(threads[t], NULL);

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double elapsed = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

        paired_cvp_worker_t agg;
        memset(&agg, 0, sizeof(agg));
        for (int t = 0; t < nthreads; t++) {
            welford_merge(&agg.g_x5, &workers[t].g_x5);
            welford_merge(&agg.g_gold, &workers[t].g_gold);
            welford_merge(&agg.dg, &workers[t].dg);
            welford_merge(&agg.x2_x5, &workers[t].x2_x5);
            welford_merge(&agg.x2_gold, &workers[t].x2_gold);
            if (workers[t].max_x2_x5 > agg.max_x2_x5) agg.max_x2_x5 = workers[t].max_x2_x5;
            if (workers[t].max_x2_gold > agg.max_x2_gold) agg.max_x2_gold = workers[t].max_x2_gold;
            agg.both_in_L0 += workers[t].both_in_L0;
            agg.x5_wins += workers[t].x5_wins;
            agg.gold_wins += workers[t].gold_wins;
            agg.exact_ties += workers[t].exact_ties;
            agg.membership_errors += workers[t].membership_errors;
        }
        if (agg.membership_errors > 0) {
            fprintf(stderr, "FATAL: %llu membership errors!\n", (unsigned long long)agg.membership_errors);
            return 3;
        }

        double gx = agg.g_x5.mean, sex = welford_se(&agg.g_x5);
        double gg = agg.g_gold.mean, seg = welford_se(&agg.g_gold);
        double dg = agg.dg.mean, sedg = welford_se(&agg.dg);
        double vx = welford_var(&agg.g_x5), vg = welford_var(&agg.g_gold), vd = welford_var(&agg.dg);
        double corr = (vx > 0 && vg > 0) ? (vx + vg - vd) / (2.0 * sqrt(vx * vg)) : 0.0;

        printf("==================================================================================\n");
        printf("PAIRED CRN EXACT-CVP: L_5^(x^5) vs L_5 | N=%d | threads=%d | seed=%llu | %.2fs (%.1f pairs/s)\n",
               N, nthreads, (unsigned long long)base_seed, elapsed, N / elapsed);
        printf("Membership errors = 0 | Uncertified fallbacks = 0 | CRN corr = %.4f\n", corr);
        printf("==================================================================================\n");
        printf("  G(L_5^(x^5)) = %.8f +/- %.8f  (vs Zador: %+.2f sigma)\n", gx, sex, (gx - G_ZADOR_32) / sex);
        printf("  G(L_5 Gold)  = %.8f +/- %.8f  (vs Zador: %+.2f sigma)\n", gg, seg, (gg - G_ZADOR_32) / seg);
        printf("  Delta G      = %+.8f +/- %.8f  (paired z = %+.2f sigma)\n", dg, sedg, dg / sedg);
        printf("  Wins: x5=%llu, gold=%llu, ties=%llu (both_L0=%llu)\n",
               (unsigned long long)agg.x5_wins, (unsigned long long)agg.gold_wins,
               (unsigned long long)agg.exact_ties, (unsigned long long)agg.both_in_L0);

        if (out_json) {
            FILE *fp = fopen(out_json, "w");
            if (!fp) { perror("fopen"); return 4; }
            fprintf(fp, "{\n");
            fprintf(fp, "  \"mode\": \"paired_cvp\",\n");
            fprintf(fp, "  \"N\": %d, \"threads\": %d, \"seed\": %llu,\n", N, nthreads, (unsigned long long)base_seed);
            fprintf(fp, "  \"elapsed_seconds\": %.4f,\n", elapsed);
            fprintf(fp, "  \"membership_errors\": 0, \"uncertified_fallbacks\": 0,\n");
            fprintf(fp, "  \"G_zador_32\": %.12f,\n", G_ZADOR_32);
            fprintf(fp, "  \"G_x5\": %.12f, \"G_x5_se\": %.12f, \"G_x5_m2\": %.16e, \"z_x5_vs_zador\": %.4f,\n",
                    gx, sex, agg.g_x5.m2, (gx - G_ZADOR_32) / sex);
            fprintf(fp, "  \"G_gold\": %.12f, \"G_gold_se\": %.12f, \"G_gold_m2\": %.16e, \"z_gold_vs_zador\": %.4f,\n",
                    gg, seg, agg.g_gold.m2, (gg - G_ZADOR_32) / seg);
            fprintf(fp, "  \"delta_G\": %.12f, \"delta_G_se\": %.12f, \"delta_G_m2\": %.16e, \"z_delta_G\": %.4f,\n",
                    dg, sedg, agg.dg.m2, dg / sedg);
            fprintf(fp, "  \"crn_corr\": %.8f,\n", corr);
            fprintf(fp, "  \"max_x2_x5\": %.10f, \"max_x2_gold\": %.10f,\n", agg.max_x2_x5, agg.max_x2_gold);
            fprintf(fp, "  \"x5_wins\": %llu, \"gold_wins\": %llu, \"exact_ties\": %llu, \"both_in_L0\": %llu\n",
                    (unsigned long long)agg.x5_wins, (unsigned long long)agg.gold_wins,
                    (unsigned long long)agg.exact_ties, (unsigned long long)agg.both_in_L0);
            fprintf(fp, "}\n");
            fclose(fp);
        }

        free(threads);
        free(workers);
        return 0;
    }

    if (strcmp(argv[1], "paired_raymarch") == 0) {
        if (argc < 5) { fprintf(stderr, "paired_raymarch requires <N> <threads> <seed> [out_json]\n"); return 1; }
        int N = atoi(argv[2]);
        int nthreads = atoi(argv[3]);
        uint64_t base_seed = strtoull(argv[4], NULL, 10);
        const char *out_json = (argc >= 6) ? argv[5] : NULL;

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        pthread_t *threads = calloc((size_t)nthreads, sizeof(pthread_t));
        paired_rm_worker_t *workers = calloc((size_t)nthreads, sizeof(paired_rm_worker_t));
        int base_n = N / nthreads, rem = N % nthreads;
        for (int t = 0; t < nthreads; t++) {
            workers[t].tid = t;
            workers[t].N_samples = base_n + (t < rem ? 1 : 0);
            workers[t].seed = base_seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1));
            workers[t].scale_inv = scale_inv;
            pthread_create(&threads[t], NULL, paired_rm_worker, &workers[t]);
        }
        for (int t = 0; t < nthreads; t++) pthread_join(threads[t], NULL);

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double elapsed = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

        paired_rm_worker_t agg;
        memset(&agg, 0, sizeof(agg));
        for (int t = 0; t < nthreads; t++) {
            merge_lat_rm_stats(&agg.x5, &workers[t].x5);
            merge_lat_rm_stats(&agg.gold, &workers[t].gold);
            welford_merge(&agg.dg_dir, &workers[t].dg_dir);
            welford_merge(&agg.dg_pyr, &workers[t].dg_pyr);
            welford_merge(&agg.drho2,  &workers[t].drho2);
            welford_merge(&agg.dy2,    &workers[t].dy2);
            welford_merge(&agg.dqdiag, &workers[t].dqdiag);
            welford_merge(&agg.dcdiag, &workers[t].dcdiag);
            welford_merge(&agg.dcoff,  &workers[t].dcoff);
            welford_merge(&agg.dcavg,  &workers[t].dcavg);
            welford_merge(&agg.dth24,  &workers[t].dth24);
            welford_merge(&agg.dth32,  &workers[t].dth32);
            welford_merge(&agg.dth40,  &workers[t].dth40);
            welford_merge(&agg.dth48,  &workers[t].dth48);
            agg.membership_errors += workers[t].membership_errors;
        }
        if (agg.membership_errors > 0) {
            fprintf(stderr, "FATAL: %llu membership errors!\n", (unsigned long long)agg.membership_errors);
            return 3;
        }

        double gx_dir = agg.x5.x2.mean / 32.0, sex_dir = welford_se(&agg.x5.x2) / 32.0;
        double gg_dir = agg.gold.x2.mean / 32.0, seg_dir = welford_se(&agg.gold.x2) / 32.0;
        double gx_pyr = agg.x5.p2.mean / 34.0, sex_pyr = welford_se(&agg.x5.p2) / 34.0;
        double gg_pyr = agg.gold.p2.mean / 34.0, seg_pyr = welford_se(&agg.gold.p2) / 34.0;

        printf("==================================================================================\n");
        printf("PAIRED CRN EXACT-CVP RAY-MARCHING: L_5^(x^5) vs L_5 | N=%d | threads=%d | seed=%llu | %.2fs (%.1f pairs/s)\n",
               N, nthreads, (unsigned long long)base_seed, elapsed, N / elapsed);
        printf("Membership errors = 0 | Uncertified fallbacks = 0\n");
        printf("==================================================================================\n");
        printf("  G_direct  x5   = %.8f +/- %.8f (vs Zador: %+.2fs)\n", gx_dir, sex_dir, (gx_dir - G_ZADOR_32) / sex_dir);
        printf("  G_direct  gold = %.8f +/- %.8f (vs Zador: %+.2fs)\n", gg_dir, seg_dir, (gg_dir - G_ZADOR_32) / seg_dir);
        printf("  Delta G_direct = %+.8f +/- %.8f (paired z = %+.2fs)\n", agg.dg_dir.mean, welford_se(&agg.dg_dir), agg.dg_dir.mean / welford_se(&agg.dg_dir));
        printf("  G_pyramid x5   = %.8f +/- %.8f (vs Zador: %+.2fs)\n", gx_pyr, sex_pyr, (gx_pyr - G_ZADOR_32) / sex_pyr);
        printf("  G_pyramid gold = %.8f +/- %.8f (vs Zador: %+.2fs)\n", gg_pyr, seg_pyr, (gg_pyr - G_ZADOR_32) / seg_pyr);
        printf("  Delta G_pyr    = %+.8f +/- %.8f (paired z = %+.2fs)\n", agg.dg_pyr.mean, welford_se(&agg.dg_pyr), agg.dg_pyr.mean / welford_se(&agg.dg_pyr));
        printf("  c_diag(x5)     = %+.8f +/- %.8f (z = %+.2fs) | gold = %+.8f +/- %.8f | delta = %+.8f (z=%+.2fs)\n",
               agg.x5.cdiag_rb.mean, welford_se(&agg.x5.cdiag_rb), agg.x5.cdiag_rb.mean / welford_se(&agg.x5.cdiag_rb),
               agg.gold.cdiag_rb.mean, welford_se(&agg.gold.cdiag_rb),
               agg.dcdiag.mean, agg.dcdiag.mean / welford_se(&agg.dcdiag));
        printf("  c_off(x5)      = %+.8f +/- %.8f (z = %+.2fs) | gold = %+.8f +/- %.8f | delta = %+.8f (z=%+.2fs)\n",
               agg.x5.coff_rb.mean, welford_se(&agg.x5.coff_rb), agg.x5.coff_rb.mean / welford_se(&agg.x5.coff_rb),
               agg.gold.coff_rb.mean, welford_se(&agg.gold.coff_rb),
               agg.dcoff.mean, agg.dcoff.mean / welford_se(&agg.dcoff));
        printf("  Shell weights (x5 vs gold):\n");
        printf("    theta_24: %.6f vs %.6f (delta = %+.6f +/- %.6f, z = %+.2fs)\n",
               (double)agg.x5.shell_hits[12] / N, (double)agg.gold.shell_hits[12] / N,
               agg.dth24.mean, welford_se(&agg.dth24), agg.dth24.mean / welford_se(&agg.dth24));
        printf("    theta_32: %.6f vs %.6f (delta = %+.6f +/- %.6f, z = %+.2fs)\n",
               (double)agg.x5.shell_hits[16] / N, (double)agg.gold.shell_hits[16] / N,
               agg.dth32.mean, welford_se(&agg.dth32), agg.dth32.mean / welford_se(&agg.dth32));
        printf("    theta_40: %.6f vs %.6f (delta = %+.6f +/- %.6f, z = %+.2fs)\n",
               (double)agg.x5.shell_hits[20] / N, (double)agg.gold.shell_hits[20] / N,
               agg.dth40.mean, welford_se(&agg.dth40), agg.dth40.mean / welford_se(&agg.dth40));
        printf("    theta_48: %.6f vs %.6f (delta = %+.6f +/- %.6f, z = %+.2fs)\n",
               (double)agg.x5.shell_hits[24] / N, (double)agg.gold.shell_hits[24] / N,
               agg.dth48.mean, welford_se(&agg.dth48), agg.dth48.mean / welford_se(&agg.dth48));

        if (out_json) {
            FILE *fp = fopen(out_json, "w");
            if (!fp) { perror("fopen"); return 4; }
            fprintf(fp, "{\n");
            fprintf(fp, "  \"mode\": \"paired_raymarch\",\n");
            fprintf(fp, "  \"N\": %d, \"threads\": %d, \"seed\": %llu,\n", N, nthreads, (unsigned long long)base_seed);
            fprintf(fp, "  \"elapsed_seconds\": %.4f,\n", elapsed);
            fprintf(fp, "  \"membership_errors\": 0, \"uncertified_fallbacks\": 0,\n");
            fprintf(fp, "  \"G_zador_32\": %.12f,\n", G_ZADOR_32);
            write_lat_rm_json(fp, "L5_x5", &agg.x5, scale_inv);
            fprintf(fp, ",\n");
            write_lat_rm_json(fp, "L5_gold", &agg.gold, scale_inv);
            fprintf(fp, ",\n");
            fprintf(fp, "  \"paired_deltas_x5_minus_gold\": {\n");
            fprintf(fp, "    \"delta_G_direct\": %.12f, \"delta_G_direct_se\": %.12f, \"delta_G_direct_m2\": %.16e, \"z_delta_G_direct\": %.4f,\n",
                    agg.dg_dir.mean, welford_se(&agg.dg_dir), agg.dg_dir.m2, agg.dg_dir.mean / welford_se(&agg.dg_dir));
            fprintf(fp, "    \"delta_G_pyramid\": %.12f, \"delta_G_pyramid_se\": %.12f, \"delta_G_pyramid_m2\": %.16e, \"z_delta_G_pyramid\": %.4f,\n",
                    agg.dg_pyr.mean, welford_se(&agg.dg_pyr), agg.dg_pyr.m2, agg.dg_pyr.mean / welford_se(&agg.dg_pyr));
            fprintf(fp, "    \"delta_rho2\": %.12f, \"delta_rho2_se\": %.12f, \"z_delta_rho2\": %.4f,\n",
                    agg.drho2.mean, welford_se(&agg.drho2), agg.drho2.mean / welford_se(&agg.drho2));
            fprintf(fp, "    \"delta_y2\": %.12f, \"delta_y2_se\": %.12f, \"z_delta_y2\": %.4f,\n",
                    agg.dy2.mean, welford_se(&agg.dy2), agg.dy2.mean / welford_se(&agg.dy2));
            fprintf(fp, "    \"delta_qdiag\": %.12f, \"delta_qdiag_se\": %.12f, \"z_delta_qdiag\": %.4f,\n",
                    agg.dqdiag.mean, welford_se(&agg.dqdiag), agg.dqdiag.mean / welford_se(&agg.dqdiag));
            fprintf(fp, "    \"delta_cdiag_rb\": %.12f, \"delta_cdiag_rb_se\": %.12f, \"z_delta_cdiag_rb\": %.4f,\n",
                    agg.dcdiag.mean, welford_se(&agg.dcdiag), agg.dcdiag.mean / welford_se(&agg.dcdiag));
            fprintf(fp, "    \"delta_coff_rb\": %.12f, \"delta_coff_rb_se\": %.12f, \"z_delta_coff_rb\": %.4f,\n",
                    agg.dcoff.mean, welford_se(&agg.dcoff), agg.dcoff.mean / welford_se(&agg.dcoff));
            fprintf(fp, "    \"delta_cavg_rb\": %.12f, \"delta_cavg_rb_se\": %.12f, \"z_delta_cavg_rb\": %.4f,\n",
                    agg.dcavg.mean, welford_se(&agg.dcavg), agg.dcavg.mean / welford_se(&agg.dcavg));
            fprintf(fp, "    \"delta_theta_24\": %.10f, \"delta_theta_24_se\": %.10f, \"z_theta_24\": %.4f,\n",
                    agg.dth24.mean, welford_se(&agg.dth24), agg.dth24.mean / welford_se(&agg.dth24));
            fprintf(fp, "    \"delta_theta_32\": %.10f, \"delta_theta_32_se\": %.10f, \"z_theta_32\": %.4f,\n",
                    agg.dth32.mean, welford_se(&agg.dth32), agg.dth32.mean / welford_se(&agg.dth32));
            fprintf(fp, "    \"delta_theta_40\": %.10f, \"delta_theta_40_se\": %.10f, \"z_theta_40\": %.4f,\n",
                    agg.dth40.mean, welford_se(&agg.dth40), agg.dth40.mean / welford_se(&agg.dth40));
            fprintf(fp, "    \"delta_theta_48\": %.10f, \"delta_theta_48_se\": %.10f, \"z_theta_48\": %.4f\n",
                    agg.dth48.mean, welford_se(&agg.dth48), agg.dth48.mean / welford_se(&agg.dth48));
            fprintf(fp, "  }\n}\n");
            fclose(fp);
        }

        free(threads);
        free(workers);
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 1;
}
