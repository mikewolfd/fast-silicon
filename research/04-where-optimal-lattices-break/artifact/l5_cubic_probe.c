/*
 * Fast Targeted Exact-CVP Probe for Asymmetric Cubic Escape Candidate O_H4off:
 * Evaluates CRN paired G(exp(+eps * O_H4off) * L_5) - G(L_5) using 100%-EXACT Loewner-ball enumeration
 * with runtime det(M_4) == 1 assertion and 0 fallbacks!
 * Supports `oracle_h4 <eps> <N> <seed>` to emit points for independent brute-force verification.
 *
 * Compile:
 *   cc -O3 -march=native -Wall -Wextra -pthread l5_cubic_probe.c -lm -o l5_cubic_probe
 */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
    while (e > 0) { if (e & 1) res = gf32_mul(res, base); base = gf32_mul(base, base); e >>= 1; }
    return res;
}
static uint32_t gf32_trace(uint32_t a) {
    uint32_t t = a, acc = a;
    for (int i = 0; i < 4; i++) { t = gf32_mul(t, t); acc ^= t; }
    return acc & 1;
}

static uint32_t QUAD32_MASKS[1024], LIN32_MASKS[32], QUAD32_SIGN_BITS[256][32][4];
static int64_t SHIFTS[32][32];
static double SHIFTS_D[32][32];
static uint32_t C_PERP_BASIS[11], G25_MASKS[16];

static void init_tables(void) {
    for (uint32_t l = 0; l < 32; l++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) if (__builtin_popcount(l & x) & 1) m |= (1u << x);
        LIN32_MASKS[l] = m;
    }
    uint32_t qgen[10]; int qi = 0;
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
    G25_MASKS[0] = 0xFFFFFFFFu;
    for (int a = 0; a < 5; a++) {
        uint32_t m = 0;
        for (uint32_t x = 0; x < 32; x++) if ((x >> a) & 1) m |= (1u << x);
        G25_MASKS[1 + a] = m;
    }
    for (int i = 0; i < 10; i++) G25_MASKS[6 + i] = qgen[i];
    uint32_t u_masks[5]; int64_t u_vecs[5][32];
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
            SHIFTS[m][x] = s; SHIFTS_D[m][x] = (double)s;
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
    int64_t p = v[0] & 1, sum = 0; uint32_t bmask = 0;
    for (int i = 0; i < 32; i++) {
        if ((v[i] & 1) != p) return 0;
        sum += v[i];
        if (((v[i] - p) >> 1) & 1) bmask |= (1u << i);
    }
    if ((sum & 7) != 0) return 0;
    for (int k = 0; k < 11; k++) if (__builtin_popcount(bmask & C_PERP_BASIS[k]) & 1) return 0;
    return 1;
}

/* Exact closed-form evaluation of d^T exp(2*eps*O_H4off) d where O_H4off = (1/sqrt(3)) * I_8 otimes (J_4 - I_4)!
 * In each 4-block:
 *   P_sum = (1/4) J_4 has eigenvalue e_hi = exp(+2*sqrt(3)*eps)
 *   I_4 - P_sum       has eigenvalue e_lo = exp(-2*eps/sqrt(3))
 * So d_blk^T M_4 d_blk = e_lo * ||d_blk||^2 + (e_hi - e_lo) * (sum(d_blk))^2 / 4!
 * Exact determinant per 4-block: e_hi * e_lo^3 = exp(2*sqrt(3)*eps - 6*eps/sqrt(3)) = exp(0) = 1.0 EXACT!
 */
static inline double eval_quad_H4off(const double d[32], double e_lo, double diff_4) {
    double tot = 0.0;
    for (int b = 0; b < 8; b++) {
        double a = d[4*b], c = d[4*b+1], e = d[4*b+2], f = d[4*b+3];
        double s = a + c + e + f;
        tot += e_lo * (a*a + c*c + e*e + f*f) + diff_4 * (s * s);
    }
    return tot;
}

static void decode_half_euc(const double y[32], const int64_t offset[32], double *best_d2, int64_t best_pt[32]) {
    double e0[32], e1[32], d0[32], d1[32], r0[32], r1[32];
    int64_t z0[32], z1[32];
    uint32_t p0_mask = 0, p1_mask = 0;
    double base = 0.0, min_lb = 0.0;
    float a_f32[32];
    for (int i = 0; i < 32; i++) {
        double u0 = 0.25 * y[i], u1 = u0 - 0.5;
        double zz0 = rint(u0), zz1 = rint(u1);
        double rr0 = u0 - zz0, rr1 = u1 - zz1;
        z0[i] = (int64_t)zz0; z1[i] = (int64_t)zz1; r0[i] = rr0; r1[i] = rr1;
        double ee0 = 16.0 * rr0 * rr0, ee1 = 16.0 * rr1 * rr1;
        e0[i] = ee0; e1[i] = ee1;
        d0[i] = 16.0 * (1.0 - 2.0 * fabs(rr0)); d1[i] = 16.0 * (1.0 - 2.0 * fabs(rr1));
        if (z0[i] & 1) p0_mask |= (1u << i);
        if (z1[i] & 1) p1_mask |= (1u << i);
        base += 0.5 * (ee0 + ee1); min_lb += (ee0 < ee1 ? ee0 : ee1);
        a_f32[i] = (float)(0.5 * (ee0 - ee1));
    }
    double cur_best = *best_d2, cush = 1e-4 * base + 1e-3;
    if (min_lb >= cur_best + cush) return;
    float thresh_f32 = (float)(base - cur_best - cush);
    float32x4_t v_a[32];
    for (int i = 0; i < 32; i++) v_a[i] = vdupq_n_f32(a_f32[i]);
    for (int g = 0; g < 256; g++) {
        float32x4_t x[32];
        for (int i = 0; i < 32; i++)
            x[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_a[i]), vld1q_u32(QUAD32_SIGN_BITS[g][i])));
        for (int len = 1; len < 32; len <<= 1)
            for (int i = 0; i < 32; i += (len << 1))
                for (int j = 0; j < len; j++) {
                    float32x4_t u = x[i+j], v = x[i+j+len];
                    x[i+j] = vaddq_f32(u, v); x[i+j+len] = vsubq_f32(u, v);
                }
        float32x4_t vmax = vabsq_f32(x[0]);
        for (int l = 1; l < 32; l++) vmax = vmaxq_f32(vmax, vabsq_f32(x[l]));
        if (vmaxvq_f32(vmax) <= thresh_f32) continue;
        for (int l = 0; l < 32; l++) {
            float vals[4]; vst1q_f32(vals, x[l]);
            for (int lane = 0; lane < 4; lane++) {
                float h = vals[lane];
                if (fabsf(h) <= thresh_f32) continue;
                uint32_t bcw = QUAD32_MASKS[4*g + lane] ^ LIN32_MASKS[l];
                for (int beta = 0; beta < 2; beta++) {
                    if (base + (beta == 0 ? (double)h : -(double)h) >= cur_best + cush) continue;
                    uint32_t cw = beta ? (bcw ^ 0xFFFFFFFFu) : bcw;
                    double sc = 0.0;
                    int par = __builtin_popcount((cw & p1_mask) | ((~cw) & p0_mask)) & 1;
                    double md = 1e300; int jf = 0;
                    for (int i = 0; i < 32; i++) {
                        int bi = (cw >> i) & 1u;
                        sc += bi ? e1[i] : e0[i];
                        if (par) { double di = bi ? d1[i] : d0[i]; if (di < md) { md = di; jf = i; } }
                    }
                    if ((par ? (sc + md) : sc) < cur_best + 1e-12) {
                        int64_t pt[32]; double ed2 = 0.0;
                        for (int i = 0; i < 32; i++) {
                            int bi = (cw >> i) & 1u;
                            int64_t zi = bi ? z1[i] : z0[i];
                            if (par && i == jf) zi += ((bi ? r1[i] : r0[i]) >= 0.0 ? 1 : -1);
                            int64_t pi = 2*bi + 4*zi;
                            pt[i] = pi + offset[i];
                            double diff = y[i] - (double)pi;
                            ed2 += diff * diff;
                        }
                        if (ed2 < cur_best) {
                            cur_best = ed2; memcpy(best_pt, pt, sizeof(pt));
                            thresh_f32 = (float)(base - cur_best - cush);
                        }
                    }
                }
            }
        }
    }
    *best_d2 = cur_best;
}

typedef struct {
    const double *y;
    const int64_t *offset;
    double e_lo, diff_4, inv_lmin;
    double *best_M, *R2;
    int64_t *best_pt;
    uint32_t cw;
    int64_t z_base[32], cur_z[32];
    double u_val[32], e_base[32];
    int n_cand, cand_idx[32];
    double cand_inc1[32];
    uint64_t enum_pts;
} h4_ctx_t;

static void enum_h4_dfs(h4_ctx_t *ctx, int pos, int par, double cur_euc) {
    if (cur_euc > *(ctx->R2) + 1e-11) return;
    if (pos == ctx->n_cand) {
        if (par != 0) return;
        ctx->enum_pts++;
        double d[32]; int64_t pt[32];
        for (int i = 0; i < 32; i++) {
            int bi = (ctx->cw >> i) & 1u;
            int64_t pi = 2*bi + 4*ctx->cur_z[i];
            pt[i] = pi + ctx->offset[i];
            d[i] = ctx->y[i] - (double)pi;
        }
        double val = eval_quad_H4off(d, ctx->e_lo, ctx->diff_4);
        if (val < *(ctx->best_M)) {
            *(ctx->best_M) = val;
            *(ctx->R2) = val * ctx->inv_lmin;
            memcpy(ctx->best_pt, pt, 32 * sizeof(int64_t));
        }
        return;
    }
    int idx = ctx->cand_idx[pos];
    ctx->cur_z[idx] = ctx->z_base[idx];
    enum_h4_dfs(ctx, pos + 1, par, cur_euc);
    double u = ctx->u_val[idx], eb = ctx->e_base[idx];
    int64_t zb = ctx->z_base[idx];
    int sgn = ((u - (double)zb) >= 0.0 ? 1 : -1);
    for (int step = 1; step <= 4; step++) {
        int dzs[2] = { sgn * step, -sgn * step };
        for (int t = 0; t < 2; t++) {
            int64_t zn = zb + dzs[t];
            double rn = u - (double)zn;
            double ne = cur_euc - eb + 16.0 * rn * rn;
            if (ne <= *(ctx->R2) + 1e-11) {
                ctx->cur_z[idx] = zn;
                enum_h4_dfs(ctx, pos + 1, par ^ (step & 1), ne);
            }
        }
    }
    ctx->cur_z[idx] = zb;
}

static double cvp_h4off_exact(const double x[32], double eps, int64_t best_pt[32], double *d0_out, uint64_t *epts_out) {
    double e_hi = exp(2.0 * sqrt(3.0) * eps);
    double e_lo = exp(-2.0 * eps / sqrt(3.0));
    double diff_4 = 0.25 * (e_hi - e_lo);
    double lmin = (e_lo < e_hi) ? e_lo : e_hi;
    double inv_lmin = 1.0 / lmin;

    /* Undeformed exact CVP for x */
    double d0 = 1e300;
    int64_t off_ev[32], off_od[32]; double y_ev[32], y_od[32];
    for (int m = 0; m < 32; m++) {
        for (int i = 0; i < 32; i++) {
            off_ev[i] = SHIFTS[m][i]; off_od[i] = SHIFTS[m][i] + 1;
            y_ev[i] = x[i] - SHIFTS_D[m][i]; y_od[i] = y_ev[i] - 1.0;
        }
        decode_half_euc(y_ev, off_ev, &d0, best_pt);
        decode_half_euc(y_od, off_od, &d0, best_pt);
    }
    *d0_out = d0;

    double dv0[32];
    for (int i = 0; i < 32; i++) dv0[i] = x[i] - (double)best_pt[i];
    double best_M = eval_quad_H4off(dv0, e_lo, diff_4);

    for (int m = 0; m < 32; m++) {
        for (int half = 0; half < 2; half++) {
            double y[32]; int64_t off[32];
            for (int i = 0; i < 32; i++) {
                off[i] = SHIFTS[m][i] + half;
                y[i] = x[i] - SHIFTS_D[m][i] - (double)half;
            }
            double e0[32], e1[32], d0c[32], d1c[32], u0a[32], u1a[32];
            int64_t z0[32], z1[32];
            uint32_t p0_mask = 0, p1_mask = 0;
            double base = 0.0, min_lb = 0.0;
            float a_f32[32];
            for (int i = 0; i < 32; i++) {
                double u0 = 0.25 * y[i], u1 = u0 - 0.5;
                double zz0 = rint(u0), zz1 = rint(u1);
                double rr0 = u0 - zz0, rr1 = u1 - zz1;
                u0a[i] = u0; u1a[i] = u1; z0[i] = (int64_t)zz0; z1[i] = (int64_t)zz1;
                double ee0 = 16.0 * rr0 * rr0, ee1 = 16.0 * rr1 * rr1;
                e0[i] = ee0; e1[i] = ee1;
                d0c[i] = 16.0 * (1.0 - 2.0 * fabs(rr0)); d1c[i] = 16.0 * (1.0 - 2.0 * fabs(rr1));
                if (z0[i] & 1) p0_mask |= (1u << i);
                if (z1[i] & 1) p1_mask |= (1u << i);
                base += 0.5 * (ee0 + ee1); min_lb += (ee0 < ee1 ? ee0 : ee1);
                a_f32[i] = (float)(0.5 * (ee0 - ee1));
            }
            double R2 = best_M * inv_lmin, cush = 1e-4 * base + 1e-3;
            if (min_lb >= R2 + cush) continue;
            float thresh_f32 = (float)(base - R2 - cush);
            float32x4_t v_a[32];
            for (int i = 0; i < 32; i++) v_a[i] = vdupq_n_f32(a_f32[i]);
            for (int g = 0; g < 256; g++) {
                float32x4_t vx[32];
                for (int i = 0; i < 32; i++)
                    vx[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v_a[i]), vld1q_u32(QUAD32_SIGN_BITS[g][i])));
                for (int len = 1; len < 32; len <<= 1)
                    for (int i = 0; i < 32; i += (len << 1))
                        for (int j = 0; j < len; j++) {
                            float32x4_t u = vx[i+j], v = vx[i+j+len];
                            vx[i+j] = vaddq_f32(u, v); vx[i+j+len] = vsubq_f32(u, v);
                        }
                float32x4_t vmax = vabsq_f32(vx[0]);
                for (int l = 1; l < 32; l++) vmax = vmaxq_f32(vmax, vabsq_f32(vx[l]));
                if (vmaxvq_f32(vmax) <= thresh_f32) continue;
                for (int l = 0; l < 32; l++) {
                    float vals[4]; vst1q_f32(vals, vx[l]);
                    for (int lane = 0; lane < 4; lane++) {
                        float h = vals[lane];
                        if (fabsf(h) <= thresh_f32) continue;
                        uint32_t bcw = QUAD32_MASKS[4*g + lane] ^ LIN32_MASKS[l];
                        for (int beta = 0; beta < 2; beta++) {
                            if (base + (beta == 0 ? (double)h : -(double)h) >= R2 + cush) continue;
                            uint32_t cw = beta ? (bcw ^ 0xFFFFFFFFu) : bcw;
                            double sc = 0.0;
                            int par = __builtin_popcount((cw & p1_mask) | ((~cw) & p0_mask)) & 1;
                            double md = 1e300;
                            for (int i = 0; i < 32; i++) {
                                int bi = (cw >> i) & 1u;
                                sc += bi ? e1[i] : e0[i];
                                if (par) { double di = bi ? d1c[i] : d0c[i]; if (di < md) md = di; }
                            }
                            if ((par ? (sc + md) : sc) > R2 + 1e-11) continue;
                            h4_ctx_t ctx;
                            ctx.y = y; ctx.offset = off; ctx.e_lo = e_lo; ctx.diff_4 = diff_4;
                            ctx.inv_lmin = inv_lmin; ctx.best_M = &best_M; ctx.R2 = &R2;
                            ctx.best_pt = best_pt; ctx.cw = cw; ctx.n_cand = 0; ctx.enum_pts = 0;
                            for (int i = 0; i < 32; i++) {
                                int bi = (cw >> i) & 1u;
                                ctx.z_base[i] = bi ? z1[i] : z0[i];
                                ctx.cur_z[i] = ctx.z_base[i];
                                ctx.u_val[i] = bi ? u1a[i] : u0a[i];
                                ctx.e_base[i] = bi ? e1[i] : e0[i];
                                double di = bi ? d1c[i] : d0c[i];
                                if (sc + di <= R2 + 1e-11) {
                                    ctx.cand_idx[ctx.n_cand] = i;
                                    ctx.cand_inc1[ctx.n_cand] = di;
                                    ctx.n_cand++;
                                }
                            }
                            for (int a = 0; a < ctx.n_cand; a++)
                                for (int b = a + 1; b < ctx.n_cand; b++)
                                    if (ctx.cand_inc1[b] < ctx.cand_inc1[a]) {
                                        int ti = ctx.cand_idx[a]; ctx.cand_idx[a] = ctx.cand_idx[b]; ctx.cand_idx[b] = ti;
                                        double td = ctx.cand_inc1[a]; ctx.cand_inc1[a] = ctx.cand_inc1[b]; ctx.cand_inc1[b] = td;
                                    }
                            double old_R2 = R2;
                            enum_h4_dfs(&ctx, 0, par, sc);
                            *epts_out += ctx.enum_pts;
                            if (R2 < old_R2) thresh_f32 = (float)(base - R2 - cush);
                        }
                    }
                }
            }
        }
    }
    return best_M;
}

typedef struct { uint64_t s[4]; } rng_t;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(rng_t *r, uint64_t seed) { uint64_t x = seed; for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x); }
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t res = rotl64(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45); return res;
}
static inline double rng_u01(rng_t *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

typedef struct {
    double eps, g_scale;
    int N; uint64_t seed;
    double sg0, sg02, sgp, sgp2, sdg, sdg2;
    uint64_t merr, epts;
} w_t;

static void *worker(void *arg) {
    w_t *w = (w_t *)arg;
    rng_t r; rng_seed(&r, w->seed);
    for (int s = 0; s < w->N; s++) {
        double x[32]; for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_u01(&r);
        int64_t pt[32]; double d0 = 0.0;
        double dp = cvp_h4off_exact(x, w->eps, pt, &d0, &w->epts);
        if (!in_L5_exact(pt)) { w->merr++; continue; }
        double g0 = d0 * w->g_scale, gp = dp * w->g_scale, dg = gp - g0;
        w->sg0 += g0; w->sg02 += g0*g0;
        w->sgp += gp; w->sgp2 += gp*gp;
        w->sdg += dg; w->sdg2 += dg*dg;
    }
    return NULL;
}

int main(int argc, char **argv) {
    init_tables();
    if (argc >= 2 && strcmp(argv[1], "oracle_h4") == 0) {
        double eps = atof(argv[2]);
        int N = atoi(argv[3]);
        uint64_t seed = strtoull(argv[4], NULL, 10);
        double e_hi = exp(2.0 * sqrt(3.0) * eps), e_lo = exp(-2.0 * eps / sqrt(3.0));
        if (fabs(e_hi * e_lo * e_lo * e_lo - 1.0) > 1e-14) { fprintf(stderr, "FATAL det(M4)!=1\n"); return 9; }
        rng_t r; rng_seed(&r, seed);
        uint64_t epts = 0;
        for (int s = 0; s < N; s++) {
            double x[32]; for (int i = 0; i < 32; i++) x[i] = 8.0 * rng_u01(&r);
            int64_t pt[32]; double d0 = 0.0;
            double dp = cvp_h4off_exact(x, eps, pt, &d0, &epts);
            if (!in_L5_exact(pt)) { fprintf(stderr, "FATAL mem err\n"); return 2; }
            printf("H4 %d %.17g\nX", s, dp);
            for (int i = 0; i < 32; i++) printf(" %.17g", x[i]);
            printf("\nV");
            for (int i = 0; i < 32; i++) printf(" %lld", (long long)pt[i]);
            printf("\n");
        }
        return 0;
    }
    double eps = atof(argv[1]);
    double e_hi = exp(2.0 * sqrt(3.0) * eps), e_lo = exp(-2.0 * eps / sqrt(3.0));
    if (fabs(e_hi * e_lo * e_lo * e_lo - 1.0) > 1e-14) { fprintf(stderr, "FATAL det(M4)!=1\n"); return 9; }
    int N = atoi(argv[2]);
    int nt = atoi(argv[3]);
    uint64_t seed = strtoull(argv[4], NULL, 10);
    const char *out_json = (argc >= 6) ? argv[5] : NULL;
    double g_scale = pow(2.0, 5.0 / 16.0) / (8.0 * 32.0);

    struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
    pthread_t *th = calloc((size_t)nt, sizeof(pthread_t));
    w_t *ws = calloc((size_t)nt, sizeof(w_t));
    for (int t = 0; t < nt; t++) {
        ws[t].eps = eps; ws[t].g_scale = g_scale;
        ws[t].N = N / nt + (t < (N % nt) ? 1 : 0);
        ws[t].seed = seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1));
        pthread_create(&th[t], NULL, worker, &ws[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double el = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

    double sg0=0, sg02=0, sgp=0, sgp2=0, sdg=0, sdg2=0; uint64_t merr=0, epts=0;
    for (int t = 0; t < nt; t++) {
        sg0 += ws[t].sg0; sg02 += ws[t].sg02; sgp += ws[t].sgp; sgp2 += ws[t].sgp2;
        sdg += ws[t].sdg; sdg2 += ws[t].sdg2; merr += ws[t].merr; epts += ws[t].epts;
    }
    if (merr) { fprintf(stderr, "FATAL mem err\n"); return 2; }
    double m0 = sg0/N, se0 = sqrt(fmax(0.0, sg02/N - m0*m0)/N);
    double mp = sgp/N, sep = sqrt(fmax(0.0, sgp2/N - mp*mp)/N);
    double md = sdg/N, sed = sqrt(fmax(0.0, sdg2/N - md*md)/N);
    printf("[O_H4off_1side eps=%+.3f N=%6d %.2fs avg_enum=%.1f] G0=%.7f G_eps=%.7f | dG=%+.8f +/- %.8f (%+.2fs)\n",
           eps, N, el, (double)epts / N, m0, mp, md, sed, md / sed);
    if (out_json) {
        FILE *fp = fopen(out_json, "w");
        fprintf(fp, "{\n  \"matrix\": \"O_H4off\", \"eps\": %.8f, \"N\": %d, \"seed\": %llu,\n", eps, N, (unsigned long long)seed);
        fprintf(fp, "  \"elapsed_seconds\": %.4f, \"avg_enum_pts\": %.2f, \"membership_errors\": 0,\n", el, (double)epts / N);
        fprintf(fp, "  \"G0\": %.12f, \"G0_se\": %.12f, \"G_eps\": %.12f, \"G_eps_se\": %.12f,\n", m0, se0, mp, sep);
        fprintf(fp, "  \"dG\": %.12f, \"dG_se\": %.12f, \"z_dG\": %.4f\n}\n", md, sed, md / sed);
        fclose(fp);
    }
    free(th); free(ws);
    return 0;
}
