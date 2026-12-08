/*
 * bw16_cert_iv.c — 100% Rigorous Outward-Rounded IEEE-754 Directed-Rounding Interval Certifier
 * for 16D BW_16 Periodic Local Crystallization (Outward-Rounded Interval Certification).
 *
 * Compile with:
 *   clang -O3 -Wall -Wextra -Werror -frounding-math -fno-fast-math -ffp-contract=off \
 *         -fPIC -shared bw16_cert_iv.c -o libbw16_cert_iv.dylib -lm
 *
 * Rigor guarantees (ZERO trust in float64 rounding or libm sin/cos):
 *   1. Compiled with -frounding-math -fno-fast-math -ffp-contract=off (strict IEEE-754 constrained FP).
 *   2. Runtime hardware FPCR self-test verifying BOTH scalar and AArch64 NEON float64x2_t
 *      strictly obey FE_UPWARD and FE_DOWNWARD!
 *   3. Self-contained exact-integer range reduction + interval Taylor cos/sin on |theta| <= pi/4.
 *   4. Exact 50-dps precomputed e(x), o(x) tables + exact analytic Lipschitz cushion (1/3)*X/(M-1),
 *      with exact-keyed per-call cache on (is_r8, (v . k0_num) mod 2^20) and support-grouped
 *      L1-cache NEON accumulation (240 supports x 128 signs for R_12^+, 30x64 + 240x1 for R_8^+).
 *   5. Exact algebraic PSD witnesses Sigma = A_Sig^T A_Sig >= 0, Gamma = A_Gam^T A_Gam >= 0.
 *   6. Exact bit-verified skew-partial-transpose symmetry on N (N = N^T = -N^{PT}, zero width).
 *   7. Rump's outward-rounded congruence C = Q * H * Q^T with strict Gershgorin diagonal dominance
 *      using separate noinline NEON-accelerated FE_UPWARD / FE_DOWNWARD passes!
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fenv.h>
#pragma STDC FENV_ACCESS ON
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
    double lo;
    double hi;
} iv_t;

/* Support group: all vectors in a group share exact nonzero indices `idx` and `pair_id`! */
typedef struct {
    int is_r8;
    int nnz;
    int npairs;
    int np2;              /* npairs rounded up to even (<= 46) for NEON */
    uint8_t idx[10];
    uint8_t pair_id[48];
    int n_vecs;
    int8_t *v_val;        /* [n_vecs * 10] in {-2, -1, 1, 2} */
    double *p_val;        /* [n_vecs * 48] exact signed powers of 2, 0-padded */
} SupportGroup;

typedef struct {
    int n_groups_r8;
    int n_groups_tot;
    SupportGroup *groups;
    int sym_idx[16][16];
} LatticeShells;

/* ============================================================================
 * Hardware-Verified Directed-Rounding Primitives (Scalar + AArch64 NEON)
 * ============================================================================ */

static inline double barrier_d(double x) {
    __asm__ volatile("" : "+w"(x));
    return x;
}

static inline void set_round_up(void) {
    fesetround(FE_UPWARD);
    __asm__ volatile("" ::: "memory");
}

static inline void set_round_dn(void) {
    fesetround(FE_DOWNWARD);
    __asm__ volatile("" ::: "memory");
}

static inline void set_round_near(void) {
    fesetround(FE_TONEAREST);
    __asm__ volatile("" ::: "memory");
}

static int verify_round_up_active(void) {
    double u  = barrier_d(1.0) + barrier_d(1e-17);
    double un = barrier_d(-1.0) + barrier_d(-1e-17);
    int ok = (fegetround() == FE_UPWARD) && (u > 1.0) && (un == -1.0);
#if defined(__aarch64__)
    double va_arr[2] = {barrier_d(1.0), barrier_d(-1.0)};
    double vb_arr[2] = {barrier_d(1e-17), barrier_d(-1e-17)};
    float64x2_t vr = vaddq_f64(vld1q_f64(va_arr), vld1q_f64(vb_arr));
    double vo[2];
    vst1q_f64(vo, vr);
    ok = ok && (vo[0] > 1.0) && (vo[1] == -1.0);
#endif
    return ok;
}

static int verify_round_dn_active(void) {
    double d  = barrier_d(1.0) + barrier_d(1e-17);
    double dn = barrier_d(-1.0) + barrier_d(-1e-17);
    int ok = (fegetround() == FE_DOWNWARD) && (d == 1.0) && (dn < -1.0);
#if defined(__aarch64__)
    double va_arr[2] = {barrier_d(1.0), barrier_d(-1.0)};
    double vb_arr[2] = {barrier_d(1e-17), barrier_d(-1e-17)};
    float64x2_t vr = vaddq_f64(vld1q_f64(va_arr), vld1q_f64(vb_arr));
    double vo[2];
    vst1q_f64(vo, vr);
    ok = ok && (vo[0] == 1.0) && (vo[1] < -1.0);
#endif
    return ok;
}

/* All primitives below ASSUME FE_UPWARD is active! */
static inline double up_add(double a, double b) { return a + b; }
static inline double dn_add(double a, double b) { return -((-a) + (-b)); }
static inline double up_sub(double a, double b) { return a - b; }
static inline double dn_sub(double a, double b) { return -(b - a); }
static inline double up_mul(double a, double b) { return a * b; }
static inline double dn_mul(double a, double b) { return -((-a) * b); }
static inline double up_div(double a, double b) { return a / b; }
static inline double dn_div(double a, double b) { return -((-a) / b); }

static inline iv_t iv_make(double lo, double hi) {
    iv_t r = {lo, hi};
    return r;
}

static inline iv_t iv_neg(iv_t x) {
    iv_t r = {-x.hi, -x.lo};
    return r;
}

static inline iv_t iv_add(iv_t a, iv_t b) {
    iv_t r = {dn_add(a.lo, b.lo), up_add(a.hi, b.hi)};
    return r;
}

static inline iv_t iv_sub(iv_t a, iv_t b) {
    iv_t r = {dn_sub(a.lo, b.hi), up_sub(a.hi, b.lo)};
    return r;
}

static inline iv_t iv_mul(iv_t a, iv_t b) {
    double l1 = dn_mul(a.lo, b.lo);
    double l2 = dn_mul(a.lo, b.hi);
    double l3 = dn_mul(a.hi, b.lo);
    double l4 = dn_mul(a.hi, b.hi);
    double lo = l1;
    if (l2 < lo) lo = l2;
    if (l3 < lo) lo = l3;
    if (l4 < lo) lo = l4;

    double u1 = up_mul(a.lo, b.lo);
    double u2 = up_mul(a.lo, b.hi);
    double u3 = up_mul(a.hi, b.lo);
    double u4 = up_mul(a.hi, b.hi);
    double hi = u1;
    if (u2 > hi) hi = u2;
    if (u3 > hi) hi = u3;
    if (u4 > hi) hi = u4;

    iv_t r = {lo, hi};
    return r;
}

/* Assumes b.lo > 0.0 */
static inline iv_t iv_div_pos(iv_t a, iv_t b) {
    double lo = (a.lo >= 0.0) ? dn_div(a.lo, b.hi) : dn_div(a.lo, b.lo);
    double hi = (a.hi >= 0.0) ? up_div(a.hi, b.lo) : up_div(a.hi, b.hi);
    iv_t r = {lo, hi};
    return r;
}

static inline iv_t iv_scale_int(iv_t x, int k) {
    if (k == 0) return iv_make(0.0, 0.0);
    if (k == 1) return x;
    if (k == -1) return iv_neg(x);
    double kd = (double)k;
    if (k > 0) return iv_make(dn_mul(x.lo, kd), up_mul(x.hi, kd));
    return iv_make(dn_mul(x.hi, kd), up_mul(x.lo, kd));
}

/* ============================================================================
 * Self-Contained Outward-Rounded cos(2*pi*N/2^20), sin(2*pi*N/2^20) (ZERO libm!)
 * ============================================================================ */

static iv_t g_inv_fact[17];
static int g_inv_fact_init = 0;

static void init_inv_fact_under_up(void) {
    if (g_inv_fact_init) return;
    double fact = 1.0;
    g_inv_fact[0] = iv_make(1.0, 1.0);
    g_inv_fact[1] = iv_make(1.0, 1.0);
    for (int k = 2; k <= 16; k++) {
        fact *= (double)k;
        g_inv_fact[k] = iv_make(dn_div(1.0, fact), up_div(1.0, fact));
    }
    g_inv_fact_init = 1;
}

static inline void cos_sin_2pi_dyadic(int64_t N, iv_t twopi, iv_t *out_c, iv_t *out_s) {
    int64_t r = N & ((1LL << 20) - 1);
    int64_t q = ((r + (1LL << 17)) >> 18) & 3;
    int64_t rem = r - (q << 18);
    if (rem >= (1LL << 19)) rem -= (1LL << 20);
    double y = (double)rem * (1.0 / 1048576.0);
    iv_t theta = (y >= 0.0)
        ? iv_make(dn_mul(y, twopi.lo), up_mul(y, twopi.hi))
        : iv_make(dn_mul(y, twopi.hi), up_mul(y, twopi.lo));

    iv_t t2 = iv_mul(theta, theta);
    if (t2.lo < 0.0) t2.lo = 0.0;

    iv_t c = g_inv_fact[16];
    c = iv_sub(g_inv_fact[14], iv_mul(t2, c));
    c = iv_sub(g_inv_fact[12], iv_mul(t2, c));
    c = iv_sub(g_inv_fact[10], iv_mul(t2, c));
    c = iv_sub(g_inv_fact[8],  iv_mul(t2, c));
    c = iv_sub(g_inv_fact[6],  iv_mul(t2, c));
    c = iv_sub(g_inv_fact[4],  iv_mul(t2, c));
    c = iv_sub(g_inv_fact[2],  iv_mul(t2, c));
    c = iv_sub(iv_make(1.0, 1.0), iv_mul(t2, c));
    c = iv_add(c, iv_make(-1e-17, 1e-17));

    iv_t sp = g_inv_fact[15];
    sp = iv_sub(g_inv_fact[13], iv_mul(t2, sp));
    sp = iv_sub(g_inv_fact[11], iv_mul(t2, sp));
    sp = iv_sub(g_inv_fact[9],  iv_mul(t2, sp));
    sp = iv_sub(g_inv_fact[7],  iv_mul(t2, sp));
    sp = iv_sub(g_inv_fact[5],  iv_mul(t2, sp));
    sp = iv_sub(g_inv_fact[3],  iv_mul(t2, sp));
    sp = iv_sub(iv_make(1.0, 1.0), iv_mul(t2, sp));
    iv_t s = iv_add(iv_mul(theta, sp), iv_make(-1e-16, 1e-16));

    iv_t rc, rs;
    if (q == 0)      { rc = c;          rs = s;          }
    else if (q == 1) { rc = iv_neg(s);  rs = c;          }
    else if (q == 2) { rc = iv_neg(c);  rs = iv_neg(s);  }
    else             { rc = s;          rs = iv_neg(c);  }

    if (rc.lo < -1.0) rc.lo = -1.0;
    if (rc.hi >  1.0) rc.hi =  1.0;
    if (rs.lo < -1.0) rs.lo = -1.0;
    if (rs.hi >  1.0) rs.hi =  1.0;
    *out_c = rc;
    *out_s = rs;
}

/* ============================================================================
 * Exported API 0: Self-Test & Support-Grouped Shell Preprocessing
 * ============================================================================ */

int bw16_fenv_self_test(void) {
    set_round_up();
    int ok_up = verify_round_up_active();
    double a1 = up_add(1.0, 1e-17);
    double d1 = dn_add(1.0, 1e-17);
    double a2 = up_sub(1.0, 1e-17);
    double d2 = dn_sub(1.0, 1e-17);
    double one_plus = 1.0 + 2.220446049250313e-16;
    double um  = up_mul(one_plus, one_plus);
    double dm  = dn_mul(one_plus, one_plus);
    double umn = up_mul(-one_plus, one_plus);
    double dmn = dn_mul(-one_plus, one_plus);
    double ud  = up_div(1.0, 3.0);
    double dd  = dn_div(1.0, 3.0);

    set_round_dn();
    int ok_dn = verify_round_dn_active();
    set_round_near();

    int ok = ok_up && ok_dn
        && (a1 > 1.0) && (d1 == 1.0)
        && (a2 == 1.0) && (d2 < 1.0)
        && (um > dm) && (umn > dmn) && (ud > dd);
    return ok ? 1 : 0;
}

void bw16_test_cos_sin(int64_t N, double twopi_lo, double twopi_hi, double *out4) {
    set_round_up();
    init_inv_fact_under_up();
    iv_t c, s;
    cos_sin_2pi_dyadic(N, iv_make(twopi_lo, twopi_hi), &c, &s);
    set_round_near();
    out4[0] = c.lo;
    out4[1] = c.hi;
    out4[2] = s.lo;
    out4[3] = s.hi;
}

static int build_shell_groups(
    const int64_t *vecs, int n_vecs, int is_r8,
    const int sym_idx[16][16],
    SupportGroup **out_groups, int *out_ng
) {
    /* Bucket by 16-bit nonzero support mask (exact!) */
    int *mask_to_gid = (int *)malloc(65536 * sizeof(int));
    if (!mask_to_gid) return -1;
    for (int i = 0; i < 65536; i++) mask_to_gid[i] = -1;

    int cap = 512, ng = 0;
    SupportGroup *grps = (SupportGroup *)calloc((size_t)cap, sizeof(SupportGroup));
    int *caps = (int *)calloc((size_t)cap, sizeof(int));

    for (int vi = 0; vi < n_vecs; vi++) {
        const int64_t *row = vecs + (size_t)vi * 16;
        uint16_t mask = 0;
        int cnt = 0;
        uint8_t idx_tmp[10];
        int8_t val_tmp[10];
        for (int j = 0; j < 16; j++) {
            if (row[j] != 0) {
                if (cnt >= 10 || row[j] < -2 || row[j] > 2) {
                    free(mask_to_gid); free(grps); free(caps);
                    return -2;
                }
                mask |= (uint16_t)(1u << j);
                idx_tmp[cnt] = (uint8_t)j;
                val_tmp[cnt] = (int8_t)row[j];
                cnt++;
            }
        }
        int gid = mask_to_gid[mask];
        if (gid < 0) {
            if (ng == cap) {
                cap *= 2;
                grps = (SupportGroup *)realloc(grps, (size_t)cap * sizeof(SupportGroup));
                caps = (int *)realloc(caps, (size_t)cap * sizeof(int));
            }
            gid = ng++;
            mask_to_gid[mask] = gid;
            SupportGroup *g = &grps[gid];
            memset(g, 0, sizeof(SupportGroup));
            g->is_r8 = is_r8;
            g->nnz = cnt;
            memcpy(g->idx, idx_tmp, (size_t)cnt);
            int np = 0;
            for (int p = 0; p < cnt; p++) {
                for (int q = p; q < cnt; q++) {
                    g->pair_id[np++] = (uint8_t)sym_idx[idx_tmp[p]][idx_tmp[q]];
                }
            }
            g->npairs = np;
            g->np2 = (np + 1) & ~1;
            caps[gid] = 16;
            g->v_val = (int8_t *)calloc((size_t)caps[gid] * 10, sizeof(int8_t));
            g->p_val = (double *)calloc((size_t)caps[gid] * 48, sizeof(double));
        }
        SupportGroup *g = &grps[gid];
        if (g->n_vecs == caps[gid]) {
            int oldc = caps[gid];
            caps[gid] *= 2;
            g->v_val = (int8_t *)realloc(g->v_val, (size_t)caps[gid] * 10 * sizeof(int8_t));
            g->p_val = (double *)realloc(g->p_val, (size_t)caps[gid] * 48 * sizeof(double));
            memset(g->v_val + oldc * 10, 0, (size_t)(caps[gid] - oldc) * 10 * sizeof(int8_t));
            memset(g->p_val + oldc * 48, 0, (size_t)(caps[gid] - oldc) * 48 * sizeof(double));
        }
        int s = g->n_vecs++;
        memcpy(g->v_val + s * 10, val_tmp, (size_t)cnt);
        double *pv = g->p_val + s * 48;
        int np = 0;
        for (int p = 0; p < cnt; p++) {
            for (int q = p; q < cnt; q++) {
                pv[np++] = (double)(val_tmp[p] * val_tmp[q]);
            }
        }
        for (int p = np; p < 48; p++) pv[p] = 0.0;
    }

    free(mask_to_gid);
    free(caps);
    *out_groups = grps;
    *out_ng = ng;
    return 0;
}

void *bw16_shells_create(const int64_t *rel8, int n_r8, const int64_t *rel12, int n_r12) {
    LatticeShells *sh = (LatticeShells *)calloc(1, sizeof(LatticeShells));
    if (!sh) return NULL;
    int k_idx = 0;
    for (int a = 0; a < 16; a++) {
        for (int b = a; b < 16; b++) {
            sh->sym_idx[a][b] = k_idx;
            sh->sym_idx[b][a] = k_idx;
            k_idx++;
        }
    }
    SupportGroup *g8 = NULL, *g12 = NULL;
    int ng8 = 0, ng12 = 0;
    if (build_shell_groups(rel8, n_r8, 1, sh->sym_idx, &g8, &ng8) != 0) { free(sh); return NULL; }
    if (build_shell_groups(rel12, n_r12, 0, sh->sym_idx, &g12, &ng12) != 0) { free(g8); free(sh); return NULL; }

    sh->n_groups_r8 = ng8;
    sh->n_groups_tot = ng8 + ng12;
    sh->groups = (SupportGroup *)calloc((size_t)sh->n_groups_tot, sizeof(SupportGroup));
    memcpy(sh->groups, g8, (size_t)ng8 * sizeof(SupportGroup));
    memcpy(sh->groups + ng8, g12, (size_t)ng12 * sizeof(SupportGroup));
    free(g8);
    free(g12);
    return (void *)sh;
}

void bw16_shells_free(void *ptr) {
    if (!ptr) return;
    LatticeShells *sh = (LatticeShells *)ptr;
    for (int i = 0; i < sh->n_groups_tot; i++) {
        free(sh->groups[i].v_val);
        free(sh->groups[i].p_val);
    }
    free(sh->groups);
    free(sh);
}

/* ============================================================================
 * Exported API 1: Support-Grouped L1-Cache NEON Outward-Rounded Assembly!
 * ============================================================================ */

typedef struct {
    int32_t key;
    iv_t w_vv, w_I, ds_vv, ds_I;
    double w_z_vv, w_z_I;
} PhaseCacheEntry;

#define PHASE_CACHE_BITS 11
#define PHASE_CACHE_SIZE (1 << PHASE_CACHE_BITS)

int bw16_assemble_blocks_iv(
    const void *shells_ptr,
    const int64_t *k0_num,
    int use_r8_only,
    int n_pts,
    const double *e8_lo, const double *e8_hi,
    const double *o8_lo, const double *o8_hi, double cush8_hi,
    const double *e12_lo, const double *e12_hi,
    const double *o12_lo, const double *o12_hi, double cush12_hi,
    const double *const_iv,
    double *M0_lo, double *M0_hi,
    double *G_lo,  double *G_hi,
    double *Z_lo,  double *Z_hi
) {
    const LatticeShells *sh = (const LatticeShells *)shells_ptr;
    set_round_up();
    if (!verify_round_up_active()) {
        set_round_near();
        return -10;
    }
    init_inv_fact_under_up();

    iv_t twopi   = iv_make(const_iv[0], const_iv[1]);
    double fourpi2_lo = const_iv[2], fourpi2_hi = const_iv[3];
    iv_t cvv8    = iv_make(const_iv[4], const_iv[5]);
    iv_t cI8     = iv_make(const_iv[6], const_iv[7]);
    iv_t cvv12   = iv_make(const_iv[8], const_iv[9]);
    iv_t cI12    = iv_make(const_iv[10], const_iv[11]);
    iv_t r12_flr = iv_make(const_iv[12], const_iv[13]);

    static PhaseCacheEntry pcache[PHASE_CACHE_SIZE];
    for (int i = 0; i < PHASE_CACHE_SIZE; i++) pcache[i].key = -1;

    double M0_sym_hi[136], M0_sym_lo_neg[136];
    double G_sym_hi[16][136], G_sym_lo_neg[16][136];
    double G_sh_hi[16], G_sh_lo_neg[16];
    double QU_hi[136], QU_lo_neg[136];
    static double S_hi[136 * 136];
    static double S_lo_neg[136 * 136];

    memset(M0_sym_hi, 0, sizeof(M0_sym_hi));
    memset(M0_sym_lo_neg, 0, sizeof(M0_sym_lo_neg));
    memset(G_sym_hi, 0, sizeof(G_sym_hi));
    memset(G_sym_lo_neg, 0, sizeof(G_sym_lo_neg));
    memset(G_sh_hi, 0, sizeof(G_sh_hi));
    memset(G_sh_lo_neg, 0, sizeof(G_sh_lo_neg));
    memset(QU_hi, 0, sizeof(QU_hi));
    memset(QU_lo_neg, 0, sizeof(QU_lo_neg));
    memset(S_hi, 0, sizeof(S_hi));
    memset(S_lo_neg, 0, sizeof(S_lo_neg));

    /* L1-cache local group accumulators */
    double loc_M_hi[48], loc_M_ln[48];
    double loc_Q_hi[48], loc_Q_ln[48];
    double loc_G_hi[10][48], loc_G_ln[10][48];
    double loc_S_hi[48 * 48], loc_S_ln[48 * 48];

    double m0_sh_hi = 0.0, m0_sh_lo_neg = 0.0;
    int ng_end = use_r8_only ? sh->n_groups_r8 : sh->n_groups_tot;

    for (int gi = 0; gi < ng_end; gi++) {
        const SupportGroup *g = &sh->groups[gi];
        int is_r8 = g->is_r8;
        int cnt = g->nnz;
        int np = g->npairs;
        int np2 = g->np2;

        memset(loc_M_hi, 0, (size_t)np2 * sizeof(double));
        memset(loc_M_ln, 0, (size_t)np2 * sizeof(double));
        memset(loc_Q_hi, 0, (size_t)np2 * sizeof(double));
        memset(loc_Q_ln, 0, (size_t)np2 * sizeof(double));
        for (int t = 0; t < cnt; t++) {
            memset(loc_G_hi[t], 0, (size_t)np2 * sizeof(double));
            memset(loc_G_ln[t], 0, (size_t)np2 * sizeof(double));
        }
        for (int p = 0; p < np; p++) {
            memset(loc_S_hi + p * 48, 0, (size_t)np2 * sizeof(double));
            memset(loc_S_ln + p * 48, 0, (size_t)np2 * sizeof(double));
        }

        for (int s = 0; s < g->n_vecs; s++) {
            const int8_t *vv = g->v_val + s * 10;
            const double *pv = g->p_val + s * 48;

            int64_t N = 0;
            for (int t = 0; t < cnt; t++) {
                N += (int64_t)vv[t] * k0_num[g->idx[t]];
            }
            int32_t r_mod = (int32_t)(N & ((1LL << 20) - 1));
            int32_t ckey = (r_mod << 1) | is_r8;
            uint32_t slot = ((uint32_t)ckey * 2654435761u) >> (32 - PHASE_CACHE_BITS);
            PhaseCacheEntry *ent = &pcache[slot];

            iv_t w_vv, w_I, ds_vv, ds_I;
            double w_z_vv, w_z_I;
            if (ent->key == ckey) {
                w_vv = ent->w_vv; w_I = ent->w_I;
                ds_vv = ent->ds_vv; ds_I = ent->ds_I;
                w_z_vv = ent->w_z_vv; w_z_I = ent->w_z_I;
            } else {
                iv_t cvv = is_r8 ? cvv8 : cvv12;
                iv_t cI  = is_r8 ? cI8  : cI12;
                const double *elo = is_r8 ? e8_lo : e12_lo;
                const double *ehi = is_r8 ? e8_hi : e12_hi;
                const double *olo = is_r8 ? o8_lo : o12_lo;
                const double *ohi = is_r8 ? o8_hi : o12_hi;
                double cush = is_r8 ? cush8_hi : cush12_hi;

                iv_t c0, s0;
                cos_sin_2pi_dyadic(N, twopi, &c0, &s0);

                iv_t w_iv = iv_sub(iv_make(1.0, 1.0), c0);
                if (w_iv.lo < 0.0) w_iv.lo = 0.0;
                if (w_iv.hi > 2.0) w_iv.hi = 2.0;
                w_vv = iv_mul(w_iv, cvv);
                w_I  = iv_mul(w_iv, cI);

                iv_t ds_iv = iv_mul(twopi, s0);
                ds_vv = iv_mul(ds_iv, cvv);
                ds_I  = iv_mul(ds_iv, cI);

                double g_min = 1e300, g_max = -1e300;
                for (int m = 0; m < n_pts; m++) {
                    iv_t t1 = iv_mul(c0, iv_make(elo[m], ehi[m]));
                    iv_t t2 = iv_mul(s0, iv_make(olo[m], ohi[m]));
                    iv_t gm = iv_sub(t1, t2);
                    if (gm.lo < g_min) g_min = gm.lo;
                    if (gm.hi > g_max) g_max = gm.hi;
                }
                double lo_pre = dn_sub(g_min, cush);
                double hi_pre = up_add(g_max, cush);
                double aL_lo = (lo_pre >= 0.0) ? dn_mul(lo_pre, fourpi2_lo) : dn_mul(lo_pre, fourpi2_hi);
                double aU_hi = (hi_pre >= 0.0) ? up_mul(hi_pre, fourpi2_hi) : up_mul(hi_pre, fourpi2_lo);

                w_z_vv = (aL_lo >= 0.0) ? dn_mul(aL_lo, cvv.lo) : dn_mul(aL_lo, cvv.hi);
                w_z_I  = (aU_hi >= 0.0) ? up_mul(aU_hi, cI.hi)  : up_mul(aU_hi, cI.lo);

                ent->key = ckey;
                ent->w_vv = w_vv; ent->w_I = w_I;
                ent->ds_vv = ds_vv; ent->ds_I = ds_I;
                ent->w_z_vv = w_z_vv; ent->w_z_I = w_z_I;
            }

            m0_sh_hi     = m0_sh_hi + w_I.hi;
            m0_sh_lo_neg = m0_sh_lo_neg + (-w_I.lo);

#if defined(__aarch64__)
            /* Branchless NEON interval scaling:
               For interval [lo, hi] and exact pv, under FE_UPWARD:
                 hi_term = max(lo * pv, hi * pv)
                 ln_term = max((-lo) * pv, (-hi) * pv)  >= -(exact lower bound)! */
            float64x2_t vw_lo  = vdupq_n_f64(w_vv.lo);
            float64x2_t vw_hi  = vdupq_n_f64(w_vv.hi);
            float64x2_t vwn_lo = vdupq_n_f64(-w_vv.lo);
            float64x2_t vwn_hi = vdupq_n_f64(-w_vv.hi);
            float64x2_t vq_p   = vdupq_n_f64(w_z_I);
            float64x2_t vq_n   = vdupq_n_f64(-w_z_I);
            for (int p = 0; p < np2; p += 2) {
                float64x2_t vp = vld1q_f64(pv + p);
                float64x2_t th = vmaxq_f64(vmulq_f64(vw_lo, vp), vmulq_f64(vw_hi, vp));
                float64x2_t tl = vmaxq_f64(vmulq_f64(vwn_lo, vp), vmulq_f64(vwn_hi, vp));
                vst1q_f64(loc_M_hi + p, vaddq_f64(vld1q_f64(loc_M_hi + p), th));
                vst1q_f64(loc_M_ln + p, vaddq_f64(vld1q_f64(loc_M_ln + p), tl));
                vst1q_f64(loc_Q_hi + p, vaddq_f64(vld1q_f64(loc_Q_hi + p), vmulq_f64(vq_p, vp)));
                vst1q_f64(loc_Q_ln + p, vaddq_f64(vld1q_f64(loc_Q_ln + p), vmulq_f64(vq_n, vp)));
            }

            /* Local G_a accumulation (contiguous L1 NEON, zero scatter!) */
            for (int t = 0; t < cnt; t++) {
                int a = g->idx[t];
                int va = vv[t];
                iv_t dsi_a = iv_scale_int(ds_I, va);
                G_sh_hi[a]     = G_sh_hi[a] + dsi_a.hi;
                G_sh_lo_neg[a] = G_sh_lo_neg[a] + (-dsi_a.lo);

                iv_t dsv_a = iv_scale_int(ds_vv, va);
                float64x2_t vg_lo  = vdupq_n_f64(dsv_a.lo);
                float64x2_t vg_hi  = vdupq_n_f64(dsv_a.hi);
                float64x2_t vgn_lo = vdupq_n_f64(-dsv_a.lo);
                float64x2_t vgn_hi = vdupq_n_f64(-dsv_a.hi);
                double *gh = loc_G_hi[t];
                double *gl = loc_G_ln[t];
                for (int p = 0; p < np2; p += 2) {
                    float64x2_t vp = vld1q_f64(pv + p);
                    float64x2_t th = vmaxq_f64(vmulq_f64(vg_lo, vp), vmulq_f64(vg_hi, vp));
                    float64x2_t tl = vmaxq_f64(vmulq_f64(vgn_lo, vp), vmulq_f64(vgn_hi, vp));
                    vst1q_f64(gh + p, vaddq_f64(vld1q_f64(gh + p), th));
                    vst1q_f64(gl + p, vaddq_f64(vld1q_f64(gl + p), tl));
                }
            }

            /* Local S_48x48 accumulation (contiguous L1 NEON upper triangle, zero indirect indexing!) */
            for (int p = 0; p < np; p++) {
                double w_p = w_z_vv * pv[p]; /* exact signed power-of-2 scaling! */
                float64x2_t vwp = vdupq_n_f64(w_p);
                float64x2_t vwn = vdupq_n_f64(-w_p);
                double *rh = loc_S_hi + p * 48;
                double *rl = loc_S_ln + p * 48;
                int q0 = p & ~1;
                for (int q = q0; q < np2; q += 2) {
                    float64x2_t vq = vld1q_f64(pv + q);
                    vst1q_f64(rh + q, vaddq_f64(vld1q_f64(rh + q), vmulq_f64(vwp, vq)));
                    vst1q_f64(rl + q, vaddq_f64(vld1q_f64(rl + q), vmulq_f64(vwn, vq)));
                }
            }
#else
            for (int p = 0; p < np; p++) {
                iv_t term = iv_scale_int(w_vv, (int)pv[p]);
                loc_M_hi[p] = loc_M_hi[p] + term.hi;
                loc_M_ln[p] = loc_M_ln[p] + (-term.lo);
                double qt = w_z_I * pv[p];
                loc_Q_hi[p] = loc_Q_hi[p] + qt;
                loc_Q_ln[p] = loc_Q_ln[p] + (-qt);
            }
            for (int t = 0; t < cnt; t++) {
                int a = g->idx[t];
                iv_t dsi_a = iv_scale_int(ds_I, vv[t]);
                G_sh_hi[a] = G_sh_hi[a] + dsi_a.hi;
                G_sh_lo_neg[a] = G_sh_lo_neg[a] + (-dsi_a.lo);
                iv_t dsv_a = iv_scale_int(ds_vv, vv[t]);
                for (int p = 0; p < np; p++) {
                    iv_t term = iv_scale_int(dsv_a, (int)pv[p]);
                    loc_G_hi[t][p] = loc_G_hi[t][p] + term.hi;
                    loc_G_ln[t][p] = loc_G_ln[t][p] + (-term.lo);
                }
            }
            for (int p = 0; p < np; p++) {
                double w_p = w_z_vv * pv[p];
                double *rh = loc_S_hi + p * 48;
                double *rl = loc_S_ln + p * 48;
                for (int q = p; q < np; q++) {
                    double st = w_p * pv[q];
                    rh[q] = rh[q] + st;
                    rl[q] = rl[q] + (-st);
                }
            }
#endif
        }

        /* Scatter-add ONCE per support group into global 136 / 136x136 arrays! */
        for (int p = 0; p < np; p++) {
            int pid_p = g->pair_id[p];
            M0_sym_hi[pid_p]     = M0_sym_hi[pid_p]     + loc_M_hi[p];
            M0_sym_lo_neg[pid_p] = M0_sym_lo_neg[pid_p] + loc_M_ln[p];
            QU_hi[pid_p]         = QU_hi[pid_p]         + loc_Q_hi[p];
            QU_lo_neg[pid_p]     = QU_lo_neg[pid_p]     + loc_Q_ln[p];

            double *dst_hi = S_hi + pid_p * 136;
            double *dst_ln = S_lo_neg + pid_p * 136;
            const double *src_hi = loc_S_hi + p * 48;
            const double *src_ln = loc_S_ln + p * 48;
            for (int q = p; q < np; q++) {
                int pid_q = g->pair_id[q];
                dst_hi[pid_q] = dst_hi[pid_q] + src_hi[q];
                dst_ln[pid_q] = dst_ln[pid_q] + src_ln[q];
            }
        }
        for (int t = 0; t < cnt; t++) {
            int a = g->idx[t];
            double *dst_hi = G_sym_hi[a];
            double *dst_ln = G_sym_lo_neg[a];
            for (int p = 0; p < np; p++) {
                int pid_p = g->pair_id[p];
                dst_hi[pid_p] = dst_hi[pid_p] + loc_G_hi[t][p];
                dst_ln[pid_p] = dst_ln[pid_p] + loc_G_ln[t][p];
            }
        }
    }

    if (use_r8_only) {
        m0_sh_hi     = m0_sh_hi + r12_flr.hi;
        m0_sh_lo_neg = m0_sh_lo_neg + (-r12_flr.lo);
    }

    iv_t m0_sh = iv_make(-m0_sh_lo_neg, m0_sh_hi);
    for (int i = 0; i < 16; i++) {
        for (int j = i; j < 16; j++) {
            int pid = sh->sym_idx[i][j];
            iv_t v = iv_make(-M0_sym_lo_neg[pid], M0_sym_hi[pid]);
            if (i == j) v = iv_sub(v, m0_sh);
            M0_lo[i * 16 + j] = M0_lo[j * 16 + i] = v.lo;
            M0_hi[i * 16 + j] = M0_hi[j * 16 + i] = v.hi;
        }
    }

    for (int a = 0; a < 16; a++) {
        iv_t gsh = iv_make(-G_sh_lo_neg[a], G_sh_hi[a]);
        double *gl = G_lo + a * 256;
        double *gh = G_hi + a * 256;
        for (int i = 0; i < 16; i++) {
            for (int j = i; j < 16; j++) {
                int pid = sh->sym_idx[i][j];
                iv_t v = iv_make(-G_sym_lo_neg[a][pid], G_sym_hi[a][pid]);
                if (i == j) v = iv_sub(v, gsh);
                gl[i * 16 + j] = gl[j * 16 + i] = v.lo;
                gh[i * 16 + j] = gh[j * 16 + i] = v.hi;
            }
        }
    }

    for (int a = 0; a < 16; a++) {
        for (int i = 0; i < 16; i++) {
            int row_z = a * 16 + i;
            int pid_ai = sh->sym_idx[a][i];
            for (int b = 0; b < 16; b++) {
                int pid_ab = sh->sym_idx[a][b];
                iv_t qu_ab = iv_make(-QU_lo_neg[pid_ab], QU_hi[pid_ab]);
                for (int j = 0; j < 16; j++) {
                    int col_z = b * 16 + j;
                    if (col_z < row_z) continue;
                    int pid_bj = sh->sym_idx[b][j];
                    int r_s = (pid_ai <= pid_bj) ? pid_ai : pid_bj;
                    int c_s = (pid_ai <= pid_bj) ? pid_bj : pid_ai;
                    iv_t v = iv_make(-S_lo_neg[r_s * 136 + c_s], S_hi[r_s * 136 + c_s]);
                    if (i == j) v = iv_sub(v, qu_ab);
                    Z_lo[row_z * 256 + col_z] = Z_lo[col_z * 256 + row_z] = v.lo;
                    Z_hi[row_z * 256 + col_z] = Z_hi[col_z * 256 + row_z] = v.hi;
                }
            }
        }
    }

    set_round_near();
    return 0;
}

/* ============================================================================
 * Fast Hardware-Verified NEON Directed-Rounding 272x272 Matrix Multiply!
 * ============================================================================ */

static inline void matmul_272_kernel(const double *A, const double *BT, double *C) {
#if defined(__aarch64__)
    for (int i = 0; i < 272; i += 2) {
        const double *a0 = A + i * 272;
        const double *a1 = A + (i + 1) * 272;
        double *c0 = C + i * 272;
        double *c1 = C + (i + 1) * 272;
        for (int j = 0; j < 272; j += 4) {
            const double *b0 = BT + (j + 0) * 272;
            const double *b1 = BT + (j + 1) * 272;
            const double *b2 = BT + (j + 2) * 272;
            const double *b3 = BT + (j + 3) * 272;
            float64x2_t s00 = vdupq_n_f64(0.0), s01 = vdupq_n_f64(0.0);
            float64x2_t s02 = vdupq_n_f64(0.0), s03 = vdupq_n_f64(0.0);
            float64x2_t s10 = vdupq_n_f64(0.0), s11 = vdupq_n_f64(0.0);
            float64x2_t s12 = vdupq_n_f64(0.0), s13 = vdupq_n_f64(0.0);
            for (int k = 0; k < 272; k += 2) {
                float64x2_t va0 = vld1q_f64(a0 + k);
                float64x2_t va1 = vld1q_f64(a1 + k);
                float64x2_t vb0 = vld1q_f64(b0 + k);
                float64x2_t vb1 = vld1q_f64(b1 + k);
                float64x2_t vb2 = vld1q_f64(b2 + k);
                float64x2_t vb3 = vld1q_f64(b3 + k);
                s00 = vaddq_f64(s00, vmulq_f64(va0, vb0));
                s01 = vaddq_f64(s01, vmulq_f64(va0, vb1));
                s02 = vaddq_f64(s02, vmulq_f64(va0, vb2));
                s03 = vaddq_f64(s03, vmulq_f64(va0, vb3));
                s10 = vaddq_f64(s10, vmulq_f64(va1, vb0));
                s11 = vaddq_f64(s11, vmulq_f64(va1, vb1));
                s12 = vaddq_f64(s12, vmulq_f64(va1, vb2));
                s13 = vaddq_f64(s13, vmulq_f64(va1, vb3));
            }
            c0[j + 0] = vgetq_lane_f64(s00, 0) + vgetq_lane_f64(s00, 1);
            c0[j + 1] = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
            c0[j + 2] = vgetq_lane_f64(s02, 0) + vgetq_lane_f64(s02, 1);
            c0[j + 3] = vgetq_lane_f64(s03, 0) + vgetq_lane_f64(s03, 1);
            c1[j + 0] = vgetq_lane_f64(s10, 0) + vgetq_lane_f64(s10, 1);
            c1[j + 1] = vgetq_lane_f64(s11, 0) + vgetq_lane_f64(s11, 1);
            c1[j + 2] = vgetq_lane_f64(s12, 0) + vgetq_lane_f64(s12, 1);
            c1[j + 3] = vgetq_lane_f64(s13, 0) + vgetq_lane_f64(s13, 1);
        }
    }
#else
    for (int i = 0; i < 272; i++) {
        const double *ai = A + i * 272;
        double *ci = C + i * 272;
        for (int j = 0; j < 272; j++) {
            const double *bj = BT + j * 272;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int k = 0; k < 272; k += 4) {
                s0 = s0 + ai[k + 0] * bj[k + 0];
                s1 = s1 + ai[k + 1] * bj[k + 1];
                s2 = s2 + ai[k + 2] * bj[k + 2];
                s3 = s3 + ai[k + 3] * bj[k + 3];
            }
            ci[j] = (s0 + s1) + (s2 + s3);
        }
    }
#endif
}

__attribute__((noinline))
static int matmul_272_up(const double *A, const double *BT, double *C) {
    set_round_up();
    if (!verify_round_up_active()) { set_round_near(); return -1; }
    matmul_272_kernel(A, BT, C);
    set_round_near();
    return 0;
}

__attribute__((noinline))
static int matmul_272_dn(const double *A, const double *BT, double *C) {
    set_round_dn();
    if (!verify_round_dn_active()) { set_round_near(); return -1; }
    matmul_272_kernel(A, BT, C);
    set_round_near();
    return 0;
}

/* ============================================================================
 * Exported API 2: Verify H(k0, r; A_Sig, A_Gam, N) > 0 via Rump Gershgorin Certificate!
 * ============================================================================ */

int bw16_verify_ball_from_blocks_iv(
    const int64_t *k0_num,
    int64_t r_num,
    int use_clip,
    const double *const_iv,
    const double *M0_lo, const double *M0_hi,
    const double *G_lo,  const double *G_hi,
    const double *Z_lo,  const double *Z_hi,
    const double *A_Sig,
    const double *A_Gam,
    const double *N_raw,
    const double *Q,
    double *out_min_margin,
    double *out_max_H_rad
) {
    *out_min_margin = -1e300;
    *out_max_H_rad = -1.0;

    if (r_num <= 0) return -1;

    for (int i = 0; i < 256; i++) {
        if (!isfinite(A_Sig[i])) return -2;
        if (use_clip && !isfinite(A_Gam[i])) return -2;
    }
    for (int i = 0; i < 272 * 272; i++) {
        if (!isfinite(N_raw[i]) || !isfinite(Q[i])) return -2;
    }
    for (int a = 0; a < 17; a++) {
        for (int b = 0; b < 17; b++) {
            for (int i = 0; i < 16; i++) {
                int r1 = a * 16 + i;
                for (int j = 0; j < 16; j++) {
                    int c1 = b * 16 + j;
                    double v = N_raw[r1 * 272 + c1];
                    if (a == b || i == j) {
                        if (v != 0.0) return -3;
                    } else {
                        if (N_raw[c1 * 272 + r1] != v) return -3;
                        if (N_raw[(a * 16 + j) * 272 + (b * 16 + i)] != -v) return -3;
                    }
                }
            }
        }
    }

    static double H_lo[272 * 272];
    static double H_hi[272 * 272];
    static double H_mid[272 * 272];
    static double H_mid_T[272 * 272];
    static double H_rad[272 * 272];
    static double H_rad_T[272 * 272];
    static double Q_abs[272 * 272];
    static double P_hi[272 * 272];
    static double P_lo[272 * 272];
    static double E1[272 * 272];
    static double P_mid[272 * 272];
    static double P_rad[272 * 272];
    static double C_hi[272 * 272];
    static double C_lo[272 * 272];
    static double E2[272 * 272];

    set_round_up();
    if (!verify_round_up_active()) { set_round_near(); return -10; }

    iv_t Sig[16][16], Gam[16][16];
    for (int i = 0; i < 16; i++) {
        for (int j = i; j < 16; j++) {
            double sh = 0.0, sln = 0.0;
            for (int k = 0; k < 16; k++) {
                double a = A_Sig[k * 16 + i];
                double b = A_Sig[k * 16 + j];
                sh  = sh  + (a * b);
                sln = sln + ((-a) * b);
            }
            Sig[i][j] = Sig[j][i] = iv_make(-sln, sh);
            if (use_clip) {
                double gh = 0.0, gln = 0.0;
                for (int k = 0; k < 16; k++) {
                    double a = A_Gam[k * 16 + i];
                    double b = A_Gam[k * 16 + j];
                    gh  = gh  + (a * b);
                    gln = gln + ((-a) * b);
                }
                Gam[i][j] = Gam[j][i] = iv_make(-gln, gh);
            } else {
                Gam[i][j] = Gam[j][i] = iv_make(0.0, 0.0);
            }
        }
    }

    double r_exact = (double)r_num * (1.0 / 1048576.0);
    double half_r  = 0.5 * r_exact;
    iv_t half_r_iv = iv_make(half_r, half_r);
    iv_t r_iv      = iv_make(r_exact, r_exact);
    iv_t half_r2   = iv_mul(half_r_iv, r_iv);

    iv_t c00_iv = iv_make(0.0, 0.0);
    iv_t c0a_iv[16];
    if (use_clip) {
        int64_t k0_sq_int = 0;
        for (int a = 0; a < 16; a++) {
            k0_sq_int += k0_num[a] * k0_num[a];
        }
        double k0_sq_exact = (double)k0_sq_int * (1.0 / 1099511627776.0);
        iv_t r0_sq_iv = iv_make(const_iv[14], const_iv[15]);
        iv_t r2_iv    = iv_mul(r_iv, r_iv);
        c00_iv = iv_div_pos(iv_sub(iv_make(k0_sq_exact, k0_sq_exact), r0_sq_iv), r2_iv);
        for (int a = 0; a < 16; a++) {
            double ka = (double)k0_num[a] * (1.0 / 1048576.0);
            c0a_iv[a] = iv_div_pos(iv_make(ka, ka), r_iv);
        }
    }

    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            iv_t v = iv_make(M0_lo[i * 16 + j], M0_hi[i * 16 + j]);
            v = iv_sub(v, Sig[i][j]);
            if (use_clip) v = iv_sub(v, iv_mul(c00_iv, Gam[i][j]));
            H_lo[i * 272 + j] = v.lo;
            H_hi[i * 272 + j] = v.hi;
        }
    }

    for (int a = 0; a < 16; a++) {
        const double *gl = G_lo + a * 256;
        const double *gh = G_hi + a * 256;
        int off = (a + 1) * 16;
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < 16; j++) {
                iv_t v = iv_mul(half_r_iv, iv_make(gl[i * 16 + j], gh[i * 16 + j]));
                if (use_clip) v = iv_sub(v, iv_mul(c0a_iv[a], Gam[i][j]));
                double n0a = N_raw[i * 272 + (off + j)];
                iv_t v0a = iv_add(v, iv_make(n0a, n0a));
                H_lo[i * 272 + (off + j)] = v0a.lo;
                H_hi[i * 272 + (off + j)] = v0a.hi;
                H_lo[(off + j) * 272 + i] = v0a.lo;
                H_hi[(off + j) * 272 + i] = v0a.hi;
            }
        }
    }

    for (int a = 0; a < 16; a++) {
        int off_a = (a + 1) * 16;
        for (int b = 0; b < 16; b++) {
            int off_b = (b + 1) * 16;
            for (int i = 0; i < 16; i++) {
                int r_z = a * 16 + i;
                int r_h = off_a + i;
                for (int j = 0; j < 16; j++) {
                    int c_z = b * 16 + j;
                    int c_h = off_b + j;
                    iv_t v = iv_mul(half_r2, iv_make(Z_lo[r_z * 256 + c_z], Z_hi[r_z * 256 + c_z]));
                    if (a == b) {
                        v = iv_add(v, Sig[i][j]);
                        if (use_clip) v = iv_sub(v, Gam[i][j]);
                    }
                    double nab = N_raw[r_h * 272 + c_h];
                    v = iv_add(v, iv_make(nab, nab));
                    H_lo[r_h * 272 + c_h] = v.lo;
                    H_hi[r_h * 272 + c_h] = v.hi;
                }
            }
        }
    }

    set_round_near();
    for (int i = 0; i < 272; i++) {
        for (int j = 0; j < 272; j++) {
            int idx = i * 272 + j;
            if (!isfinite(H_lo[idx]) || !isfinite(H_hi[idx]) || H_lo[idx] > H_hi[idx]) {
                return -4;
            }
            double mid = 0.5 * (H_lo[idx] + H_hi[idx]);
            H_mid[idx] = mid;
            H_mid_T[j * 272 + i] = mid;
            Q_abs[idx] = fabs(Q[idx]);
        }
    }

    set_round_up();
    if (!verify_round_up_active()) { set_round_near(); return -10; }
    double max_rad = 0.0;
    for (int i = 0; i < 272; i++) {
        for (int j = 0; j < 272; j++) {
            int idx = i * 272 + j;
            double r1 = up_sub(H_hi[idx], H_mid[idx]);
            double r2 = up_sub(H_mid[idx], H_lo[idx]);
            double rad = (r1 > r2) ? r1 : r2;
            if (rad < 0.0) rad = 0.0;
            H_rad[idx] = rad;
            H_rad_T[j * 272 + i] = rad;
            if (rad > max_rad) max_rad = rad;
        }
    }
    *out_max_H_rad = max_rad;
    set_round_near();

    if (matmul_272_up(Q, H_mid_T, P_hi) != 0) return -11;
    if (matmul_272_dn(Q, H_mid_T, P_lo) != 0) return -12;
    if (matmul_272_up(Q_abs, H_rad_T, E1) != 0) return -13;

    for (int i = 0; i < 272 * 272; i++) {
        P_mid[i] = 0.5 * (P_lo[i] + P_hi[i]);
    }
    set_round_up();
    if (!verify_round_up_active()) { set_round_near(); return -10; }
    for (int i = 0; i < 272 * 272; i++) {
        double r1 = up_sub(P_hi[i], P_mid[i]);
        double r2 = up_sub(P_mid[i], P_lo[i]);
        double r0 = (r1 > r2) ? r1 : r2;
        P_rad[i] = up_add(r0, E1[i]);
    }
    set_round_near();

    if (matmul_272_up(P_mid, Q, C_hi) != 0) return -14;
    if (matmul_272_dn(P_mid, Q, C_lo) != 0) return -15;
    if (matmul_272_up(P_rad, Q_abs, E2) != 0) return -16;

    set_round_up();
    if (!verify_round_up_active()) { set_round_near(); return -10; }
    double min_margin = 1e300;
    for (int i = 0; i < 272; i++) {
        int ii = i * 272 + i;
        double diag_lo = dn_sub(C_lo[ii], E2[ii]);
        double off_sum = 0.0;
        for (int j = 0; j < 272; j++) {
            if (j == i) continue;
            int ij = i * 272 + j;
            double clo = dn_sub(C_lo[ij], E2[ij]);
            double chi = up_add(C_hi[ij], E2[ij]);
            double a1 = fabs(clo);
            double a2 = fabs(chi);
            double amax = (a1 > a2) ? a1 : a2;
            off_sum = up_add(off_sum, amax);
        }
        double margin = dn_sub(diag_lo, off_sum);
        if (!isfinite(margin)) {
            set_round_near();
            *out_min_margin = -1e300;
            return -5;
        }
        if (margin < min_margin) min_margin = margin;
    }
    set_round_near();

    *out_min_margin = min_margin;
    return (min_margin > 0.0) ? 1 : 0;
}
