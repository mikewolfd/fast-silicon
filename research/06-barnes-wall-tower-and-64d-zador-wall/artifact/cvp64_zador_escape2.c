
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define INF_D 1e300

typedef struct {
    int coord;
    double c1, c2, c3;
    int8_t w0, s;
    uint8_t m1, m2;
    uint32_t synd;   /* primary coupling/syndrome bits */
    uint32_t loc;    /* local RM(3,5) 6-bit syndrome */
    uint32_t extra;  /* extra parity bits (mode 102) */
} CoordCand;

static void sort_cands(CoordCand *arr, int n) {
    for (int i = 1; i < n; i++) {
        CoordCand key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].c1 > key.c1) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

static void recon_half(const CoordCand *cands, int n, uint64_t pack, int *w_out) {
    for (int i = 0; i < n; i++) {
        int k = (int)((pack >> (2 * i)) & 3ULL);
        int c = cands[i].coord;
        int w = cands[i].w0;
        if (k == 1) w += cands[i].s;
        else if (k == 2) w -= cands[i].s;
        else if (k == 3) w += 2 * cands[i].s;
        w_out[c] = w;
    }
}

static void build_half(const double *y, int offset,
                       const uint32_t *synd_col, const uint32_t *loc_col, const uint32_t *extra_col,
                       CoordCand *cands,
                       uint32_t *synd0_out, uint32_t *loc0_out, uint32_t *extra0_out, uint8_t *mod4_0_out) {
    uint32_t s0 = 0, l0 = 0, e0 = 0;
    uint8_t m0 = 0;
    for (int i = 0; i < 32; i++) {
        double yi = y[offset + i];
        double wi = nearbyint(yi);
        int w0 = (int)wi;
        double r = yi - wi;
        double ar = fabs(r);
        int8_t sg = (r >= 0.0) ? 1 : -1;
        uint32_t sc = synd_col ? synd_col[offset + i] : 0U;
        uint32_t lc = loc_col ? loc_col[i] : 0U;
        uint32_t ec = extra_col ? extra_col[offset + i] : 0U;
        if (w0 & 1) { s0 ^= sc; l0 ^= lc; e0 ^= ec; }
        m0 = (uint8_t)((m0 + (uint8_t)(w0 & 3)) & 3);
        cands[i].coord = i;
        cands[i].c1 = fmax(0.0, 1.0 - 2.0 * ar);
        cands[i].c2 = 1.0 + 2.0 * ar;
        cands[i].c3 = 4.0 - 4.0 * ar;
        cands[i].w0 = (int8_t)w0;
        cands[i].s = sg;
        cands[i].m1 = (uint8_t)(sg & 3);
        cands[i].m2 = (uint8_t)((-sg) & 3);
        cands[i].synd = sc;
        cands[i].loc = lc;
        cands[i].extra = ec;
    }
    sort_cands(cands, 32);
    *synd0_out = s0; *loc0_out = l0; *extra0_out = e0; *mod4_0_out = m0;
}

/* =========================================================================
 * RM(3,6) + r_extra bits MITM (used by Mode 100 [r_extra=0] and Mode 102!)
 *   Left/Right local constraint: loc == 0 (RM(3,5) on each half).
 *   Coupling state = (((extra << 10) | coup10) << 1) | ((mod4 >> 1) & 1)
 *   Max bits: r_extra <= 8 => state bits <= 19 (524,288 states, sparse dirty clear!).
 * ========================================================================= */
typedef struct {
    const CoordCand *cands;
    double budget;
    double *best_cost;
    uint64_t *best_pack;
    uint32_t *dirty;
    int n_dirty;
    const double *best_L;
    const uint64_t *pack_L;
    double *global_best_extra;
    uint64_t *win_pack_L;
    uint64_t *win_pack_R;
    double min_L_cost;
    uint8_t target_bit; /* (target_mod4 >> 1) & 1 */
    uint32_t target_extra;
    int found;
    uint64_t nodes;
} RmExtCtx;

static void dfs_rm_L(RmExtCtx *ctx, int idx, double cost, uint32_t loc, uint32_t coup, uint32_t extra, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (((extra << 10) | coup) << 1) | ((mod4 >> 1) & 1U);
        if (ctx->best_cost[st] > 1e100) {
            ctx->dirty[ctx->n_dirty++] = st;
            ctx->best_cost[st] = cost;
            ctx->best_pack[st] = pack;
        } else if (cost < ctx->best_cost[st]) {
            ctx->best_cost[st] = cost;
            ctx->best_pack[st] = pack;
        }
    } else {
        if (idx >= 32) return;
        if ((loc & 1U) == 0U) {
            if (idx + 1 >= 32 || cost + ctx->cands[idx].c1 + ctx->cands[idx + 1].c1 >= ctx->budget) return;
        } else {
            if (cost + ctx->cands[idx].c1 >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t nl = loc ^ c->loc, nc = coup ^ c->synd, ne = extra ^ c->extra;
        dfs_rm_L(ctx, i + 1, nc1, nl, nc, ne, (uint8_t)((mod4 + c->m1) & 3), pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget)
            dfs_rm_L(ctx, i + 1, nc2, nl, nc, ne, (uint8_t)((mod4 + c->m2) & 3), pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget)
            dfs_rm_L(ctx, i + 1, nc3, loc, coup, extra, (uint8_t)((mod4 + 2) & 3), pack | (3ULL << (2 * i)));
    }
}

static void dfs_rm_R(RmExtCtx *ctx, int idx, double cost, uint32_t loc, uint32_t coup, uint32_t extra, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = ((((extra ^ ctx->target_extra) << 10) | coup) << 1) | (((mod4 >> 1) & 1U) ^ ctx->target_bit);
        double lc = ctx->best_L[st];
        if (lc < INF_D * 0.5) {
            double tot = cost + lc;
            if (tot < *(ctx->global_best_extra)) {
                *(ctx->global_best_extra) = tot;
                *(ctx->win_pack_L) = ctx->pack_L[st];
                *(ctx->win_pack_R) = pack;
                ctx->found = 1;
                double nb = tot - ctx->min_L_cost;
                if (nb < ctx->budget) ctx->budget = nb;
            }
        }
    } else {
        if (idx >= 32) return;
        if ((loc & 1U) == 0U) {
            if (idx + 1 >= 32 || cost + ctx->cands[idx].c1 + ctx->cands[idx + 1].c1 >= ctx->budget) return;
        } else {
            if (cost + ctx->cands[idx].c1 >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t nl = loc ^ c->loc, nc = coup ^ c->synd, ne = extra ^ c->extra;
        dfs_rm_R(ctx, i + 1, nc1, nl, nc, ne, (uint8_t)((mod4 + c->m1) & 3), pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget)
            dfs_rm_R(ctx, i + 1, nc2, nl, nc, ne, (uint8_t)((mod4 + c->m2) & 3), pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget)
            dfs_rm_R(ctx, i + 1, nc3, loc, coup, extra, (uint8_t)((mod4 + 2) & 3), pack | (3ULL << (2 * i)));
    }
}

static int run_rm_ext_shift(
    const double *y, double rem,
    const uint32_t *q10_64, const uint32_t *rm15_32, const uint32_t *extra_col,
    uint8_t target_bit, uint32_t target_extra,
    double *best_L, uint64_t *pack_L, uint32_t *dirty,
    double *out_extra, int *w_out, uint64_t *nodes_acc
) {
    CoordCand cL[32], cR[32];
    uint32_t sL, lL, eL, sR, lR, eR;
    uint8_t mL, mR;
    build_half(y, 0, q10_64, rm15_32, extra_col, cL, &sL, &lL, &eL, &mL);
    build_half(y, 32, q10_64, rm15_32, extra_col, cR, &sR, &lR, &eR, &mR);

    double min_R0 = 0.0;
    if (lR != 0) min_R0 = ((lR & 1U) == 0U) ? (cR[0].c1 + cR[1].c1) : cR[0].c1;
    double bL = rem - min_R0 + 1e-12;
    if (bL <= 0.0) return 0;

    double g_extra = rem;
    uint64_t wpL = 0, wpR = 0;
    int found = 0;

    RmExtCtx ctxL = {cL, bL, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_bit, target_extra, 0, 0};
    dfs_rm_L(&ctxL, 0, 0.0, lL, sL, eL, mL, 0ULL);
    *nodes_acc += ctxL.nodes;
    int n_dirty = ctxL.n_dirty;

    double min_L = INF_D;
    for (int k = 0; k < n_dirty; k++) {
        double v = best_L[dirty[k]];
        if (v < min_L) min_L = v;
    }
    if (min_L < rem) {
        RmExtCtx ctxR = {cR, rem - min_L + 1e-12, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_bit, target_extra, 0, 0};
        dfs_rm_R(&ctxR, 0, 0.0, lR, sR, eR, mR, 0ULL);
        *nodes_acc += ctxR.nodes;
        found = ctxR.found;
    }
    for (int k = 0; k < n_dirty; k++) best_L[dirty[k]] = INF_D;
    if (found) {
        recon_half(cL, 32, wpL, w_out);
        recon_half(cR, 32, wpR, w_out + 32);
        *out_extra = g_extra;
    }
    return found;
}

/* =========================================================================
 * MODE 100: Delta_6 K-coset superlattice/packing exact CVP via Phi(Lambda_6) = Delta_6!
 *   Phi = I_32 (x) [[1, 1], [1, -1]], Phi^T = Phi, Phi^2 = 2*I_64.
 *   For target x and integer shifts s_u (u = 0..K-1, t_u = (1/2)*Phi*s_u in Z^64):
 *     z = (1/2) * Phi * x
 *     min_{v in Delta_6 + s_u} ||x - v||^2 = 2 * min_{w_L6 in Lambda_6} ||(z - t_u) - w_L6||^2.
 * ========================================================================= */
typedef struct { double e0; int idx; } SP;
static int cmp_sp(const void *a, const void *b) {
    double da = ((const SP *)a)->e0, db = ((const SP *)b)->e0;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

void decode_batch_delta6_super(
    int K, const int32_t *t_shifts, /* K * 64 ints: t_u = (1/2)*Phi*s_u */
    const uint64_t *rm1_masks,      /* 128 masks of RM(1,6) */
    int N, const double *X,         /* N * 64 targets in Delta_6 space */
    const uint32_t *q10_64, const uint32_t *rm15_32,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    const int max_states = 2048;
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint64_t *pack_L = (uint64_t *)malloc((size_t)max_states * sizeof(uint64_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    /* Precompute parity masks of t_shifts */
    uint64_t *t_par = (uint64_t *)malloc((size_t)K * sizeof(uint64_t));
    for (int u = 0; u < K; u++) {
        uint64_t m = 0ULL;
        for (int i = 0; i < 64; i++) if (t_shifts[u * 64 + i] & 1) m |= (1ULL << i);
        t_par[u] = m;
    }

    int M_tot = K * 128;
    double *E0_arr = (double *)malloc((size_t)M_tot * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M_tot * sizeof(SP));
    int best_w[64], tmp_w[64];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double z[64];
        for (int k = 0; k < 32; k++) {
            z[2 * k]     = 0.5 * (x[2 * k] + x[2 * k + 1]);
            z[2 * k + 1] = 0.5 * (x[2 * k] - x[2 * k + 1]);
        }
        /* 8-byte LUT for E0(mask) = sum_i dist((z_i - mask_i)/2, Z)^2 */
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                double zi = z[blk * 8 + bit];
                double y0 = 0.5 * zi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (zi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = r0 * r0;
                e1_b[bit] = r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        double min_E0 = INF_D;
        for (int u = 0; u < K; u++) {
            uint64_t tp = t_par[u];
            int base = u * 128;
            for (int a_idx = 0; a_idx < 128; a_idx++) {
                uint64_t m = tp ^ rm1_masks[a_idx];
                double e = lut[0][m & 255] + lut[1][(m >> 8) & 255] + lut[2][(m >> 16) & 255] + lut[3][(m >> 24) & 255] +
                           lut[4][(m >> 32) & 255] + lut[5][(m >> 40) & 255] + lut[6][(m >> 48) & 255] + lut[7][(m >> 56) & 255];
                E0_arr[base + a_idx] = e;
                if (e < min_E0) min_E0 = e;
            }
        }
        double cap = min_E0 + 3.2;
        int n_sel = 0;
        for (int idx = 0; idx < M_tot; idx++) {
            if (E0_arr[idx] <= cap) { sp[n_sel].e0 = E0_arr[idx]; sp[n_sel].idx = idx; n_sel++; }
        }
        if (n_sel < 32) {
            n_sel = M_tot;
            for (int idx = 0; idx < M_tot; idx++) { sp[idx].e0 = E0_arr[idx]; sp[idx].idx = idx; }
        }
        qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_idx = -1;
        uint64_t tot_nodes = 0;
        double y[64];

        double seed_Bs[7] = {0.5, 1.0, 1.6, 2.4, 3.5, 5.0, 8.0};
        int n_seed = (n_sel < 12) ? n_sel : 12;
        for (int bi = 0; bi < 7 && cur_best_y2 > 1e100; bi++) {
            for (int oi = 0; oi < n_seed; oi++) {
                int idx = sp[oi].idx;
                if (sp[oi].e0 >= cur_best_y2) break;
                double B = seed_Bs[bi];
                if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                int u = idx >> 7, a_idx = idx & 127;
                const int32_t *tu = t_shifts + u * 64;
                uint64_t am = rm1_masks[a_idx];
                for (int i = 0; i < 64; i++) y[i] = 0.5 * (z[i] - (double)tu[i] - (double)((am >> i) & 1ULL));
                double extra = 0.0;
                if (run_rm_ext_shift(y, B + 1e-12, q10_64, rm15_32, NULL, 0, 0U, best_L, pack_L, dirty, &extra, tmp_w, &tot_nodes)) {
                    if (sp[oi].e0 + extra < cur_best_y2) {
                        cur_best_y2 = sp[oi].e0 + extra;
                        best_idx = idx;
                        memcpy(best_w, tmp_w, sizeof(best_w));
                    }
                }
            }
        }
        if (cur_best_y2 > cap && n_sel < M_tot) {
            n_sel = M_tot;
            for (int idx = 0; idx < M_tot; idx++) { sp[idx].e0 = E0_arr[idx]; sp[idx].idx = idx; }
            qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);
        }
        for (int oi = 0; oi < n_sel; oi++) {
            int idx = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            int u = idx >> 7, a_idx = idx & 127;
            const int32_t *tu = t_shifts + u * 64;
            uint64_t am = rm1_masks[a_idx];
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (z[i] - (double)tu[i] - (double)((am >> i) & 1ULL));
            double extra = 0.0;
            if (run_rm_ext_shift(y, rem, q10_64, rm15_32, NULL, 0, 0U, best_L, pack_L, dirty, &extra, tmp_w, &tot_nodes)) {
                if (sp[oi].e0 + extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + extra;
                    best_idx = idx;
                    memcpy(best_w, tmp_w, sizeof(best_w));
                }
            }
        }
        /* Reconstruct exact vector in Delta_6 + s_u: v_out = Phi(a + 2*best_w + t_u)! */
        int u = best_idx >> 7, a_idx = best_idx & 127;
        const int32_t *tu = t_shifts + u * 64;
        uint64_t am = rm1_masks[a_idx];
        int w_tot[64];
        for (int i = 0; i < 64; i++) w_tot[i] = (int)((am >> i) & 1ULL) + 2 * best_w[i] + tu[i];
        double exact_d2 = 0.0;
        for (int k = 0; k < 32; k++) {
            int v0 = w_tot[2 * k] + w_tot[2 * k + 1];
            int v1 = w_tot[2 * k] - w_tot[2 * k + 1];
            if (V_out) { V_out[n * 64 + 2 * k] = v0; V_out[n * 64 + 2 * k + 1] = v1; }
            double d0 = x[2 * k] - (double)v0;
            double d1 = x[2 * k + 1] - (double)v1;
            exact_d2 += d0 * d0 + d1 * d1;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    free(best_L); free(pack_L); free(dirty); free(t_par); free(E0_arr); free(sp);
}

/* =========================================================================
 * MODE 101: General linear 3-level C_0 + 2*C_1 + 4*D_64 (r_bits <= 18, state = 2^{r_bits+2})
 * ========================================================================= */
typedef struct {
    const CoordCand *cands;
    double budget;
    double *best_cost;
    uint64_t *best_pack;
    uint32_t *dirty;
    int n_dirty;
    const double *best_L;
    const uint64_t *pack_L;
    double *global_best_extra;
    uint64_t *win_pack_L;
    uint64_t *win_pack_R;
    double min_L_cost;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
} LinCtx;

static void dfs_lin_L(LinCtx *ctx, int idx, double cost, uint32_t synd, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    uint32_t st = (synd << 2) | mod4;
    if (ctx->best_cost[st] > 1e100) { ctx->dirty[ctx->n_dirty++] = st; ctx->best_cost[st] = cost; ctx->best_pack[st] = pack; }
    else if (cost < ctx->best_cost[st]) { ctx->best_cost[st] = cost; ctx->best_pack[st] = pack; }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t ns = synd ^ c->synd;
        dfs_lin_L(ctx, i + 1, nc1, ns, (uint8_t)((mod4 + c->m1) & 3), pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget) dfs_lin_L(ctx, i + 1, nc2, ns, (uint8_t)((mod4 + c->m2) & 3), pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget) dfs_lin_L(ctx, i + 1, nc3, synd, (uint8_t)((mod4 + 2) & 3), pack | (3ULL << (2 * i)));
    }
}

static void dfs_lin_R(LinCtx *ctx, int idx, double cost, uint32_t synd, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    uint32_t st = (synd << 2) | ((ctx->target_mod4 - mod4) & 3U);
    double lc = ctx->best_L[st];
    if (lc < INF_D * 0.5) {
        double tot = cost + lc;
        if (tot < *(ctx->global_best_extra)) {
            *(ctx->global_best_extra) = tot;
            *(ctx->win_pack_L) = ctx->pack_L[st];
            *(ctx->win_pack_R) = pack;
            ctx->found = 1;
            double nb = tot - ctx->min_L_cost;
            if (nb < ctx->budget) ctx->budget = nb;
        }
    }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t ns = synd ^ c->synd;
        dfs_lin_R(ctx, i + 1, nc1, ns, (uint8_t)((mod4 + c->m1) & 3), pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget) dfs_lin_R(ctx, i + 1, nc2, ns, (uint8_t)((mod4 + c->m2) & 3), pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget) dfs_lin_R(ctx, i + 1, nc3, synd, (uint8_t)((mod4 + 2) & 3), pack | (3ULL << (2 * i)));
    }
}

void decode_batch_linear(
    int r_bits, const uint32_t *H_col,
    int M0, const uint64_t *c0_masks,
    int N, const double *X,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    int max_states = 1 << (r_bits + 2);
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint64_t *pack_L = (uint64_t *)malloc((size_t)max_states * sizeof(uint64_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    double *E0_arr = (double *)malloc((size_t)M0 * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_w[64], tmp_w[64];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                double xi = x[blk * 8 + bit];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = r0 * r0; e1_b[bit] = r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = c0_masks[m];
            sp[m].e0 = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                       lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
            sp[m].idx = m;
        }
        qsort(sp, (size_t)M0, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        uint64_t tot_nodes = 0;
        double y[64];

        double seed_Bs[7] = {0.4, 0.85, 1.4, 2.2, 3.4, 5.0, 8.0};
        int n_seed = (M0 < 8) ? M0 : 8;
        for (int bi = 0; bi < 7 && cur_best_y2 > 1e100; bi++) {
            for (int oi = 0; oi < n_seed; oi++) {
                int m = sp[oi].idx;
                if (sp[oi].e0 >= cur_best_y2) break;
                double B = seed_Bs[bi];
                if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                uint64_t am = c0_masks[m];
                int wt_a = __builtin_popcountll(am);
                uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
                for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((am >> i) & 1ULL));
                CoordCand cL[32], cR[32];
                uint32_t sL, lL, eL, sR, lR, eR; uint8_t mL, mR;
                build_half(y, 0, H_col, NULL, NULL, cL, &sL, &lL, &eL, &mL);
                build_half(y, 32, H_col, NULL, NULL, cR, &sR, &lR, &eR, &mR);
                LinCtx ctxL = {cL, B + 1e-12, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_mod4, 0, 0};
                dfs_lin_L(&ctxL, 0, 0.0, sL, mL, 0ULL);
                tot_nodes += ctxL.nodes;
                int nd = ctxL.n_dirty;
                double min_L = INF_D;
                for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
                double g_extra = B + 1e-12; uint64_t wpL = 0, wpR = 0; int found = 0;
                if (min_L < B + 1e-12) {
                    LinCtx ctxR = {cR, B + 1e-12 - min_L, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_mod4, 0, 0};
                    dfs_lin_R(&ctxR, 0, 0.0, sR, mR, 0ULL);
                    tot_nodes += ctxR.nodes;
                    found = ctxR.found;
                }
                for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
                if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + g_extra; best_m = m;
                    recon_half(cL, 32, wpL, best_w); recon_half(cR, 32, wpR, best_w + 32);
                }
            }
        }
        for (int oi = 0; oi < M0; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            uint64_t am = c0_masks[m];
            int wt_a = __builtin_popcountll(am);
            uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((am >> i) & 1ULL));
            CoordCand cL[32], cR[32];
            uint32_t sL, lL, eL, sR, lR, eR; uint8_t mL, mR;
            build_half(y, 0, H_col, NULL, NULL, cL, &sL, &lL, &eL, &mL);
            build_half(y, 32, H_col, NULL, NULL, cR, &sR, &lR, &eR, &mR);
            LinCtx ctxL = {cL, rem + 1e-12, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_mod4, 0, 0};
            dfs_lin_L(&ctxL, 0, 0.0, sL, mL, 0ULL);
            tot_nodes += ctxL.nodes;
            int nd = ctxL.n_dirty;
            double min_L = INF_D;
            for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
            double g_extra = rem; uint64_t wpL = 0, wpR = 0; int found = 0;
            if (min_L < rem) {
                LinCtx ctxR = {cR, rem - min_L + 1e-12, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_mod4, 0, 0};
                dfs_lin_R(&ctxR, 0, 0.0, sR, mR, 0ULL);
                tot_nodes += ctxR.nodes;
                found = ctxR.found;
            }
            for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
            if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                cur_best_y2 = sp[oi].e0 + g_extra; best_m = m;
                recon_half(cL, 32, wpL, best_w); recon_half(cR, 32, wpR, best_w + 32);
            }
        }
        uint64_t ab = c0_masks[best_m];
        double exact_d2 = 0.0;
        for (int i = 0; i < 64; i++) {
            int vi = (int)((ab >> i) & 1ULL) + 2 * best_w[i];
            if (V_out) V_out[n * 64 + i] = vi;
            double d = x[i] - (double)vi;
            exact_d2 += d * d;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    free(best_L); free(pack_L); free(dirty); free(E0_arr); free(sp);
}

/* =========================================================================
 * MODE 102: RM(3,6) + r_extra (<= 8) linear parity checks + 4*D_64 with arbitrary C_0!
 *   Covers M(RM(3,6)), C_0[k0=2..7]+2*RM(3,6), M(C_28^perp), M(eBCH[64,36,12]),
 *   AND exact dual 8 * Lambda_{BS64,D}^* when target_extra_per_a is provided!
 * ========================================================================= */
void decode_batch_rm36_ext(
    int r_extra, const uint32_t *extra_col, /* NULL if r_extra == 0 */
    int M0, const uint64_t *c0_masks, const uint32_t *target_extra_arr, /* NULL => all 0 */
    int N, const double *X,
    const uint32_t *q10_64, const uint32_t *rm15_32,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    int max_states = 1 << (11 + r_extra);
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint64_t *pack_L = (uint64_t *)malloc((size_t)max_states * sizeof(uint64_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_w[64], tmp_w[64];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                double xi = x[blk * 8 + bit];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = r0 * r0; e1_b[bit] = r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = c0_masks[m];
            sp[m].e0 = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                       lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
            sp[m].idx = m;
        }
        qsort(sp, (size_t)M0, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        uint64_t tot_nodes = 0;
        double y[64];

        double seed_Bs[8] = {0.6, 1.2, 2.0, 3.0, 4.5, 6.5, 9.0, 14.0};
        int n_seed = (M0 < 8) ? M0 : 8;
        for (int bi = 0; bi < 8 && cur_best_y2 > 1e100; bi++) {
            for (int oi = 0; oi < n_seed; oi++) {
                int m = sp[oi].idx;
                if (sp[oi].e0 >= cur_best_y2) break;
                double B = seed_Bs[bi];
                if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                uint64_t am = c0_masks[m];
                int wt_a = __builtin_popcountll(am);
                uint8_t tbit = (uint8_t)(((4 - ((wt_a >> 1) & 3)) >> 1) & 1);
                uint32_t textra = target_extra_arr ? target_extra_arr[m] : 0U;
                for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((am >> i) & 1ULL));
                double extra = 0.0;
                if (run_rm_ext_shift(y, B + 1e-12, q10_64, rm15_32, extra_col, tbit, textra, best_L, pack_L, dirty, &extra, tmp_w, &tot_nodes)) {
                    if (sp[oi].e0 + extra < cur_best_y2) {
                        cur_best_y2 = sp[oi].e0 + extra; best_m = m;
                        memcpy(best_w, tmp_w, sizeof(best_w));
                    }
                }
            }
        }
        for (int oi = 0; oi < M0; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            uint64_t am = c0_masks[m];
            int wt_a = __builtin_popcountll(am);
            uint8_t tbit = (uint8_t)(((4 - ((wt_a >> 1) & 3)) >> 1) & 1);
            uint32_t textra = target_extra_arr ? target_extra_arr[m] : 0U;
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((am >> i) & 1ULL));
            double extra = 0.0;
            if (run_rm_ext_shift(y, rem, q10_64, rm15_32, extra_col, tbit, textra, best_L, pack_L, dirty, &extra, tmp_w, &tot_nodes)) {
                if (sp[oi].e0 + extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + extra; best_m = m;
                    memcpy(best_w, tmp_w, sizeof(best_w));
                }
            }
        }
        uint64_t ab = c0_masks[best_m];
        double exact_d2 = 0.0;
        for (int i = 0; i < 64; i++) {
            int vi = (int)((ab >> i) & 1ULL) + 2 * best_w[i];
            if (V_out) V_out[n * 64 + i] = vi;
            double d = x[i] - (double)vi;
            exact_d2 += d * d;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    free(best_L); free(pack_L); free(dirty); free(sp);
}

/* =========================================================================
 * MODE 103: Z_4-linear Goethals G(6) (size 2^47, d=8) in C_0 + 2*G(6) + 4*D_64!
 *   State = (12-bit Z_4 Kerdock synd << 7) | (5-bit T^3 mod-2 synd << 2) | (mod4 & 3)
 *   Total states = 2^19 = 524,288 (sparse dirty clear!).
 * ========================================================================= */
typedef struct {
    double cost;
    uint8_t k0, k1, d_mod4;
    uint8_t s0, s1, s2, s3, s4, s5;
    uint8_t t3; /* 5-bit XOR contribution when (z4_val & 1) == 1! */
} GoOpt;

typedef struct {
    int c0, c1;
    int8_t w0_0, s_0, w0_1, s_1;
    GoOpt opts[16];
} GoPair;

static void sort_go_opts(GoOpt *opts) {
    for (int i = 1; i < 16; i++) {
        GoOpt key = opts[i]; int j = i - 1;
        while (j >= 0 && opts[j].cost > key.cost) { opts[j + 1] = opts[j]; j--; }
        opts[j + 1] = key;
    }
}
static void sort_go_pairs(GoPair *arr, int n) {
    for (int i = 1; i < n; i++) {
        GoPair key = arr[i]; int j = i - 1;
        while (j >= 0 && arr[j].opts[1].cost > key.opts[1].cost) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

typedef struct {
    const GoPair *pairs;
    double budget;
    double *best_cost;
    uint64_t *best_pack;
    uint32_t *dirty;
    int n_dirty;
    const double *best_L;
    const uint64_t *pack_L;
    double *global_best_extra;
    uint64_t *win_pack_L;
    uint64_t *win_pack_R;
    double min_L_cost;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
} GoCtx;

static inline uint32_t pk_go(uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3, uint8_t s4, uint8_t s5, uint8_t t3, uint8_t m4) {
    uint32_t z = (uint32_t)s0 | ((uint32_t)s1 << 2) | ((uint32_t)s2 << 4) |
                 ((uint32_t)s3 << 6) | ((uint32_t)s4 << 8) | ((uint32_t)s5 << 10);
    return (z << 7) | ((uint32_t)t3 << 2) | (uint32_t)m4;
}

static void dfs_go_L(GoCtx *ctx, int idx, double cost,
                     uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3, uint8_t s4, uint8_t s5,
                     uint8_t t3, uint8_t m4, uint64_t pack) {
    ctx->nodes++;
    uint32_t st = pk_go(s0, s1, s2, s3, s4, s5, t3, m4);
    if (ctx->best_cost[st] > 1e100) { ctx->dirty[ctx->n_dirty++] = st; ctx->best_cost[st] = cost; ctx->best_pack[st] = pack; }
    else if (cost < ctx->best_cost[st]) { ctx->best_cost[st] = cost; ctx->best_pack[st] = pack; }
    for (int i = idx; i < 16; i++) {
        const GoPair *p = &ctx->pairs[i];
        if (cost + p->opts[1].cost >= ctx->budget) break;
        const GoOpt *o0 = &p->opts[0];
        for (int o = 1; o < 16; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            const GoOpt *po = &p->opts[o];
            dfs_go_L(ctx, i + 1, nc,
                (s0+po->s0-o0->s0)&3, (s1+po->s1-o0->s1)&3, (s2+po->s2-o0->s2)&3,
                (s3+po->s3-o0->s3)&3, (s4+po->s4-o0->s4)&3, (s5+po->s5-o0->s5)&3,
                t3 ^ po->t3 ^ o0->t3, (m4 + po->d_mod4) & 3, pack | ((uint64_t)o << (4 * i)));
        }
    }
}

static void dfs_go_R(GoCtx *ctx, int idx, double cost,
                     uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3, uint8_t s4, uint8_t s5,
                     uint8_t t3, uint8_t m4, uint64_t pack) {
    ctx->nodes++;
    uint32_t st = pk_go((4-s0)&3, (4-s1)&3, (4-s2)&3, (4-s3)&3, (4-s4)&3, (4-s5)&3, t3, (ctx->target_mod4 - m4) & 3);
    double lc = ctx->best_L[st];
    if (lc < INF_D * 0.5) {
        double tot = cost + lc;
        if (tot < *(ctx->global_best_extra)) {
            *(ctx->global_best_extra) = tot;
            *(ctx->win_pack_L) = ctx->pack_L[st];
            *(ctx->win_pack_R) = pack;
            ctx->found = 1;
            double nb = tot - ctx->min_L_cost;
            if (nb < ctx->budget) ctx->budget = nb;
        }
    }
    for (int i = idx; i < 16; i++) {
        const GoPair *p = &ctx->pairs[i];
        if (cost + p->opts[1].cost >= ctx->budget) break;
        const GoOpt *o0 = &p->opts[0];
        for (int o = 1; o < 16; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            const GoOpt *po = &p->opts[o];
            dfs_go_R(ctx, i + 1, nc,
                (s0+po->s0-o0->s0)&3, (s1+po->s1-o0->s1)&3, (s2+po->s2-o0->s2)&3,
                (s3+po->s3-o0->s3)&3, (s4+po->s4-o0->s4)&3, (s5+po->s5-o0->s5)&3,
                t3 ^ po->t3 ^ o0->t3, (m4 + po->d_mod4) & 3, pack | ((uint64_t)o << (4 * i)));
        }
    }
}

void decode_batch_goethals(
    int M0, const uint64_t *c0_masks,
    int N, const double *X,
    const int32_t *z4_pairs, const int32_t *z4_gk, const uint8_t *t3_col,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    static const uint8_t inv_gray[2][2] = {{0, 1}, {3, 2}};
    const int max_states = 1 << 19;
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint64_t *pack_L = (uint64_t *)malloc((size_t)max_states * sizeof(uint64_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_w[64], tmp_w[64];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                double xi = x[blk * 8 + bit];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = r0 * r0; e1_b[bit] = r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = c0_masks[m];
            sp[m].e0 = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                       lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
            sp[m].idx = m;
        }
        qsort(sp, (size_t)M0, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        uint64_t tot_nodes = 0;
        double y[64];

        /* Helper lambda via inline loop for seed + full pass */
        for (int pass = 0; pass < 2; pass++) {
            double seed_Bs[6] = {0.45, 0.9, 1.5, 2.3, 3.5, 6.0};
            int max_bi = (pass == 0) ? 6 : 1;
            int lim_oi = (pass == 0) ? ((M0 < 8) ? M0 : 8) : M0;
            for (int bi = 0; bi < max_bi; bi++) {
                if (pass == 0 && cur_best_y2 < 1e100) break;
                for (int oi = 0; oi < lim_oi; oi++) {
                    int m = sp[oi].idx;
                    double rem = (pass == 0) ? seed_Bs[bi] : (cur_best_y2 - sp[oi].e0);
                    if (pass == 0 && cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < rem) rem = cur_best_y2 - sp[oi].e0;
                    if (rem <= 1e-13) break;
                    uint64_t am = c0_masks[m];
                    int wt_a = __builtin_popcountll(am);
                    uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
                    for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((am >> i) & 1ULL));

                    GoPair pL[16], pR[16];
                    uint8_t sL[6] = {0}, sR[6] = {0}, tL = 0, tR = 0, modL = 0, modR = 0;
                    for (int h = 0; h < 2; h++) {
                        GoPair *arr = (h == 0) ? pL : pR;
                        uint8_t *s_acc = (h == 0) ? sL : sR;
                        uint8_t *t_acc = (h == 0) ? &tL : &tR;
                        uint8_t *m_acc = (h == 0) ? &modL : &modR;
                        for (int pi = 0; pi < 16; pi++) {
                            int j = h * 16 + pi;
                            int c0 = z4_pairs[2 * j], c1 = z4_pairs[2 * j + 1];
                            double y0 = y[c0], y1 = y[c1];
                            int w0_0 = (int)nearbyint(y0), w0_1 = (int)nearbyint(y1);
                            double r0 = y0 - (double)w0_0, r1 = y1 - (double)w0_1;
                            int8_t sg0 = (r0 >= 0.0) ? 1 : -1, sg1 = (r1 >= 0.0) ? 1 : -1;
                            double ar0 = fabs(r0), ar1 = fabs(r1);
                            double cost0[4] = {0.0, fmax(0.0, 1.0 - 2.0*ar0), 1.0 + 2.0*ar0, 4.0 - 4.0*ar0};
                            double cost1[4] = {0.0, fmax(0.0, 1.0 - 2.0*ar1), 1.0 + 2.0*ar1, 4.0 - 4.0*ar1};
                            int8_t dw0[4] = {0, sg0, (int8_t)(-sg0), (int8_t)(2*sg0)};
                            int8_t dw1[4] = {0, sg1, (int8_t)(-sg1), (int8_t)(2*sg1)};
                            arr[pi].c0 = c0; arr[pi].c1 = c1;
                            arr[pi].w0_0 = (int8_t)w0_0; arr[pi].s_0 = sg0;
                            arr[pi].w0_1 = (int8_t)w0_1; arr[pi].s_1 = sg1;
                            int io = 0;
                            for (int k0 = 0; k0 < 4; k0++) {
                                int b0 = (w0_0 + dw0[k0]) & 1;
                                for (int k1 = 0; k1 < 4; k1++) {
                                    int b1 = (w0_1 + dw1[k1]) & 1;
                                    uint8_t zv = inv_gray[b0][b1];
                                    GoOpt *po = &arr[pi].opts[io++];
                                    po->cost = cost0[k0] + cost1[k1];
                                    po->k0 = (uint8_t)k0; po->k1 = (uint8_t)k1;
                                    po->d_mod4 = (uint8_t)((dw0[k0] + dw1[k1]) & 3);
                                    po->s0 = (uint8_t)((z4_gk[0*32 + j] * zv) & 3);
                                    po->s1 = (uint8_t)((z4_gk[1*32 + j] * zv) & 3);
                                    po->s2 = (uint8_t)((z4_gk[2*32 + j] * zv) & 3);
                                    po->s3 = (uint8_t)((z4_gk[3*32 + j] * zv) & 3);
                                    po->s4 = (uint8_t)((z4_gk[4*32 + j] * zv) & 3);
                                    po->s5 = (uint8_t)((z4_gk[5*32 + j] * zv) & 3);
                                    po->t3 = (zv & 1U) ? t3_col[j] : 0U;
                                }
                            }
                            s_acc[0] = (s_acc[0] + arr[pi].opts[0].s0) & 3;
                            s_acc[1] = (s_acc[1] + arr[pi].opts[0].s1) & 3;
                            s_acc[2] = (s_acc[2] + arr[pi].opts[0].s2) & 3;
                            s_acc[3] = (s_acc[3] + arr[pi].opts[0].s3) & 3;
                            s_acc[4] = (s_acc[4] + arr[pi].opts[0].s4) & 3;
                            s_acc[5] = (s_acc[5] + arr[pi].opts[0].s5) & 3;
                            *t_acc ^= arr[pi].opts[0].t3;
                            *m_acc = (*m_acc + (uint8_t)((w0_0 + w0_1) & 3)) & 3;
                            sort_go_opts(arr[pi].opts);
                        }
                        sort_go_pairs(arr, 16);
                    }
                    GoCtx ctxL = {pL, rem + 1e-12, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_mod4, 0, 0};
                    dfs_go_L(&ctxL, 0, 0.0, sL[0], sL[1], sL[2], sL[3], sL[4], sL[5], tL, modL, 0ULL);
                    tot_nodes += ctxL.nodes;
                    int nd = ctxL.n_dirty;
                    double min_L = INF_D;
                    for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
                    double g_extra = rem + ((pass == 0) ? 1e-12 : 0.0);
                    uint64_t wpL = 0, wpR = 0; int found = 0;
                    if (min_L < g_extra) {
                        GoCtx ctxR = {pR, g_extra - min_L + 1e-12, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_mod4, 0, 0};
                        dfs_go_R(&ctxR, 0, 0.0, sR[0], sR[1], sR[2], sR[3], sR[4], sR[5], tR, modR, 0ULL);
                        tot_nodes += ctxR.nodes;
                        found = ctxR.found;
                    }
                    for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
                    if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                        cur_best_y2 = sp[oi].e0 + g_extra; best_m = m;
                        for (int h = 0; h < 2; h++) {
                            GoPair *arr = (h == 0) ? pL : pR;
                            uint64_t pk = (h == 0) ? wpL : wpR;
                            for (int pi = 0; pi < 16; pi++) {
                                int o = (int)((pk >> (4 * pi)) & 15ULL);
                                const GoOpt *po = &arr[pi].opts[o];
                                int8_t dw0[4] = {0, arr[pi].s_0, (int8_t)(-arr[pi].s_0), (int8_t)(2*arr[pi].s_0)};
                                int8_t dw1[4] = {0, arr[pi].s_1, (int8_t)(-arr[pi].s_1), (int8_t)(2*arr[pi].s_1)};
                                best_w[arr[pi].c0] = arr[pi].w0_0 + dw0[po->k0];
                                best_w[arr[pi].c1] = arr[pi].w0_1 + dw1[po->k1];
                            }
                        }
                    }
                }
            }
        }
        uint64_t ab = c0_masks[best_m];
        double exact_d2 = 0.0;
        for (int i = 0; i < 64; i++) {
            int vi = (int)((ab >> i) & 1ULL) + 2 * best_w[i];
            if (V_out) V_out[n * 64 + i] = vi;
            double d = x[i] - (double)vi;
            exact_d2 += d * d;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    free(best_L); free(pack_L); free(dirty); free(sp);
}


/* =========================================================================
 * MODE 105: Genuine 3-level Construction D lattice: s_u + 2*w (w mod 2 in C_1, sum(s_u + 2*w) = 0 mod 8)
 *   where s_u = sum_{j=0}^{k0-1} u_j * b_j in Z^64 (integer sum, NOT XOR!).
 *   Requires C_0 subset C_1 (even), wt(b_j) = 0 mod 4 => sum(s_u) = 0 mod 4 ALWAYS!
 * ========================================================================= */
void decode_batch_linear_constd(
    int r_bits, const uint32_t *H_col,
    int M0, const int32_t *s_shifts, /* M0 * 64 ints */
    int N, const double *X,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    int max_states = 1 << (r_bits + 2);
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint64_t *pack_L = (uint64_t *)malloc((size_t)max_states * sizeof(uint64_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    uint64_t *s_par = (uint64_t *)malloc((size_t)M0 * sizeof(uint64_t));
    uint8_t *s_tmod4 = (uint8_t *)malloc((size_t)M0 * sizeof(uint8_t));
    for (int m = 0; m < M0; m++) {
        uint64_t pm = 0ULL;
        int sm = 0;
        const int32_t *su = s_shifts + m * 64;
        for (int i = 0; i < 64; i++) {
            if (su[i] & 1) pm |= (1ULL << i);
            sm += su[i];
        }
        s_par[m] = pm;
        /* sum(s_u + 2*w) = 0 mod 8 <=> 2*sum(w) = -sm mod 8 <=> sum(w) = -(sm/2) mod 4 */
        s_tmod4[m] = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
    }

    double *E0_arr = (double *)malloc((size_t)M0 * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_w[64], tmp_w[64];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                double xi = x[blk * 8 + bit];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = r0 * r0; e1_b[bit] = r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        double min_E0 = INF_D;
        for (int m = 0; m < M0; m++) {
            uint64_t a = s_par[m];
            double e = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                       lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
            E0_arr[m] = e;
            if (e < min_E0) min_E0 = e;
        }
        double cap = min_E0 + 2.6;
        int n_sel = 0;
        for (int m = 0; m < M0; m++) if (E0_arr[m] <= cap) { sp[n_sel].e0 = E0_arr[m]; sp[n_sel].idx = m; n_sel++; }
        if (n_sel < 24) { n_sel = M0; for (int m = 0; m < M0; m++) { sp[m].e0 = E0_arr[m]; sp[m].idx = m; } }
        qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        uint64_t tot_nodes = 0;
        double y[64];

        double seed_Bs[7] = {0.35, 0.75, 1.25, 2.0, 3.0, 4.5, 7.0};
        int n_seed = (n_sel < 8) ? n_sel : 8;
        for (int bi = 0; bi < 7 && cur_best_y2 > 1e100; bi++) {
            for (int oi = 0; oi < n_seed; oi++) {
                int m = sp[oi].idx;
                if (sp[oi].e0 >= cur_best_y2) break;
                double B = seed_Bs[bi];
                if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                const int32_t *su = s_shifts + m * 64;
                uint8_t target_mod4 = s_tmod4[m];
                for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)su[i]);
                CoordCand cL[32], cR[32];
                uint32_t sL, lL, eL, sR, lR, eR; uint8_t mL, mR;
                build_half(y, 0, H_col, NULL, NULL, cL, &sL, &lL, &eL, &mL);
                build_half(y, 32, H_col, NULL, NULL, cR, &sR, &lR, &eR, &mR);
                LinCtx ctxL = {cL, B + 1e-12, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_mod4, 0, 0};
                dfs_lin_L(&ctxL, 0, 0.0, sL, mL, 0ULL);
                tot_nodes += ctxL.nodes;
                int nd = ctxL.n_dirty;
                double min_L = INF_D;
                for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
                double g_extra = B + 1e-12; uint64_t wpL = 0, wpR = 0; int found = 0;
                if (min_L < B + 1e-12) {
                    LinCtx ctxR = {cR, B + 1e-12 - min_L, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_mod4, 0, 0};
                    dfs_lin_R(&ctxR, 0, 0.0, sR, mR, 0ULL);
                    tot_nodes += ctxR.nodes;
                    found = ctxR.found;
                }
                for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
                if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + g_extra; best_m = m;
                    recon_half(cL, 32, wpL, best_w); recon_half(cR, 32, wpR, best_w + 32);
                }
            }
        }
        if (cur_best_y2 > cap && n_sel < M0) {
            n_sel = M0; for (int m = 0; m < M0; m++) { sp[m].e0 = E0_arr[m]; sp[m].idx = m; }
            qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);
        }
        for (int oi = 0; oi < n_sel; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            const int32_t *su = s_shifts + m * 64;
            uint8_t target_mod4 = s_tmod4[m];
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)su[i]);
            CoordCand cL[32], cR[32];
            uint32_t sL, lL, eL, sR, lR, eR; uint8_t mL, mR;
            build_half(y, 0, H_col, NULL, NULL, cL, &sL, &lL, &eL, &mL);
            build_half(y, 32, H_col, NULL, NULL, cR, &sR, &lR, &eR, &mR);
            LinCtx ctxL = {cL, rem + 1e-12, best_L, pack_L, dirty, 0, NULL, NULL, NULL, NULL, NULL, 0.0, target_mod4, 0, 0};
            dfs_lin_L(&ctxL, 0, 0.0, sL, mL, 0ULL);
            tot_nodes += ctxL.nodes;
            int nd = ctxL.n_dirty;
            double min_L = INF_D;
            for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
            double g_extra = rem; uint64_t wpL = 0, wpR = 0; int found = 0;
            if (min_L < rem) {
                LinCtx ctxR = {cR, rem - min_L + 1e-12, NULL, NULL, NULL, 0, best_L, pack_L, &g_extra, &wpL, &wpR, min_L, target_mod4, 0, 0};
                dfs_lin_R(&ctxR, 0, 0.0, sR, mR, 0ULL);
                tot_nodes += ctxR.nodes;
                found = ctxR.found;
            }
            for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
            if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                cur_best_y2 = sp[oi].e0 + g_extra; best_m = m;
                recon_half(cL, 32, wpL, best_w); recon_half(cR, 32, wpR, best_w + 32);
            }
        }
        const int32_t *sb = s_shifts + best_m * 64;
        double exact_d2 = 0.0;
        for (int i = 0; i < 64; i++) {
            int vi = sb[i] + 2 * best_w[i];
            if (V_out) V_out[n * 64 + i] = vi;
            double d = x[i] - (double)vi;
            exact_d2 += d * d;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    free(best_L); free(pack_L); free(dirty); free(s_par); free(s_tmod4); free(E0_arr); free(sp);
}
