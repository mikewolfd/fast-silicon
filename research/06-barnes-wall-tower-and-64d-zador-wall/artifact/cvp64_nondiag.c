/*
 * cvp64_nondiag.c — Fast 100%-Exact Non-Diagonal SL_64(R) CVP Engine & Zero-MITM Oracles
 * for BW_64 (Lambda_6) and L_D(eBCH_16, eBCH_51).
 *
 * Implements:
 *   1. decode_batch_bw64_blk2 : 100%-exact MITM for arbitrary 32x(2x2) SPD block metric M on BW_64
 *   2. decode_batch_ld_blk2   : 100%-exact MITM for arbitrary 32x(2x2) SPD block metric M on L_D
 *   3. decode_batch_full_dense: 100%-exact spectral-envelope MITM for ANY dense 64x64 SPD M (BW_64 / L_D)
 *   4. independent_raw_oracle_blk2 / independent_raw_oracle_full : zero-MITM raw exhaustive C oracles!
 *
 * Zero approximations, complete unbounded integer enumeration per coordinate/pair,
 * pointer-sorted candidates (zero struct copies), precomputed exact 2D minima per target,
 * and hard overflow checks (return status != 0 if any static/dynamic limit ever hit).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define INF_D 1e300
#define MAX_PAIR_OPTS 96
#define MAX_COORD_OPTS 32

/* =========================================================================
 * Exact 2D Cholesky Ellipse Enumeration for Block-2x2 SPD Metric M_p
 * ========================================================================= */
typedef struct {
    double cost;
    int16_t w0, w1;
    uint8_t d_mod4;
    uint32_t d_loc;
    uint32_t d_syn;
} PairOpt;

typedef struct {
    int c0, c1;
    int n_opts;
    PairOpt opts[MAX_PAIR_OPTS];
} PairCand;

static void sort_pair_opts(PairOpt *a, int n) {
    for (int i = 1; i < n; i++) {
        PairOpt k = a[i];
        int j = i - 1;
        while (j >= 0 && a[j].cost > k.cost) { a[j + 1] = a[j]; j--; }
        a[j + 1] = k;
    }
}

static void sort_pair_ptrs(const PairCand **ptrs, int n) {
    for (int i = 1; i < n; i++) {
        const PairCand *k = ptrs[i];
        double k1 = (k->n_opts > 1) ? k->opts[1].cost : INF_D;
        int j = i - 1;
        while (j >= 0) {
            double j1 = (ptrs[j]->n_opts > 1) ? ptrs[j]->opts[1].cost : INF_D;
            if (j1 <= k1) break;
            ptrs[j + 1] = ptrs[j];
            j--;
        }
        ptrs[j + 1] = k;
    }
}

static double exact_2d_min(double y0, double y1, double a, double b, double c,
                           int *w0_best, int *w1_best) {
    double det = a * c - b * b;
    double schur = det / a;
    int w1_0 = (int)nearbyint(y1);
    double c0_0 = y0 - (b / a) * ((double)w1_0 - y1);
    int w0_0 = (int)nearbyint(c0_0);
    double d0 = (double)w0_0 - y0, d1 = (double)w1_0 - y1;
    double best = a * d0 * d0 + 2.0 * b * d0 * d1 + c * d1 * d1;
    int bw0 = w0_0, bw1 = w1_0;

    double r1 = sqrt((best + 1e-13) / schur);
    int lo1 = (int)floor(y1 - r1), hi1 = (int)ceil(y1 + r1);
    for (int w1 = lo1; w1 <= hi1; w1++) {
        double dd1 = (double)w1 - y1;
        double rem = best - schur * dd1 * dd1;
        if (rem < -1e-13) continue;
        if (rem < 0.0) rem = 0.0;
        double center = y0 - (b / a) * dd1;
        double r0 = sqrt((rem + 1e-13) / a);
        int lo0 = (int)floor(center - r0), hi0 = (int)ceil(center + r0);
        for (int w0 = lo0; w0 <= hi0; w0++) {
            double dd0 = (double)w0 - y0;
            double q = a * dd0 * dd0 + 2.0 * b * dd0 * dd1 + c * dd1 * dd1;
            if (q < best) { best = q; bw0 = w0; bw1 = w1; }
        }
    }
    if (w0_best) *w0_best = bw0;
    if (w1_best) *w1_best = bw1;
    return best;
}

/* Fast exact 2D pair enumeration using precomputed (e0, bw0, bw1) */
static int build_pair_2d_fast(
    int c0, int c1, double y0, double y1,
    double a, double b, double c,
    double e0, int bw0, int bw1,
    uint32_t loc0_mask, uint32_t loc1_mask,
    uint32_t syn0_mask, uint32_t syn1_mask,
    double budget,
    PairCand *out_cand,
    uint32_t *base_loc_out, uint32_t *base_syn_out, uint8_t *base_mod4_out
) {
    uint32_t bloc = ((bw0 & 1) ? loc0_mask : 0U) ^ ((bw1 & 1) ? loc1_mask : 0U);
    uint32_t bsyn = ((bw0 & 1) ? syn0_mask : 0U) ^ ((bw1 & 1) ? syn1_mask : 0U);
    uint8_t bmod4 = (uint8_t)((bw0 + bw1) & 3);
    *base_loc_out = bloc;
    *base_syn_out = bsyn;
    *base_mod4_out = bmod4;

    out_cand->c0 = c0;
    out_cand->c1 = c1;

    double det = a * c - b * b;
    double schur = det / a;
    double R2 = e0 + fmax(0.0, budget) + 1e-11;
    double r1 = sqrt(R2 / schur);
    int lo1 = (int)floor(y1 - r1), hi1 = (int)ceil(y1 + r1);
    int n_opts = 0;

    for (int w1 = lo1; w1 <= hi1; w1++) {
        double dd1 = (double)w1 - y1;
        double rem = R2 - schur * dd1 * dd1;
        if (rem < -1e-12) continue;
        if (rem < 0.0) rem = 0.0;
        double center = y0 - (b / a) * dd1;
        double r0 = sqrt((rem + 1e-12) / a);
        int lo0 = (int)floor(center - r0), hi0 = (int)ceil(center + r0);
        for (int w0 = lo0; w0 <= hi0; w0++) {
            double dd0 = (double)w0 - y0;
            double q = a * dd0 * dd0 + 2.0 * b * dd0 * dd1 + c * dd1 * dd1;
            double inc = q - e0;
            if (inc < 0.0) inc = 0.0;
            if (w0 == bw0 && w1 == bw1) inc = 0.0;
            else if (inc >= budget + 1e-11) continue;
            if (n_opts >= MAX_PAIR_OPTS) return -1;
            PairOpt *po = &out_cand->opts[n_opts++];
            po->cost = inc;
            po->w0 = (int16_t)w0;
            po->w1 = (int16_t)w1;
            po->d_mod4 = (uint8_t)(((w0 + w1) - (bw0 + bw1)) & 3);
            uint32_t ploc = ((w0 & 1) ? loc0_mask : 0U) ^ ((w1 & 1) ? loc1_mask : 0U);
            uint32_t psyn = ((w0 & 1) ? syn0_mask : 0U) ^ ((w1 & 1) ? syn1_mask : 0U);
            po->d_loc = ploc ^ bloc;
            po->d_syn = psyn ^ bsyn;
        }
    }
    sort_pair_opts(out_cand->opts, n_opts);
    if (out_cand->opts[0].w0 != bw0 || out_cand->opts[0].w1 != bw1) {
        for (int k = 1; k < n_opts; k++) {
            if (out_cand->opts[k].w0 == bw0 && out_cand->opts[k].w1 == bw1) {
                PairOpt tmp = out_cand->opts[0];
                out_cand->opts[0] = out_cand->opts[k];
                out_cand->opts[k] = tmp;
                break;
            }
        }
    }
    out_cand->n_opts = n_opts;
    return 0;
}

typedef struct { double e0; int idx; } SP;
static int cmp_sp(const void *a, const void *b) {
    double da = ((const SP *)a)->e0, db = ((const SP *)b)->e0;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* =========================================================================
 * 1. BW_64 Block-2x2 Exact MITM Solver (16 Left pairs + 16 Right pairs)
 * ========================================================================= */
typedef struct {
    const PairCand **pairs;
    double budget;
    double *best_cost;
    uint8_t *best_pack;
    const double *best_L;
    const uint8_t *pack_L;
    double *global_best_extra;
    uint8_t *win_pack_L;
    uint8_t *win_pack_R;
    double min_L_cost;
    uint8_t target_bit;
    int found;
    uint64_t nodes;
    uint8_t cur_pack[16];
} Blk2RmCtx;

static void dfs_blk2_rm_L(Blk2RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (syn << 1) | ((mod4 >> 1) & 1U);
        if (cost < ctx->best_cost[st]) {
            ctx->best_cost[st] = cost;
            memcpy(ctx->best_pack + st * 16, ctx->cur_pack, 16);
        }
    } else {
        if (idx >= 16) return;
        const PairCand *p0 = ctx->pairs[idx];
        if (p0->n_opts <= 1 || cost + p0->opts[1].cost >= ctx->budget) return;
    }
    for (int i = idx; i < 16; i++) {
        const PairCand *p = ctx->pairs[i];
        if (p->n_opts <= 1 || cost + p->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < p->n_opts; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint8_t)o;
            dfs_blk2_rm_L(ctx, i + 1, nc, loc ^ p->opts[o].d_loc, syn ^ p->opts[o].d_syn,
                          (uint8_t)((mod4 + p->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static void dfs_blk2_rm_R(Blk2RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (syn << 1) | (((mod4 >> 1) & 1U) ^ ctx->target_bit);
        double lc = ctx->best_L[st];
        if (lc < INF_D * 0.5) {
            double tot = cost + lc;
            if (tot < *(ctx->global_best_extra)) {
                *(ctx->global_best_extra) = tot;
                memcpy(ctx->win_pack_L, ctx->pack_L + st * 16, 16);
                memcpy(ctx->win_pack_R, ctx->cur_pack, 16);
                ctx->found = 1;
                double nb = tot - ctx->min_L_cost;
                if (nb < ctx->budget) ctx->budget = nb;
            }
        }
    } else {
        if (idx >= 16) return;
        const PairCand *p0 = ctx->pairs[idx];
        if (p0->n_opts <= 1 || cost + p0->opts[1].cost >= ctx->budget) return;
    }
    for (int i = idx; i < 16; i++) {
        const PairCand *p = ctx->pairs[i];
        if (p->n_opts <= 1 || cost + p->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < p->n_opts; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint8_t)o;
            dfs_blk2_rm_R(ctx, i + 1, nc, loc ^ p->opts[o].d_loc, syn ^ p->opts[o].d_syn,
                          (uint8_t)((mod4 + p->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static int run_one_shift_bw64_blk2(
    uint64_t a_mask, double rem,
    const double *x, const int32_t *pair_idx, const double *M_blk,
    const double e0_pair[32][4], const int bw0_pair[32][4], const int bw1_pair[32][4],
    const uint32_t *rm15_col, const uint32_t *q10_col,
    double *best_L, uint8_t *pack_L,
    double *out_extra, int *w_out, uint64_t *nodes_acc, int *err_flag
) {
    int wt_a = __builtin_popcountll(a_mask);
    uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
    uint8_t target_bit = (target_mod4 >> 1) & 1;

    PairCand pL[16], pR[16];
    const PairCand *ptrL[16], *ptrR[16];
    uint32_t lL = 0, sL = 0, lR = 0, sR = 0;
    uint8_t mL = 0, mR = 0;

    for (int h = 0; h < 2; h++) {
        PairCand *arr = (h == 0) ? pL : pR;
        const PairCand **ptrs = (h == 0) ? ptrL : ptrR;
        uint32_t *l_acc = (h == 0) ? &lL : &lR;
        uint32_t *s_acc = (h == 0) ? &sL : &sR;
        uint8_t  *m_acc = (h == 0) ? &mL : &mR;
        for (int k = 0; k < 16; k++) {
            int p = h * 16 + k;
            int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
            int b0 = (int)((a_mask >> c0) & 1ULL), b1 = (int)((a_mask >> c1) & 1ULL);
            int pat = b0 | (b1 << 1);
            double y0 = 0.5 * (x[c0] - (double)b0), y1 = 0.5 * (x[c1] - (double)b1);
            uint32_t bl = 0, bs = 0; uint8_t bm = 0;
            int rc = build_pair_2d_fast(
                c0, c1, y0, y1, M_blk[3 * p], M_blk[3 * p + 1], M_blk[3 * p + 2],
                e0_pair[p][pat], bw0_pair[p][pat], bw1_pair[p][pat],
                rm15_col[c0 & 31], rm15_col[c1 & 31],
                q10_col[c0 & 31], q10_col[c1 & 31],
                rem + 1e-11, &arr[k], &bl, &bs, &bm
            );
            if (rc != 0) { *err_flag = -1; return 0; }
            ptrs[k] = &arr[k];
            *l_acc ^= bl; *s_acc ^= bs; *m_acc = (uint8_t)((*m_acc + bm) & 3);
        }
        sort_pair_ptrs(ptrs, 16);
    }

    double min_R = (lR == 0) ? 0.0 : ((ptrR[0]->n_opts > 1) ? ptrR[0]->opts[1].cost : INF_D);
    double bL = rem - min_R + 1e-11;
    if (bL <= 0.0) return 0;

    for (int s = 0; s < 2048; s++) best_L[s] = INF_D;
    double g_extra = rem;
    uint8_t wpL[16] = {0}, wpR[16] = {0};
    int found = 0;

    Blk2RmCtx ctxL;
    memset(&ctxL, 0, sizeof(ctxL));
    ctxL.pairs = ptrL; ctxL.budget = bL; ctxL.best_cost = best_L; ctxL.best_pack = pack_L;
    ctxL.target_bit = target_bit;
    dfs_blk2_rm_L(&ctxL, 0, 0.0, lL, sL, mL);
    *nodes_acc += ctxL.nodes;

    double min_L = INF_D;
    for (int s = 0; s < 2048; s++) if (best_L[s] < min_L) min_L = best_L[s];
    if (min_L < rem) {
        Blk2RmCtx ctxR;
        memset(&ctxR, 0, sizeof(ctxR));
        ctxR.pairs = ptrR; ctxR.budget = rem - min_L + 1e-11;
        ctxR.best_L = best_L; ctxR.pack_L = pack_L;
        ctxR.global_best_extra = &g_extra; ctxR.win_pack_L = wpL; ctxR.win_pack_R = wpR;
        ctxR.min_L_cost = min_L; ctxR.target_bit = target_bit;
        dfs_blk2_rm_R(&ctxR, 0, 0.0, lR, sR, mR);
        *nodes_acc += ctxR.nodes;
        found = ctxR.found;
    }
    if (found) {
        for (int k = 0; k < 16; k++) {
            const PairOpt *oL = &ptrL[k]->opts[wpL[k]];
            w_out[ptrL[k]->c0] = oL->w0; w_out[ptrL[k]->c1] = oL->w1;
            const PairOpt *oR = &ptrR[k]->opts[wpR[k]];
            w_out[ptrR[k]->c0] = oR->w0; w_out[ptrR[k]->c1] = oR->w1;
        }
        *out_extra = g_extra;
    }
    return found;
}

int decode_batch_bw64_blk2(
    int M0, const uint64_t *c0_masks,
    int N, const double *X,
    const int32_t *pair_idx,
    const double *M_blk,
    const uint32_t *rm15_col, const uint32_t *q10_col,
    const int32_t *V_seed,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    double best_L[2048];
    uint8_t pack_L[2048 * 16];
    SP sp[128];
    int best_w[64], tmp_w[64], best_v[64];
    int err_flag = 0;

    double lam_max = 1.0;
    for (int p = 0; p < 32; p++) {
        double a = M_blk[3 * p], b = M_blk[3 * p + 1], c = M_blk[3 * p + 2];
        double lmax = 0.5 * ((a + c) + sqrt((a - c) * (a - c) + 4.0 * b * b));
        if (lmax > lam_max) lam_max = lmax;
    }

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double e0_pair[32][4];
        int bw0_pair[32][4], bw1_pair[32][4];
        for (int p = 0; p < 32; p++) {
            int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
            double ma = M_blk[3 * p], mb = M_blk[3 * p + 1], mc = M_blk[3 * p + 2];
            for (int pat = 0; pat < 4; pat++) {
                double y0 = 0.5 * (x[c0] - (double)(pat & 1));
                double y1 = 0.5 * (x[c1] - (double)((pat >> 1) & 1));
                e0_pair[p][pat] = exact_2d_min(y0, y1, ma, mb, mc, &bw0_pair[p][pat], &bw1_pair[p][pat]);
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = c0_masks[m];
            double e = 0.0;
            for (int p = 0; p < 32; p++) {
                int pat = (int)(((a >> pair_idx[2 * p]) & 1ULL) | (((a >> pair_idx[2 * p + 1]) & 1ULL) << 1));
                e += e0_pair[p][pat];
            }
            sp[m].e0 = e;
            sp[m].idx = m;
        }
        qsort(sp, (size_t)M0, sizeof(SP), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        int has_seed = 0;
        double seed_d2 = INF_D;
        uint64_t tot_nodes = 0;

        if (V_seed) {
            seed_d2 = 0.0;
            for (int i = 0; i < 64; i++) best_v[i] = V_seed[n * 64 + i];
            for (int p = 0; p < 32; p++) {
                int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
                double d0 = x[c0] - (double)best_v[c0], d1 = x[c1] - (double)best_v[c1];
                seed_d2 += M_blk[3 * p] * d0 * d0 + 2.0 * M_blk[3 * p + 1] * d0 * d1 + M_blk[3 * p + 2] * d1 * d1;
            }
            cur_best_y2 = seed_d2 * 0.25;
            has_seed = 1;
        } else {
            double seed_Bs[8] = {0.40, 0.80, 1.30, 2.00, 3.20, 5.00, 8.50, 16.0};
            int n_seed = (M0 < 8) ? M0 : 8;
            for (int bi = 0; bi < 8 && cur_best_y2 > 1e100; bi++) {
                for (int oi = 0; oi < n_seed; oi++) {
                    int m = sp[oi].idx;
                    if (sp[oi].e0 >= cur_best_y2) break;
                    double B = seed_Bs[bi] * lam_max;
                    if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                    double extra = 0.0;
                    if (run_one_shift_bw64_blk2(c0_masks[m], B + 1e-11, x, pair_idx, M_blk,
                                                e0_pair, bw0_pair, bw1_pair, rm15_col, q10_col,
                                                best_L, pack_L, &extra, tmp_w, &tot_nodes, &err_flag)) {
                        if (sp[oi].e0 + extra < cur_best_y2) {
                            cur_best_y2 = sp[oi].e0 + extra;
                            best_m = m;
                            memcpy(best_w, tmp_w, sizeof(best_w));
                        }
                    }
                    if (err_flag) return err_flag;
                }
            }
            if (best_m < 0) return -2;
        }

        for (int oi = 0; oi < M0; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            double extra = 0.0;
            if (run_one_shift_bw64_blk2(c0_masks[m], rem, x, pair_idx, M_blk,
                                        e0_pair, bw0_pair, bw1_pair, rm15_col, q10_col,
                                        best_L, pack_L, &extra, tmp_w, &tot_nodes, &err_flag)) {
                if (sp[oi].e0 + extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + extra;
                    best_m = m;
                    memcpy(best_w, tmp_w, sizeof(best_w));
                }
            }
            if (err_flag) return err_flag;
        }
        double exact_d2 = 0.0;
        if (best_m >= 0) {
            uint64_t ab = c0_masks[best_m];
            for (int i = 0; i < 64; i++) best_v[i] = (int)((ab >> i) & 1ULL) + 2 * best_w[i];
            for (int p = 0; p < 32; p++) {
                int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
                double d0 = x[c0] - (double)best_v[c0], d1 = x[c1] - (double)best_v[c1];
                exact_d2 += M_blk[3 * p] * d0 * d0 + 2.0 * M_blk[3 * p + 1] * d0 * d1 + M_blk[3 * p + 2] * d1 * d1;
            }
        } else {
            if (!has_seed) return -2;
            exact_d2 = seed_d2;
        }
        if (V_out) for (int i = 0; i < 64; i++) V_out[n * 64 + i] = best_v[i];
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
    return 0;
}

/* =========================================================================
 * 2. L_D(eBCH_16, eBCH_51) Block-2x2 Exact MITM Solver (Arbitrary 32 pairs!)
 * ========================================================================= */
typedef struct {
    const PairCand **pairs;
    double budget;
    double *best_cost;
    uint8_t *best_pack;
    uint32_t *dirty;
    int n_dirty;
    const double *best_L;
    const uint8_t *pack_L;
    double *global_best_extra;
    uint8_t *win_pack_L;
    uint8_t *win_pack_R;
    double min_L_cost;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
    uint8_t cur_pack[16];
} Blk2LinCtx;

static void dfs_blk2_lin_L(Blk2LinCtx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    uint32_t st = (syn << 2) | mod4;
    if (ctx->best_cost[st] > 1e100) {
        ctx->dirty[ctx->n_dirty++] = st;
        ctx->best_cost[st] = cost;
        memcpy(ctx->best_pack + (size_t)st * 16, ctx->cur_pack, 16);
    } else if (cost < ctx->best_cost[st]) {
        ctx->best_cost[st] = cost;
        memcpy(ctx->best_pack + (size_t)st * 16, ctx->cur_pack, 16);
    }
    for (int i = idx; i < 16; i++) {
        const PairCand *p = ctx->pairs[i];
        if (p->n_opts <= 1 || cost + p->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < p->n_opts; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint8_t)o;
            dfs_blk2_lin_L(ctx, i + 1, nc, syn ^ p->opts[o].d_syn,
                           (uint8_t)((mod4 + p->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static void dfs_blk2_lin_R(Blk2LinCtx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    uint32_t st = (syn << 2) | ((ctx->target_mod4 - mod4) & 3U);
    double lc = ctx->best_L[st];
    if (lc < INF_D * 0.5) {
        double tot = cost + lc;
        if (tot < *(ctx->global_best_extra)) {
            *(ctx->global_best_extra) = tot;
            memcpy(ctx->win_pack_L, ctx->pack_L + (size_t)st * 16, 16);
            memcpy(ctx->win_pack_R, ctx->cur_pack, 16);
            ctx->found = 1;
            double nb = tot - ctx->min_L_cost;
            if (nb < ctx->budget) ctx->budget = nb;
        }
    }
    for (int i = idx; i < 16; i++) {
        const PairCand *p = ctx->pairs[i];
        if (p->n_opts <= 1 || cost + p->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < p->n_opts; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint8_t)o;
            dfs_blk2_lin_R(ctx, i + 1, nc, syn ^ p->opts[o].d_syn,
                           (uint8_t)((mod4 + p->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static int run_one_shift_ld_blk2(
    const int32_t *su, uint8_t target_mod4, double rem,
    const double *x, const int32_t *pair_idx, const double *M_blk,
    const double e0_pair[32][4], const int bw0_pair[32][4], const int bw1_pair[32][4],
    const uint32_t *H_col,
    double *best_L, uint8_t *pack_L, uint32_t *dirty,
    double *out_extra, int *w_out, uint64_t *nodes_acc, int *err_flag
) {
    PairCand pL[16], pR[16];
    const PairCand *ptrL[16], *ptrR[16];
    uint32_t sL = 0, sR = 0;
    uint8_t mL = 0, mR = 0;

    for (int h = 0; h < 2; h++) {
        PairCand *arr = (h == 0) ? pL : pR;
        const PairCand **ptrs = (h == 0) ? ptrL : ptrR;
        uint32_t *s_acc = (h == 0) ? &sL : &sR;
        uint8_t  *m_acc = (h == 0) ? &mL : &mR;
        for (int k = 0; k < 16; k++) {
            int p = h * 16 + k;
            int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
            int s0 = su[c0], s1 = su[c1];
            int b0 = s0 & 1, b1 = s1 & 1;
            int q0 = (s0 - b0) / 2, q1 = (s1 - b1) / 2;
            int pat = b0 | (b1 << 1);
            double y0 = 0.5 * (x[c0] - (double)s0), y1 = 0.5 * (x[c1] - (double)s1);
            uint32_t bl = 0, bs = 0; uint8_t bm = 0;
            int rc = build_pair_2d_fast(
                c0, c1, y0, y1, M_blk[3 * p], M_blk[3 * p + 1], M_blk[3 * p + 2],
                e0_pair[p][pat], bw0_pair[p][pat] - q0, bw1_pair[p][pat] - q1,
                0U, 0U, H_col[c0], H_col[c1],
                rem + 1e-11, &arr[k], &bl, &bs, &bm
            );
            if (rc != 0) { *err_flag = -1; return 0; }
            ptrs[k] = &arr[k];
            *s_acc ^= bs; *m_acc = (uint8_t)((*m_acc + bm) & 3);
        }
        sort_pair_ptrs(ptrs, 16);
    }

    Blk2LinCtx ctxL;
    memset(&ctxL, 0, sizeof(ctxL));
    ctxL.pairs = ptrL; ctxL.budget = rem + 1e-11;
    ctxL.best_cost = best_L; ctxL.best_pack = pack_L; ctxL.dirty = dirty;
    ctxL.target_mod4 = target_mod4;
    dfs_blk2_lin_L(&ctxL, 0, 0.0, sL, mL);
    *nodes_acc += ctxL.nodes;
    int nd = ctxL.n_dirty;

    double min_L = INF_D;
    for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
    double g_extra = rem;
    uint8_t wpL[16] = {0}, wpR[16] = {0};
    int found = 0;
    if (min_L < rem) {
        Blk2LinCtx ctxR;
        memset(&ctxR, 0, sizeof(ctxR));
        ctxR.pairs = ptrR; ctxR.budget = rem - min_L + 1e-11;
        ctxR.best_L = best_L; ctxR.pack_L = pack_L;
        ctxR.global_best_extra = &g_extra; ctxR.win_pack_L = wpL; ctxR.win_pack_R = wpR;
        ctxR.min_L_cost = min_L; ctxR.target_mod4 = target_mod4;
        dfs_blk2_lin_R(&ctxR, 0, 0.0, sR, mR);
        *nodes_acc += ctxR.nodes;
        found = ctxR.found;
    }
    for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
    if (found) {
        for (int k = 0; k < 16; k++) {
            const PairOpt *oL = &ptrL[k]->opts[wpL[k]];
            w_out[ptrL[k]->c0] = oL->w0; w_out[ptrL[k]->c1] = oL->w1;
            const PairOpt *oR = &ptrR[k]->opts[wpR[k]];
            w_out[ptrR[k]->c0] = oR->w0; w_out[ptrR[k]->c1] = oR->w1;
        }
        *out_extra = g_extra;
    }
    return found;
}

int decode_batch_ld_blk2(
    int r_bits, const uint32_t *H_col,
    int M0, const int32_t *s_shifts,
    int N, const double *X,
    const int32_t *pair_idx,
    const double *M_blk,
    const int32_t *V_seed,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    int max_states = 1 << (r_bits + 2);
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    uint8_t *pack_L = (uint8_t *)malloc((size_t)max_states * 16 * sizeof(uint8_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    uint8_t *s_pbytes = (uint8_t *)malloc((size_t)M0 * 8 * sizeof(uint8_t));
    uint8_t *s_tmod4 = (uint8_t *)malloc((size_t)M0 * sizeof(uint8_t));
    for (int m = 0; m < M0; m++) {
        const int32_t *su = s_shifts + (size_t)m * 64;
        int sm = 0;
        for (int i = 0; i < 64; i++) sm += su[i];
        s_tmod4[m] = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
        for (int blk = 0; blk < 8; blk++) {
            uint8_t pat = 0;
            for (int k = 0; k < 4; k++) {
                int p = blk * 4 + k;
                int b0 = su[pair_idx[2 * p]] & 1;
                int b1 = su[pair_idx[2 * p + 1]] & 1;
                pat |= (uint8_t)((b0 | (b1 << 1)) << (2 * k));
            }
            s_pbytes[(size_t)m * 8 + blk] = pat;
        }
    }

    double lam_max = 1.0;
    for (int p = 0; p < 32; p++) {
        double a = M_blk[3 * p], b = M_blk[3 * p + 1], c = M_blk[3 * p + 2];
        double lmax = 0.5 * ((a + c) + sqrt((a - c) * (a - c) + 4.0 * b * b));
        if (lmax > lam_max) lam_max = lmax;
    }

    double *E0_arr = (double *)malloc((size_t)M0 * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_w[64], tmp_w[64], best_v[64];
    int err_flag = 0;

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double e0_pair[32][4];
        int bw0_pair[32][4], bw1_pair[32][4];
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            for (int k = 0; k < 4; k++) {
                int p = blk * 4 + k;
                int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
                double ma = M_blk[3 * p], mb = M_blk[3 * p + 1], mc = M_blk[3 * p + 2];
                for (int pat2 = 0; pat2 < 4; pat2++) {
                    double y0 = 0.5 * (x[c0] - (double)(pat2 & 1));
                    double y1 = 0.5 * (x[c1] - (double)((pat2 >> 1) & 1));
                    e0_pair[p][pat2] = exact_2d_min(y0, y1, ma, mb, mc, &bw0_pair[p][pat2], &bw1_pair[p][pat2]);
                }
            }
            int base_p = blk * 4;
            for (int pat = 0; pat < 256; pat++) {
                lut[blk][pat] = e0_pair[base_p][pat & 3] + e0_pair[base_p + 1][(pat >> 2) & 3] +
                                e0_pair[base_p + 2][(pat >> 4) & 3] + e0_pair[base_p + 3][(pat >> 6) & 3];
            }
        }
        double min_E0 = INF_D;
        for (int m = 0; m < M0; m++) {
            const uint8_t *pb = s_pbytes + (size_t)m * 8;
            double e = lut[0][pb[0]] + lut[1][pb[1]] + lut[2][pb[2]] + lut[3][pb[3]] +
                       lut[4][pb[4]] + lut[5][pb[5]] + lut[6][pb[6]] + lut[7][pb[7]];
            E0_arr[m] = e;
            if (e < min_E0) min_E0 = e;
        }

        double cur_best_y2 = INF_D;
        int best_m = -1;
        int has_seed = 0;
        double seed_d2 = INF_D;
        uint64_t tot_nodes = 0;
        int n_sel = 0;

        if (V_seed) {
            seed_d2 = 0.0;
            for (int i = 0; i < 64; i++) best_v[i] = V_seed[n * 64 + i];
            for (int p = 0; p < 32; p++) {
                int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
                double d0 = x[c0] - (double)best_v[c0], d1 = x[c1] - (double)best_v[c1];
                seed_d2 += M_blk[3 * p] * d0 * d0 + 2.0 * M_blk[3 * p + 1] * d0 * d1 + M_blk[3 * p + 2] * d1 * d1;
            }
            cur_best_y2 = seed_d2 * 0.25;
            has_seed = 1;
            double cap = cur_best_y2 + 1e-10;
            for (int m = 0; m < M0; m++) if (E0_arr[m] <= cap) { sp[n_sel].e0 = E0_arr[m]; sp[n_sel].idx = m; n_sel++; }
            qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);
        } else {
            double cap = min_E0 + 2.8 * lam_max;
            for (int m = 0; m < M0; m++) if (E0_arr[m] <= cap) { sp[n_sel].e0 = E0_arr[m]; sp[n_sel].idx = m; n_sel++; }
            if (n_sel < 24) { n_sel = M0; for (int m = 0; m < M0; m++) { sp[m].e0 = E0_arr[m]; sp[m].idx = m; } }
            qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);

            double seed_Bs[8] = {0.35, 0.75, 1.25, 2.0, 3.0, 4.5, 7.0, 12.0};
            int n_seed = (n_sel < 8) ? n_sel : 8;
            for (int bi = 0; bi < 8 && cur_best_y2 > 1e100; bi++) {
                for (int oi = 0; oi < n_seed; oi++) {
                    int m = sp[oi].idx;
                    if (sp[oi].e0 >= cur_best_y2) break;
                    double B = seed_Bs[bi] * lam_max;
                    if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                    double extra = 0.0;
                    if (run_one_shift_ld_blk2(s_shifts + (size_t)m * 64, s_tmod4[m], B + 1e-11,
                                              x, pair_idx, M_blk, e0_pair, bw0_pair, bw1_pair,
                                              H_col, best_L, pack_L, dirty,
                                              &extra, tmp_w, &tot_nodes, &err_flag)) {
                        if (sp[oi].e0 + extra < cur_best_y2) {
                            cur_best_y2 = sp[oi].e0 + extra;
                            best_m = m;
                            memcpy(best_w, tmp_w, sizeof(best_w));
                        }
                    }
                    if (err_flag) goto cleanup;
                }
            }
            if (best_m < 0) { err_flag = -2; goto cleanup; }
            if (cur_best_y2 > cap && n_sel < M0) {
                n_sel = M0;
                for (int m = 0; m < M0; m++) { sp[m].e0 = E0_arr[m]; sp[m].idx = m; }
                qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);
            }
        }

        for (int oi = 0; oi < n_sel; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            double extra = 0.0;
            if (run_one_shift_ld_blk2(s_shifts + (size_t)m * 64, s_tmod4[m], rem,
                                      x, pair_idx, M_blk, e0_pair, bw0_pair, bw1_pair,
                                      H_col, best_L, pack_L, dirty,
                                      &extra, tmp_w, &tot_nodes, &err_flag)) {
                if (sp[oi].e0 + extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + extra;
                    best_m = m;
                    memcpy(best_w, tmp_w, sizeof(best_w));
                }
            }
            if (err_flag) goto cleanup;
        }
        double exact_d2 = 0.0;
        if (best_m >= 0) {
            const int32_t *sb = s_shifts + (size_t)best_m * 64;
            for (int i = 0; i < 64; i++) best_v[i] = sb[i] + 2 * best_w[i];
            for (int p = 0; p < 32; p++) {
                int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
                double d0 = x[c0] - (double)best_v[c0], d1 = x[c1] - (double)best_v[c1];
                exact_d2 += M_blk[3 * p] * d0 * d0 + 2.0 * M_blk[3 * p + 1] * d0 * d1 + M_blk[3 * p + 2] * d1 * d1;
            }
        } else {
            if (!has_seed) { err_flag = -2; goto cleanup; }
            exact_d2 = seed_d2;
        }
        if (V_out) for (int i = 0; i < 64; i++) V_out[n * 64 + i] = best_v[i];
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }

cleanup:
    free(best_L); free(pack_L); free(dirty); free(s_pbytes); free(s_tmod4); free(E0_arr); free(sp);
    return err_flag;
}

/* =========================================================================
 * 3. Full Dense 64x64 SPD Metric M Exact Spectral-Envelope MITM
 * ========================================================================= */
typedef struct {
    double cost;
    int16_t w;
    uint8_t d_mod4;
    uint32_t d_loc;
    uint32_t d_syn;
} CoordOpt;

typedef struct {
    int coord;
    int n_opts;
    CoordOpt opts[MAX_COORD_OPTS];
} FullCoordCand;

static void sort_full_coord_ptrs(const FullCoordCand **ptrs, int n) {
    for (int i = 1; i < n; i++) {
        const FullCoordCand *k = ptrs[i];
        double k1 = (k->n_opts > 1) ? k->opts[1].cost : INF_D;
        int j = i - 1;
        while (j >= 0) {
            double j1 = (ptrs[j]->n_opts > 1) ? ptrs[j]->opts[1].cost : INF_D;
            if (j1 <= k1) break;
            ptrs[j + 1] = ptrs[j];
            j--;
        }
        ptrs[j + 1] = k;
    }
}

static int build_half_full_cands(
    const double *y, int offset, const double *D_diag,
    const uint32_t *loc_col, const uint32_t *syn_col,
    double budget,
    FullCoordCand *cands, const FullCoordCand **ptrs,
    uint32_t *loc0_out, uint32_t *syn0_out, uint8_t *mod4_0_out
) {
    uint32_t l0 = 0, s0 = 0; uint8_t m0 = 0;
    for (int i = 0; i < 32; i++) {
        int idx = offset + i;
        double yi = y[idx];
        double wi = nearbyint(yi);
        int w0 = (int)wi;
        double r0 = yi - wi;
        double d_i = D_diag[idx];
        double base_e = d_i * r0 * r0;
        uint32_t lc = loc_col ? loc_col[i] : 0U;
        uint32_t sc = syn_col ? syn_col[idx] : 0U;
        if (w0 & 1) { l0 ^= lc; s0 ^= sc; }
        m0 = (uint8_t)((m0 + (uint8_t)(w0 & 3)) & 3);

        cands[i].coord = idx;
        double rad = sqrt((base_e + fmax(0.0, budget) + 1e-11) / d_i);
        int lo = (int)floor(yi - rad), hi = (int)ceil(yi + rad);
        int n_opts = 0;
        for (int w = lo; w <= hi; w++) {
            double inc = d_i * ((double)w - yi) * ((double)w - yi) - base_e;
            if (inc < 0.0) inc = 0.0;
            if (w == w0) inc = 0.0;
            else if (inc >= budget + 1e-11) continue;
            if (n_opts >= MAX_COORD_OPTS) return -1;
            CoordOpt *co = &cands[i].opts[n_opts++];
            co->cost = inc;
            co->w = (int16_t)w;
            co->d_mod4 = (uint8_t)((w - w0) & 3);
            int par_flip = (w ^ w0) & 1;
            co->d_loc = par_flip ? lc : 0U;
            co->d_syn = par_flip ? sc : 0U;
        }
        for (int a = 1; a < n_opts; a++) {
            CoordOpt key = cands[i].opts[a]; int b = a - 1;
            while (b >= 0 && cands[i].opts[b].cost > key.cost) { cands[i].opts[b + 1] = cands[i].opts[b]; b--; }
            cands[i].opts[b + 1] = key;
        }
        if (cands[i].opts[0].w != w0) {
            for (int a = 1; a < n_opts; a++) if (cands[i].opts[a].w == w0) {
                CoordOpt tmp = cands[i].opts[0]; cands[i].opts[0] = cands[i].opts[a]; cands[i].opts[a] = tmp; break;
            }
        }
        cands[i].n_opts = n_opts;
        ptrs[i] = &cands[i];
    }
    sort_full_coord_ptrs(ptrs, 32);
    *loc0_out = l0; *syn0_out = s0; *mod4_0_out = m0;
    return 0;
}

typedef struct {
    double cost;
    int32_t next;
    int16_t wL[32];
} LeftNode;

typedef struct {
    int mode_bw64;
    const FullCoordCand **cands;
    double budget;
    int32_t *head;
    uint32_t *dirty;
    int n_dirty;
    LeftNode *pool;
    int pool_len;
    int pool_cap;
    int pool_err;
    const double *x;
    const int32_t *su;
    const double *M_full;
    double e0_D;
    double *best_qM;
    int *best_v;
    double min_L_cost;
    uint8_t target_val;
    uint64_t nodes;
    uint64_t full_evals;
    int16_t cur_w[32];
} FullEnvCtx;

static inline double eval_quad64(const double *r, const double *M) {
    double tot = 0.0;
    for (int i = 0; i < 64; i++) {
        double ri = r[i];
        const double *row = M + i * 64;
        double acc = 0.0;
        for (int j = 0; j < 64; j++) acc += row[j] * r[j];
        tot += ri * acc;
    }
    return tot;
}

static void dfs_env_L(FullEnvCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (ctx->pool_err) return;
    if (!ctx->mode_bw64 || loc == 0) {
        uint32_t st = ctx->mode_bw64 ? ((syn << 1) | ((mod4 >> 1) & 1U)) : ((syn << 2) | mod4);
        if (ctx->pool_len >= ctx->pool_cap) {
            int new_cap = ctx->pool_cap * 2;
            LeftNode *np = (LeftNode *)realloc(ctx->pool, (size_t)new_cap * sizeof(LeftNode));
            if (!np) { ctx->pool_err = -3; return; }
            ctx->pool = np;
            ctx->pool_cap = new_cap;
        }
        int nid = ctx->pool_len++;
        if (ctx->head[st] == -1) ctx->dirty[ctx->n_dirty++] = st;
        ctx->pool[nid].cost = cost;
        ctx->pool[nid].next = ctx->head[st];
        memcpy(ctx->pool[nid].wL, ctx->cur_w, 32 * sizeof(int16_t));
        ctx->head[st] = nid;
    } else {
        if (idx >= 32) return;
        const FullCoordCand *c0 = ctx->cands[idx];
        if ((loc & 1U) == 0U) {
            if (idx + 1 >= 32 || c0->n_opts <= 1 || ctx->cands[idx + 1]->n_opts <= 1 ||
                cost + c0->opts[1].cost + ctx->cands[idx + 1]->opts[1].cost >= ctx->budget) return;
        } else {
            if (c0->n_opts <= 1 || cost + c0->opts[1].cost >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const FullCoordCand *c = ctx->cands[i];
        if (c->n_opts <= 1 || cost + c->opts[1].cost >= ctx->budget) break;
        int lc_idx = c->coord & 31;
        int16_t w_orig = ctx->cur_w[lc_idx];
        for (int o = 1; o < c->n_opts; o++) {
            double nc = cost + c->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_w[lc_idx] = c->opts[o].w;
            dfs_env_L(ctx, i + 1, nc, loc ^ c->opts[o].d_loc, syn ^ c->opts[o].d_syn,
                      (uint8_t)((mod4 + c->opts[o].d_mod4) & 3));
            if (ctx->pool_err) return;
        }
        ctx->cur_w[lc_idx] = w_orig;
    }
}

static void dfs_env_R(FullEnvCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (!ctx->mode_bw64 || loc == 0) {
        uint32_t st = ctx->mode_bw64
            ? ((syn << 1) | (((mod4 >> 1) & 1U) ^ ctx->target_val))
            : ((syn << 2) | ((ctx->target_val - mod4) & 3U));
        int32_t nid = ctx->head[st];
        if (nid != -1) {
            double cur_rem = (*(ctx->best_qM)) * 0.25 - ctx->e0_D + 1e-11;
            double r[64];
            for (int j = 0; j < 32; j++) {
                int v_j = ctx->su[32 + j] + 2 * (int)ctx->cur_w[j];
                r[32 + j] = ctx->x[32 + j] - (double)v_j;
            }
            while (nid != -1) {
                const LeftNode *ln = &ctx->pool[nid];
                if (ln->cost + cost < cur_rem) {
                    for (int j = 0; j < 32; j++) {
                        int v_j = ctx->su[j] + 2 * (int)ln->wL[j];
                        r[j] = ctx->x[j] - (double)v_j;
                    }
                    double qM = eval_quad64(r, ctx->M_full);
                    ctx->full_evals++;
                    if (qM < *(ctx->best_qM)) {
                        *(ctx->best_qM) = qM;
                        for (int j = 0; j < 32; j++) {
                            ctx->best_v[j]      = ctx->su[j]      + 2 * (int)ln->wL[j];
                            ctx->best_v[32 + j] = ctx->su[32 + j] + 2 * (int)ctx->cur_w[j];
                        }
                        cur_rem = qM * 0.25 - ctx->e0_D + 1e-11;
                        double nb = cur_rem - ctx->min_L_cost;
                        if (nb < ctx->budget) ctx->budget = nb;
                    }
                }
                nid = ln->next;
            }
        }
    } else {
        if (idx >= 32) return;
        const FullCoordCand *c0 = ctx->cands[idx];
        if ((loc & 1U) == 0U) {
            if (idx + 1 >= 32 || c0->n_opts <= 1 || ctx->cands[idx + 1]->n_opts <= 1 ||
                cost + c0->opts[1].cost + ctx->cands[idx + 1]->opts[1].cost >= ctx->budget) return;
        } else {
            if (c0->n_opts <= 1 || cost + c0->opts[1].cost >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const FullCoordCand *c = ctx->cands[i];
        if (c->n_opts <= 1 || cost + c->opts[1].cost >= ctx->budget) break;
        int lc_idx = c->coord & 31;
        int16_t w_orig = ctx->cur_w[lc_idx];
        for (int o = 1; o < c->n_opts; o++) {
            double nc = cost + c->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_w[lc_idx] = c->opts[o].w;
            dfs_env_R(ctx, i + 1, nc, loc ^ c->opts[o].d_loc, syn ^ c->opts[o].d_syn,
                      (uint8_t)((mod4 + c->opts[o].d_mod4) & 3));
        }
        ctx->cur_w[lc_idx] = w_orig;
    }
}

int decode_batch_full_dense(
    int mode_bw64,
    int r_bits, const uint32_t *H_col,
    const uint32_t *rm15_col, const uint32_t *q10_col,
    int M0, const int32_t *s_shifts,
    int N, const double *X,
    const double *M_full,
    const double *D_diag,
    const int32_t *V_seed,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out, uint64_t *evals_out
) {
    int max_states = mode_bw64 ? 2048 : (1 << (r_bits + 2));
    int32_t *head = (int32_t *)malloc((size_t)max_states * sizeof(int32_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) head[s] = -1;

    int pool_cap = 65536;
    LeftNode *pool = (LeftNode *)malloc((size_t)pool_cap * sizeof(LeftNode));

    uint64_t *s_par = (uint64_t *)malloc((size_t)M0 * sizeof(uint64_t));
    uint8_t *s_tval = (uint8_t *)malloc((size_t)M0 * sizeof(uint8_t));
    for (int m = 0; m < M0; m++) {
        const int32_t *su = s_shifts + (size_t)m * 64;
        uint64_t pm = 0ULL; int sm = 0;
        for (int i = 0; i < 64; i++) {
            if (su[i] & 1) pm |= (1ULL << i);
            sm += su[i];
        }
        s_par[m] = pm;
        uint8_t tmod4 = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
        s_tval[m] = mode_bw64 ? ((tmod4 >> 1) & 1U) : tmod4;
    }

    uint32_t q10_64[64];
    if (mode_bw64) {
        for (int i = 0; i < 32; i++) { q10_64[i] = q10_col[i]; q10_64[32 + i] = q10_col[i]; }
    }

    double *E0_arr = (double *)malloc((size_t)M0 * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_v[64];
    int err_flag = 0;

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                int idx = blk * 8 + bit;
                double xi = x[idx], di = D_diag[idx];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = di * r0 * r0;
                e1_b[bit] = di * r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = s_par[m];
            E0_arr[m] = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                        lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
        }

        double best_qM = INF_D;
        if (V_seed) {
            double r[64];
            for (int i = 0; i < 64; i++) {
                best_v[i] = V_seed[n * 64 + i];
                r[i] = x[i] - (double)best_v[i];
            }
            best_qM = eval_quad64(r, M_full);
        } else {
            double r[64];
            for (int i = 0; i < 64; i++) {
                best_v[i] = 8 * (int)nearbyint(x[i] / 8.0);
                r[i] = x[i] - (double)best_v[i];
            }
            best_qM = eval_quad64(r, M_full);
        }

        double cap = best_qM * 0.25 + 1e-10;
        int n_sel = 0;
        for (int m = 0; m < M0; m++) {
            if (E0_arr[m] <= cap) { sp[n_sel].e0 = E0_arr[m]; sp[n_sel].idx = m; n_sel++; }
        }
        qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);

        uint64_t tot_nodes = 0, tot_evals = 0;
        double y[64];

        for (int oi = 0; oi < n_sel; oi++) {
            int m = sp[oi].idx;
            double rem = best_qM * 0.25 - sp[oi].e0;
            if (rem <= 1e-13) break;
            const int32_t *su = s_shifts + (size_t)m * 64;
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)su[i]);

            FullCoordCand cL[32], cR[32];
            const FullCoordCand *ptrL[32], *ptrR[32];
            uint32_t lL = 0, sL = 0, lR = 0, sR = 0;
            uint8_t mL = 0, mR = 0;
            int rcL = build_half_full_cands(y, 0, D_diag, mode_bw64 ? rm15_col : NULL,
                                            mode_bw64 ? q10_64 : H_col, rem + 1e-11, cL, ptrL, &lL, &sL, &mL);
            int rcR = build_half_full_cands(y, 32, D_diag, mode_bw64 ? rm15_col : NULL,
                                            mode_bw64 ? q10_64 : H_col, rem + 1e-11, cR, ptrR, &lR, &sR, &mR);
            if (rcL != 0 || rcR != 0) { err_flag = -1; goto cleanup; }

            double min_R0 = 0.0;
            if (mode_bw64 && lR != 0) {
                if ((lR & 1U) == 0U)
                    min_R0 = (ptrR[0]->n_opts > 1 && ptrR[1]->n_opts > 1) ? (ptrR[0]->opts[1].cost + ptrR[1]->opts[1].cost) : INF_D;
                else
                    min_R0 = (ptrR[0]->n_opts > 1) ? ptrR[0]->opts[1].cost : INF_D;
            }
            double bL = rem - min_R0 + 1e-11;
            if (bL <= 0.0) continue;

            FullEnvCtx ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.mode_bw64 = mode_bw64;
            ctx.cands = ptrL; ctx.budget = bL;
            ctx.head = head; ctx.dirty = dirty; ctx.n_dirty = 0;
            ctx.pool = pool; ctx.pool_len = 0; ctx.pool_cap = pool_cap;
            for (int i = 0; i < 32; i++) ctx.cur_w[ptrL[i]->coord & 31] = ptrL[i]->opts[0].w;
            dfs_env_L(&ctx, 0, 0.0, lL, sL, mL);
            pool = ctx.pool; pool_cap = ctx.pool_cap;
            tot_nodes += ctx.nodes;
            if (ctx.pool_err) { err_flag = ctx.pool_err; goto cleanup; }

            int n_dirty = ctx.n_dirty;
            if (ctx.pool_len > 0) {
                double min_L = INF_D;
                for (int k = 0; k < ctx.pool_len; k++) if (pool[k].cost < min_L) min_L = pool[k].cost;
                if (min_L < rem + 1e-11) {
                    ctx.cands = ptrR;
                    ctx.budget = rem - min_L + 1e-11;
                    ctx.x = x; ctx.su = su; ctx.M_full = M_full;
                    ctx.e0_D = sp[oi].e0; ctx.best_qM = &best_qM; ctx.best_v = best_v;
                    ctx.min_L_cost = min_L; ctx.target_val = s_tval[m];
                    ctx.nodes = 0; ctx.full_evals = 0;
                    for (int i = 0; i < 32; i++) ctx.cur_w[ptrR[i]->coord & 31] = ptrR[i]->opts[0].w;
                    dfs_env_R(&ctx, 0, 0.0, lR, sR, mR);
                    tot_nodes += ctx.nodes;
                    tot_evals += ctx.full_evals;
                }
            }
            for (int k = 0; k < n_dirty; k++) head[dirty[k]] = -1;
        }
        d2_out[n] = best_qM;
        if (V_out) {
            for (int i = 0; i < 64; i++) V_out[n * 64 + i] = best_v[i];
        }
        if (nodes_out) nodes_out[n] = tot_nodes;
        if (evals_out) evals_out[n] = tot_evals;
    }

cleanup:
    free(head); free(dirty); free(pool); free(s_par); free(s_tval); free(E0_arr); free(sp);
    return err_flag;
}

/* =========================================================================
 * 4. INDEPENDENT ZERO-MITM RAW EXHAUSTIVE C ORACLES
 * ========================================================================= */
typedef struct {
    const FullCoordCand **cands;
    const double *x;
    const int32_t *su;
    const double *M_full;
    double e0_D;
    double *best_qM;
    double budget;
    uint8_t target_mod4;
    uint64_t nodes;
    int16_t cur_w[64];
} RawFullCtx;

static void dfs_raw_full(RawFullCtx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (syn == 0U && mod4 == ctx->target_mod4) {
        double r[64];
        for (int i = 0; i < 64; i++) r[i] = ctx->x[i] - (double)(ctx->su[i] + 2 * (int)ctx->cur_w[i]);
        double qM = eval_quad64(r, ctx->M_full);
        if (qM < *(ctx->best_qM)) {
            *(ctx->best_qM) = qM;
            double nb = qM * 0.25 - ctx->e0_D + 1e-11;
            if (nb < ctx->budget) ctx->budget = nb;
        }
    }
    for (int i = idx; i < 64; i++) {
        const FullCoordCand *c = ctx->cands[i];
        if (c->n_opts <= 1 || cost + c->opts[1].cost >= ctx->budget) break;
        int ci = c->coord;
        int16_t w_orig = ctx->cur_w[ci];
        for (int o = 1; o < c->n_opts; o++) {
            double nc = cost + c->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_w[ci] = c->opts[o].w;
            dfs_raw_full(ctx, i + 1, nc, syn ^ c->opts[o].d_syn,
                         (uint8_t)((mod4 + c->opts[o].d_mod4) & 3));
        }
        ctx->cur_w[ci] = w_orig;
    }
}

double independent_raw_oracle_full(
    int M0, const int32_t *s_shifts, const uint32_t *syn_cols,
    const double *x, const double *M_full, const double *D_diag,
    double init_ub_qM, uint64_t *nodes_out
) {
    double best_qM = init_ub_qM;
    uint64_t tot_nodes = 0;
    for (int m = 0; m < M0; m++) {
        const int32_t *su = s_shifts + (size_t)m * 64;
        int sm = 0;
        double e0 = 0.0;
        double y[64];
        for (int i = 0; i < 64; i++) {
            sm += su[i];
            y[i] = 0.5 * (x[i] - (double)su[i]);
            double r = y[i] - nearbyint(y[i]);
            e0 += D_diag[i] * r * r;
        }
        if (e0 >= best_qM * 0.25 + 1e-11) continue;
        uint8_t target_mod4 = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
        double rem = best_qM * 0.25 - e0 + 1e-11;

        FullCoordCand cands[64];
        const FullCoordCand *ptrs[64];
        uint32_t syn0 = 0; uint8_t mod4_0 = 0;
        for (int i = 0; i < 64; i++) {
            double yi = y[i], wi = nearbyint(yi);
            int w0 = (int)wi;
            double r0 = yi - wi, di = D_diag[i], base_e = di * r0 * r0;
            if (w0 & 1) syn0 ^= syn_cols[i];
            mod4_0 = (uint8_t)((mod4_0 + (uint8_t)(w0 & 3)) & 3);
            cands[i].coord = i;
            double rad = sqrt((base_e + rem + 1e-11) / di);
            int lo = (int)floor(yi - rad), hi = (int)ceil(yi + rad);
            int no = 0;
            for (int w = lo; w <= hi; w++) {
                double inc = di * ((double)w - yi) * ((double)w - yi) - base_e;
                if (inc < 0.0) inc = 0.0;
                if (w == w0) inc = 0.0;
                else if (inc >= rem + 1e-11) continue;
                if (no >= MAX_COORD_OPTS) return -1.0;
                cands[i].opts[no].cost = inc;
                cands[i].opts[no].w = (int16_t)w;
                cands[i].opts[no].d_mod4 = (uint8_t)((w - w0) & 3);
                cands[i].opts[no].d_loc = 0U;
                cands[i].opts[no].d_syn = ((w ^ w0) & 1) ? syn_cols[i] : 0U;
                no++;
            }
            for (int a = 1; a < no; a++) {
                CoordOpt key = cands[i].opts[a]; int b = a - 1;
                while (b >= 0 && cands[i].opts[b].cost > key.cost) { cands[i].opts[b + 1] = cands[i].opts[b]; b--; }
                cands[i].opts[b + 1] = key;
            }
            if (cands[i].opts[0].w != w0) {
                for (int a = 1; a < no; a++) if (cands[i].opts[a].w == w0) {
                    CoordOpt tmp = cands[i].opts[0]; cands[i].opts[0] = cands[i].opts[a]; cands[i].opts[a] = tmp; break;
                }
            }
            cands[i].n_opts = no;
            ptrs[i] = &cands[i];
        }
        sort_full_coord_ptrs(ptrs, 64);

        RawFullCtx ctx;
        ctx.cands = ptrs; ctx.x = x; ctx.su = su; ctx.M_full = M_full;
        ctx.e0_D = e0; ctx.best_qM = &best_qM; ctx.budget = rem;
        ctx.target_mod4 = target_mod4; ctx.nodes = 0;
        for (int i = 0; i < 64; i++) ctx.cur_w[ptrs[i]->coord] = ptrs[i]->opts[0].w;
        dfs_raw_full(&ctx, 0, 0.0, syn0, mod4_0);
        tot_nodes += ctx.nodes;
    }
    if (nodes_out) *nodes_out = tot_nodes;
    return best_qM;
}

typedef struct {
    const PairCand **pairs;
    double best_extra;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
} RawBlk2Ctx;

static void dfs_raw_blk2(RawBlk2Ctx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (syn == 0U && mod4 == ctx->target_mod4) {
        if (cost < ctx->best_extra) { ctx->best_extra = cost; ctx->found = 1; }
    }
    for (int i = idx; i < 32; i++) {
        const PairCand *p = ctx->pairs[i];
        if (p->n_opts <= 1 || cost + p->opts[1].cost >= ctx->best_extra) break;
        for (int o = 1; o < p->n_opts; o++) {
            double nc = cost + p->opts[o].cost;
            if (nc >= ctx->best_extra) break;
            dfs_raw_blk2(ctx, i + 1, nc, syn ^ p->opts[o].d_syn,
                         (uint8_t)((mod4 + p->opts[o].d_mod4) & 3));
        }
    }
}

double independent_raw_oracle_blk2(
    int M0, const int32_t *s_shifts, const uint32_t *syn_cols,
    const double *x, const int32_t *pair_idx, const double *M_blk,
    double init_ub_qM, uint64_t *nodes_out
) {
    double best_y2 = init_ub_qM * 0.25;
    uint64_t tot_nodes = 0;
    for (int m = 0; m < M0; m++) {
        const int32_t *su = s_shifts + (size_t)m * 64;
        int sm = 0;
        double y[64];
        for (int i = 0; i < 64; i++) {
            sm += su[i];
            y[i] = 0.5 * (x[i] - (double)su[i]);
        }
        double e0 = 0.0;
        double e0p[32]; int bw0p[32], bw1p[32];
        for (int p = 0; p < 32; p++) {
            int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
            e0p[p] = exact_2d_min(y[c0], y[c1], M_blk[3 * p], M_blk[3 * p + 1], M_blk[3 * p + 2], &bw0p[p], &bw1p[p]);
            e0 += e0p[p];
        }
        if (e0 >= best_y2) continue;
        double rem = best_y2 - e0;
        uint8_t target_mod4 = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
        PairCand pairs[32];
        const PairCand *ptrs[32];
        uint32_t syn0 = 0; uint8_t mod4_0 = 0;
        for (int p = 0; p < 32; p++) {
            int c0 = pair_idx[2 * p], c1 = pair_idx[2 * p + 1];
            uint32_t bl = 0, bs = 0; uint8_t bm = 0;
            int rc = build_pair_2d_fast(
                c0, c1, y[c0], y[c1], M_blk[3 * p], M_blk[3 * p + 1], M_blk[3 * p + 2],
                e0p[p], bw0p[p], bw1p[p],
                0U, 0U, syn_cols[c0], syn_cols[c1], rem + 1e-11,
                &pairs[p], &bl, &bs, &bm
            );
            if (rc != 0) return -1.0;
            ptrs[p] = &pairs[p];
            syn0 ^= bs;
            mod4_0 = (uint8_t)((mod4_0 + bm) & 3);
        }
        sort_pair_ptrs(ptrs, 32);
        RawBlk2Ctx ctx = {ptrs, rem, target_mod4, 0, 0};
        dfs_raw_blk2(&ctx, 0, 0.0, syn0, mod4_0);
        tot_nodes += ctx.nodes;
        if (ctx.found && e0 + ctx.best_extra < best_y2) best_y2 = e0 + ctx.best_extra;
    }
    if (nodes_out) *nodes_out = tot_nodes;
    return 4.0 * best_y2;
}

/* =========================================================================
 * 6. Fast 100%-Exact Arbitrary-Diagonal Weighted MITM Solver for L_D
 *    (Complete integer enumeration per coordinate + optional V_seed warm-start)
 * ========================================================================= */
typedef struct {
    const FullCoordCand **cands;
    double budget;
    double *best_cost;
    int16_t *best_wL; /* max_states * 32 int16_t */
    uint32_t *dirty;
    int n_dirty;
    const double *best_L;
    const int16_t *wL_tbl;
    double *global_best_extra;
    int16_t *win_wL;
    int16_t *win_wR;
    double min_L_cost;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
    int16_t cur_w[32];
} DiagLdCtx;

static void dfs_diag_ld_L(DiagLdCtx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    uint32_t st = (syn << 2) | mod4;
    if (ctx->best_cost[st] > 1e100) {
        ctx->dirty[ctx->n_dirty++] = st;
        ctx->best_cost[st] = cost;
        memcpy(ctx->best_wL + (size_t)st * 32, ctx->cur_w, 32 * sizeof(int16_t));
    } else if (cost < ctx->best_cost[st]) {
        ctx->best_cost[st] = cost;
        memcpy(ctx->best_wL + (size_t)st * 32, ctx->cur_w, 32 * sizeof(int16_t));
    }
    for (int i = idx; i < 32; i++) {
        const FullCoordCand *c = ctx->cands[i];
        if (c->n_opts <= 1 || cost + c->opts[1].cost >= ctx->budget) break;
        int lc = c->coord & 31;
        int16_t w_orig = ctx->cur_w[lc];
        for (int o = 1; o < c->n_opts; o++) {
            double nc = cost + c->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_w[lc] = c->opts[o].w;
            dfs_diag_ld_L(ctx, i + 1, nc, syn ^ c->opts[o].d_syn,
                          (uint8_t)((mod4 + c->opts[o].d_mod4) & 3));
        }
        ctx->cur_w[lc] = w_orig;
    }
}

static void dfs_diag_ld_R(DiagLdCtx *ctx, int idx, double cost, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    uint32_t st = (syn << 2) | ((ctx->target_mod4 - mod4) & 3U);
    double lc_val = ctx->best_L[st];
    if (lc_val < INF_D * 0.5) {
        double tot = cost + lc_val;
        if (tot < *(ctx->global_best_extra)) {
            *(ctx->global_best_extra) = tot;
            memcpy(ctx->win_wL, ctx->wL_tbl + (size_t)st * 32, 32 * sizeof(int16_t));
            memcpy(ctx->win_wR, ctx->cur_w, 32 * sizeof(int16_t));
            ctx->found = 1;
            double nb = tot - ctx->min_L_cost;
            if (nb < ctx->budget) ctx->budget = nb;
        }
    }
    for (int i = idx; i < 32; i++) {
        const FullCoordCand *c = ctx->cands[i];
        if (c->n_opts <= 1 || cost + c->opts[1].cost >= ctx->budget) break;
        int lc = c->coord & 31;
        int16_t w_orig = ctx->cur_w[lc];
        for (int o = 1; o < c->n_opts; o++) {
            double nc = cost + c->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_w[lc] = c->opts[o].w;
            dfs_diag_ld_R(ctx, i + 1, nc, syn ^ c->opts[o].d_syn,
                          (uint8_t)((mod4 + c->opts[o].d_mod4) & 3));
        }
        ctx->cur_w[lc] = w_orig;
    }
}

int decode_batch_ld_diag(
    int r_bits, const uint32_t *H_col,
    int M0, const int32_t *s_shifts,
    int N, const double *X,
    const double *wt,
    const int32_t *V_seed,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    int max_states = 1 << (r_bits + 2);
    double *best_L = (double *)malloc((size_t)max_states * sizeof(double));
    int16_t *wL_tbl = (int16_t *)malloc((size_t)max_states * 32 * sizeof(int16_t));
    uint32_t *dirty = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    for (int s = 0; s < max_states; s++) best_L[s] = INF_D;

    uint64_t *s_par = (uint64_t *)malloc((size_t)M0 * sizeof(uint64_t));
    uint8_t *s_tmod4 = (uint8_t *)malloc((size_t)M0 * sizeof(uint8_t));
    for (int m = 0; m < M0; m++) {
        const int32_t *su = s_shifts + (size_t)m * 64;
        uint64_t pm = 0ULL; int sm = 0;
        for (int i = 0; i < 64; i++) { if (su[i] & 1) pm |= (1ULL << i); sm += su[i]; }
        s_par[m] = pm;
        s_tmod4[m] = (uint8_t)((4 - ((sm >> 1) & 3)) & 3);
    }

    double *E0_arr = (double *)malloc((size_t)M0 * sizeof(double));
    SP *sp = (SP *)malloc((size_t)M0 * sizeof(SP));
    int best_v[64];
    int16_t best_wL[32], best_wR[32];
    int err_flag = 0;

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                int idx = blk * 8 + bit;
                double xi = x[idx], wti = wt[idx];
                double y0 = 0.5 * xi, r0 = y0 - nearbyint(y0);
                double y1 = 0.5 * (xi - 1.0), r1 = y1 - nearbyint(y1);
                e0_b[bit] = wti * r0 * r0;
                e1_b[bit] = wti * r1 * r1;
            }
            for (int pat = 0; pat < 256; pat++) {
                double s = 0.0;
                for (int bit = 0; bit < 8; bit++) s += ((pat >> bit) & 1) ? e1_b[bit] : e0_b[bit];
                lut[blk][pat] = s;
            }
        }
        for (int m = 0; m < M0; m++) {
            uint64_t a = s_par[m];
            E0_arr[m] = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                        lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
        }

        double seed_d2 = 0.0;
        for (int i = 0; i < 64; i++) {
            best_v[i] = V_seed ? V_seed[n * 64 + i] : (8 * (int)nearbyint(x[i] / 8.0));
            double d = x[i] - (double)best_v[i];
            seed_d2 += wt[i] * d * d;
        }
        double cur_best_y2 = seed_d2 * 0.25;
        int best_m = -1;
        uint64_t tot_nodes = 0;

        int n_sel = 0;
        double cap = cur_best_y2 + 1e-10;
        for (int m = 0; m < M0; m++) if (E0_arr[m] <= cap) { sp[n_sel].e0 = E0_arr[m]; sp[n_sel].idx = m; n_sel++; }
        qsort(sp, (size_t)n_sel, sizeof(SP), cmp_sp);

        double y[64];
        for (int oi = 0; oi < n_sel; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            const int32_t *su = s_shifts + (size_t)m * 64;
            for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)su[i]);

            FullCoordCand cL[32], cR[32];
            const FullCoordCand *ptrL[32], *ptrR[32];
            uint32_t lL = 0, sL = 0, lR = 0, sR = 0; uint8_t mL = 0, mR = 0;
            if (build_half_full_cands(y, 0, wt, NULL, H_col, rem + 1e-11, cL, ptrL, &lL, &sL, &mL) != 0 ||
                build_half_full_cands(y, 32, wt, NULL, H_col, rem + 1e-11, cR, ptrR, &lR, &sR, &mR) != 0) {
                err_flag = -1; goto cleanup;
            }
            DiagLdCtx ctxL;
            memset(&ctxL, 0, sizeof(ctxL));
            ctxL.cands = ptrL; ctxL.budget = rem + 1e-11;
            ctxL.best_cost = best_L; ctxL.best_wL = wL_tbl; ctxL.dirty = dirty;
            ctxL.target_mod4 = s_tmod4[m];
            for (int i = 0; i < 32; i++) ctxL.cur_w[ptrL[i]->coord & 31] = ptrL[i]->opts[0].w;
            dfs_diag_ld_L(&ctxL, 0, 0.0, sL, mL);
            tot_nodes += ctxL.nodes;
            int nd = ctxL.n_dirty;

            double min_L = INF_D;
            for (int k = 0; k < nd; k++) { double v = best_L[dirty[k]]; if (v < min_L) min_L = v; }
            double g_extra = rem;
            int16_t tmpL[32], tmpR[32];
            int found = 0;
            if (min_L < rem) {
                DiagLdCtx ctxR;
                memset(&ctxR, 0, sizeof(ctxR));
                ctxR.cands = ptrR; ctxR.budget = rem - min_L + 1e-11;
                ctxR.best_L = best_L; ctxR.wL_tbl = wL_tbl;
                ctxR.global_best_extra = &g_extra; ctxR.win_wL = tmpL; ctxR.win_wR = tmpR;
                ctxR.min_L_cost = min_L; ctxR.target_mod4 = s_tmod4[m];
                for (int i = 0; i < 32; i++) ctxR.cur_w[ptrR[i]->coord & 31] = ptrR[i]->opts[0].w;
                dfs_diag_ld_R(&ctxR, 0, 0.0, sR, mR);
                tot_nodes += ctxR.nodes;
                found = ctxR.found;
            }
            for (int k = 0; k < nd; k++) best_L[dirty[k]] = INF_D;
            if (found && sp[oi].e0 + g_extra < cur_best_y2) {
                cur_best_y2 = sp[oi].e0 + g_extra;
                best_m = m;
                memcpy(best_wL, tmpL, sizeof(best_wL));
                memcpy(best_wR, tmpR, sizeof(best_wR));
            }
        }
        double exact_d2 = 0.0;
        if (best_m >= 0) {
            const int32_t *sb = s_shifts + (size_t)best_m * 64;
            for (int i = 0; i < 32; i++) {
                best_v[i] = sb[i] + 2 * (int)best_wL[i];
                best_v[32 + i] = sb[32 + i] + 2 * (int)best_wR[i];
            }
            for (int i = 0; i < 64; i++) {
                double d = x[i] - (double)best_v[i];
                exact_d2 += wt[i] * d * d;
            }
        } else {
            exact_d2 = seed_d2;
        }
        if (V_out) for (int i = 0; i < 64; i++) V_out[n * 64 + i] = best_v[i];
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }

cleanup:
    free(best_L); free(wL_tbl); free(dirty); free(s_par); free(s_tmod4); free(E0_arr); free(sp);
    return err_flag;
}

