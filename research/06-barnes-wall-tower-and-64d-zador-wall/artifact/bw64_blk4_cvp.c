/*
 * bw64_blk4_cvp.c — 100%-Exact MITM CVP Engine for Arbitrary 16x(4x4) SPD Block Metric M on BW_64 (Lambda_6).
 *
 * Splits BW_64's 64 coordinates into 16 disjoint 4x4 blocks (8 Left in [0..31], 8 Right in [32..63]).
 * Uses exact 4x4 upper-triangular Cholesky ellipsoid enumeration per block (zero spectral-envelope slack!)
 * followed by exact 8-Left + 8-Right Meet-in-the-Middle over RM(3,6) + 4*D_64.
 *
 * ZERO approximations, hard overflow check (returns != 0 if MAX_QUAD_OPTS ever exceeded).
 * Compile:
 *   cc -O3 -march=native -shared -fPIC bw64_blk4_cvp.c -o libbw64_blk4_cvp.so -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define INF_D 1e300
#define MAX_QUAD_OPTS 2048

typedef struct {
    double cost;
    int16_t w[4];
    uint8_t d_mod4;
    uint32_t d_loc;
    uint32_t d_syn;
} QuadOpt;

typedef struct {
    int q_idx;
    int n_opts;
    QuadOpt opts[MAX_QUAD_OPTS];
} QuadCand;

static void sort_quad_opts(QuadOpt *a, int n) {
    /* Shell sort (fast for n up to 768) */
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; i++) {
            QuadOpt tmp = a[i];
            int j = i;
            while (j >= gap && a[j - gap].cost > tmp.cost) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = tmp;
        }
    }
}

static void sort_quad_ptrs(const QuadCand **ptrs, int n) {
    for (int i = 1; i < n; i++) {
        const QuadCand *k = ptrs[i];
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

/* Compute upper-triangular R (row-major 4x4) such that R^T R = M (symmetric 4x4 SPD) */
static int cholesky_upper_4x4(const double M[16], double R[16]) {
    memset(R, 0, 16 * sizeof(double));
    for (int i = 0; i < 4; i++) {
        for (int j = i; j < 4; j++) {
            double s = M[4 * i + j];
            for (int k = 0; k < i; k++) s -= R[4 * k + i] * R[4 * k + j];
            if (i == j) {
                if (s <= 1e-15) return -1;
                R[4 * i + i] = sqrt(s);
            } else {
                R[4 * i + j] = s / R[4 * i + i];
            }
        }
    }
    return 0;
}

/* Exact 4D Babai + bounded Cholesky enumeration to find global integer min of ||R (w - y)||^2 */
static double exact_4d_min(const double y[4], const double R[16], int bw_out[4]) {
    /* Babai nearest-plane upper bound */
    int wb[4];
    double d[4];
    for (int i = 3; i >= 0; i--) {
        double shift = 0.0;
        for (int j = i + 1; j < 4; j++) shift += R[4 * i + j] * d[j];
        double target = y[i] - shift / R[4 * i + i];
        wb[i] = (int)nearbyint(target);
        d[i] = (double)wb[i] - y[i];
    }
    double best = 0.0;
    for (int i = 0; i < 4; i++) {
        double z = 0.0;
        for (int j = i; j < 4; j++) z += R[4 * i + j] * d[j];
        best += z * z;
    }
    int bw[4] = {wb[0], wb[1], wb[2], wb[3]};

    double r33 = R[15], r22 = R[10], r11 = R[5], r00 = R[0];
    double rad3 = sqrt((best + 1e-13)) / r33;
    int lo3 = (int)floor(y[3] - rad3), hi3 = (int)ceil(y[3] + rad3);
    for (int w3 = lo3; w3 <= hi3; w3++) {
        double d3 = (double)w3 - y[3];
        double z3 = r33 * d3;
        double rem2 = best - z3 * z3;
        if (rem2 < -1e-13) continue;
        if (rem2 < 0.0) rem2 = 0.0;
        double c2 = y[2] - (R[11] * d3) / r22;
        double rad2 = sqrt(rem2 + 1e-13) / r22;
        int lo2 = (int)floor(c2 - rad2), hi2 = (int)ceil(c2 + rad2);
        for (int w2 = lo2; w2 <= hi2; w2++) {
            double d2 = (double)w2 - y[2];
            double z2 = r22 * d2 + R[11] * d3;
            double rem1 = rem2 - z2 * z2;
            if (rem1 < -1e-13) continue;
            if (rem1 < 0.0) rem1 = 0.0;
            double c1 = y[1] - (R[6] * d2 + R[7] * d3) / r11;
            double rad1 = sqrt(rem1 + 1e-13) / r11;
            int lo1 = (int)floor(c1 - rad1), hi1 = (int)ceil(c1 + rad1);
            for (int w1 = lo1; w1 <= hi1; w1++) {
                double d1 = (double)w1 - y[1];
                double z1 = r11 * d1 + R[6] * d2 + R[7] * d3;
                double rem0 = rem1 - z1 * z1;
                if (rem0 < -1e-13) continue;
                if (rem0 < 0.0) rem0 = 0.0;
                double c0 = y[0] - (R[1] * d1 + R[2] * d2 + R[3] * d3) / r00;
                int w0 = (int)nearbyint(c0);
                double d0 = (double)w0 - y[0];
                double z0 = r00 * d0 + R[1] * d1 + R[2] * d2 + R[3] * d3;
                double q = z3 * z3 + z2 * z2 + z1 * z1 + z0 * z0;
                if (q < best) {
                    best = q;
                    bw[0] = w0; bw[1] = w1; bw[2] = w2; bw[3] = w3;
                }
            }
        }
    }
    for (int i = 0; i < 4; i++) bw_out[i] = bw[i];
    return best;
}

static int build_quad_4d_fast(
    int q_idx, const double y[4], const double R[16],
    double e0, const int bw[4],
    const uint32_t loc_m[4], const uint32_t syn_m[4],
    double budget,
    QuadCand *out_cand,
    uint32_t *base_loc_out, uint32_t *base_syn_out, uint8_t *base_mod4_out
) {
    uint32_t bloc = 0, bsyn = 0;
    uint8_t bmod4 = (uint8_t)((bw[0] + bw[1] + bw[2] + bw[3]) & 3);
    for (int i = 0; i < 4; i++) {
        if (bw[i] & 1) { bloc ^= loc_m[i]; bsyn ^= syn_m[i]; }
    }
    *base_loc_out = bloc;
    *base_syn_out = bsyn;
    *base_mod4_out = bmod4;
    out_cand->q_idx = q_idx;

    double R2 = e0 + fmax(0.0, budget) + 1e-11;
    double r33 = R[15], r22 = R[10], r11 = R[5], r00 = R[0];
    double rad3 = sqrt(R2) / r33;
    int lo3 = (int)floor(y[3] - rad3), hi3 = (int)ceil(y[3] + rad3);
    int n_opts = 0;

    for (int w3 = lo3; w3 <= hi3; w3++) {
        double d3 = (double)w3 - y[3];
        double z3 = r33 * d3;
        double rem2 = R2 - z3 * z3;
        if (rem2 < -1e-12) continue;
        if (rem2 < 0.0) rem2 = 0.0;
        double c2 = y[2] - (R[11] * d3) / r22;
        double rad2 = sqrt(rem2 + 1e-12) / r22;
        int lo2 = (int)floor(c2 - rad2), hi2 = (int)ceil(c2 + rad2);
        for (int w2 = lo2; w2 <= hi2; w2++) {
            double d2 = (double)w2 - y[2];
            double z2 = r22 * d2 + R[11] * d3;
            double rem1 = rem2 - z2 * z2;
            if (rem1 < -1e-12) continue;
            if (rem1 < 0.0) rem1 = 0.0;
            double c1 = y[1] - (R[6] * d2 + R[7] * d3) / r11;
            double rad1 = sqrt(rem1 + 1e-12) / r11;
            int lo1 = (int)floor(c1 - rad1), hi1 = (int)ceil(c1 + rad1);
            for (int w1 = lo1; w1 <= hi1; w1++) {
                double d1 = (double)w1 - y[1];
                double z1 = r11 * d1 + R[6] * d2 + R[7] * d3;
                double rem0 = rem1 - z1 * z1;
                if (rem0 < -1e-12) continue;
                if (rem0 < 0.0) rem0 = 0.0;
                double c0 = y[0] - (R[1] * d1 + R[2] * d2 + R[3] * d3) / r00;
                double rad0 = sqrt(rem0 + 1e-12) / r00;
                int lo0 = (int)floor(c0 - rad0), hi0 = (int)ceil(c0 + rad0);
                for (int w0 = lo0; w0 <= hi0; w0++) {
                    double d0 = (double)w0 - y[0];
                    double z0 = r00 * d0 + R[1] * d1 + R[2] * d2 + R[3] * d3;
                    double qval = z3 * z3 + z2 * z2 + z1 * z1 + z0 * z0;
                    double inc = qval - e0;
                    if (inc < 0.0) inc = 0.0;
                    int is_base = (w0 == bw[0] && w1 == bw[1] && w2 == bw[2] && w3 == bw[3]);
                    if (is_base) inc = 0.0;
                    else if (inc >= budget + 1e-11) continue;
                    if (n_opts >= MAX_QUAD_OPTS) return -1;
                    QuadOpt *qo = &out_cand->opts[n_opts++];
                    qo->cost = inc;
                    qo->w[0] = (int16_t)w0; qo->w[1] = (int16_t)w1;
                    qo->w[2] = (int16_t)w2; qo->w[3] = (int16_t)w3;
                    qo->d_mod4 = (uint8_t)(((w0 + w1 + w2 + w3) - (bw[0] + bw[1] + bw[2] + bw[3])) & 3);
                    uint32_t ploc = ((w0 & 1) ? loc_m[0] : 0U) ^ ((w1 & 1) ? loc_m[1] : 0U)
                                  ^ ((w2 & 1) ? loc_m[2] : 0U) ^ ((w3 & 1) ? loc_m[3] : 0U);
                    uint32_t psyn = ((w0 & 1) ? syn_m[0] : 0U) ^ ((w1 & 1) ? syn_m[1] : 0U)
                                  ^ ((w2 & 1) ? syn_m[2] : 0U) ^ ((w3 & 1) ? syn_m[3] : 0U);
                    qo->d_loc = ploc ^ bloc;
                    qo->d_syn = psyn ^ bsyn;
                }
            }
        }
    }
    sort_quad_opts(out_cand->opts, n_opts);
    if (out_cand->opts[0].w[0] != bw[0] || out_cand->opts[0].w[1] != bw[1]
        || out_cand->opts[0].w[2] != bw[2] || out_cand->opts[0].w[3] != bw[3]) {
        for (int k = 1; k < n_opts; k++) {
            if (out_cand->opts[k].w[0] == bw[0] && out_cand->opts[k].w[1] == bw[1]
                && out_cand->opts[k].w[2] == bw[2] && out_cand->opts[k].w[3] == bw[3]) {
                QuadOpt tmp = out_cand->opts[0];
                out_cand->opts[0] = out_cand->opts[k];
                out_cand->opts[k] = tmp;
                break;
            }
        }
    }
    out_cand->n_opts = n_opts;
    return 0;
}

typedef struct { double e0; int idx; } SQ;
static int cmp_sq(const void *a, const void *b) {
    double da = ((const SQ *)a)->e0, db = ((const SQ *)b)->e0;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct {
    const QuadCand **quads;
    double budget;
    double *best_cost;
    uint16_t *best_pack;
    const double *best_L;
    const uint16_t *pack_L;
    double *global_best_extra;
    uint16_t *win_pack_L;
    uint16_t *win_pack_R;
    double min_L_cost;
    uint8_t target_bit;
    int found;
    uint64_t nodes;
    uint16_t cur_pack[8];
} Blk4RmCtx;

static void dfs_blk4_rm_L(Blk4RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (syn << 1) | ((mod4 >> 1) & 1U);
        if (cost < ctx->best_cost[st]) {
            ctx->best_cost[st] = cost;
            memcpy(ctx->best_pack + st * 8, ctx->cur_pack, 8 * sizeof(uint16_t));
        }
    } else {
        if (idx >= 8) return;
        const QuadCand *q0 = ctx->quads[idx];
        if (q0->n_opts <= 1 || cost + q0->opts[1].cost >= ctx->budget) return;
    }
    for (int i = idx; i < 8; i++) {
        const QuadCand *q = ctx->quads[i];
        if (q->n_opts <= 1 || cost + q->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < q->n_opts; o++) {
            double nc = cost + q->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint16_t)o;
            dfs_blk4_rm_L(ctx, i + 1, nc, loc ^ q->opts[o].d_loc, syn ^ q->opts[o].d_syn,
                          (uint8_t)((mod4 + q->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static void dfs_blk4_rm_R(Blk4RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t syn, uint8_t mod4) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (syn << 1) | (((mod4 >> 1) & 1U) ^ ctx->target_bit);
        double lc = ctx->best_L[st];
        if (lc < INF_D * 0.5) {
            double tot = cost + lc;
            if (tot < *(ctx->global_best_extra)) {
                *(ctx->global_best_extra) = tot;
                memcpy(ctx->win_pack_L, ctx->pack_L + st * 8, 8 * sizeof(uint16_t));
                memcpy(ctx->win_pack_R, ctx->cur_pack, 8 * sizeof(uint16_t));
                ctx->found = 1;
                double nb = tot - ctx->min_L_cost;
                if (nb < ctx->budget) ctx->budget = nb;
            }
        }
    } else {
        if (idx >= 8) return;
        const QuadCand *q0 = ctx->quads[idx];
        if (q0->n_opts <= 1 || cost + q0->opts[1].cost >= ctx->budget) return;
    }
    for (int i = idx; i < 8; i++) {
        const QuadCand *q = ctx->quads[i];
        if (q->n_opts <= 1 || cost + q->opts[1].cost >= ctx->budget) break;
        for (int o = 1; o < q->n_opts; o++) {
            double nc = cost + q->opts[o].cost;
            if (nc >= ctx->budget) break;
            ctx->cur_pack[i] = (uint16_t)o;
            dfs_blk4_rm_R(ctx, i + 1, nc, loc ^ q->opts[o].d_loc, syn ^ q->opts[o].d_syn,
                          (uint8_t)((mod4 + q->opts[o].d_mod4) & 3));
        }
        ctx->cur_pack[i] = 0;
    }
}

static int run_one_shift_bw64_blk4(
    uint64_t a_mask, double rem,
    const double *x, const double R_blk[16][16],
    const double e0_quad[16][16], const int bw_quad[16][16][4],
    const uint32_t *rm15_col, const uint32_t *q10_col,
    double *best_L, uint16_t *pack_L,
    double *out_extra, int *w_out, uint64_t *nodes_acc, int *err_flag
) {
    int wt_a = __builtin_popcountll(a_mask);
    uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
    uint8_t target_bit = (target_mod4 >> 1) & 1;

    QuadCand *qL = (QuadCand *)malloc(8 * sizeof(QuadCand));
    QuadCand *qR = (QuadCand *)malloc(8 * sizeof(QuadCand));
    if (!qL || !qR) { free(qL); free(qR); *err_flag = -3; return 0; }
    const QuadCand *ptrL[8], *ptrR[8];
    uint32_t lL = 0, sL = 0, lR = 0, sR = 0;
    uint8_t mL = 0, mR = 0;

    for (int h = 0; h < 2; h++) {
        QuadCand *arr = (h == 0) ? qL : qR;
        const QuadCand **ptrs = (h == 0) ? ptrL : ptrR;
        uint32_t *l_acc = (h == 0) ? &lL : &lR;
        uint32_t *s_acc = (h == 0) ? &sL : &sR;
        uint8_t  *m_acc = (h == 0) ? &mL : &mR;
        for (int k = 0; k < 8; k++) {
            int q = h * 8 + k;
            int base_c = 4 * q;
            int pat = 0;
            double y[4];
            uint32_t loc_m[4], syn_m[4];
            for (int r = 0; r < 4; r++) {
                int c = base_c + r;
                int b = (int)((a_mask >> c) & 1ULL);
                pat |= (b << r);
                y[r] = 0.5 * (x[c] - (double)b);
                loc_m[r] = rm15_col[c & 31];
                syn_m[r] = q10_col[c & 31];
            }
            uint32_t bl = 0, bs = 0; uint8_t bm = 0;
            int rc = build_quad_4d_fast(
                q, y, R_blk[q], e0_quad[q][pat], bw_quad[q][pat],
                loc_m, syn_m, rem + 1e-11, &arr[k], &bl, &bs, &bm
            );
            if (rc != 0) { free(qL); free(qR); *err_flag = -1; return 0; }
            ptrs[k] = &arr[k];
            *l_acc ^= bl; *s_acc ^= bs; *m_acc = (uint8_t)((*m_acc + bm) & 3);
        }
        sort_quad_ptrs(ptrs, 8);
    }

    double min_R = (lR == 0) ? 0.0 : ((ptrR[0]->n_opts > 1) ? ptrR[0]->opts[1].cost : INF_D);
    double bL = rem - min_R + 1e-11;
    if (bL <= 0.0) { free(qL); free(qR); return 0; }

    for (int st = 0; st < 2048; st++) best_L[st] = INF_D;
    Blk4RmCtx ctxL;
    memset(&ctxL, 0, sizeof(ctxL));
    ctxL.quads = ptrL; ctxL.budget = bL; ctxL.best_cost = best_L; ctxL.best_pack = pack_L;
    dfs_blk4_rm_L(&ctxL, 0, 0.0, lL, sL, mL);
    *nodes_acc += ctxL.nodes;

    double min_L = INF_D;
    for (int st = 0; st < 2048; st++) if (best_L[st] < min_L) min_L = best_L[st];
    if (min_L >= rem + 1e-11) { free(qL); free(qR); return 0; }

    double best_extra = rem;
    uint16_t win_L[8], win_R[8];
    Blk4RmCtx ctxR;
    memset(&ctxR, 0, sizeof(ctxR));
    ctxR.quads = ptrR; ctxR.budget = rem - min_L + 1e-11;
    ctxR.best_L = best_L; ctxR.pack_L = pack_L;
    ctxR.global_best_extra = &best_extra;
    ctxR.win_pack_L = win_L; ctxR.win_pack_R = win_R;
    ctxR.min_L_cost = min_L; ctxR.target_bit = target_bit;
    dfs_blk4_rm_R(&ctxR, 0, 0.0, lR, sR, mR);
    *nodes_acc += ctxR.nodes;

    if (ctxR.found) {
        *out_extra = best_extra;
        for (int k = 0; k < 8; k++) {
            const QuadCand *ql = ptrL[k];
            const QuadOpt *ol = &ql->opts[win_L[k]];
            int bcL = 4 * ql->q_idx;
            for (int r = 0; r < 4; r++) w_out[bcL + r] = ol->w[r];

            const QuadCand *qr = ptrR[k];
            const QuadOpt *or_ = &qr->opts[win_R[k]];
            int bcR = 4 * qr->q_idx;
            for (int r = 0; r < 4; r++) w_out[bcR + r] = or_->w[r];
        }
        free(qL); free(qR);
        return 1;
    }
    free(qL); free(qR);
    return 0;
}

int decode_batch_bw64_blk4(
    int n_shifts, const uint64_t *a_masks,
    int N, const double *X_all,
    const double *M_blk4,       /* 16 x 16 doubles (16 symmetric 4x4 SPD blocks) */
    const uint32_t *rm15_col, const uint32_t *q10_col,
    const int32_t *V_seed_all,  /* optional N x 64 warm start */
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    double R_blk[16][16];
    for (int q = 0; q < 16; q++) {
        if (cholesky_upper_4x4(M_blk4 + q * 16, R_blk[q]) != 0) return -2;
    }

    double *best_L = (double *)malloc(2048 * sizeof(double));
    uint16_t *pack_L = (uint16_t *)malloc(2048 * 8 * sizeof(uint16_t));
    if (!best_L || !pack_L) { free(best_L); free(pack_L); return -3; }

    for (int n = 0; n < N; n++) {
        const double *x = X_all + (size_t)n * 64;
        double e0_quad[16][16];
        int bw_quad[16][16][4];
        /* Precompute exact 4D min for all 16 blocks x 16 4-bit patterns */
        for (int q = 0; q < 16; q++) {
            int bc = 4 * q;
            for (int pat = 0; pat < 16; pat++) {
                double y[4];
                for (int r = 0; r < 4; r++) {
                    int b = (pat >> r) & 1;
                    y[r] = 0.5 * (x[bc + r] - (double)b);
                }
                e0_quad[q][pat] = exact_4d_min(y, R_blk[q], bw_quad[q][pat]);
            }
        }

        SQ order[128];
        for (int s = 0; s < n_shifts; s++) {
            uint64_t am = a_masks[s];
            double e0 = 0.0;
            for (int q = 0; q < 16; q++) {
                int pat = (int)((am >> (4 * q)) & 15ULL);
                e0 += e0_quad[q][pat];
            }
            order[s].e0 = e0; order[s].idx = s;
        }
        qsort(order, (size_t)n_shifts, sizeof(SQ), cmp_sq);

        double best_d2_w = INF_D; /* in w-units = d2 / 4 */
        int best_v[64];
        memset(best_v, 0, sizeof(best_v));
        if (V_seed_all) {
            const int32_t *vs = V_seed_all + (size_t)n * 64;
            double seed_d2 = 0.0;
            for (int q = 0; q < 16; q++) {
                const double *Mq = M_blk4 + q * 16;
                double rv[4];
                for (int r = 0; r < 4; r++) {
                    best_v[4 * q + r] = vs[4 * q + r];
                    rv[r] = (double)vs[4 * q + r] - x[4 * q + r];
                }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        seed_d2 += Mq[4 * i + j] * rv[i] * rv[j];
            }
            best_d2_w = 0.25 * seed_d2 + 1e-11;
        }

        uint64_t nodes_acc = 0;
        int err_flag = 0;
        int w_tmp[64];
        for (int k = 0; k < n_shifts; k++) {
            double e0 = order[k].e0;
            if (e0 >= best_d2_w - 1e-12) break;
            uint64_t am = a_masks[order[k].idx];
            double rem = best_d2_w - e0;
            double extra = INF_D;
            int found = run_one_shift_bw64_blk4(
                am, rem, x, R_blk, e0_quad, bw_quad,
                rm15_col, q10_col, best_L, pack_L,
                &extra, w_tmp, &nodes_acc, &err_flag
            );
            if (err_flag) { free(best_L); free(pack_L); return err_flag; }
            if (found) {
                double cand_w = e0 + extra;
                if (cand_w < best_d2_w) {
                    best_d2_w = cand_w;
                    for (int c = 0; c < 64; c++) best_v[c] = 2 * w_tmp[c] + (int)((am >> c) & 1ULL);
                }
            }
        }

        /* Exact final float64 evaluation */
        double exact_d2 = 0.0;
        for (int q = 0; q < 16; q++) {
            const double *Mq = M_blk4 + q * 16;
            double rv[4];
            for (int r = 0; r < 4; r++) rv[r] = (double)best_v[4 * q + r] - x[4 * q + r];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    exact_d2 += Mq[4 * i + j] * rv[i] * rv[j];
        }
        d2_out[n] = exact_d2;
        if (V_out) for (int c = 0; c < 64; c++) V_out[(size_t)n * 64 + c] = best_v[c];
        if (nodes_out) nodes_out[n] = nodes_acc;
    }

    free(best_L);
    free(pack_L);
    return 0;
}
