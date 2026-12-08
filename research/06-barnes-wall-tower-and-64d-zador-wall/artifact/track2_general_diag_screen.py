#!/usr/bin/env python3
"""
Track 2 General Arbitrary-Diagonal 100%-Exact MITM CVP Solver & Direction Screen for BW_64:
  BW_64(eps; S) = diag(exp(eps * S_0), ..., exp(eps * S_63)) * BW_64,  sum(S_i) = 0  (det = 1 identically!).

Because the exact MITM solver works for ANY 64 positive weights wt[i] = exp(2 * eps * S_i),
we screen 6 distinct traceless diagonal strain directions S:
  1. S_32      : +1 on 0..31, -1 on 32..63 (Plotkin hyperplane split, ||S||_F^2 = 64)
  2. S_nonlin  : balanced degree-2 Boolean (-1)^{(x0&x1)^(x2&x3)^x4^x5} (||S||_F^2 = 64, orthogonal to RM(1,6)!)
  3. S_rand32  : random balanced +-1 split of 64 coords (||S||_F^2 = 64)
  4. S_rank16  : +1^8, -1^8, 0^48 (||S||_F^2 = 16)
  5. S_rank8   : +1^4, -1^4, 0^56 (||S||_F^2 = 8)
  6. S_rank2   : +1, -1, 0^62 (||S||_F^2 = 2)

Verifies <= 1e-12 parity against independent raw-RM(2,6) zero-MITM exhaustive C oracle for general weights!
"""
import ctypes
from itertools import combinations
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import subprocess
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

OUT_DIR = Path(__file__).resolve().parent

def build_rm_rows(r, m=6):
    n = 1 << m
    rows = []
    for deg in range(r + 1):
        for comb in combinations(range(m), deg):
            v = 0
            for x in range(n):
                bit = 1
                for k in comb:
                    if not ((x >> k) & 1):
                        bit = 0
                        break
                if bit:
                    v |= (1 << x)
            rows.append(v)
    return rows

def gf2_rref(rows):
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1: x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1: basis[i] ^= x
            basis.append(x); pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]

def enum_linear_masks(basis):
    k = len(basis)
    out = np.empty(1 << k, dtype=np.uint64)
    cur = 0; out[0] = 0
    for step in range(1, 1 << k):
        lsb = (step & -step).bit_length() - 1
        cur ^= basis[lsb]
        out[step] = cur
    return out

RM1_B, RM1_P = gf2_rref(build_rm_rows(1, 6))
RM3_B, RM3_P = gf2_rref(build_rm_rows(3, 6))
RM1_MASKS = enum_linear_masks(RM1_B)
RM2_ROWS = build_rm_rows(2, 6)
RM26_COLS = np.array([sum((((RM2_ROWS[r] >> i) & 1) << r) for r in range(22)) for i in range(64)], dtype=np.uint32)
RM15_COL = np.array([1 | (a << 1) for a in range(32)], dtype=np.uint32)
Q10_rows = [sum((1 << x) for x in range(32) if ((x >> c[0]) & 1) and ((x >> c[1]) & 1)) for c in combinations(range(5), 2)]
Q10_COL = np.array([sum((((Q10_rows[k] >> a) & 1) << k) for k in range(10)) for a in range(32)], dtype=np.uint32)

def in_gf2_span(v, basis, pivots):
    x = v
    for b, p in zip(basis, pivots):
        if (x >> p) & 1: x ^= b
    return x == 0

def in_lambda6(v):
    a = 0
    for i in range(64):
        if int(v[i]) & 1: a |= (1 << i)
    if not in_gf2_span(a, RM1_B, RM1_P): return False
    b = 0
    for i in range(64):
        ai = (a >> i) & 1
        if ((int(v[i]) - ai) >> 1) & 1: b |= (1 << i)
    if not in_gf2_span(b, RM3_B, RM3_P): return False
    return (int(sum(int(x) for x in v)) % 8) == 0

C_GEN_SRC = r'''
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
    uint32_t synd;
    uint32_t loc;
} CoordCand;

static void sort_cands(CoordCand *arr, int n) {
    for (int i = 1; i < n; i++) {
        CoordCand key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].c1 > key.c1) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

static void reconstruct_half(const CoordCand *cands, int n, uint64_t pack, int *w_out) {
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

typedef struct {
    const CoordCand *cands;
    double budget;
    double *best_cost;
    uint64_t *best_pack;
    const double *best_L;
    const uint64_t *pack_L;
    double *global_best_extra;
    uint64_t *win_pack_L;
    uint64_t *win_pack_R;
    double min_L_cost;
    uint8_t target_bit;
    int found;
    uint64_t nodes;
} RmCtx;

static void dfs_rm_left(RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t coup, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (coup << 1) | ((mod4 >> 1) & 1);
        if (cost < ctx->best_cost[st]) { ctx->best_cost[st] = cost; ctx->best_pack[st] = pack; }
    } else {
        if (idx >= 32) return;
        if ((loc & 1) == 0) {
            if (idx + 1 >= 32 || cost + ctx->cands[idx].c1 + ctx->cands[idx + 1].c1 >= ctx->budget) return;
        } else {
            if (cost + ctx->cands[idx].c1 >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t nloc = loc ^ c->loc;
        uint32_t ncoup = coup ^ c->synd;
        dfs_rm_left(ctx, i + 1, nc1, nloc, ncoup, (mod4 + c->m1) & 3, pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget) dfs_rm_left(ctx, i + 1, nc2, nloc, ncoup, (mod4 + c->m2) & 3, pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget) dfs_rm_left(ctx, i + 1, nc3, loc, coup, (mod4 + 2) & 3, pack | (3ULL << (2 * i)));
    }
}

static void dfs_rm_right(RmCtx *ctx, int idx, double cost, uint32_t loc, uint32_t coup, uint8_t mod4, uint64_t pack) {
    ctx->nodes++;
    if (loc == 0) {
        uint32_t st = (coup << 1) | (((mod4 >> 1) & 1) ^ ctx->target_bit);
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
        if ((loc & 1) == 0) {
            if (idx + 1 >= 32 || cost + ctx->cands[idx].c1 + ctx->cands[idx + 1].c1 >= ctx->budget) return;
        } else {
            if (cost + ctx->cands[idx].c1 >= ctx->budget) return;
        }
    }
    for (int i = idx; i < 32; i++) {
        const CoordCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->budget) break;
        uint32_t nloc = loc ^ c->loc;
        uint32_t ncoup = coup ^ c->synd;
        dfs_rm_right(ctx, i + 1, nc1, nloc, ncoup, (mod4 + c->m1) & 3, pack | (1ULL << (2 * i)));
        double nc2 = cost + c->c2;
        if (nc2 < ctx->budget) dfs_rm_right(ctx, i + 1, nc2, nloc, ncoup, (mod4 + c->m2) & 3, pack | (2ULL << (2 * i)));
        double nc3 = cost + c->c3;
        if (nc3 < ctx->budget) dfs_rm_right(ctx, i + 1, nc3, loc, coup, (mod4 + 2) & 3, pack | (3ULL << (2 * i)));
    }
}

static void build_half_cands_vec(const double *y, int offset, const double *wt,
                                 const uint32_t *q10_col, const uint32_t *rm15_col,
                                 CoordCand *cands,
                                 uint32_t *synd0_out, uint32_t *loc0_out, uint8_t *mod4_0_out) {
    uint32_t synd0 = 0, loc0 = 0; uint8_t mod4_0 = 0;
    for (int i = 0; i < 32; i++) {
        double yi = y[offset + i];
        double wi = nearbyint(yi);
        int w0 = (int)wi;
        double r = yi - wi;
        double ar = fabs(r);
        double wti = wt[offset + i];
        int8_t s = (r >= 0.0) ? 1 : -1;
        if (w0 & 1) {
            synd0 ^= q10_col[i];
            loc0 ^= rm15_col[i];
        }
        mod4_0 = (mod4_0 + (uint8_t)(w0 & 3)) & 3;
        cands[i].coord = i;
        cands[i].c1 = wti * fmax(0.0, 1.0 - 2.0 * ar);
        cands[i].c2 = wti * (1.0 + 2.0 * ar);
        cands[i].c3 = wti * (4.0 - 4.0 * ar);
        cands[i].w0 = (int8_t)w0;
        cands[i].s = s;
        cands[i].m1 = (uint8_t)(s & 3);
        cands[i].m2 = (uint8_t)((-s) & 3);
        cands[i].synd = q10_col[i];
        cands[i].loc = rm15_col[i];
    }
    sort_cands(cands, 32);
    *synd0_out = synd0; *loc0_out = loc0; *mod4_0_out = mod4_0;
}

typedef struct { double e0; int idx; } ShiftPair;
static int cmp_sp(const void *a, const void *b) {
    double da = ((const ShiftPair *)a)->e0, db = ((const ShiftPair *)b)->e0;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int run_one_shift_bw64_vec(
    uint64_t a_mask, double rem,
    const double *x, const double *wt,
    const uint32_t *rm15_col, const uint32_t *q10_col,
    double *best_L, uint64_t *pack_L,
    double *out_extra, int *w_out, uint64_t *nodes_acc
) {
    const int n_states = 2048;
    int wt_a = __builtin_popcountll(a_mask);
    uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
    uint8_t target_bit = (target_mod4 >> 1) & 1;

    double y[64];
    for (int i = 0; i < 64; i++) y[i] = 0.5 * (x[i] - (double)((a_mask >> i) & 1ULL));

    CoordCand cL[32], cR[32];
    uint32_t syL, syR, lL, lR; uint8_t mL, mR;
    build_half_cands_vec(y, 0,  wt, q10_col, rm15_col, cL, &syL, &lL, &mL);
    build_half_cands_vec(y, 32, wt, q10_col, rm15_col, cR, &syR, &lR, &mR);

    /* Put the half with HIGHER sum of cheapest-8 c1 costs on the table-building side! */
    double sL = 0.0, sR = 0.0;
    for (int i = 0; i < 8; i++) { sL += cL[i].c1; sR += cR[i].c1; }
    int swap_halves = (sR > sL) ? 1 : 0;
    CoordCand *c1 = swap_halves ? cR : cL;
    CoordCand *c2 = swap_halves ? cL : cR;
    uint32_t sy1 = swap_halves ? syR : syL, sy2 = swap_halves ? syL : syR;
    uint32_t l1  = swap_halves ? lR  : lL,  l2  = swap_halves ? lL  : lR;
    uint8_t  m1  = swap_halves ? mR  : mL,  m2  = swap_halves ? mL  : mR;

    double min_2 = (l2 == 0) ? 0.0 : ((l2 & 1) ? c2[0].c1 : (c2[0].c1 + c2[1].c1));
    double b1 = rem - min_2 + 1e-12;
    if (b1 <= 0.0) return 0;

    for (int s = 0; s < n_states; s++) best_L[s] = INF_D;
    double g_extra = rem;
    uint64_t wp1 = 0, wp2 = 0;
    int found = 0;

    RmCtx ctx1 = {c1, b1, best_L, pack_L, NULL, NULL, NULL, NULL, NULL, 0.0, target_bit, 0, 0};
    dfs_rm_left(&ctx1, 0, 0.0, l1, sy1, m1, 0ULL);
    *nodes_acc += ctx1.nodes;

    double min_1 = INF_D;
    for (int s = 0; s < n_states; s++) if (best_L[s] < min_1) min_1 = best_L[s];
    if (min_1 < rem) {
        RmCtx ctx2 = {c2, rem - min_1 + 1e-12, NULL, NULL, best_L, pack_L, &g_extra, &wp1, &wp2, min_1, target_bit, 0, 0};
        dfs_rm_right(&ctx2, 0, 0.0, l2, sy2, m2, 0ULL);
        *nodes_acc += ctx2.nodes;
        found = ctx2.found;
    }
    if (found) {
        if (!swap_halves) {
            reconstruct_half(c1, 32, wp1, w_out);
            reconstruct_half(c2, 32, wp2, w_out + 32);
        } else {
            reconstruct_half(c2, 32, wp2, w_out);
            reconstruct_half(c1, 32, wp1, w_out + 32);
        }
        *out_extra = g_extra;
    }
    return found;
}

void decode_batch_bw64_diag(
    int M0, const uint64_t *c0_masks,
    int N, const double *X,
    const double *wt,
    const uint32_t *rm15_col, const uint32_t *q10_col,
    double *d2_out, int32_t *V_out, uint64_t *nodes_out
) {
    double best_L[2048];
    uint64_t pack_L[2048];
    ShiftPair sp[128];
    int best_w[64], tmp_w[64];
    double w_max = 1.0;
    for (int i = 0; i < 64; i++) if (wt[i] > w_max) w_max = wt[i];

    for (int n = 0; n < N; n++) {
        const double *x = X + n * 64;
        double lut[8][256];
        for (int blk = 0; blk < 8; blk++) {
            double e0_b[8], e1_b[8];
            for (int bit = 0; bit < 8; bit++) {
                int idx = blk * 8 + bit;
                double xi = x[idx];
                double wti = wt[idx];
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
            uint64_t a = c0_masks[m];
            double e = lut[0][a & 255] + lut[1][(a >> 8) & 255] + lut[2][(a >> 16) & 255] + lut[3][(a >> 24) & 255] +
                       lut[4][(a >> 32) & 255] + lut[5][(a >> 40) & 255] + lut[6][(a >> 48) & 255] + lut[7][(a >> 56) & 255];
            sp[m].e0 = e;
            sp[m].idx = m;
        }
        qsort(sp, (size_t)M0, sizeof(ShiftPair), cmp_sp);

        double cur_best_y2 = INF_D;
        int best_m = -1;
        uint64_t tot_nodes = 0;

        double seed_Bs[8] = {0.35, 0.70, 1.15, 1.80, 2.80, 4.50, 8.00, 16.0};
        int n_seed = (M0 < 8) ? M0 : 8;
        for (int bi = 0; bi < 8 && cur_best_y2 > 1e100; bi++) {
            for (int oi = 0; oi < n_seed; oi++) {
                int m = sp[oi].idx;
                if (sp[oi].e0 >= cur_best_y2) break;
                double B = seed_Bs[bi] * w_max;
                if (cur_best_y2 < 1e100 && cur_best_y2 - sp[oi].e0 < B) B = cur_best_y2 - sp[oi].e0;
                double extra = 0.0;
                if (run_one_shift_bw64_vec(c0_masks[m], B + 1e-12, x, wt, rm15_col, q10_col, best_L, pack_L, &extra, tmp_w, &tot_nodes)) {
                    if (sp[oi].e0 + extra < cur_best_y2) {
                        cur_best_y2 = sp[oi].e0 + extra;
                        best_m = m;
                        memcpy(best_w, tmp_w, sizeof(best_w));
                    }
                }
            }
        }
        for (int oi = 0; oi < M0; oi++) {
            int m = sp[oi].idx;
            double rem = cur_best_y2 - sp[oi].e0;
            if (rem <= 1e-13) break;
            double extra = 0.0;
            if (run_one_shift_bw64_vec(c0_masks[m], rem, x, wt, rm15_col, q10_col, best_L, pack_L, &extra, tmp_w, &tot_nodes)) {
                if (sp[oi].e0 + extra < cur_best_y2) {
                    cur_best_y2 = sp[oi].e0 + extra;
                    best_m = m;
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
            exact_d2 += wt[i] * d * d;
        }
        d2_out[n] = exact_d2;
        if (nodes_out) nodes_out[n] = tot_nodes;
    }
}

/* Independent raw-RM(2,6) 64-coord exhaustive oracle for arbitrary diagonal weights wt[64]! */
typedef struct {
    int coord;
    double c1, c2, c3;
    int8_t w0, s;
    uint8_t m1, m2;
    uint32_t synd22;
} RawCand;
static void sort_raw(RawCand *a, int n) {
    for (int i = 1; i < n; i++) {
        RawCand k = a[i]; int j = i - 1;
        while (j >= 0 && a[j].c1 > k.c1) { a[j + 1] = a[j]; j--; }
        a[j + 1] = k;
    }
}
typedef struct {
    const RawCand *cands;
    double best_extra;
    uint8_t target_mod4;
    int found;
    uint64_t nodes;
} RawCtx;
static void dfs_raw(RawCtx *ctx, int idx, double cost, uint32_t synd22, uint8_t mod4) {
    ctx->nodes++;
    if (synd22 == 0 && mod4 == ctx->target_mod4) {
        if (cost < ctx->best_extra) { ctx->best_extra = cost; ctx->found = 1; }
    }
    for (int i = idx; i < 64; i++) {
        const RawCand *c = &ctx->cands[i];
        double nc1 = cost + c->c1;
        if (nc1 >= ctx->best_extra) break;
        uint32_t ns = synd22 ^ c->synd22;
        dfs_raw(ctx, i + 1, nc1, ns, (mod4 + c->m1) & 3);
        double nc2 = cost + c->c2;
        if (nc2 < ctx->best_extra) dfs_raw(ctx, i + 1, nc2, ns, (mod4 + c->m2) & 3);
        double nc3 = cost + c->c3;
        if (nc3 < ctx->best_extra) dfs_raw(ctx, i + 1, nc3, synd22, (mod4 + 2) & 3);
    }
}
double independent_raw_oracle_diag(
    int M0, const uint64_t *c0_masks, const uint32_t *rm26_cols,
    const double *x, const double *wt, double init_ub_d2, uint64_t *nodes_out
) {
    double best_y2 = init_ub_d2 * 0.25;
    uint64_t tot_nodes = 0;
    for (int m = 0; m < M0; m++) {
        uint64_t a = c0_masks[m];
        int wt_a = __builtin_popcountll(a);
        uint8_t target_mod4 = (uint8_t)((4 - ((wt_a >> 1) & 3)) & 3);
        double e0 = 0.0; RawCand cands[64]; uint32_t synd0 = 0; uint8_t mod4_0 = 0;
        for (int i = 0; i < 64; i++) {
            double wti = wt[i];
            double yi = 0.5 * (x[i] - (double)((a >> i) & 1ULL));
            double wi = nearbyint(yi); int w0 = (int)wi;
            double r = yi - wi, ar = fabs(r);
            int8_t s = (r >= 0.0) ? 1 : -1;
            e0 += wti * r * r;
            if (w0 & 1) synd0 ^= rm26_cols[i];
            mod4_0 = (mod4_0 + (uint8_t)(w0 & 3)) & 3;
            cands[i].coord = i;
            cands[i].c1 = wti * fmax(0.0, 1.0 - 2.0 * ar);
            cands[i].c2 = wti * (1.0 + 2.0 * ar);
            cands[i].c3 = wti * (4.0 - 4.0 * ar);
            cands[i].w0 = (int8_t)w0; cands[i].s = s;
            cands[i].m1 = (uint8_t)(s & 3); cands[i].m2 = (uint8_t)((-s) & 3);
            cands[i].synd22 = rm26_cols[i];
        }
        if (e0 >= best_y2) continue;
        sort_raw(cands, 64);
        RawCtx ctx = {cands, best_y2 - e0, target_mod4, 0, 0};
        dfs_raw(&ctx, 0, 0.0, synd0, mod4_0);
        tot_nodes += ctx.nodes;
        if (ctx.found && e0 + ctx.best_extra < best_y2) best_y2 = e0 + ctx.best_extra;
    }
    if (nodes_out) *nodes_out = tot_nodes;
    return 4.0 * best_y2;
}
'''

SO_DIAG = OUT_DIR / "libcvp64_bw64_diag.so"
C_DIAG = OUT_DIR / "cvp64_bw64_diag.c"

def build_diag_so():
    C_DIAG.write_text(C_GEN_SRC)
    subprocess.run(["clang", "-O3", "-march=native", "-shared", "-fPIC", str(C_DIAG), "-o", str(SO_DIAG), "-lm"], check=True)

_LIB = None
def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(SO_DIAG))
        _LIB.decode_batch_bw64_diag.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        _LIB.independent_raw_oracle_diag.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.POINTER(ctypes.c_uint64),
        ]
        _LIB.independent_raw_oracle_diag.restype = ctypes.c_double
    return _LIB

def decode_diag(X_chunk, wt_vec, return_V=False):
    lib = get_lib()
    X_c = np.ascontiguousarray(X_chunk, dtype=np.float64)
    wt_c = np.ascontiguousarray(wt_vec, dtype=np.float64)
    N = X_c.shape[0]
    d2 = np.empty(N, dtype=np.float64)
    V = np.empty((N, 64), dtype=np.int32) if return_V else None
    nodes = np.empty(N, dtype=np.uint64)
    lib.decode_batch_bw64_diag(
        len(RM1_MASKS), RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        wt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if return_V else None,
        nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return d2, V, nodes

def _worker_diag(args):
    X_chunk, wt_vec, check_n = args
    d2, V, nodes = decode_diag(X_chunk, wt_vec, return_V=(check_n > 0))
    return d2, (V[:check_n] if check_n > 0 else None), int(nodes.sum())

def make_directions():
    # 1. S_32: Plotkin hyperplane split (+1 on 0..31, -1 on 32..63)
    S_32 = np.array([1.0]*32 + [-1.0]*32)
    # 2. S_nonlin: balanced degree-2 Boolean (-1)^{(x0&x1)^(x2&x3)^x4^x5} (orthogonal to RM(1,6)!)
    S_nonlin = np.array([1.0 if (((x&1)&((x>>1)&1)) ^ (((x>>2)&1)&((x>>3)&1)) ^ ((x>>4)&1) ^ ((x>>5)&1)) == 0 else -1.0 for x in range(64)])
    assert abs(S_nonlin.sum()) < 1e-12
    # 3. S_rand32: random balanced +-1 split
    rng_s = np.random.default_rng(7777)
    perm = rng_s.permutation(64)
    S_rand32 = np.ones(64); S_rand32[perm[:32]] = -1.0
    # 4. S_rank16: +1 on 0..7, -1 on 8..15, 0 on 16..63
    S_rank16 = np.zeros(64); S_rank16[:8] = 1.0; S_rank16[8:16] = -1.0
    # 5. S_rank8: +1 on 0..3, -1 on 4..7, 0 on 8..63
    S_rank8 = np.zeros(64); S_rank8[:4] = 1.0; S_rank8[4:8] = -1.0
    # 6. S_rank2: +1 on 0, -1 on 1, 0 on 2..63
    S_rank2 = np.zeros(64); S_rank2[0] = 1.0; S_rank2[1] = -1.0
    # 7. S_quad_gauss: Gaussian traceless diagonal normalized to ||S||_F^2 = 64
    S_g = rng_s.standard_normal(64)
    S_g -= S_g.mean()
    S_g *= math.sqrt(64.0 / np.sum(S_g * S_g))
    return [
        ("S_32 (Plotkin split)",   S_32,     [0.01, 0.03, 0.05, 0.06, 0.08]),
        ("S_nonlin (deg-2 bent)",  S_nonlin, [0.02, 0.05, 0.08, 0.12, 0.15, 0.20]),
        ("S_rand32 (rand +-1)",    S_rand32, [0.02, 0.05, 0.08, 0.12, 0.15, 0.20]),
        ("S_gauss (random diag)",  S_g,      [0.02, 0.05, 0.08, 0.12, 0.15]),
        ("S_rank16 (+1^8,-1^8)",   S_rank16, [0.05, 0.10, 0.15, 0.20, 0.25]),
        ("S_rank8  (+1^4,-1^4)",   S_rank8,  [0.05, 0.10, 0.15, 0.25, 0.35]),
        ("S_rank2  (+1,-1,0..)",   S_rank2,  [0.10, 0.20, 0.35, 0.50, 0.70]),
    ]

if __name__ == "__main__":
    build_diag_so()
    lib = get_lib()
    print(f"[BUILD] Compiled {SO_DIAG} cleanly!", flush=True)

    # Parity check on S_nonlin and S_rank2 vs independent raw-RM(2,6) oracle!
    rng_chk = np.random.default_rng(999)
    X_chk = rng_chk.uniform(0.0, 8.0, size=(3, 64))
    dirs = make_directions()
    for name, S, _ in (dirs[1], dirs[3], dirs[6]):
        wt = np.exp(2.0 * 0.15 * S)
        d2_c, V_c, _ = decode_diag(X_chk, wt, return_V=True)
        errs = []
        for i in range(3):
            assert in_lambda6(V_c[i])
            xi = np.ascontiguousarray(X_chk[i], dtype=np.float64)
            on = ctypes.c_uint64(0)
            d2_ref = lib.independent_raw_oracle_diag(
                len(RM1_MASKS), RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                RM26_COLS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                xi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                wt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_c[i] + 1e-3), ctypes.byref(on),
            )
            errs.append(abs(d2_c[i] - d2_ref))
        assert max(errs) < 1e-12
        print(f"  [PASS] Parity {name:24s} (eps=0.15): 3/3 EXACT MATCH (max_err={max(errs):.2e})", flush=True)

    # Fast 2-core N = 2,000 antithetic screen across all 7 diagonal directions!
    N_SCR = 2000
    N_WORKERS = 2
    SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)
    C_THEORY = -0.00017713801740052237
    rng = np.random.default_rng(2026120799)
    X_scr = rng.uniform(0.0, 8.0, size=(N_SCR, 64))
    chunks = np.array_split(X_scr, N_WORKERS)

    screen_res = {}
    with mp_proc.Pool(N_WORKERS) as pool:
        outs0 = pool.map(_worker_diag, [(chunks[w], np.ones(64), 0) for w in range(N_WORKERS)])
        g0 = np.concatenate([o[0] for o in outs0]) / SCALE_BW64
        print(f"\nBaseline BW_64 (N={N_SCR}): G = {g0.mean():.7f} +- {g0.std(ddof=1)/math.sqrt(N_SCR):.7f}", flush=True)
        for name, S, eps_list in dirs:
            sn2 = float(np.sum(S * S))
            print(f"\n--- Direction: {name} (||S||_F^2 = {sn2:.1f}) ---", flush=True)
            dir_out = {}
            for eps in eps_list:
                t0 = time.time()
                wt_p = np.exp(+2.0 * eps * S)
                wt_m = np.exp(-2.0 * eps * S)
                op = pool.map(_worker_diag, [(chunks[w], wt_p, 0) for w in range(N_WORKERS)])
                om = pool.map(_worker_diag, [(chunks[w], wt_m, 0) for w in range(N_WORKERS)])
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
                gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
                gsym = 0.5 * (gp + gm)
                diff = gsym - g0
                dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_SCR))
                c_emp = dm / (sn2 * eps * eps); c_se = dse / (sn2 * eps * eps)
                dt = time.time() - t0
                print(f"  eps={eps:4.2f} (||eS||_F={eps*math.sqrt(sn2):.2f}): G={gsym.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+6.2f}s) | c_emp={c_emp:+.7f}+-{c_se:.7f} | {dt:4.1f}s", flush=True)
                dir_out[f"{eps:.2f}"] = {"eps": eps, "G": float(gsym.mean()), "dG": dm, "dG_se": dse, "z": dm/dse, "c_emp": c_emp, "c_se": c_se, "sec": round(dt, 2)}
            screen_res[name] = {"norm2": sn2, "runs": dir_out}

    (OUT_DIR / "track2_diag_screen.json").write_text(json.dumps(screen_res, indent=2))
    print(f"\nSaved {OUT_DIR / 'track2_diag_screen.json'}", flush=True)
