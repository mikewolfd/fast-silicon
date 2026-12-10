/*
 * Exact-Integer Golay-FWHT + Octad-FWHT Assembler for the 24D Leech Lattice R_4^+ (98,280 vectors)
 * under 8-phase universal exact-dyadic quadratic envelopes!
 *
 * ZERO floating-point operations inside assembly! 100% exact int64_t arithmetic!
 * Computes for any k0_num in Lambda_24^int (and any 8-phase integer tables d0_m, d1_m, d2_m, d0_p, d1_p, d2_p):
 *   - m0_I_int           : sum_{v in R4+} d0_p[r(v)]
 *   - g_I_int[24]        : sum_{v in R4+} d1_p[r(v)] * v_a
 *   - Q_I_int[24][24]    : sum_{v in R4+} d2_p[r(v)] * v_a * v_b
 *   - M0_vv_int[24][24]  : sum_{v in R4+} d0_m[r(v)] * v_i * v_j
 *   - G_vv_int[24][24][24]: sum_{v in R4+} d1_m[r(v)] * v_a * v_i * v_j
 *   - Z_vv_int[576][576] : sum_{v in R4+} d2_m[r(v)] * v_a * v_i * v_b * v_j
 *
 * Exploits exact 6-bit octad FWHT (759 octads x 64) + exact 11-bit half-Golay FWHT (25 x 2048),
 * reducing 98,280 x 300 x 300 (~8.85B ops) to ~1.5M integer ops (< 1 ms/orbit!).
 */

#include <stdint.h>
#include <string.h>

static int g_inited = 0;
static uint8_t  g_octads[759][8];
static uint16_t g_hmask[24];          /* 11-bit column mask for half-Golay G_24^(0) */
static int8_t   g_bsign[2048][24];    /* b(u)_i = (-1)^popcount(u & h[i]) */

/* Canonical sym2, sym3, sym4 index helpers for 0 <= a <= b <= c <= d < 24 */
static inline int sym2_idx(int a, int b) {
    return a + (b * (b + 1)) / 2;
}

static inline int sym3_idx(int a, int b, int c) {
    return a + (b * (b + 1)) / 2 + (c * (c + 1) * (c + 2)) / 6;
}

static inline int sym4_idx(int a, int b, int c, int d) {
    return a + (b * (b + 1)) / 2 + (c * (c + 1) * (c + 2)) / 6
             + (d * (d + 1) * (d + 2) * (d + 3)) / 24;
}

static inline void fwht_i64(int64_t *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < n; i += step) {
            int64_t *p = a + i;
            int64_t *q = p + len;
            for (int j = 0; j < len; ++j) {
                int64_t x = p[j];
                int64_t y = q[j];
                p[j] = x + y;
                q[j] = x - y;
            }
        }
    }
}

void leech_fwht_init(const int32_t *octads_759x8, const uint32_t *g24_half_basis_11) {
    for (int r = 0; r < 759; ++r) {
        for (int j = 0; j < 8; ++j) {
            g_octads[r][j] = (uint8_t)octads_759x8[8 * r + j];
        }
    }
    for (int i = 0; i < 24; ++i) {
        uint16_t m = 0;
        for (int t = 0; t < 11; ++t) {
            if ((g24_half_basis_11[t] >> i) & 1u) {
                m |= (uint16_t)(1u << t);
            }
        }
        g_hmask[i] = m;
    }
    for (int u = 0; u < 2048; ++u) {
        for (int i = 0; i < 24; ++i) {
            int parity = __builtin_popcount((unsigned)(u & g_hmask[i])) & 1;
            g_bsign[u][i] = parity ? (int8_t)-1 : (int8_t)1;
        }
    }
    g_inited = 1;
}

static const int64_t MULT_COEFF[5] = {0, -4, 8, -28, 80};

/*
 * Assemble exact integer tensors for one orbit k0_num[24].
 * Returns 0 on success, negative if any (v . k0_num) is not divisible by 8!
 *
 * Output buffers:
 *   m0_I_out       : [1] int64
 *   g_I_out        : [24] int64
 *   Q_I_out        : [24*24] int64
 *   M0_vv_out      : [24*24] int64
 *   G_vv_out       : [24*24*24] int64
 *   S4_out         : [17550] int64  (symmetric 4-tensor, 0 <= a <= b <= c <= d < 24)
 *   phase_cnt_out  : [8] int64 (optional, can be NULL)
 */
int leech_fwht_assemble_int(
    const int64_t k0_num[24],
    const int64_t d0_m[8],
    const int64_t d1_m[8],
    const int64_t d2_m[8],
    const int64_t d0_p[8],
    const int64_t d1_p[8],
    const int64_t d2_p[8],
    int64_t *m0_I_out,
    int64_t g_I_out[24],
    int64_t Q_I_out[576],
    int64_t M0_vv_out[576],
    int64_t G_vv_out[13824],
    int64_t S4_out[17550],
    int64_t phase_cnt_out[8]
) {
    if (!g_inited) return -1;

    int64_t m0_I = 0;
    int64_t g_I[24];
    int64_t S2_Q[300];
    int64_t S2_M0[300];
    int64_t S3_G[2600];
    int64_t pcnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    memset(g_I, 0, sizeof(g_I));
    memset(S2_Q, 0, sizeof(S2_Q));
    memset(S2_M0, 0, sizeof(S2_M0));
    memset(S3_G, 0, sizeof(S3_G));
    memset(S4_out, 0, 17550 * sizeof(int64_t));

    /* ===================================================================== */
    /* Shape 1: (4^2, 0^22), 552 vectors (first nonzero coord == +4)         */
    /* ===================================================================== */
    for (int a = 0; a < 24; ++a) {
        int64_t ka4 = 4 * k0_num[a];
        for (int b = a + 1; b < 24; ++b) {
            for (int si = 0; si < 2; ++si) {
                int64_t sb = si ? 4 : -4;
                int64_t dot = ka4 + sb * k0_num[b];
                if (dot & 7) return -10;
                int r = (int)((dot >> 3) & 7);
                pcnt[r]++;

                m0_I += d0_p[r];
                g_I[a] += d1_p[r] * 4;
                g_I[b] += d1_p[r] * sb;

                int idx_aa = sym2_idx(a, a);
                int idx_ab = sym2_idx(a, b);
                int idx_bb = sym2_idx(b, b);
                int64_t s4b = 4 * sb;
                S2_M0[idx_aa] += d0_m[r] * 16;
                S2_M0[idx_ab] += d0_m[r] * s4b;
                S2_M0[idx_bb] += d0_m[r] * 16;

                S2_Q[idx_aa] += d2_p[r] * 16;
                S2_Q[idx_ab] += d2_p[r] * s4b;
                S2_Q[idx_bb] += d2_p[r] * 16;

                int64_t w1 = d1_m[r];
                S3_G[sym3_idx(a, a, a)] += w1 * 64;
                S3_G[sym3_idx(a, a, b)] += w1 * (16 * sb);
                S3_G[sym3_idx(a, b, b)] += w1 * 64;
                S3_G[sym3_idx(b, b, b)] += w1 * (16 * sb);

                int64_t w2 = d2_m[r];
                S4_out[sym4_idx(a, a, a, a)] += w2 * 256;
                S4_out[sym4_idx(a, a, a, b)] += w2 * (64 * sb);
                S4_out[sym4_idx(a, a, b, b)] += w2 * 256;
                S4_out[sym4_idx(a, b, b, b)] += w2 * (64 * sb);
                S4_out[sym4_idx(b, b, b, b)] += w2 * 256;
            }
        }
    }

    /* ===================================================================== */
    /* Shape 2: (2^8, 0^16), 759 octads x 64 even-sign vectors (6-bit FWHT)  */
    /* ===================================================================== */
    static const int OCT_MASK[8] = {0, 1, 2, 4, 8, 16, 32, 63};
    int64_t w1p[64], w2p[64], w0m[64], w1m[64], w2m[64];

    for (int oc = 0; oc < 759; ++oc) {
        const uint8_t *O = g_octads[oc];
        int64_t ko[8];
        for (int t = 0; t < 8; ++t) ko[t] = 2 * k0_num[O[t]];

        for (int m = 0; m < 64; ++m) {
            int64_t dot = ko[0];
            for (int t = 1; t <= 6; ++t) {
                dot += ((m >> (t - 1)) & 1) ? -ko[t] : ko[t];
            }
            dot += (__builtin_parity((unsigned)m)) ? -ko[7] : ko[7];
            if (dot & 7) return -20;
            int r = (int)((dot >> 3) & 7);
            pcnt[r]++;
            m0_I += d0_p[r];
            w1p[m] = d1_p[r];
            w2p[m] = d2_p[r];
            w0m[m] = d0_m[r];
            w1m[m] = d1_m[r];
            w2m[m] = d2_m[r];
        }

        fwht_i64(w1p, 64);
        fwht_i64(w2p, 64);
        fwht_i64(w0m, 64);
        fwht_i64(w1m, 64);
        fwht_i64(w2m, 64);

        /* O[0] < O[1] < ... < O[7], so t0 <= t1 <= t2 <= t3 => i0 <= i1 <= i2 <= i3! */
        for (int t0 = 0; t0 < 8; ++t0) {
            int i0 = O[t0];
            int m0 = OCT_MASK[t0];
            g_I[i0] += 2 * w1p[m0];
            for (int t1 = t0; t1 < 8; ++t1) {
                int i1 = O[t1];
                int m01 = m0 ^ OCT_MASK[t1];
                int idx2 = sym2_idx(i0, i1);
                S2_M0[idx2] += 4 * w0m[m01];
                S2_Q[idx2] += 4 * w2p[m01];
                for (int t2 = t1; t2 < 8; ++t2) {
                    int i2 = O[t2];
                    int m012 = m01 ^ OCT_MASK[t2];
                    S3_G[sym3_idx(i0, i1, i2)] += 8 * w1m[m012];
                    for (int t3 = t2; t3 < 8; ++t3) {
                        int i3 = O[t3];
                        int m0123 = m012 ^ OCT_MASK[t3];
                        S4_out[sym4_idx(i0, i1, i2, i3)] += 16 * w2m[m0123];
                    }
                }
            }
        }
    }

    /* ===================================================================== */
    /* Shape 3: (3^1, 1^23), 2048 half-Golay codewords x 24 pos (11-bit FWHT)*/
    /* ===================================================================== */
    /* Allocate on heap/static: 25 * 2048 * 8 bytes = 409 KB per tensor (tiny!) */
    static int64_t A1p_tot[2048], A1p_p[24][2048];
    static int64_t A2p_tot[2048], A2p_p[24][2048];
    static int64_t A0m_tot[2048], A0m_p[24][2048];
    static int64_t A1m_tot[2048], A1m_p[24][2048];
    static int64_t A2m_tot[2048], A2m_p[24][2048];

    for (int u = 0; u < 2048; ++u) {
        const int8_t *bu = g_bsign[u];
        int64_t base_dot = 0;
        for (int i = 0; i < 24; ++i) base_dot += (int64_t)bu[i] * k0_num[i];

        int64_t s1p = 0, s2p = 0, s0m = 0, s1m = 0, s2m = 0;
        for (int p = 0; p < 24; ++p) {
            int64_t dot = base_dot - 4 * (int64_t)bu[p] * k0_num[p];
            if (dot & 7) return -30;
            int r = (int)((dot >> 3) & 7);
            pcnt[r]++;
            m0_I += d0_p[r];

            int64_t v1p = d1_p[r]; s1p += v1p; A1p_p[p][u] = v1p;
            int64_t v2p = d2_p[r]; s2p += v2p; A2p_p[p][u] = v2p;
            int64_t v0m = d0_m[r]; s0m += v0m; A0m_p[p][u] = v0m;
            int64_t v1m = d1_m[r]; s1m += v1m; A1m_p[p][u] = v1m;
            int64_t v2m = d2_m[r]; s2m += v2m; A2m_p[p][u] = v2m;
        }
        A1p_tot[u] = s1p;
        A2p_tot[u] = s2p;
        A0m_tot[u] = s0m;
        A1m_tot[u] = s1m;
        A2m_tot[u] = s2m;
    }

    fwht_i64(A1p_tot, 2048);
    fwht_i64(A2p_tot, 2048);
    fwht_i64(A0m_tot, 2048);
    fwht_i64(A1m_tot, 2048);
    fwht_i64(A2m_tot, 2048);
    for (int p = 0; p < 24; ++p) {
        fwht_i64(A1p_p[p], 2048);
        fwht_i64(A2p_p[p], 2048);
        fwht_i64(A0m_p[p], 2048);
        fwht_i64(A1m_p[p], 2048);
        fwht_i64(A2m_p[p], 2048);
    }

    /* Degree 1: g_I */
    for (int i = 0; i < 24; ++i) {
        uint16_t mi = g_hmask[i];
        g_I[i] += A1p_tot[mi] - 4 * A1p_p[i][mi];
    }

    /* Degree 2: S2_M0 and S2_Q */
    for (int i = 0; i < 24; ++i) {
        uint16_t mi = g_hmask[i];
        int idx_ii = sym2_idx(i, i);
        S2_M0[idx_ii] += A0m_tot[0] + 8 * A0m_p[i][0];
        S2_Q[idx_ii]  += A2p_tot[0] + 8 * A2p_p[i][0];
        for (int j = i + 1; j < 24; ++j) {
            uint16_t mij = mi ^ g_hmask[j];
            int idx_ij = sym2_idx(i, j);
            S2_M0[idx_ij] += A0m_tot[mij] - 4 * A0m_p[i][mij] - 4 * A0m_p[j][mij];
            S2_Q[idx_ij]  += A2p_tot[mij] - 4 * A2p_p[i][mij] - 4 * A2p_p[j][mij];
        }
    }

    /* Degree 3: S3_G */
    for (int i = 0; i < 24; ++i) {
        uint16_t mi = g_hmask[i];
        for (int j = i; j < 24; ++j) {
            uint16_t mij = mi ^ g_hmask[j];
            for (int k = j; k < 24; ++k) {
                uint16_t m = mij ^ g_hmask[k];
                int64_t val = A1m_tot[m];
                if (i == j && j == k) {
                    val += MULT_COEFF[3] * A1m_p[i][m];
                } else if (i == j) {
                    val += MULT_COEFF[2] * A1m_p[i][m] + MULT_COEFF[1] * A1m_p[k][m];
                } else if (j == k) {
                    val += MULT_COEFF[1] * A1m_p[i][m] + MULT_COEFF[2] * A1m_p[j][m];
                } else {
                    val += MULT_COEFF[1] * (A1m_p[i][m] + A1m_p[j][m] + A1m_p[k][m]);
                }
                S3_G[sym3_idx(i, j, k)] += val;
            }
        }
    }

    /* Degree 4: S4_out (17,550 canonical entries 0 <= i <= j <= k <= l < 24) */
    for (int i = 0; i < 24; ++i) {
        uint16_t mi = g_hmask[i];
        for (int j = i; j < 24; ++j) {
            uint16_t mij = mi ^ g_hmask[j];
            for (int k = j; k < 24; ++k) {
                uint16_t mijk = mij ^ g_hmask[k];
                for (int l = k; l < 24; ++l) {
                    uint16_t m = mijk ^ g_hmask[l];
                    int64_t val = A2m_tot[m];
                    /* Partition of (i <= j <= k <= l) into distinct values & multiplicities */
                    int p0 = i, c0 = 1;
                    int p1 = -1, c1 = 0;
                    int p2 = -1, c2 = 0;
                    int p3 = -1, c3 = 0;
                    if (j == p0) { c0++; } else { p1 = j; c1 = 1; }
                    if (k == p0) { c0++; } else if (k == p1) { c1++; } else if (p1 < 0) { p1 = k; c1 = 1; } else { p2 = k; c2 = 1; }
                    if (l == p0) { c0++; } else if (l == p1) { c1++; } else if (l == p2) { c2++; } else if (p1 < 0) { p1 = l; c1 = 1; } else if (p2 < 0) { p2 = l; c2 = 1; } else { p3 = l; c3 = 1; }

                    val += MULT_COEFF[c0] * A2m_p[p0][m];
                    if (p1 >= 0) val += MULT_COEFF[c1] * A2m_p[p1][m];
                    if (p2 >= 0) val += MULT_COEFF[c2] * A2m_p[p2][m];
                    if (p3 >= 0) val += MULT_COEFF[c3] * A2m_p[p3][m];

                    S4_out[sym4_idx(i, j, k, l)] += val;
                }
            }
        }
    }

    /* Expand symmetric tables into dense 24x24 and 24x24x24 outputs */
    *m0_I_out = m0_I;
    memcpy(g_I_out, g_I, sizeof(g_I));
    for (int i = 0; i < 24; ++i) {
        for (int j = i; j < 24; ++j) {
            int idx2 = sym2_idx(i, j);
            M0_vv_out[24 * i + j] = S2_M0[idx2];
            M0_vv_out[24 * j + i] = S2_M0[idx2];
            Q_I_out[24 * i + j]   = S2_Q[idx2];
            Q_I_out[24 * j + i]   = S2_Q[idx2];
        }
    }
    for (int a = 0; a < 24; ++a) {
        for (int i = 0; i < 24; ++i) {
            for (int j = i; j < 24; ++j) {
                /* sort (a, i, j) */
                int x = a, y = i, z = j;
                if (x > y) { int t = x; x = y; y = t; }
                if (y > z) { int t = y; y = z; z = t; }
                if (x > y) { int t = x; x = y; y = t; }
                int64_t v = S3_G[sym3_idx(x, y, z)];
                G_vv_out[(a * 24 + i) * 24 + j] = v;
                G_vv_out[(a * 24 + j) * 24 + i] = v;
            }
        }
    }
    if (phase_cnt_out) {
        memcpy(phase_cnt_out, pcnt, sizeof(pcnt));
    }
    return 0;
}

/*
 * Fast expand S4[17550] -> Z_vv_576[576 * 576] float64 (scaled by `scale_vv`)
 * minus `scale_I * (Q_I kron I_24)` in < 0.1 ms!
 */
void expand_Z576_double(
    const int64_t S4[17550],
    const int64_t Q_I[576],
    double scale_vv,
    double scale_I,
    double *Z_out_576x576
) {
    /* Pre-index 576 pairs (a,i) -> row = 24*a + i */
    for (int a = 0; a < 24; ++a) {
        for (int i = 0; i < 24; ++i) {
            int r = 24 * a + i;
            double *Zrow = Z_out_576x576 + (size_t)r * 576;
            for (int b = 0; b < 24; ++b) {
                int x0 = a < b ? a : b;
                int x1 = a < b ? b : a;
                double qab = scale_I * (double)Q_I[24 * a + b];
                int cbase = 24 * b;
                for (int j = 0; j < 24; ++j) {
                    /* sort (x0, x1, i, j) */
                    int y0 = i < j ? i : j;
                    int y1 = i < j ? j : i;
                    int p0 = x0 < y0 ? x0 : y0;
                    int q0 = x0 < y0 ? y0 : x0;
                    int p1 = x1 < y1 ? x1 : y1;
                    int q1 = x1 < y1 ? y1 : x1;
                    int m0 = q0 < p1 ? q0 : p1;
                    int m1 = q0 < p1 ? p1 : q0;
                    double v = scale_vv * (double)S4[sym4_idx(p0, m0, m1, q1)];
                    if (i == j) v -= qab;
                    Zrow[cbase + j] = v;
                }
            }
        }
    }
}
