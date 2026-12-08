/*
 * Ultra-fast 100% Exact 2^24 = 16,777,216-Point Affine F_2^24 Fiber BFS &
 * Schreier Stabilizer Extractor for Lambda_24 / 2^k Lambda_24 (T_2, T_4, T_8, ...).
 *
 * Every transition w -> delta_g ^ (w * A_g mod 2) uses 3x256 byte-LUT XORs (~1 ns/step),
 * partitioning ALL 16,777,216 fiber points into exact orbits in ~0.2-0.8 seconds with
 * exact integer checksum == 2^24, plus verified mod-M Schreier stabilizer generators!
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N_PTS (1u << 24)
#define N_WORDS (N_PTS >> 6)

static uint64_t *g_vis = NULL;
static uint32_t *g_queue = NULL;
static uint32_t *g_parent = NULL;
static uint8_t  *g_edge = NULL;

static int ensure_buffers(int want_schreier) {
    if (!g_vis) {
        g_vis = (uint64_t *)malloc(N_WORDS * sizeof(uint64_t));
        if (!g_vis) return -1;
    }
    if (!g_queue) {
        g_queue = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));
        if (!g_queue) return -2;
    }
    if (want_schreier) {
        if (!g_parent) {
            g_parent = (uint32_t *)malloc(N_PTS * sizeof(uint32_t));
            if (!g_parent) return -3;
        }
        if (!g_edge) {
            g_edge = (uint8_t *)malloc(N_PTS * sizeof(uint8_t));
            if (!g_edge) return -4;
        }
    }
    return 0;
}

static inline void matmul_mod(const uint8_t *A, const uint8_t *B, uint8_t *C, uint8_t mask) {
    for (int i = 0; i < 24; ++i) {
        const uint8_t *Ai = A + 24 * i;
        uint8_t *Ci = C + 24 * i;
        for (int j = 0; j < 24; ++j) {
            uint32_t acc = 0;
            for (int k = 0; k < 24; ++k) {
                acc += (uint32_t)Ai[k] * (uint32_t)B[24 * k + j];
            }
            Ci[j] = (uint8_t)(acc & mask);
        }
    }
}

static inline void mat_ident(uint8_t *M) {
    memset(M, 0, 576);
    for (int i = 0; i < 24; ++i) M[24 * i + i] = 1;
}

static inline int mat_is_ident(const uint8_t *M) {
    for (int i = 0; i < 24; ++i) {
        for (int j = 0; j < 24; ++j) {
            if (M[24 * i + j] != (i == j ? 1 : 0)) return 0;
        }
    }
    return 1;
}

static int verify_fixes_vec(const uint8_t x[24], const uint8_t *M, uint8_t fix_mask) {
    for (int j = 0; j < 24; ++j) {
        uint32_t acc = 0;
        for (int i = 0; i < 24; ++i) {
            acc += (uint32_t)x[i] * (uint32_t)M[24 * i + j];
        }
        if ((acc & fix_mask) != (x[j] & fix_mask)) return 0;
    }
    return 1;
}

/* Reconstruct T_u (forward path from root to u) and T_u_inv (reverse path from u to root). */
static void trace_path_forward(
    uint32_t root, uint32_t u,
    const uint8_t *gen_mats, uint8_t mask,
    uint8_t *T_out
) {
    uint8_t path[4096];
    int plen = 0;
    uint32_t cur = u;
    while (cur != root && plen < 4096) {
        path[plen++] = g_edge[cur];
        cur = g_parent[cur];
    }
    uint8_t tmp[576];
    mat_ident(T_out);
    for (int i = plen - 1; i >= 0; --i) {
        const uint8_t *Ag = gen_mats + 576 * (int)path[i];
        matmul_mod(T_out, Ag, tmp, mask);
        memcpy(T_out, tmp, 576);
    }
}

static void trace_path_inverse(
    uint32_t root, uint32_t v,
    const uint8_t *gen_mats, const int *inv_idx, uint8_t mask,
    uint8_t *Tinv_out
) {
    uint8_t tmp[576];
    mat_ident(Tinv_out);
    uint32_t cur = v;
    int steps = 0;
    while (cur != root && steps < 4096) {
        int gi = inv_idx[(int)g_edge[cur]];
        const uint8_t *Agi = gen_mats + 576 * gi;
        matmul_mod(Tinv_out, Agi, tmp, mask);
        memcpy(Tinv_out, tmp, 576);
        cur = g_parent[cur];
        steps++;
    }
}

/*
 * Exhaustive 2^24-point affine F_2^24 BFS.
 *
 * Returns number of orbits (>= 1) on success, or negative error code on failure.
 * Exact checksum sum(orb_sizes) == 16,777,216 is asserted internally!
 */
int bfs_affine_f24(
    int n_gens,
    const uint32_t *lut,        /* [n_gens * 3 * 256] */
    const uint32_t *deltas,     /* [n_gens] */
    int want_schreier,
    int mod_M,                  /* power of 2, e.g. 8 or 16 */
    int mod_fix,                /* power of 2, e.g. 2, 4, or 8 */
    const uint8_t y_parent[24], /* parent vector mod M */
    int shift_scale,            /* 1 for T_2, 2 for T_2->T_4, 4 for T_4->T_8 */
    const uint8_t *gen_mats,    /* [n_gens * 576] mod M */
    const int *inv_idx,         /* [n_gens] */
    int max_orbs,
    int max_schreier,           /* max Schreier gens per orbit (e.g. 24) */
    uint32_t *orb_reps_out,     /* [max_orbs] */
    uint32_t *orb_sizes_out,    /* [max_orbs] */
    uint8_t *schreier_out,      /* [max_orbs * max_schreier * 576] */
    int *schreier_cnt_out       /* [max_orbs] */
) {
    int rc = ensure_buffers(want_schreier);
    if (rc != 0) return rc;

    memset(g_vis, 0, N_WORDS * sizeof(uint64_t));

    uint8_t mask = (uint8_t)(mod_M - 1);
    uint8_t fix_mask = (uint8_t)(mod_fix - 1);
    int n_orbs = 0;
    uint64_t total_vis = 0;
    uint32_t scan_word = 0;

    while (1) {
        /* Find next unvisited bit */
        while (scan_word < N_WORDS && g_vis[scan_word] == ~0ULL) scan_word++;
        if (scan_word >= N_WORDS) break;
        uint64_t invw = ~g_vis[scan_word];
        int bit = __builtin_ctzll(invw);
        uint32_t start = (scan_word << 6) | (uint32_t)bit;

        if (n_orbs >= max_orbs) return -10;

        /* Mark start visited */
        g_vis[scan_word] |= (1ULL << bit);
        g_queue[0] = start;
        if (want_schreier) {
            g_parent[start] = start;
            g_edge[start] = 0;
        }
        uint32_t head = 0, tail = 1;

        if (want_schreier) {
            while (head < tail) {
                uint32_t u = g_queue[head++];
                uint32_t b0 = u & 0xFFu;
                uint32_t b1 = (u >> 8) & 0xFFu;
                uint32_t b2 = (u >> 16) & 0xFFu;
                for (int g = 0; g < n_gens; ++g) {
                    const uint32_t *lg = lut + (size_t)g * 768u;
                    uint32_t v = deltas[g] ^ lg[b0] ^ lg[256u + b1] ^ lg[512u + b2];
                    uint32_t vw = v >> 6;
                    uint64_t vm = 1ULL << (v & 63u);
                    if (!(g_vis[vw] & vm)) {
                        g_vis[vw] |= vm;
                        g_parent[v] = u;
                        g_edge[v] = (uint8_t)g;
                        g_queue[tail++] = v;
                    }
                }
            }
        } else {
            while (head < tail) {
                uint32_t u = g_queue[head++];
                uint32_t b0 = u & 0xFFu;
                uint32_t b1 = (u >> 8) & 0xFFu;
                uint32_t b2 = (u >> 16) & 0xFFu;
                for (int g = 0; g < n_gens; ++g) {
                    const uint32_t *lg = lut + (size_t)g * 768u;
                    uint32_t v = deltas[g] ^ lg[b0] ^ lg[256u + b1] ^ lg[512u + b2];
                    uint32_t vw = v >> 6;
                    uint64_t vm = 1ULL << (v & 63u);
                    if (!(g_vis[vw] & vm)) {
                        g_vis[vw] |= vm;
                        g_queue[tail++] = v;
                    }
                }
            }
        }

        orb_reps_out[n_orbs] = start;
        orb_sizes_out[n_orbs] = tail;
        total_vis += (uint64_t)tail;

        /* Extract verified Schreier stabilizer generators for this orbit */
        if (want_schreier && max_schreier > 0) {
            uint8_t x_start[24];
            for (int j = 0; j < 24; ++j) {
                x_start[j] = (uint8_t)((y_parent[j] + shift_scale * ((start >> j) & 1u)) & mask);
            }
            uint8_t *out_base = schreier_out + (size_t)n_orbs * (size_t)max_schreier * 576u;
            int found = 0;

            uint8_t Tu[576], Tvi[576], tmp[576], S[576];
            uint64_t rng_st = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)start * 0xbf58476d1ce4e5b9ULL) ^ (uint64_t)n_orbs;

            /* First probe direct generators at root (handles fixed points immediately!), then random nodes in orbit */
            int max_probes = 640;
            for (int pr = 0; pr < max_probes && found < max_schreier; ++pr) {
                uint32_t u;
                int g;
                if (pr < n_gens) {
                    u = start;
                    g = pr;
                } else {
                    /* SplitMix64 deterministic PRNG */
                    rng_st += 0x9e3779b97f4a7c15ULL;
                    uint64_t z = rng_st;
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    z = z ^ (z >> 31);
                    u = g_queue[(uint32_t)(z % (uint64_t)tail)];
                    g = (int)((z >> 32) % (uint64_t)n_gens);
                }
                const uint32_t *lg = lut + (size_t)g * 768u;
                uint32_t v = deltas[g] ^ lg[u & 0xFFu] ^ lg[256u + ((u >> 8) & 0xFFu)] ^ lg[512u + ((u >> 16) & 0xFFu)];

                /* Skip trivial tree edge and its immediate reverse */
                if (v != start && g_parent[v] == u && g_edge[v] == (uint8_t)g) continue;
                if (u != start && g_parent[u] == v && g_edge[u] == (uint8_t)inv_idx[g]) continue;

                trace_path_forward(start, u, gen_mats, mask, Tu);
                trace_path_inverse(start, v, gen_mats, inv_idx, mask, Tvi);
                matmul_mod(Tu, gen_mats + 576 * g, tmp, mask);
                matmul_mod(tmp, Tvi, S, mask);

                if (mat_is_ident(S)) continue;
                if (!verify_fixes_vec(x_start, S, fix_mask)) return -99;

                /* Dedup against already-collected Schreier generators */
                int dup = 0;
                for (int k = 0; k < found; ++k) {
                    if (memcmp(out_base + (size_t)k * 576u, S, 576) == 0) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) {
                    memcpy(out_base + (size_t)found * 576u, S, 576);
                    found++;
                }
            }
            schreier_cnt_out[n_orbs] = found;
        }

        n_orbs++;
    }

    if (total_vis != (uint64_t)N_PTS) return -88;
    return n_orbs;
}
