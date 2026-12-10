/*
 * dump_dag_state.c — Hardware-Directed-Rounding C State Dumper for DAG Inductive Tail Base Case.
 *
 * Splits the linear positive Leech Voronoi face recursion into:
 *   - mode "deep"    : term_P = 0, keep b_S -> dumps certified [U_deep_lo, U_deep_hi] at n = N_0
 *   - mode "shallow" : b_S = 0, keep term_P -> dumps certified U_sh_hi at n = N_0 (FE_UPWARD only)
 *
 * Compiles with:
 *   cc -O2 -frounding-math -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
 *      -o dump_dag_state dump_dag_state.c -lm
 */

#pragma STDC FENV_ACCESS ON

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DAG_MAGIC   0x34434652u /* "4CFR" */
#define STATE_MAGIC 0x34435354u /* "4CST" */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t M;
    uint32_t E;
    uint32_t top_idx;
    uint32_t idx_a1a1;
    uint32_t idx_a2;
    uint32_t reserved;
} DagHeader;

typedef struct {
    uint32_t magic;
    uint32_t mode; /* 1 = deep (lo+hi), 2 = shallow (hi only) */
    uint32_t N0;
    uint32_t M;
    uint32_t top_idx;
    uint32_t idx_a2;
    double snap_n100k_top_lo;
    double snap_n100k_top_hi;
    double snap_n100k_a2_lo;
    double snap_n100k_a2_hi;
} StateHeader;

static inline void compiler_barrier(void) {
    __asm__ volatile("" ::: "memory");
}

static void set_round_checked(int mode) {
    compiler_barrier();
    if (fesetround(mode) != 0) {
        fprintf(stderr, "FATAL: fesetround(%d) failed!\n", mode);
        exit(2);
    }
    compiler_barrier();
    if (fegetround() != mode) {
        fprintf(stderr, "FATAL: fegetround() mismatch!\n");
        exit(2);
    }
    compiler_barrier();
}

__attribute__((noinline)) static double div_vol(double a, double b) { volatile double va = a, vb = b; return va / vb; }
__attribute__((noinline)) static double add_vol(double a, double b) { volatile double va = a, vb = b; return va + vb; }
__attribute__((noinline)) static double sub_vol(double a, double b) { volatile double va = a, vb = b; return va - vb; }
__attribute__((noinline)) static double mul_vol(double a, double b) { volatile double va = a, vb = b; return va * vb; }

__attribute__((noinline))
static void verify_fenv_liveness(void) {
    set_round_checked(FE_DOWNWARD);
    double d_third = div_vol(1.0, 3.0);
    double d_add = add_vol(1.0, 1e-17);
    double d_sub = sub_vol(1.0, 1e-17);
    double d_subn = mul_vol(DBL_TRUE_MIN, 0.5);
    set_round_checked(FE_UPWARD);
    double u_third = div_vol(1.0, 3.0);
    double u_add = add_vol(1.0, 1e-17);
    double u_sub = sub_vol(1.0, 1e-17);
    double u_subn = mul_vol(DBL_TRUE_MIN, 0.5);
    set_round_checked(FE_TONEAREST);

    if (!(u_third > d_third) || nextafter(d_third, INFINITY) != u_third) {
        fprintf(stderr, "FATAL: FENV liveness failed on 1/3!\n");
        exit(3);
    }
    if (d_add != 1.0 || u_add != nextafter(1.0, INFINITY)) {
        fprintf(stderr, "FATAL: FENV addition liveness failed on 1 + 1e-17!\n");
        exit(3);
    }
    if (d_sub != nextafter(1.0, 0.0) || u_sub != 1.0) {
        fprintf(stderr, "FATAL: FENV subtraction liveness failed on 1 - 1e-17!\n");
        exit(3);
    }
    if (d_subn != 0.0 || u_subn != DBL_TRUE_MIN) {
        fprintf(stderr, "FATAL: FTZ=0 check failed!\n");
        exit(3);
    }
}

static void read_exact(FILE *fp, void *buf, size_t nbytes) {
    if (fread(buf, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "FATAL: truncated DAG file!\n");
        exit(4);
    }
}

static void write_exact(FILE *fp, const void *buf, size_t elem_size, size_t count) {
    if (fwrite(buf, elem_size, count, fp) != count) {
        fprintf(stderr, "FATAL: short fwrite writing state file!\n");
        exit(4);
    }
}

__attribute__((noinline))
static void sweep_step(
    uint32_t n,
    uint32_t M,
    const int32_t * __restrict d,
    const double * __restrict s_arr,
    const double * __restrict half_s_arr,
    const double * __restrict term_arr,
    const double * __restrict b_arr,
    const uint32_t * __restrict row_ptr,
    const uint32_t * __restrict edge_col,
    const double * __restrict c_arr,
    double * __restrict U
) {
    const double dn = (double)n;
    const double two_n = 2.0 * dn;

    if (n == 0u) {
        for (uint32_t i = 0; i < M; ++i) {
            int32_t di = d[i];
            if (di == 0) {
                U[i] = term_arr[i];
            } else {
                double acc = b_arr[i];
                uint32_t st = row_ptr[i];
                uint32_t en = row_ptr[i + 1u];
                for (uint32_t k = st; k < en; ++k) {
                    acc = acc + c_arr[k] * U[edge_col[k]];
                }
                U[i] = acc / (double)di;
            }
        }
    } else {
        for (uint32_t i = 0; i < M; ++i) {
            int32_t di = d[i];
            if (di == 0) {
                U[i] = U[i] * half_s_arr[i];
            } else {
                double acc = b_arr[i];
                double prev_term = (dn * s_arr[i]) * U[i];
                acc = acc + prev_term;
                uint32_t st = row_ptr[i];
                uint32_t en = row_ptr[i + 1u];
                for (uint32_t k = st; k < en; ++k) {
                    acc = acc + c_arr[k] * U[edge_col[k]];
                }
                double denom = (double)di + two_n;
                U[i] = acc / denom;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <dag.bin> <N_0> <deep|shallow> <out_state.bin>\n", argv[0]);
        return 1;
    }
    const char *dag_path = argv[1];
    uint32_t N0 = (uint32_t)strtoul(argv[2], NULL, 10);
    const char *mode_str = argv[3];
    const char *out_path = argv[4];

    uint32_t mode = 0;
    if (strcmp(mode_str, "deep") == 0) mode = 1u;
    else if (strcmp(mode_str, "shallow") == 0) mode = 2u;
    else {
        fprintf(stderr, "FATAL: mode must be 'deep' or 'shallow'\n");
        return 1;
    }

    verify_fenv_liveness();

    FILE *fp = fopen(dag_path, "rb");
    if (!fp) { perror("fopen dag"); return 4; }
    DagHeader hdr;
    read_exact(fp, &hdr, sizeof(hdr));
    if (hdr.magic != DAG_MAGIC || hdr.version != 1u) {
        fprintf(stderr, "FATAL: bad DAG magic\n");
        return 4;
    }
    if (hdr.M == 0u || hdr.top_idx >= hdr.M || hdr.idx_a1a1 >= hdr.M || hdr.idx_a2 >= hdr.M) {
        fprintf(stderr, "FATAL: invalid DAG header indices (M=%u, top=%u, a1a1=%u, a2=%u)\n",
                hdr.M, hdr.top_idx, hdr.idx_a1a1, hdr.idx_a2);
        return 4;
    }
    uint32_t M = hdr.M, E = hdr.E;
    int32_t *d = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    double *s_lo = (double *)malloc((size_t)M * sizeof(double));
    double *s_hi = (double *)malloc((size_t)M * sizeof(double));
    double *half_s_lo = (double *)malloc((size_t)M * sizeof(double));
    double *half_s_hi = (double *)malloc((size_t)M * sizeof(double));
    double *term_lo = (double *)malloc((size_t)M * sizeof(double));
    double *term_hi = (double *)malloc((size_t)M * sizeof(double));
    double *b_lo = (double *)malloc((size_t)M * sizeof(double));
    double *b_hi = (double *)malloc((size_t)M * sizeof(double));
    uint32_t *row_ptr = (uint32_t *)malloc(((size_t)M + 1u) * sizeof(uint32_t));
    uint32_t *edge_col = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    double *c_lo = (double *)malloc((size_t)E * sizeof(double));
    double *c_hi = (double *)malloc((size_t)E * sizeof(double));

    if (!d || !s_lo || !s_hi || !half_s_lo || !half_s_hi ||
        !term_lo || !term_hi || !b_lo || !b_hi ||
        !row_ptr || !edge_col || !c_lo || !c_hi) {
        fprintf(stderr, "FATAL: malloc failed loading DAG\n");
        return 4;
    }

    read_exact(fp, d, (size_t)M * sizeof(int32_t));
    read_exact(fp, s_lo, (size_t)M * sizeof(double));
    read_exact(fp, s_hi, (size_t)M * sizeof(double));
    read_exact(fp, half_s_lo, (size_t)M * sizeof(double));
    read_exact(fp, half_s_hi, (size_t)M * sizeof(double));
    read_exact(fp, term_lo, (size_t)M * sizeof(double));
    read_exact(fp, term_hi, (size_t)M * sizeof(double));
    read_exact(fp, b_lo, (size_t)M * sizeof(double));
    read_exact(fp, b_hi, (size_t)M * sizeof(double));
    read_exact(fp, row_ptr, ((size_t)M + 1u) * sizeof(uint32_t));
    read_exact(fp, edge_col, (size_t)E * sizeof(uint32_t));
    read_exact(fp, c_lo, (size_t)E * sizeof(double));
    read_exact(fp, c_hi, (size_t)E * sizeof(double));
    fclose(fp);

    /* Validate DAG invariants: CSR monotonicity, topological order e < i, nonnegativity, lo <= hi, finite */
    if (row_ptr[0] != 0u || row_ptr[M] != E) {
        fprintf(stderr, "FATAL: invalid CSR row_ptr (row_ptr[0]=%u, row_ptr[M]=%u, E=%u)\n",
                row_ptr[0], row_ptr[M], E);
        return 4;
    }
    for (uint32_t i = 0; i < M; ++i) {
        if (d[i] < 0) {
            fprintf(stderr, "FATAL: negative node dimension d[%u]=%d\n", i, d[i]);
            return 4;
        }
        if (!(s_lo[i] >= 0.0 && s_lo[i] <= s_hi[i] && isfinite(s_hi[i])) ||
            !(half_s_lo[i] >= 0.0 && half_s_lo[i] <= half_s_hi[i] && isfinite(half_s_hi[i])) ||
            !(term_lo[i] >= 0.0 && term_lo[i] <= term_hi[i] && isfinite(term_hi[i])) ||
            !(b_lo[i] >= 0.0 && b_lo[i] <= b_hi[i] && isfinite(b_hi[i]))) {
            fprintf(stderr, "FATAL: invalid node interval at i=%u\n", i);
            return 4;
        }
        uint32_t st = row_ptr[i];
        uint32_t en = row_ptr[i + 1u];
        if (en < st || en > E) {
            fprintf(stderr, "FATAL: invalid CSR bounds at i=%u (st=%u, en=%u, E=%u)\n", i, st, en, E);
            return 4;
        }
        for (uint32_t k = st; k < en; ++k) {
            if (edge_col[k] >= i) {
                fprintf(stderr, "FATAL: non-topological edge %u -> %u\n", edge_col[k], i);
                return 4;
            }
            if (!(c_lo[k] >= 0.0 && c_lo[k] <= c_hi[k] && isfinite(c_hi[k]))) {
                fprintf(stderr, "FATAL: invalid edge interval at k=%u\n", k);
                return 4;
            }
        }
    }

    /* Zero the excluded inhomogeneous source for exact linearity split */
    if (mode == 1u) {
        memset(term_lo, 0, (size_t)M * sizeof(double));
        memset(term_hi, 0, (size_t)M * sizeof(double));
    } else {
        memset(b_lo, 0, (size_t)M * sizeof(double));
        memset(b_hi, 0, (size_t)M * sizeof(double));
    }

    double *U_lo = (double *)calloc((size_t)M, sizeof(double));
    double *U_hi = (double *)calloc((size_t)M, sizeof(double));
    if (!U_lo || !U_hi) {
        fprintf(stderr, "FATAL: calloc U failed\n");
        return 4;
    }

    StateHeader shdr;
    memset(&shdr, 0, sizeof(shdr));
    shdr.magic = STATE_MAGIC;
    shdr.mode = mode;
    shdr.N0 = N0;
    shdr.M = M;
    shdr.top_idx = hdr.top_idx;
    shdr.idx_a2 = hdr.idx_a2;

    for (uint32_t n = 0; n <= N0; ++n) {
        if (mode == 1u) {
            set_round_checked(FE_DOWNWARD);
            sweep_step(n, M, d, s_lo, half_s_lo, term_lo, b_lo, row_ptr, edge_col, c_lo, U_lo);
        }
        set_round_checked(FE_UPWARD);
        sweep_step(n, M, d, s_hi, half_s_hi, term_hi, b_hi, row_ptr, edge_col, c_hi, U_hi);

        if (n == 100000u) {
            shdr.snap_n100k_top_lo = U_lo[hdr.top_idx];
            shdr.snap_n100k_top_hi = U_hi[hdr.top_idx];
            shdr.snap_n100k_a2_lo = U_lo[hdr.idx_a2];
            shdr.snap_n100k_a2_hi = U_hi[hdr.idx_a2];
        }
    }
    set_round_checked(FE_TONEAREST);

    /* Validate finiteness and enclosure invariant on all M states */
    for (uint32_t i = 0; i < M; ++i) {
        if (!(isfinite(U_hi[i]) && U_hi[i] >= 0.0)) {
            fprintf(stderr, "FATAL: invalid U_hi[%u]=%.17e at N0=%u\n", i, U_hi[i], N0);
            return 5;
        }
        if (mode == 1u && !(isfinite(U_lo[i]) && U_lo[i] >= 0.0 && U_lo[i] <= U_hi[i])) {
            fprintf(stderr, "FATAL: invalid U_lo/hi[%u]=[%.17e, %.17e] at N0=%u\n", i, U_lo[i], U_hi[i], N0);
            return 5;
        }
    }

    FILE *out = fopen(out_path, "wb");
    if (!out) { perror("fopen out"); return 4; }
    write_exact(out, &shdr, sizeof(shdr), 1u);
    if (mode == 1u) {
        write_exact(out, U_lo, sizeof(double), (size_t)M);
    }
    write_exact(out, U_hi, sizeof(double), (size_t)M);
    if (fclose(out) != 0) {
        perror("fclose out");
        return 4;
    }

    printf("{\"mode\":\"%s\",\"N0\":%u,\"top_lo\":%.17e,\"top_hi\":%.17e,\"a2_lo\":%.17e,\"a2_hi\":%.17e,"
           "\"n100k_top_lo\":%.17e,\"n100k_top_hi\":%.17e}\n",
           mode_str, N0, U_lo[hdr.top_idx], U_hi[hdr.top_idx], U_lo[hdr.idx_a2], U_hi[hdr.idx_a2],
           shdr.snap_n100k_top_lo, shdr.snap_n100k_top_hi);

    free(d); free(s_lo); free(s_hi); free(half_s_lo); free(half_s_hi);
    free(term_lo); free(term_hi); free(b_lo); free(b_hi);
    free(row_ptr); free(edge_col); free(c_lo); free(c_hi);
    free(U_lo); free(U_hi);
    return 0;
}
