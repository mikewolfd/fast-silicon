/*
 * face_rec_iv.c — Subtraction-Free Hardware-Directed-Rounding Interval Engine
 * for the Leech Lattice (Lambda_24) 24,334-Node / 274,846-Edge Voronoi Face Recursion.
 *
 * Compiles with:
 *   cc -O2 -frounding-math -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
 *      -o face_rec_iv face_rec_iv.c -lm
 *
 * Mathematical Soundness Guarantee:
 *   Let U_tilde_S(n) := 2^{-n} U_S(n) > 0.
 *   For d_S == 0 (shallow holes):
 *     U_tilde_S(0) = term_S,
 *     U_tilde_S(n) = (s_S / 2) * U_tilde_S(n - 1).
 *   For d_S > 0 (proper Voronoi faces):
 *     U_tilde_S(0) = (b_S + sum_E c_{SE} U_tilde_E(0)) / d_S,
 *     U_tilde_S(n) = (b_S + n * s_S * U_tilde_S(n - 1) + sum_E c_{SE} U_tilde_E(n)) / (d_S + 2n).
 *
 *   Every coefficient and state is strictly nonnegative, every operation is monotonically
 *   nondecreasing in its operands (+, *, / by exact positive integer d_S + 2n < 2^53),
 *   and every edge satisfies e < i (topological order).
 *   Therefore:
 *     - Running all operations under hardware FE_DOWNWARD on U_lo guarantees U_lo[i] <= U_tilde_i(n).
 *     - Running all operations under hardware FE_UPWARD   on U_hi guarantees U_hi[i] >= U_tilde_i(n).
 *
 *   Compiler barrier discipline:
 *     - `#pragma STDC FENV_ACCESS ON` + `-frounding-math -fno-fast-math -ffp-contract=off`
 *     - Separate `__attribute__((noinline))` functions for downward, upward, and certification steps
 *     - Memory/compiler barrier `__asm__ volatile("" ::: "memory")` around every `fesetround()`
 *     - Runtime ARM64 FENV liveness & non-FTZ self-test (fails closed on any anomaly)
 *     - Post-compile `objdump -d` verification of 0 FMA instructions (`fmadd/fmsub/fnmadd/fnmsub/fmla/fmls`).
 */

#pragma STDC FENV_ACCESS ON

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DAG_MAGIC 0x34434652u /* "4CFR" */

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
    uint32_t M;
    uint32_t E;
    uint32_t top_idx;
    uint32_t idx_a1a1;
    uint32_t idx_a2;
    int32_t *d;
    double *s_lo;
    double *s_hi;
    double *half_s_lo;
    double *half_s_hi;
    double *term_lo;
    double *term_hi;
    double *b_lo;
    double *b_hi;
    uint32_t *row_ptr;
    uint32_t *edge_col;
    double *c_lo;
    double *c_hi;
} FaceDag;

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
        fprintf(stderr, "FATAL: fegetround() mismatch (expected %d, got %d)!\n", mode, fegetround());
        exit(2);
    }
    compiler_barrier();
}

__attribute__((noinline))
static double div_vol(double a, double b) {
    volatile double va = a;
    volatile double vb = b;
    return va / vb;
}

__attribute__((noinline))
static double add_vol(double a, double b) {
    volatile double va = a;
    volatile double vb = b;
    return va + vb;
}

__attribute__((noinline))
static double sub_vol(double a, double b) {
    volatile double va = a;
    volatile double vb = b;
    return va - vb;
}

__attribute__((noinline))
static double mul_vol(double a, double b) {
    volatile double va = a;
    volatile double vb = b;
    return va * vb;
}

__attribute__((noinline))
static void verify_hardware_fenv_liveness(void) {
    /* Test 1: 1.0 / 3.0 upward - downward > 0 and exact 1-ULP separation */
    set_round_checked(FE_DOWNWARD);
    double d_third = div_vol(1.0, 3.0);
    set_round_checked(FE_UPWARD);
    double u_third = div_vol(1.0, 3.0);
    set_round_checked(FE_TONEAREST);

    if (!(u_third > d_third) || nextafter(d_third, INFINITY) != u_third) {
        fprintf(stderr, "FATAL: FE_DOWNWARD/FE_UPWARD liveness failed on 1/3: d=%.17e u=%.17e\n", d_third, u_third);
        exit(3);
    }

    /* Test 2: 1.0 + 1e-17 -> 1.0 downward, nextafter(1.0, +inf) upward */
    set_round_checked(FE_DOWNWARD);
    double d_add = add_vol(1.0, 1e-17);
    set_round_checked(FE_UPWARD);
    double u_add = add_vol(1.0, 1e-17);
    set_round_checked(FE_TONEAREST);

    if (d_add != 1.0 || u_add != nextafter(1.0, INFINITY)) {
        fprintf(stderr, "FATAL: FE_DOWNWARD/FE_UPWARD addition liveness failed: d=%.17e u=%.17e\n", d_add, u_add);
        exit(3);
    }

    /* Test 3: 1.0 - 1e-17 -> nextafter(1.0, 0.0) downward, 1.0 upward */
    set_round_checked(FE_DOWNWARD);
    double d_sub = sub_vol(1.0, 1e-17);
    set_round_checked(FE_UPWARD);
    double u_sub = sub_vol(1.0, 1e-17);
    set_round_checked(FE_TONEAREST);

    if (d_sub != nextafter(1.0, 0.0) || u_sub != 1.0) {
        fprintf(stderr, "FATAL: FE_DOWNWARD/FE_UPWARD subtraction liveness failed: d=%.17e u=%.17e\n", d_sub, u_sub);
        exit(3);
    }

    /* Test 4: Subnormal non-Flush-To-Zero (FTZ==0) verification!
     * Crucial for soundness when shallow holes underflow:
     * Under FE_DOWNWARD, DBL_TRUE_MIN * 0.5 == 0.0 (sound lower bound >= 0).
     * Under FE_UPWARD,   DBL_TRUE_MIN * 0.5 == DBL_TRUE_MIN > 0 (sound upper bound, FTZ disabled!).
     */
    set_round_checked(FE_DOWNWARD);
    double d_subn = mul_vol(DBL_TRUE_MIN, 0.5);
    set_round_checked(FE_UPWARD);
    double u_subn = mul_vol(DBL_TRUE_MIN, 0.5);
    set_round_checked(FE_TONEAREST);

    if (d_subn != 0.0 || u_subn != DBL_TRUE_MIN) {
        fprintf(stderr, "FATAL: Subnormal FTZ check failed! d_subn=%.17e u_subn=%.17e (DBL_TRUE_MIN=%.17e)\n",
                d_subn, u_subn, DBL_TRUE_MIN);
        exit(3);
    }

    fprintf(stderr, "[PASS] ARM64 hardware FENV liveness & FTZ=0 verified: (1/3)_up - (1/3)_dn = %.17e (1 ULP), "
                    "subnormal FE_UPWARD(DBL_TRUE_MIN*0.5) = %.17e\n",
            u_third - d_third, u_subn);
}

static void read_exact(FILE *fp, void *buf, size_t nbytes) {
    if (fread(buf, 1, nbytes, fp) != nbytes) {
        fprintf(stderr, "FATAL: truncated DAG binary file!\n");
        exit(4);
    }
}

static void load_dag(const char *path, FaceDag *dag) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen dag");
        exit(4);
    }
    DagHeader hdr;
    read_exact(fp, &hdr, sizeof(hdr));
    if (hdr.magic != DAG_MAGIC || hdr.version != 1u) {
        fprintf(stderr, "FATAL: invalid DAG magic/version (%x / %u)\n", hdr.magic, hdr.version);
        exit(4);
    }
    if (hdr.M == 0u || hdr.top_idx >= hdr.M || hdr.idx_a1a1 >= hdr.M || hdr.idx_a2 >= hdr.M) {
        fprintf(stderr, "FATAL: invalid DAG header indices (M=%u, top=%u, a1a1=%u, a2=%u)\n",
                hdr.M, hdr.top_idx, hdr.idx_a1a1, hdr.idx_a2);
        exit(4);
    }
    dag->M = hdr.M;
    dag->E = hdr.E;
    dag->top_idx = hdr.top_idx;
    dag->idx_a1a1 = hdr.idx_a1a1;
    dag->idx_a2 = hdr.idx_a2;

    uint32_t M = dag->M;
    uint32_t E = dag->E;
    dag->d = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    dag->s_lo = (double *)malloc((size_t)M * sizeof(double));
    dag->s_hi = (double *)malloc((size_t)M * sizeof(double));
    dag->half_s_lo = (double *)malloc((size_t)M * sizeof(double));
    dag->half_s_hi = (double *)malloc((size_t)M * sizeof(double));
    dag->term_lo = (double *)malloc((size_t)M * sizeof(double));
    dag->term_hi = (double *)malloc((size_t)M * sizeof(double));
    dag->b_lo = (double *)malloc((size_t)M * sizeof(double));
    dag->b_hi = (double *)malloc((size_t)M * sizeof(double));
    dag->row_ptr = (uint32_t *)malloc(((size_t)M + 1u) * sizeof(uint32_t));
    dag->edge_col = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    dag->c_lo = (double *)malloc((size_t)E * sizeof(double));
    dag->c_hi = (double *)malloc((size_t)E * sizeof(double));

    if (!dag->d || !dag->s_lo || !dag->s_hi || !dag->half_s_lo || !dag->half_s_hi ||
        !dag->term_lo || !dag->term_hi || !dag->b_lo || !dag->b_hi ||
        !dag->row_ptr || !dag->edge_col || !dag->c_lo || !dag->c_hi) {
        fprintf(stderr, "FATAL: malloc failed loading DAG\n");
        exit(4);
    }

    read_exact(fp, dag->d, (size_t)M * sizeof(int32_t));
    read_exact(fp, dag->s_lo, (size_t)M * sizeof(double));
    read_exact(fp, dag->s_hi, (size_t)M * sizeof(double));
    read_exact(fp, dag->half_s_lo, (size_t)M * sizeof(double));
    read_exact(fp, dag->half_s_hi, (size_t)M * sizeof(double));
    read_exact(fp, dag->term_lo, (size_t)M * sizeof(double));
    read_exact(fp, dag->term_hi, (size_t)M * sizeof(double));
    read_exact(fp, dag->b_lo, (size_t)M * sizeof(double));
    read_exact(fp, dag->b_hi, (size_t)M * sizeof(double));
    read_exact(fp, dag->row_ptr, ((size_t)M + 1u) * sizeof(uint32_t));
    read_exact(fp, dag->edge_col, (size_t)E * sizeof(uint32_t));
    read_exact(fp, dag->c_lo, (size_t)E * sizeof(double));
    read_exact(fp, dag->c_hi, (size_t)E * sizeof(double));
    fclose(fp);

    /* Validate DAG invariants: topological order e < i, nonnegativity, lo <= hi */
    if (dag->row_ptr[0] != 0u || dag->row_ptr[M] != E) {
        fprintf(stderr, "FATAL: invalid CSR row_ptr\n");
        exit(4);
    }
    for (uint32_t i = 0; i < M; ++i) {
        if (dag->d[i] < 0) {
            fprintf(stderr, "FATAL: negative node dimension d[%u]=%d\n", i, dag->d[i]);
            exit(4);
        }
        if (!(dag->s_lo[i] >= 0.0 && dag->s_lo[i] <= dag->s_hi[i] && isfinite(dag->s_hi[i])) ||
            !(dag->half_s_lo[i] >= 0.0 && dag->half_s_lo[i] <= dag->half_s_hi[i] && isfinite(dag->half_s_hi[i])) ||
            !(dag->term_lo[i] >= 0.0 && dag->term_lo[i] <= dag->term_hi[i] && isfinite(dag->term_hi[i])) ||
            !(dag->b_lo[i] >= 0.0 && dag->b_lo[i] <= dag->b_hi[i] && isfinite(dag->b_hi[i]))) {
            fprintf(stderr, "FATAL: invalid node interval at i=%u\n", i);
            exit(4);
        }
        uint32_t st = dag->row_ptr[i];
        uint32_t en = dag->row_ptr[i + 1u];
        if (en < st || en > E) {
            fprintf(stderr, "FATAL: invalid CSR bounds at i=%u\n", i);
            exit(4);
        }
        for (uint32_t k = st; k < en; ++k) {
            if (dag->edge_col[k] >= i) {
                fprintf(stderr, "FATAL: non-topological edge %u -> %u\n", dag->edge_col[k], i);
                exit(4);
            }
            if (!(dag->c_lo[k] >= 0.0 && dag->c_lo[k] <= dag->c_hi[k] && isfinite(dag->c_hi[k]))) {
                fprintf(stderr, "FATAL: invalid edge interval at k=%u\n", k);
                exit(4);
            }
        }
    }
}

static void free_dag(FaceDag *dag) {
    free(dag->d);
    free(dag->s_lo);
    free(dag->s_hi);
    free(dag->half_s_lo);
    free(dag->half_s_hi);
    free(dag->term_lo);
    free(dag->term_hi);
    free(dag->b_lo);
    free(dag->b_hi);
    free(dag->row_ptr);
    free(dag->edge_col);
    free(dag->c_lo);
    free(dag->c_hi);
}

/*
 * Single-direction sweep over all M nodes in topological order.
 * MUST be invoked with hardware rounding already set to FE_DOWNWARD (for lo)
 * or FE_UPWARD (for hi). Marked noinline to prevent cross-fesetround hoisting.
 */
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
    const double two_n = 2.0 * dn; /* exact for all n < 2^52 */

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

typedef struct {
    double E_lo;
    double E_hi;
    double J6_lo;
    double J6_hi;
} TopSnap;

typedef struct {
    double ratio_lo;
    double ratio_hi;
    double th6_lo;
    double th6_hi;
    double M1sh_lo;
    double M1sh_hi;
    double Mtrue_lo;
    double Mtrue_hi;
} PointCert;

/* Separate noinline helper for FE_DOWNWARD phase of pointwise certification at p = 2n (n >= 1) */
__attribute__((noinline))
static void point_cert_down(
    uint32_t n,
    TopSnap s_prev,
    TopSnap s_cur,
    double ratio_hi,
    double a_scale_lo,
    int drop_j6,
    PointCert *out
) {
    double p = 2.0 * (double)n;
    double a_lo = (48.0 * (p + 22.0)) / (25.0 * (p + 24.0));
    a_lo = a_lo * a_scale_lo;
    out->ratio_lo = 2.0 * (s_cur.E_lo / s_prev.E_hi);
    out->th6_lo = (s_prev.J6_lo / s_prev.E_hi) / (p + 22.0);
    out->M1sh_lo = a_lo - ratio_hi;
    double termJ_lo = 0.0;
    if (!drop_j6) {
        double cJ_lo = (24.0 * a_scale_lo) / (25.0 * (p + 24.0));
        double rJ_lo = s_prev.J6_lo / s_prev.E_hi;
        termJ_lo = cJ_lo * rJ_lo;
    }
    double sum_lo = a_lo + termJ_lo;
    out->Mtrue_lo = sum_lo - ratio_hi;
}

/* Separate noinline helper for FE_UPWARD phase of pointwise certification at p = 2n (n >= 1) */
__attribute__((noinline))
static void point_cert_up(
    uint32_t n,
    TopSnap s_prev,
    TopSnap s_cur,
    double ratio_lo,
    double a_scale_hi,
    int drop_j6,
    PointCert *out
) {
    double p = 2.0 * (double)n;
    double a_hi = (48.0 * (p + 22.0)) / (25.0 * (p + 24.0));
    a_hi = a_hi * a_scale_hi;
    out->ratio_hi = 2.0 * (s_cur.E_hi / s_prev.E_lo);
    out->th6_hi = (s_prev.J6_hi / s_prev.E_lo) / (p + 22.0);
    out->M1sh_hi = a_hi - ratio_lo;
    double termJ_hi = 0.0;
    if (!drop_j6) {
        double cJ_hi = (24.0 * a_scale_hi) / (25.0 * (p + 24.0));
        double rJ_hi = s_prev.J6_hi / s_prev.E_lo;
        termJ_hi = cJ_hi * rJ_hi;
    }
    double sum_hi = a_hi + termJ_hi;
    out->Mtrue_hi = sum_hi - ratio_lo;
}

/*
 * Continuous real-p certification on [2k, 2k+2] (k = n - 1 >= 1):
 *   M_true(p) >= a_{24, 2k} + 24/(25*(2k+26)) * min(J6(2k)/E(2k), (J6(2k)/J6(2k+2))*(J6(2k)/E(2k-2))) - 2*E(2k+2)/E(2k)
 * Must be called with FE_DOWNWARD active; ratio_kp1_hi already computed under FE_UPWARD.
 */
__attribute__((noinline))
static double cont_cert_down(
    uint32_t k,
    TopSnap s_km1,
    TopSnap s_k,
    TopSnap s_kp1,
    double ratio_kp1_hi,
    double a_scale_lo,
    int drop_j6
) {
    double p_lo = 2.0 * (double)k;
    double a_lo = (48.0 * (p_lo + 22.0)) / (25.0 * (p_lo + 24.0));
    a_lo = a_lo * a_scale_lo;
    double termJ_lo = 0.0;
    if (!drop_j6) {
        double cJ_lo = (24.0 * a_scale_lo) / (25.0 * (p_lo + 26.0));
        double r1_lo = s_k.J6_lo / s_k.E_hi;
        double qa_lo = s_k.J6_lo / s_kp1.J6_hi;
        double qb_lo = s_k.J6_lo / s_km1.E_hi;
        double r2_lo = qa_lo * qb_lo;
        double rJ_lo = (r1_lo < r2_lo) ? r1_lo : r2_lo;
        termJ_lo = cJ_lo * rJ_lo;
    }
    double sum_lo = a_lo + termJ_lo;
    return sum_lo - ratio_kp1_hi;
}

__attribute__((noinline))
static double ratio_up(double num_hi, double den_lo) {
    return 2.0 * (num_hi / den_lo);
}

__attribute__((noinline))
static double scale6_down(double x, double factor) {
    return factor * x;
}

__attribute__((noinline))
static double scale6_up(double x, double factor) {
    return factor * x;
}

static int is_selected_n(uint32_t n, uint32_t N_max) {
    if (n <= 100u) return 1;
    if (n == N_max) return 1;
    /* Paper #5 PT-MCMC bridge rungs (p = 2n):
     * 2,10,20,30,42,56,70,100,130,150,200,260,340,440,580,750,1000,1350,1800,2400,3200,4300,5800,7800,10000
     * plus crossings near p=696..702 and large milestones */
    static const uint32_t special_p[] = {
        260, 340, 440, 580, 690, 692, 694, 696, 698, 700, 702, 750,
        1000, 1350, 1800, 2400, 3200, 4300, 5800, 7800, 10000,
        20000, 40000, 50000, 60000, 80000, 100000, 150000, 200000, 250000, 300000, 500000, 1000000
    };
    uint32_t p = 2u * n;
    for (size_t i = 0; i < sizeof(special_p) / sizeof(special_p[0]); ++i) {
        if (p == special_p[i]) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <dag.bin> <N_max> <out_samples.tsv> "
                        "[--drop-j6] [--a-scale <val>] [--j6-scale <val>]\n", argv[0]);
        return 1;
    }
    const char *dag_path = argv[1];
    uint32_t N_max = (uint32_t)strtoul(argv[2], NULL, 10);
    const char *out_path = argv[3];

    int drop_j6 = 0;
    double a_scale_lo = 1.0, a_scale_hi = 1.0;
    double j6_scale = 1.0;
    double j6_scale_lo = 1.0, j6_scale_hi = 1.0;

    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--drop-j6") == 0) {
            drop_j6 = 1;
        } else if (strcmp(argv[i], "--a-scale") == 0 && i + 1 < argc) {
            double v = strtod(argv[++i], NULL);
            if (!(v > 0.0 && isfinite(v))) {
                fprintf(stderr, "FATAL: invalid --a-scale value\n");
                return 1;
            }
            a_scale_lo = nextafter(v, -INFINITY);
            a_scale_hi = nextafter(v, INFINITY);
            if (v == 1.0) { a_scale_lo = 1.0; a_scale_hi = 1.0; }
        } else if (strcmp(argv[i], "--j6-scale") == 0 && i + 1 < argc) {
            j6_scale = strtod(argv[++i], NULL);
            if (!(j6_scale >= 0.0 && isfinite(j6_scale))) {
                fprintf(stderr, "FATAL: invalid --j6-scale value\n");
                return 1;
            }
            if (j6_scale == 1.0 || j6_scale == 0.5 || j6_scale == 0.0) {
                j6_scale_lo = j6_scale;
                j6_scale_hi = j6_scale;
            } else {
                j6_scale_lo = nextafter(j6_scale, -INFINITY);
                if (j6_scale_lo < 0.0) j6_scale_lo = 0.0;
                j6_scale_hi = nextafter(j6_scale, INFINITY);
            }
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    verify_hardware_fenv_liveness();

    FaceDag dag;
    load_dag(dag_path, &dag);
    uint32_t M = dag.M;

    double *U_lo = (double *)calloc((size_t)M, sizeof(double));
    double *U_hi = (double *)calloc((size_t)M, sizeof(double));
    if (!U_lo || !U_hi) {
        fprintf(stderr, "FATAL: calloc U failed\n");
        return 4;
    }

    FILE *out = fopen(out_path, "w");
    if (!out) {
        perror("fopen out");
        return 4;
    }
    fprintf(out, "n\tp\tE_tilde_lo\tE_tilde_hi\tJ6_tilde_lo\tJ6_tilde_hi\t"
                 "ratio_lo\tratio_hi\tth6_lo\tth6_hi\tM1sh_lo\tM1sh_hi\t"
                 "Mtrue_lo\tMtrue_hi\tM_cont_prev_lo\trel_width_E\trel_width_J6\n");

    TopSnap win[3];
    memset(win, 0, sizeof(win));

    uint32_t cont_pass_count = 0;
    uint32_t cont_fail_count = 0;
    uint32_t first_cont_fail_p = 0;
    uint32_t first_M1sh_neg_p = 0;
    uint32_t last_M1sh_pos_p = 0;

    double min_M_cont_lo = 1e300;
    uint32_t min_M_cont_p_lo = 0;
    double min_M_true_pt_lo = 1e300;
    uint32_t min_M_true_pt_p = 0;
    double max_th6_lo = -1.0;
    uint32_t max_th6_p = 0;

    double max_rel_w_E = 0.0;
    double max_rel_w_J6 = 0.0;
    double min_E_tilde_lo = 1e300;
    double min_J6_tilde_lo = 1e300;

    /* Outward-bracket 6.0 * j6_scale under hardware FE_DOWNWARD / FE_UPWARD */
    set_round_checked(FE_DOWNWARD);
    double c6_factor_lo = mul_vol(6.0, j6_scale_lo);
    set_round_checked(FE_UPWARD);
    double c6_factor_hi = mul_vol(6.0, j6_scale_hi);
    set_round_checked(FE_TONEAREST);
    if (!(c6_factor_lo >= 0.0 && isfinite(c6_factor_hi) && c6_factor_lo <= c6_factor_hi)) {
        fprintf(stderr, "FATAL: invalid outward-bracketed c6_factor [%.17e, %.17e]\n",
                c6_factor_lo, c6_factor_hi);
        return 4;
    }

    for (uint32_t n = 0; n <= N_max; ++n) {
        /* 1. Downward sweep */
        set_round_checked(FE_DOWNWARD);
        sweep_step(n, M, dag.d, dag.s_lo, dag.half_s_lo, dag.term_lo, dag.b_lo,
                   dag.row_ptr, dag.edge_col, dag.c_lo, U_lo);
        double cur_E_lo = U_lo[dag.top_idx];
        double cur_J6_lo = scale6_down(U_lo[dag.idx_a2], c6_factor_lo);

        /* 2. Upward sweep */
        set_round_checked(FE_UPWARD);
        sweep_step(n, M, dag.d, dag.s_hi, dag.half_s_hi, dag.term_hi, dag.b_hi,
                   dag.row_ptr, dag.edge_col, dag.c_hi, U_hi);
        double cur_E_hi = U_hi[dag.top_idx];
        double cur_J6_hi = scale6_up(U_hi[dag.idx_a2], c6_factor_hi);

        /* Safety & non-underflow invariants (strictly normal range for top & a2) */
        if (!(cur_E_lo > 1e-280 && isfinite(cur_E_hi) && cur_E_lo <= cur_E_hi)) {
            set_round_checked(FE_TONEAREST);
            fprintf(stderr, "FATAL: E_tilde enclosure/underflow violation at n=%u: [%.17e, %.17e]\n",
                    n, cur_E_lo, cur_E_hi);
            return 5;
        }
        if (!(cur_J6_lo > 1e-280 && isfinite(cur_J6_hi) && cur_J6_lo <= cur_J6_hi)) {
            set_round_checked(FE_TONEAREST);
            fprintf(stderr, "FATAL: J6_tilde enclosure/underflow violation at n=%u: [%.17e, %.17e]\n",
                    n, cur_J6_lo, cur_J6_hi);
            return 5;
        }

        if (cur_E_lo < min_E_tilde_lo) min_E_tilde_lo = cur_E_lo;
        if (cur_J6_lo < min_J6_tilde_lo) min_J6_tilde_lo = cur_J6_lo;

        TopSnap snap = { cur_E_lo, cur_E_hi, cur_J6_lo, cur_J6_hi };
        TopSnap s_km1 = win[0];
        TopSnap s_k = win[1];
        if (n >= 2u) {
            s_km1 = win[1];
            s_k = win[2];
        } else if (n == 1u) {
            s_k = win[2];
        }

        PointCert pc;
        memset(&pc, 0, sizeof(pc));
        double M_cont_lo = 0.0;

        if (n >= 1u) {
            /* FE_UPWARD is currently active: get ratio_hi first */
            double r_hi = ratio_up(snap.E_hi, s_k.E_lo);

            /* Switch to FE_DOWNWARD for point_cert_down and cont_cert_down */
            set_round_checked(FE_DOWNWARD);
            point_cert_down(n, s_k, snap, r_hi, a_scale_lo, drop_j6, &pc);
            if (n >= 2u) {
                M_cont_lo = cont_cert_down(n - 1u, s_km1, s_k, snap, r_hi, a_scale_lo, drop_j6);
            }

            /* Switch to FE_UPWARD for point_cert_up */
            set_round_checked(FE_UPWARD);
            point_cert_up(n, s_k, snap, pc.ratio_lo, a_scale_hi, drop_j6, &pc);

            /* Track single-shell zero crossing */
            if (pc.M1sh_lo > 0.0) {
                last_M1sh_pos_p = 2u * n;
            }
            if (pc.M1sh_hi < 0.0 && first_M1sh_neg_p == 0u) {
                first_M1sh_neg_p = 2u * n;
            }
            if (pc.Mtrue_lo < min_M_true_pt_lo) {
                min_M_true_pt_lo = pc.Mtrue_lo;
                min_M_true_pt_p = 2u * n;
            }
            if (pc.th6_lo > max_th6_lo) {
                max_th6_lo = pc.th6_lo;
                max_th6_p = 2u * n;
            }

            if (n >= 2u) {
                if (M_cont_lo > 0.0) {
                    cont_pass_count++;
                } else {
                    cont_fail_count++;
                    if (first_cont_fail_p == 0u) first_cont_fail_p = 2u * (n - 1u);
                }
                if (M_cont_lo < min_M_cont_lo) {
                    min_M_cont_lo = M_cont_lo;
                    min_M_cont_p_lo = 2u * (n - 1u);
                }
            }
        }

        /* Relative widths (computed under FE_UPWARD for conservative upper bound) */
        double rw_E = (cur_E_hi - cur_E_lo) / cur_E_lo;
        double rw_J6 = (cur_J6_hi - cur_J6_lo) / cur_J6_lo;
        if (rw_E > max_rel_w_E) max_rel_w_E = rw_E;
        if (rw_J6 > max_rel_w_J6) max_rel_w_J6 = rw_J6;

        if (is_selected_n(n, N_max)) {
            set_round_checked(FE_TONEAREST);
            fprintf(out, "%u\t%u\t%.17e\t%.17e\t%.17e\t%.17e\t"
                         "%.17e\t%.17e\t%.17e\t%.17e\t%.17e\t%.17e\t"
                         "%.17e\t%.17e\t%.17e\t%.6e\t%.6e\n",
                    n, 2u * n,
                    cur_E_lo, cur_E_hi, cur_J6_lo, cur_J6_hi,
                    pc.ratio_lo, pc.ratio_hi, pc.th6_lo, pc.th6_hi,
                    pc.M1sh_lo, pc.M1sh_hi, pc.Mtrue_lo, pc.Mtrue_hi,
                    M_cont_lo, rw_E, rw_J6);
        }

        win[0] = win[1];
        win[1] = win[2];
        win[2] = snap;
    }

    set_round_checked(FE_TONEAREST);
    fclose(out);
    free(U_lo);
    free(U_hi);
    free_dag(&dag);

    /* Emit machine-readable JSON summary to stdout */
    printf("{\n");
    printf("  \"N_max\": %u,\n", N_max);
    printf("  \"p_max\": %u,\n", 2u * N_max);
    printf("  \"drop_j6\": %s,\n", drop_j6 ? "true" : "false");
    printf("  \"a_scale_lo\": %.17g,\n", a_scale_lo);
    printf("  \"j6_scale\": %.17g,\n", j6_scale);
    printf("  \"c6_factor_lo\": %.17g,\n", c6_factor_lo);
    printf("  \"c6_factor_hi\": %.17g,\n", c6_factor_hi);
    printf("  \"cont_intervals_total\": %u,\n", (N_max >= 2u) ? (N_max - 1u) : 0u);
    printf("  \"cont_pass_count\": %u,\n", cont_pass_count);
    printf("  \"cont_fail_count\": %u,\n", cont_fail_count);
    printf("  \"first_cont_fail_p_lo\": %u,\n", first_cont_fail_p);
    printf("  \"min_M_cont_lo\": %.17e,\n", min_M_cont_lo);
    printf("  \"min_M_cont_interval_p_lo\": %u,\n", min_M_cont_p_lo);
    printf("  \"min_M_true_pt_lo\": %.17e,\n", min_M_true_pt_lo);
    printf("  \"min_M_true_pt_p\": %u,\n", min_M_true_pt_p);
    printf("  \"max_th6_lo\": %.17e,\n", max_th6_lo);
    printf("  \"max_th6_p\": %u,\n", max_th6_p);
    printf("  \"last_M1sh_pos_even_p\": %u,\n", last_M1sh_pos_p);
    printf("  \"first_M1sh_neg_even_p\": %u,\n", first_M1sh_neg_p);
    printf("  \"max_rel_width_E\": %.17e,\n", max_rel_w_E);
    printf("  \"max_rel_width_J6\": %.17e,\n", max_rel_w_J6);
    printf("  \"min_E_tilde_lo\": %.17e,\n", min_E_tilde_lo);
    printf("  \"min_J6_tilde_lo\": %.17e\n", min_J6_tilde_lo);
    printf("}\n");

    return 0;
}
