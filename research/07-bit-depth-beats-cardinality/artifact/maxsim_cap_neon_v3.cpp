// Exact Spherical-Cap v3 + Compiled Probabilistic RaBitQ/SiftMax Multi-Vector MaxSim (ARM64 NEON + GCD).
// Self-contained C++17 kernel library for Paper #7 ("Bit-Depth Beats Cardinality").
//
// Compile on Apple Silicon:
//   clang++ -O3 -std=c++17 -mcpu=native -shared -fPIC artifact/maxsim_cap_neon_v3.cpp -o <out.dylib>
//
// Fixes over v2:
//   1. Replaces all 6 fixed stack arrays (all_seeds[256], seed_exact[64], merged[512] in INT8 & FP16)
//      with dynamic std::vector<ScoreId> so arbitrary top_k and n_threads never overflow.
//   2. Guards empty documents (`if (c_beg >= c_end) continue;`) at all 12 sites.
//   3. Verifies `is_one_cap` rigorously (`num_caps == num_docs && doc_cap_offsets[d] == d` for all d).
//   4. Exports matched pre-converted C++ NEON baselines (`e1v3_baseline_int8_doc_topk`,
//      `e1v3_baseline_fp16_doc_topk`, `e1v3_baseline_fp16_multitok_doc_topk`) and updated auto-gate
//      `e1v3_should_use_cap_pruning`.
//   5. Adds compiled C++ NEON Probabilistic RaBitQ / SiftMax error-bounded pruner
//      (`e1v3_rabitq_siftmax_doc_topk`) using 4-bit query bitplane NEON popcount
//      (`vandq_u8` + `vcntq_u8` + `vaddlvq_u8`), supporting both Q_toks=1 (FastPplx) and
//      ragged multi-token Q_toks=32/48 (ColBERTv2 / GTE-ModernColBERT-v1).

#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct ScoreId {
    float score;
    int32_t id;
};

inline bool better_than(const ScoreId& a, const ScoreId& b) {
    return (a.score > b.score) || (a.score == b.score && a.id < b.id);
}

struct FlatTopK {
    ScoreId* buf;
    int cap;
    int size;
    int min_idx;
    float min_val;

    inline void init(ScoreId* storage, int k) {
        buf = storage;
        cap = k;
        size = 0;
        min_idx = 0;
        min_val = -1e30f;
    }

    inline void recompute_min() {
        int mi = 0;
        for (int i = 1; i < size; ++i) {
            if (better_than(buf[mi], buf[i])) mi = i;
        }
        min_idx = mi;
        min_val = buf[mi].score;
    }

    inline void push(float sc, int32_t id) {
        if (cap <= 0) return;
        ScoreId item{sc, id};
        if (size < cap) {
            buf[size++] = item;
            if (size == cap) recompute_min();
            return;
        }
        if (better_than(item, buf[min_idx])) {
            buf[min_idx] = item;
            recompute_min();
        }
    }

    inline float threshold() const {
        return (size < cap) ? -1e30f : min_val;
    }
};

inline int32_t dot_i8_neon_1q(const int8_t* __restrict__ q, const int8_t* __restrict__ d, int D) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int k = 0;
    for (; k + 64 <= D; k += 64) {
        a0 = vdotq_s32(a0, vld1q_s8(q + k + 0),  vld1q_s8(d + k + 0));
        a1 = vdotq_s32(a1, vld1q_s8(q + k + 16), vld1q_s8(d + k + 16));
        a2 = vdotq_s32(a2, vld1q_s8(q + k + 32), vld1q_s8(d + k + 32));
        a3 = vdotq_s32(a3, vld1q_s8(q + k + 48), vld1q_s8(d + k + 48));
    }
    for (; k + 16 <= D; k += 16) {
        a0 = vdotq_s32(a0, vld1q_s8(q + k), vld1q_s8(d + k));
    }
    int32_t acc = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
    for (; k < D; ++k) acc += static_cast<int32_t>(q[k]) * static_cast<int32_t>(d[k]);
    return acc;
}

inline void dot_i8_neon_4q(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const int8_t* __restrict__ d, int D, int32_t out[4]
) {
    int32x4_t a0 = vdupq_n_s32(0), b0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), b2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
    int k = 0;
    for (; k + 32 <= D; k += 32) {
        int8x16_t dl = vld1q_s8(d + k);
        int8x16_t dh = vld1q_s8(d + k + 16);
        a0 = vdotq_s32(a0, vld1q_s8(q0 + k), dl); b0 = vdotq_s32(b0, vld1q_s8(q0 + k + 16), dh);
        a1 = vdotq_s32(a1, vld1q_s8(q1 + k), dl); b1 = vdotq_s32(b1, vld1q_s8(q1 + k + 16), dh);
        a2 = vdotq_s32(a2, vld1q_s8(q2 + k), dl); b2 = vdotq_s32(b2, vld1q_s8(q2 + k + 16), dh);
        a3 = vdotq_s32(a3, vld1q_s8(q3 + k), dl); b3 = vdotq_s32(b3, vld1q_s8(q3 + k + 16), dh);
    }
    for (; k + 16 <= D; k += 16) {
        int8x16_t dv = vld1q_s8(d + k);
        a0 = vdotq_s32(a0, vld1q_s8(q0 + k), dv);
        a1 = vdotq_s32(a1, vld1q_s8(q1 + k), dv);
        a2 = vdotq_s32(a2, vld1q_s8(q2 + k), dv);
        a3 = vdotq_s32(a3, vld1q_s8(q3 + k), dv);
    }
    out[0] = vaddvq_s32(vaddq_s32(a0, b0));
    out[1] = vaddvq_s32(vaddq_s32(a1, b1));
    out[2] = vaddvq_s32(vaddq_s32(a2, b2));
    out[3] = vaddvq_s32(vaddq_s32(a3, b3));
    for (; k < D; ++k) {
        int32_t dv = static_cast<int32_t>(d[k]);
        out[0] += static_cast<int32_t>(q0[k]) * dv;
        out[1] += static_cast<int32_t>(q1[k]) * dv;
        out[2] += static_cast<int32_t>(q2[k]) * dv;
        out[3] += static_cast<int32_t>(q3[k]) * dv;
    }
}

inline float dot_f32_f16_neon_1q(const float* __restrict__ q, const uint16_t* __restrict__ d_u16, int D) {
    const __fp16* d = reinterpret_cast<const __fp16*>(d_u16);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 16 <= D; k += 16) {
        float16x8_t h0 = vld1q_f16(d + k);
        float16x8_t h1 = vld1q_f16(d + k + 8);
        a0 = vfmaq_f32(a0, vld1q_f32(q + k + 0),  vcvt_f32_f16(vget_low_f16(h0)));
        a1 = vfmaq_f32(a1, vld1q_f32(q + k + 4),  vcvt_f32_f16(vget_high_f16(h0)));
        a2 = vfmaq_f32(a2, vld1q_f32(q + k + 8),  vcvt_f32_f16(vget_low_f16(h1)));
        a3 = vfmaq_f32(a3, vld1q_f32(q + k + 12), vcvt_f32_f16(vget_high_f16(h1)));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; k < D; ++k) acc += q[k] * static_cast<float>(d[k]);
    return acc;
}

// 4-bit query bitplane x 1-bit document NEON popcount: returns sum_{b=0..3} (2^b * popcount(qp[b] & db)).
inline uint32_t rabitq_4bq_ip_neon(
    const uint8_t* __restrict__ qp0,
    const uint8_t* __restrict__ qp1,
    const uint8_t* __restrict__ qp2,
    const uint8_t* __restrict__ qp3,
    const uint8_t* __restrict__ db,
    int n_bytes
) {
    if (n_bytes == 16) {
        // Fast zero-loop specialization for D=128 (ColBERTv2 / GTE-ModernColBERT-v1: 16 B = 1 NEON reg!)
        uint8x16_t d = vld1q_u8(db);
        uint32_t c0 = vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp0), d)));
        uint32_t c1 = vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp1), d)));
        uint32_t c2 = vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp2), d)));
        uint32_t c3 = vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp3), d)));
        return c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);
    }
    uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int b = 0;
    for (; b + 64 <= n_bytes; b += 64) {
        uint8x16_t d0 = vld1q_u8(db + b + 0),  d1 = vld1q_u8(db + b + 16);
        uint8x16_t d2 = vld1q_u8(db + b + 32), d3 = vld1q_u8(db + b + 48);
        auto acc4 = [&](const uint8_t* qp) -> uint32_t {
            uint8x16_t s0 = vaddq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp + b + 0), d0)),
                                     vcntq_u8(vandq_u8(vld1q_u8(qp + b + 16), d1)));
            uint8x16_t s1 = vaddq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp + b + 32), d2)),
                                     vcntq_u8(vandq_u8(vld1q_u8(qp + b + 48), d3)));
            return static_cast<uint32_t>(vaddlvq_u8(vaddq_u8(s0, s1)));
        };
        c0 += acc4(qp0);
        c1 += acc4(qp1);
        c2 += acc4(qp2);
        c3 += acc4(qp3);
    }
    for (; b + 16 <= n_bytes; b += 16) {
        uint8x16_t d = vld1q_u8(db + b);
        c0 += vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp0 + b), d)));
        c1 += vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp1 + b), d)));
        c2 += vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp2 + b), d)));
        c3 += vaddlvq_u8(vcntq_u8(vandq_u8(vld1q_u8(qp3 + b), d)));
    }
    for (; b < n_bytes; ++b) {
        uint8_t d = db[b];
        c0 += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(qp0[b] & d)));
        c1 += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(qp1[b] & d)));
        c2 += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(qp2[b] & d)));
        c3 += static_cast<uint32_t>(__builtin_popcount(static_cast<unsigned>(qp3[b] & d)));
    }
    return c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);
}

inline bool cap_pruned_nosqrt(float s_raw, float ca, float sa2, float tau_u, float s_eps) {
    if (tau_u <= 0.0f) return false;
    float s_hi = s_raw + s_eps;
    if (s_hi >= ca) return false;
    if (s_hi < -1.0f) s_hi = -1.0f;
    float diff = tau_u - s_hi * ca - 3.0e-6f;
    if (diff <= 0.0f) return false;
    float lhs = (1.0f - s_hi) * (1.0f + s_hi) * sa2;
    return lhs < diff * diff;
}

inline bool verify_one_cap(const int32_t* doc_cap_offsets, int num_docs, int num_caps) {
    if (num_caps != num_docs) return false;
    for (int d = 0; d <= num_docs; ++d) {
        if (doc_cap_offsets[d] != d) return false;
    }
    return true;
}

inline void finalize_topk(ScoreId* items, int n, int eff_k, int top_k, int32_t* out_idx, float* out_sc) {
    std::sort(items, items + n, better_than);
    int take = std::min(n, eff_k);
    for (int i = 0; i < take; ++i) {
        out_idx[i] = items[i].id;
        out_sc[i] = items[i].score;
    }
    for (int i = take; i < top_k; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
}

template <typename Fn>
inline void run_parallel(int n_tasks, Fn&& fn) {
    if (n_tasks <= 1) {
        fn(0);
        return;
    }
    struct Ctx { Fn* f; };
    Ctx ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* p, size_t idx) { (*static_cast<Ctx*>(p)->f)(static_cast<int>(idx)); }
    );
}

thread_local std::vector<float> tl_cap_s;
thread_local std::vector<ScoreId> tl_seed;
thread_local std::vector<ScoreId> tl_topk;
thread_local std::vector<float> tl_est;
thread_local std::vector<float> tl_ub;

}  // namespace

extern "C" {

// Updated E1 auto-gate (fixes P1 #1 <=14 deg bug -> <=16.0 deg or <=0.85 * med_budget_deg).
int e1v3_should_use_cap_pruning(
    int q_toks,
    float mean_subvecs,
    float med_alpha_mesc_deg,
    float med_budget_deg
) {
    if (q_toks != 1) return 0;
    if (mean_subvecs < 4.0f) return 0;
    if (med_alpha_mesc_deg <= 16.0f || med_alpha_mesc_deg <= 0.85f * med_budget_deg) return 1;
    return 0;
}

// ---------------------------------------------------------------------------
// Matched Unpruned C++ NEON Baselines (Pre-Converted FP32 Scales / FP16)
// ---------------------------------------------------------------------------

static inline void fill_empty_topk(int Q, int top_k, int32_t* out_idx, float* out_sc) {
    const size_t total = static_cast<size_t>(Q) * static_cast<size_t>(top_k);
    for (size_t i = 0; i < total; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
}

void e1v3_baseline_int8_doc_topk(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc,
    const int8_t* __restrict__ d_i8,
    const float* __restrict__ d_sc,
    const int32_t* __restrict__ doc_offsets,
    int Q,
    int num_docs,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);

    auto run_q_range = [&](int q0, int q1) {
        if (tl_topk.size() < static_cast<size_t>(4) * eff_k) tl_topk.resize(static_cast<size_t>(4) * eff_k);
        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qs0 = q_sc[qi + 0], qs1 = q_sc[qi + 1], qs2 = q_sc[qi + 2], qs3 = q_sc[qi + 3];
            FlatTopK h0, h1, h2, h3;
            h0.init(tl_topk.data() + 0 * eff_k, eff_k);
            h1.init(tl_topk.data() + 1 * eff_k, eff_k);
            h2.init(tl_topk.data() + 2 * eff_k, eff_k);
            h3.init(tl_topk.data() + 3 * eff_k, eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    int32_t d4[4];
                    dot_i8_neon_4q(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, d4);
                    const float dsc = d_sc[wi];
                    float v0 = static_cast<float>(d4[0]) * (qs0 * dsc);
                    float v1 = static_cast<float>(d4[1]) * (qs1 * dsc);
                    float v2 = static_cast<float>(d4[2]) * (qs2 * dsc);
                    float v3 = static_cast<float>(d4[3]) * (qs3 * dsc);
                    if (v0 > m0) m0 = v0; if (v1 > m1) m1 = v1;
                    if (v2 > m2) m2 = v2; if (v3 > m3) m3 = v3;
                }
                h0.push(m0, doc); h1.push(m1, doc); h2.push(m2, doc); h3.push(m3, doc);
            }
            finalize_topk(h0.buf, h0.size, eff_k, top_k, out_idx + static_cast<size_t>(qi + 0) * top_k, out_sc + static_cast<size_t>(qi + 0) * top_k);
            finalize_topk(h1.buf, h1.size, eff_k, top_k, out_idx + static_cast<size_t>(qi + 1) * top_k, out_sc + static_cast<size_t>(qi + 1) * top_k);
            finalize_topk(h2.buf, h2.size, eff_k, top_k, out_idx + static_cast<size_t>(qi + 2) * top_k, out_sc + static_cast<size_t>(qi + 2) * top_k);
            finalize_topk(h3.buf, h3.size, eff_k, top_k, out_idx + static_cast<size_t>(qi + 3) * top_k, out_sc + static_cast<size_t>(qi + 3) * top_k);
        }
        for (; qi < q1; ++qi) {
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi];
            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    if (sc > mx) mx = sc;
                }
                h.push(mx, doc);
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    if (workers <= 1) {
        run_q_range(0, Q);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 256));
        std::vector<ScoreId> partial(static_cast<size_t>(n_tasks) * eff_k);
        std::vector<int> psz(static_cast<size_t>(n_tasks), 0);
        const int8_t* qr = q_i8;
        const float qs = q_sc[0];
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    if (sc > mx) mx = sc;
                }
                h.push(mx, doc);
            }
            psz[tid] = h.size;
        });
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < psz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        run_parallel(n_tasks, [&](int tid) {
            int qb = (Q + 3) / 4;
            int q0 = ((tid * qb) / n_tasks) * 4;
            int q1 = std::min(Q, (((tid + 1) * qb) / n_tasks) * 4);
            if (q0 < q1) run_q_range(q0, q1);
        });
    }
}

void e1v3_baseline_fp16_doc_topk(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ d_f16_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q,
    int num_docs,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);

    auto run_q_range = [&](int q0, int q1) {
        if (tl_topk.size() < static_cast<size_t>(eff_k)) tl_topk.resize(static_cast<size_t>(eff_k));
        for (int qi = q0; qi < q1; ++qi) {
            const float* qf = q_f32 + static_cast<size_t>(qi) * D;
            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    if (sc > mx) mx = sc;
                }
                h.push(mx, doc);
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    if (workers <= 1) {
        run_q_range(0, Q);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 256));
        std::vector<ScoreId> partial(static_cast<size_t>(n_tasks) * eff_k);
        std::vector<int> psz(static_cast<size_t>(n_tasks), 0);
        const float* qf = q_f32;
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    if (sc > mx) mx = sc;
                }
                h.push(mx, doc);
            }
            psz[tid] = h.size;
        });
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < psz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, Q);
        run_parallel(n_tasks, [&](int tid) {
            int q0 = (tid * Q) / n_tasks, q1 = ((tid + 1) * Q) / n_tasks;
            if (q0 < q1) run_q_range(q0, q1);
        });
    }
}

// Matched exact multi-token FP16 MaxSim baseline (supports Q_toks = 1, 32, or ragged ColBERT queries).
void e1v3_baseline_fp16_multitok_doc_topk(
    const float* __restrict__ q_f32,
    const int32_t* __restrict__ q_offsets,
    const uint16_t* __restrict__ d_f16_u16,
    const int32_t* __restrict__ doc_offsets,
    int Q,
    int num_docs,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc
) {
    if (Q <= 0 || top_k <= 0) return;
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);

    auto score_doc_exact = [&](int qt0, int qt1, int doc) -> float {
        int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
        if (w0 >= w1) return -1e30f;
        float tot = 0.0f;
        for (int qt = qt0; qt < qt1; ++qt) {
            const float* qf = q_f32 + static_cast<size_t>(qt) * D;
            float mx = -1e30f;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                if (sc > mx) mx = sc;
            }
            tot += mx;
        }
        return tot;
    };

    auto run_q_range = [&](int q0, int q1) {
        if (tl_topk.size() < static_cast<size_t>(eff_k)) tl_topk.resize(static_cast<size_t>(eff_k));
        for (int qi = q0; qi < q1; ++qi) {
            int qt0 = q_offsets[qi], qt1 = q_offsets[qi + 1];
            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) continue;
                h.push(score_doc_exact(qt0, qt1, doc), doc);
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    if (workers <= 1) {
        run_q_range(0, Q);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 128));
        std::vector<ScoreId> partial(static_cast<size_t>(n_tasks) * eff_k);
        std::vector<int> psz(static_cast<size_t>(n_tasks), 0);
        int qt0 = q_offsets[0], qt1 = q_offsets[1];
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) continue;
                h.push(score_doc_exact(qt0, qt1, doc), doc);
            }
            psz[tid] = h.size;
        });
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < psz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, Q);
        run_parallel(n_tasks, [&](int tid) {
            int q0 = (tid * Q) / n_tasks, q1 = ((tid + 1) * Q) / n_tasks;
            if (q0 < q1) run_q_range(q0, q1);
        });
    }
}

// ---------------------------------------------------------------------------
// Exact Zero-Sqrt Spherical-Cap v3 Kernels (INT8 -> INT8 and INT8 -> FP16)
// ---------------------------------------------------------------------------

void e1v3_pruned_i8cap_int8_doc_topk(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc,
    const float* __restrict__ q_sc_unit,
    const float* __restrict__ q_norm,
    const int8_t* __restrict__ cap_i8,
    const float* __restrict__ cap_sc_unit,
    const float* __restrict__ cap_cos,
    const float* __restrict__ cap_sin2,
    const int32_t* __restrict__ doc_cap_offsets,
    const int32_t* __restrict__ cap_sub_offsets,
    const int8_t* __restrict__ d_i8,
    const float* __restrict__ d_sc,
    float ell_max,
    int Q,
    int num_docs,
    int num_caps,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc,
    int64_t* __restrict__ out_stats
) {
    if (Q <= 0 || top_k <= 0) {
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);
    const bool is_one_cap = verify_one_cap(doc_cap_offsets, num_docs, num_caps);
    constexpr float kSEps = 3.0e-5f;

    auto process_q_block = [&](int q0, int q1, int64_t& loc_pruned, int64_t& loc_sv) {
        if (tl_cap_s.size() < static_cast<size_t>(4) * std::max(1, num_caps))
            tl_cap_s.resize(static_cast<size_t>(4) * std::max(1, num_caps));
        if (tl_seed.size() < static_cast<size_t>(4) * std::max(1, eff_k))
            tl_seed.resize(static_cast<size_t>(4) * std::max(1, eff_k));
        if (tl_topk.size() < static_cast<size_t>(std::max(1, eff_k)))
            tl_topk.resize(static_cast<size_t>(std::max(1, eff_k)));

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qu0 = q_sc_unit[qi + 0], qu1 = q_sc_unit[qi + 1];
            const float qu2 = q_sc_unit[qi + 2], qu3 = q_sc_unit[qi + 3];

            float* cs0 = tl_cap_s.data() + static_cast<size_t>(0) * num_caps;
            float* cs1 = tl_cap_s.data() + static_cast<size_t>(1) * num_caps;
            float* cs2 = tl_cap_s.data() + static_cast<size_t>(2) * num_caps;
            float* cs3 = tl_cap_s.data() + static_cast<size_t>(3) * num_caps;

            FlatTopK s0, s1, s2, s3;
            s0.init(tl_seed.data() + 0 * eff_k, eff_k);
            s1.init(tl_seed.data() + 1 * eff_k, eff_k);
            s2.init(tl_seed.data() + 2 * eff_k, eff_k);
            s3.init(tl_seed.data() + 3 * eff_k, eff_k);

            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    int32_t d4[4];
                    dot_i8_neon_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(doc) * D, D, d4);
                    const float csc = cap_sc_unit[doc];
                    float v0 = static_cast<float>(d4[0]) * (qu0 * csc);
                    float v1 = static_cast<float>(d4[1]) * (qu1 * csc);
                    float v2 = static_cast<float>(d4[2]) * (qu2 * csc);
                    float v3 = static_cast<float>(d4[3]) * (qu3 * csc);
                    cs0[doc] = v0; cs1[doc] = v1; cs2[doc] = v2; cs3[doc] = v3;
                    s0.push(v0, doc); s1.push(v1, doc); s2.push(v2, doc); s3.push(v3, doc);
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #1
                    float p0 = -1e30f, p1 = -1e30f, p2 = -1e30f, p3 = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        int32_t d4[4];
                        dot_i8_neon_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(ci) * D, D, d4);
                        const float csc = cap_sc_unit[ci];
                        float v0 = static_cast<float>(d4[0]) * (qu0 * csc);
                        float v1 = static_cast<float>(d4[1]) * (qu1 * csc);
                        float v2 = static_cast<float>(d4[2]) * (qu2 * csc);
                        float v3 = static_cast<float>(d4[3]) * (qu3 * csc);
                        cs0[ci] = v0; cs1[ci] = v1; cs2[ci] = v2; cs3[ci] = v3;
                        if (v0 > p0) p0 = v0; if (v1 > p1) p1 = v1;
                        if (v2 > p2) p2 = v2; if (v3 > p3) p3 = v3;
                    }
                    s0.push(p0, doc); s1.push(p1, doc); s2.push(p2, doc); s3.push(p3, doc);
                }
            }

            const FlatTopK* seeds[4] = {&s0, &s1, &s2, &s3};
            float* cs_arr[4] = {cs0, cs1, cs2, cs3};
            for (int lane = 0; lane < 4; ++lane) {
                const int qidx = qi + lane;
                const int8_t* qr = q_i8 + static_cast<size_t>(qidx) * D;
                const float qs = q_sc[qidx];
                const float qell = q_norm[qidx] * ell_max;
                const bool can_prune = (qell > 1e-12f);
                const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
                float* cs = cs_arr[lane];
                FlatTopK h;
                h.init(tl_topk.data(), eff_k);

                const FlatTopK& sd = *seeds[lane];
                for (int si = 0; si < sd.size; ++si) {
                    int doc = sd.buf[si].id;
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #2
                    int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        if (sc > mx) mx = sc;
                    }
                    loc_sv += (w1 - w0);
                    h.push(mx, doc);
                    for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
                }

                float tau_u = (h.threshold() - 1e-6f) * inv_qell;
                if (is_one_cap) {
                    for (int doc = 0; doc < num_docs; ++doc) {
                        if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                        float sr = cs[doc];
                        if (sr < -50.0f) continue;
                        if (can_prune && cap_pruned_nosqrt(sr, cap_cos[doc], cap_sin2[doc], tau_u, kSEps)) {
                            loc_pruned += 1;
                            continue;
                        }
                        int w0 = cap_sub_offsets[doc], w1 = cap_sub_offsets[doc + 1];
                        float mx = -1e30f;
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                            if (sc > mx) mx = sc;
                        }
                        loc_sv += (w1 - w0);
                        h.push(mx, doc);
                        tau_u = (h.threshold() - 1e-6f) * inv_qell;
                    }
                } else {
                    for (int doc = 0; doc < num_docs; ++doc) {
                        int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                        if (c_beg >= c_end) continue;  // Empty-doc guard #3
                        if (cs[c_beg] < -50.0f) continue;
                        bool any_live = false;
                        float mx = -1e30f;
                        for (int ci = c_beg; ci < c_end; ++ci) {
                            if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                            any_live = true;
                            int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                            for (int wi = w0; wi < w1; ++wi) {
                                float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                                if (sc > mx) mx = sc;
                            }
                            loc_sv += (w1 - w0);
                        }
                        if (!any_live) {
                            loc_pruned += 1;
                        } else {
                            h.push(mx, doc);
                            tau_u = (h.threshold() - 1e-6f) * inv_qell;
                        }
                    }
                }
                finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qidx) * top_k, out_sc + static_cast<size_t>(qidx) * top_k);
            }
        }

        for (; qi < q1; ++qi) {
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qs = q_sc[qi], qu = q_sc_unit[qi];
            const float qell = q_norm[qi] * ell_max;
            const bool can_prune = (qell > 1e-12f);
            const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
            float* cs = tl_cap_s.data();
            FlatTopK sd;
            sd.init(tl_seed.data(), eff_k);

            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    float v0 = static_cast<float>(dot_i8_neon_1q(qr, cap_i8 + static_cast<size_t>(doc) * D, D)) * (qu * cap_sc_unit[doc]);
                    cs[doc] = v0;
                    sd.push(v0, doc);
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #4
                    float p0 = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        float v0 = static_cast<float>(dot_i8_neon_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                        cs[ci] = v0;
                        if (v0 > p0) p0 = v0;
                    }
                    sd.push(p0, doc);
                }
            }

            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int si = 0; si < sd.size; ++si) {
                int doc = sd.buf[si].id;
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;  // Empty-doc guard #5
                int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    if (sc > mx) mx = sc;
                }
                loc_sv += (w1 - w0);
                h.push(mx, doc);
                for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
            }

            float tau_u = (h.threshold() - 1e-6f) * inv_qell;
            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    float sr = cs[doc];
                    if (sr < -50.0f) continue;
                    if (can_prune && cap_pruned_nosqrt(sr, cap_cos[doc], cap_sin2[doc], tau_u, kSEps)) {
                        loc_pruned += 1;
                        continue;
                    }
                    int w0 = cap_sub_offsets[doc], w1 = cap_sub_offsets[doc + 1];
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        if (sc > mx) mx = sc;
                    }
                    loc_sv += (w1 - w0);
                    h.push(mx, doc);
                    tau_u = (h.threshold() - 1e-6f) * inv_qell;
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #6
                    if (cs[c_beg] < -50.0f) continue;
                    bool any_live = false;
                    float mx = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                        any_live = true;
                        int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                            if (sc > mx) mx = sc;
                        }
                        loc_sv += (w1 - w0);
                    }
                    if (!any_live) {
                        loc_pruned += 1;
                    } else {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - 1e-6f) * inv_qell;
                    }
                }
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    int64_t tot_pruned = 0, tot_sv = 0;
    const int W = cap_sub_offsets[num_caps];
    if (workers <= 1 || (Q == 1 && W < 4096)) {
        process_q_block(0, Q, tot_pruned, tot_sv);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 512));
        std::vector<float> cap_s_par(static_cast<size_t>(std::max(1, num_caps)));
        std::vector<ScoreId> partial_seed(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_seed_sz(static_cast<size_t>(n_tasks), 0);
        const int8_t* qr = q_i8;
        const float qs = q_sc[0], qu = q_sc_unit[0];
        const float qell = q_norm[0] * ell_max;
        const bool can_prune = (qell > 1e-12f);
        const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK sd;
            sd.init(partial_seed.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                float p0 = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    float v0 = static_cast<float>(dot_i8_neon_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                    cap_s_par[ci] = v0;
                    if (v0 > p0) p0 = v0;
                }
                sd.push(p0, doc);
            }
            partial_seed_sz[tid] = sd.size;
        });
        std::vector<ScoreId> all_seeds;
        all_seeds.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial_seed.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_seed_sz[tid]; ++j) all_seeds.push_back(src[j]);
        }
        std::sort(all_seeds.begin(), all_seeds.end(), better_than);
        int n_seed = std::min(eff_k, static_cast<int>(all_seeds.size()));
        std::vector<ScoreId> seed_exact(static_cast<size_t>(std::max(1, eff_k)));
        FlatTopK h_seed;
        h_seed.init(seed_exact.data(), eff_k);
        for (int si = 0; si < n_seed; ++si) {
            int doc = all_seeds[si].id;
            int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
            if (c_beg >= c_end) continue;
            int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
            float mx = -1e30f;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                if (sc > mx) mx = sc;
            }
            tot_sv += (w1 - w0);
            h_seed.push(mx, doc);
            for (int ci = c_beg; ci < c_end; ++ci) cap_s_par[ci] = -100.0f;
        }
        const float seed_tau_u = (h_seed.threshold() - 1e-6f) * inv_qell;
        std::vector<ScoreId> partial_res(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_sz(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial_res.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            float tau_u = seed_tau_u;
            int64_t lp = 0, lsv = 0;
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_s_par[c_beg] < -50.0f) continue;
                bool any_live = false;
                float mx = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    if (can_prune && cap_pruned_nosqrt(cap_s_par[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                    any_live = true;
                    int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_neon_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        if (sc > mx) mx = sc;
                    }
                    lsv += (w1 - w0);
                }
                if (!any_live) {
                    lp += 1;
                } else {
                    h.push(mx, doc);
                    float nu = (h.threshold() - 1e-6f) * inv_qell;
                    if (nu > tau_u) tau_u = nu;
                }
            }
            partial_sz[tid] = h.size; p_pruned[tid] = lp; p_sv[tid] = lsv;
        });
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(h_seed.size) + static_cast<size_t>(n_tasks) * eff_k);
        for (int i = 0; i < h_seed.size; ++i) merged.push_back(h_seed.buf[i]);
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
            const ScoreId* src = partial_res.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_sz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int qb = (Q + 3) / 4;
            int q0 = ((tid * qb) / n_tasks) * 4;
            int q1 = std::min(Q, (((tid + 1) * qb) / n_tasks) * 4);
            if (q0 < q1) process_q_block(q0, q1, p_pruned[tid], p_sv[tid]);
        });
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
        }
    }
    if (out_stats != nullptr) {
        out_stats[0] = tot_pruned;
        out_stats[1] = tot_sv;
    }
}

void e1v3_pruned_i8cap_fp16_doc_topk(
    const float* __restrict__ q_f32,
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc_unit,
    const float* __restrict__ q_quant_err,
    const float* __restrict__ q_f32_norm,
    const int8_t* __restrict__ cap_i8,
    const float* __restrict__ cap_sc_unit,
    const float* __restrict__ cap_cos,
    const float* __restrict__ cap_sin2,
    const int32_t* __restrict__ doc_cap_offsets,
    const int32_t* __restrict__ cap_sub_offsets,
    const uint16_t* __restrict__ d_f16_u16,
    float ell_max,
    int Q,
    int num_docs,
    int num_caps,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc,
    int64_t* __restrict__ out_stats
) {
    if (Q <= 0 || top_k <= 0) {
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);

    auto process_q_block = [&](int q0, int q1, int64_t& loc_pruned, int64_t& loc_sv) {
        if (tl_cap_s.size() < static_cast<size_t>(4) * std::max(1, num_caps))
            tl_cap_s.resize(static_cast<size_t>(4) * std::max(1, num_caps));
        if (tl_seed.size() < static_cast<size_t>(4) * std::max(1, eff_k))
            tl_seed.resize(static_cast<size_t>(4) * std::max(1, eff_k));
        if (tl_topk.size() < static_cast<size_t>(std::max(1, eff_k)))
            tl_topk.resize(static_cast<size_t>(std::max(1, eff_k)));

        int qi = q0;
        for (; qi + 4 <= q1; qi += 4) {
            const int8_t* qr0 = q_i8 + static_cast<size_t>(qi + 0) * D;
            const int8_t* qr1 = q_i8 + static_cast<size_t>(qi + 1) * D;
            const int8_t* qr2 = q_i8 + static_cast<size_t>(qi + 2) * D;
            const int8_t* qr3 = q_i8 + static_cast<size_t>(qi + 3) * D;
            const float qu0 = q_sc_unit[qi + 0], qu1 = q_sc_unit[qi + 1];
            const float qu2 = q_sc_unit[qi + 2], qu3 = q_sc_unit[qi + 3];
            float* cs0 = tl_cap_s.data() + static_cast<size_t>(0) * num_caps;
            float* cs1 = tl_cap_s.data() + static_cast<size_t>(1) * num_caps;
            float* cs2 = tl_cap_s.data() + static_cast<size_t>(2) * num_caps;
            float* cs3 = tl_cap_s.data() + static_cast<size_t>(3) * num_caps;
            FlatTopK s0, s1, s2, s3;
            s0.init(tl_seed.data() + 0 * eff_k, eff_k);
            s1.init(tl_seed.data() + 1 * eff_k, eff_k);
            s2.init(tl_seed.data() + 2 * eff_k, eff_k);
            s3.init(tl_seed.data() + 3 * eff_k, eff_k);

            for (int doc = 0; doc < num_docs; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;  // Empty-doc guard #7
                float p0 = -1e30f, p1 = -1e30f, p2 = -1e30f, p3 = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    int32_t d4[4];
                    dot_i8_neon_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(ci) * D, D, d4);
                    const float csc = cap_sc_unit[ci];
                    float v0 = static_cast<float>(d4[0]) * (qu0 * csc);
                    float v1 = static_cast<float>(d4[1]) * (qu1 * csc);
                    float v2 = static_cast<float>(d4[2]) * (qu2 * csc);
                    float v3 = static_cast<float>(d4[3]) * (qu3 * csc);
                    cs0[ci] = v0; cs1[ci] = v1; cs2[ci] = v2; cs3[ci] = v3;
                    if (v0 > p0) p0 = v0; if (v1 > p1) p1 = v1;
                    if (v2 > p2) p2 = v2; if (v3 > p3) p3 = v3;
                }
                s0.push(p0, doc); s1.push(p1, doc); s2.push(p2, doc); s3.push(p3, doc);
            }

            const FlatTopK* seeds[4] = {&s0, &s1, &s2, &s3};
            float* cs_arr[4] = {cs0, cs1, cs2, cs3};
            for (int lane = 0; lane < 4; ++lane) {
                const int qidx = qi + lane;
                const float* qf = q_f32 + static_cast<size_t>(qidx) * D;
                const float qell = q_f32_norm[qidx] * ell_max;
                const bool can_prune = (qell > 1e-12f);
                const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
                const float seps = q_quant_err[qidx] + 3.0e-5f;
                float* cs = cs_arr[lane];
                FlatTopK h;
                h.init(tl_topk.data(), eff_k);
                const FlatTopK& sd = *seeds[lane];
                for (int si = 0; si < sd.size; ++si) {
                    int doc = sd.buf[si].id;
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #8
                    int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                    float mx = -1e30f;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        if (sc > mx) mx = sc;
                    }
                    loc_sv += (w1 - w0);
                    h.push(mx, doc);
                    for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
                }
                float tau_u = (h.threshold() - 1e-6f) * inv_qell;
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;  // Empty-doc guard #9
                    if (cs[c_beg] < -50.0f) continue;
                    bool any_live = false;
                    float mx = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps)) continue;
                        any_live = true;
                        int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                            if (sc > mx) mx = sc;
                        }
                        loc_sv += (w1 - w0);
                    }
                    if (!any_live) {
                        loc_pruned += 1;
                    } else {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - 1e-6f) * inv_qell;
                    }
                }
                finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qidx) * top_k, out_sc + static_cast<size_t>(qidx) * top_k);
            }
        }
        for (; qi < q1; ++qi) {
            const float* qf = q_f32 + static_cast<size_t>(qi) * D;
            const int8_t* qr = q_i8 + static_cast<size_t>(qi) * D;
            const float qu = q_sc_unit[qi];
            const float qell = q_f32_norm[qi] * ell_max;
            const bool can_prune = (qell > 1e-12f);
            const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
            const float seps = q_quant_err[qi] + 3.0e-5f;
            float* cs = tl_cap_s.data();
            FlatTopK sd;
            sd.init(tl_seed.data(), eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;  // Empty-doc guard #10
                float p0 = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    float v0 = static_cast<float>(dot_i8_neon_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                    cs[ci] = v0;
                    if (v0 > p0) p0 = v0;
                }
                sd.push(p0, doc);
            }
            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int si = 0; si < sd.size; ++si) {
                int doc = sd.buf[si].id;
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;  // Empty-doc guard #11
                int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                float mx = -1e30f;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    if (sc > mx) mx = sc;
                }
                loc_sv += (w1 - w0);
                h.push(mx, doc);
                for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
            }
            float tau_u = (h.threshold() - 1e-6f) * inv_qell;
            for (int doc = 0; doc < num_docs; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;  // Empty-doc guard #12
                if (cs[c_beg] < -50.0f) continue;
                bool any_live = false;
                float mx = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps)) continue;
                    any_live = true;
                    int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        if (sc > mx) mx = sc;
                    }
                    loc_sv += (w1 - w0);
                }
                if (!any_live) {
                    loc_pruned += 1;
                } else {
                    h.push(mx, doc);
                    tau_u = (h.threshold() - 1e-6f) * inv_qell;
                }
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    int64_t tot_pruned = 0, tot_sv = 0;
    const int W = cap_sub_offsets[num_caps];
    if (workers <= 1 || (Q == 1 && W < 4096)) {
        process_q_block(0, Q, tot_pruned, tot_sv);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 512));
        std::vector<float> cap_s_par(static_cast<size_t>(std::max(1, num_caps)));
        std::vector<ScoreId> partial_seed(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_seed_sz(static_cast<size_t>(n_tasks), 0);
        const float* qf = q_f32;
        const int8_t* qr = q_i8;
        const float qu = q_sc_unit[0];
        const float qell = q_f32_norm[0] * ell_max;
        const bool can_prune = (qell > 1e-12f);
        const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
        const float seps = q_quant_err[0] + 3.0e-5f;
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK sd;
            sd.init(partial_seed.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                float p0 = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    float v0 = static_cast<float>(dot_i8_neon_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                    cap_s_par[ci] = v0;
                    if (v0 > p0) p0 = v0;
                }
                sd.push(p0, doc);
            }
            partial_seed_sz[tid] = sd.size;
        });
        std::vector<ScoreId> all_seeds;
        all_seeds.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial_seed.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_seed_sz[tid]; ++j) all_seeds.push_back(src[j]);
        }
        std::sort(all_seeds.begin(), all_seeds.end(), better_than);
        int n_seed = std::min(eff_k, static_cast<int>(all_seeds.size()));
        std::vector<ScoreId> seed_exact(static_cast<size_t>(std::max(1, eff_k)));
        FlatTopK h_seed;
        h_seed.init(seed_exact.data(), eff_k);
        for (int si = 0; si < n_seed; ++si) {
            int doc = all_seeds[si].id;
            int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
            if (c_beg >= c_end) continue;
            int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
            float mx = -1e30f;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                if (sc > mx) mx = sc;
            }
            tot_sv += (w1 - w0);
            h_seed.push(mx, doc);
            for (int ci = c_beg; ci < c_end; ++ci) cap_s_par[ci] = -100.0f;
        }
        const float seed_tau_u = (h_seed.threshold() - 1e-6f) * inv_qell;
        std::vector<ScoreId> partial_res(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_sz(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial_res.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            float tau_u = seed_tau_u;
            int64_t lp = 0, lsv = 0;
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_s_par[c_beg] < -50.0f) continue;
                bool any_live = false;
                float mx = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    if (can_prune && cap_pruned_nosqrt(cap_s_par[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps)) continue;
                    any_live = true;
                    int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        if (sc > mx) mx = sc;
                    }
                    lsv += (w1 - w0);
                }
                if (!any_live) {
                    lp += 1;
                } else {
                    h.push(mx, doc);
                    float nu = (h.threshold() - 1e-6f) * inv_qell;
                    if (nu > tau_u) tau_u = nu;
                }
            }
            partial_sz[tid] = h.size; p_pruned[tid] = lp; p_sv[tid] = lsv;
        });
        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(h_seed.size) + static_cast<size_t>(n_tasks) * eff_k);
        for (int i = 0; i < h_seed.size; ++i) merged.push_back(h_seed.buf[i]);
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
            const ScoreId* src = partial_res.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_sz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, (Q + 3) / 4);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int qb = (Q + 3) / 4;
            int q0 = ((tid * qb) / n_tasks) * 4;
            int q1 = std::min(Q, (((tid + 1) * qb) / n_tasks) * 4);
            if (q0 < q1) process_q_block(q0, q1, p_pruned[tid], p_sv[tid]);
        });
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
        }
    }
    if (out_stats != nullptr) {
        out_stats[0] = tot_pruned;
        out_stats[1] = tot_sv;
    }
}

// ---------------------------------------------------------------------------
// Compiled C++ NEON Probabilistic RaBitQ / SiftMax Error-Bounded Pruner
// Supports BOTH Q_toks = 1 (FastPplx) AND ragged multi-token Q_toks = 32/48 (ColBERT).
// ---------------------------------------------------------------------------
// Per-doc-token precomputed RaBitQ fields (over Sabin-Gray centered + FWHT-rotated x_j = R(d_j - mu)):
//   d_bits      : uint8_t [N_vecs, D/8]  (1-bit sign of x_j, bit=1 iff x_j[c] >= 0)
//   d_pop_sign  : float   [N_vecs]       (2 * popcount(b_j) - D)
//   d_bias      : float   [N_vecs]       (-0.5 * ||x_j||^2)
//   d_scale     : float   [N_vecs]       (||x_j|| / (gamma_j * sqrt(D)), unbiased RaBitQ scale)
//   d_sigma     : float   [N_vecs]       (||x_j|| * sqrt(1 - gamma_j^2) / (gamma_j * sqrt(D - 1)))
//   d_det_scale : float   [N_vecs]       (gamma_j * ||x_j|| / sqrt(D), exact deterministic z_msb scale)
//   d_det_eta   : float   [N_vecs]       (||x_j|| * sqrt(1 - gamma_j^2), exact Cauchy-Schwarz orthogonal norm)
// Per-query-token 4-bit asymmetric bitplanes (over rotated centered q_tilde = R(q - mu)):
//   q_planes    : uint8_t [N_qtok, 4, D/8] (4 bitplanes of u_c in {0..15})
//   q_min       : float   [N_qtok]
//   q_delta     : float   [N_qtok]       ((q_max - q_min) / 15.0)
//   q_sum_u     : float   [N_qtok]       (sum_c u_c)
//   q_norm      : float   [N_qtok]       (||q_tilde||_2)
//   q_const     : float   [N_qtok]       (1.0 - 0.5 * ||q_tilde||^2)
//   q_4b_err    : float   [N_qtok]       (exact L2 error ||q_tilde - q_hat_4b||_2 for deterministic t=inf guard)
//
// Pruning parameter `t_sigma`:
//   - Finite t_sigma >= 0: probabilistic RaBitQ/SiftMax bound
//       ub_doc = sum_{i in q_toks} max_{j in doc} (est_{i,j} + (t_sigma / sqrt(n_qtok)) * q_norm_i * d_sigma_j)
//     (equals max_j(est_j + t_sigma * q_norm * d_sigma_j) for Q_toks=1; scales smoothly as sqrt(n_qtok) for ColBERT!).
//   - Negative or +inf t_sigma: exact deterministic Cauchy-Schwarz z_msb bound (1.0000 exact Recall@10!):
//       ub_doc = sum_{i in q_toks} max_{j in doc} (det_est_{i,j} + q_norm_i * d_det_eta_j + q_4b_err_i * d_norm_j + 1e-4)
void e1v3_rabitq_siftmax_doc_topk(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ q_planes,
    const float* __restrict__ q_min,
    const float* __restrict__ q_delta,
    const float* __restrict__ q_sum_u,
    const float* __restrict__ q_norm,
    const float* __restrict__ q_const,
    const float* __restrict__ q_4b_err,
    const int32_t* __restrict__ q_offsets,
    const uint8_t* __restrict__ d_bits,
    const float* __restrict__ d_pop_sign,
    const float* __restrict__ d_bias,
    const float* __restrict__ d_scale,
    const float* __restrict__ d_sigma,
    const float* __restrict__ d_det_scale,
    const float* __restrict__ d_det_eta,
    const float* __restrict__ d_norm,
    const uint16_t* __restrict__ d_f16_u16,
    const int32_t* __restrict__ doc_offsets,
    float t_sigma,
    int Q,
    int num_docs,
    int D,
    int top_k,
    int n_threads,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_sc,
    int64_t* __restrict__ out_stats
) {
    if (Q <= 0 || top_k <= 0) {
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    if (num_docs <= 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);
    const int n_bytes = D / 8;
    const bool exact_det = (t_sigma < 0.0f) || std::isinf(t_sigma);

    auto score_doc_exact = [&](int qt0, int qt1, int doc) -> float {
        int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
        if (w0 >= w1) return -1e30f;
        float tot = 0.0f;
        for (int qt = qt0; qt < qt1; ++qt) {
            const float* qf = q_f32 + static_cast<size_t>(qt) * D;
            float mx = -1e30f;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = dot_f32_f16_neon_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                if (sc > mx) mx = sc;
            }
            tot += mx;
        }
        return tot;
    };

    auto eval_stage1_doc = [&](int qt0, int qt1, int doc, float t_eff, float& out_est, float& out_ub) {
        int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
        if (w0 >= w1) {
            out_est = -1e30f;
            out_ub = -1e30f;
            return;
        }
        float sum_est = 0.0f;
        float sum_ub = 0.0f;
        for (int qt = qt0; qt < qt1; ++qt) {
            const uint8_t* base_qp = q_planes + static_cast<size_t>(qt) * 4 * n_bytes;
            const uint8_t* qp0 = base_qp + 0 * n_bytes;
            const uint8_t* qp1 = base_qp + 1 * n_bytes;
            const uint8_t* qp2 = base_qp + 2 * n_bytes;
            const uint8_t* qp3 = base_qp + 3 * n_bytes;
            const float qm = q_min[qt];
            const float qd = q_delta[qt];
            const float qsu = q_sum_u[qt];
            const float qn = q_norm[qt];
            const float qc = q_const[qt];
            const float qerr = q_4b_err[qt];
            const float t_qn = t_eff * qn;

            float mx_est = -1e30f;
            float mx_ub = -1e30f;
            for (int wi = w0; wi < w1; ++wi) {
                uint32_t ip4 = rabitq_4bq_ip_neon(qp0, qp1, qp2, qp3, d_bits + static_cast<size_t>(wi) * n_bytes, n_bytes);
                float q_dot_b = qm * d_pop_sign[wi] + qd * (2.0f * static_cast<float>(ip4) - qsu);
                float est = qc + d_bias[wi] + d_scale[wi] * q_dot_b;
                if (est > mx_est) mx_est = est;
                float ub;
                if (exact_det) {
                    // Exact deterministic Cauchy-Schwarz z_msb bound (0 false prunes!)
                    ub = qc + d_bias[wi] + d_det_scale[wi] * q_dot_b + qn * d_det_eta[wi] + qerr * d_norm[wi] + 1.0e-4f;
                    if (ub > 1.0005f) ub = 1.0005f;
                } else {
                    ub = est + t_qn * d_sigma[wi];
                }
                if (ub > mx_ub) mx_ub = ub;
            }
            sum_est += mx_est;
            sum_ub += mx_ub;
        }
        out_est = sum_est;
        out_ub = sum_ub;
    };

    auto process_q_range = [&](int q0, int q1, int64_t& loc_pruned, int64_t& loc_sv) {
        if (tl_est.size() < static_cast<size_t>(std::max(1, num_docs))) tl_est.resize(static_cast<size_t>(std::max(1, num_docs)));
        if (tl_ub.size() < static_cast<size_t>(std::max(1, num_docs))) tl_ub.resize(static_cast<size_t>(std::max(1, num_docs)));
        if (tl_seed.size() < static_cast<size_t>(std::max(1, eff_k))) tl_seed.resize(static_cast<size_t>(std::max(1, eff_k)));
        if (tl_topk.size() < static_cast<size_t>(std::max(1, eff_k))) tl_topk.resize(static_cast<size_t>(std::max(1, eff_k)));

        for (int qi = q0; qi < q1; ++qi) {
            int qt0 = q_offsets[qi], qt1 = q_offsets[qi + 1];
            int n_qtok = std::max(1, qt1 - qt0);
            float t_eff = exact_det ? 0.0f : (t_sigma / std::sqrt(static_cast<float>(n_qtok)));

            FlatTopK sd;
            sd.init(tl_seed.data(), eff_k);
            for (int doc = 0; doc < num_docs; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) {
                    tl_est[doc] = -1e30f;
                    tl_ub[doc] = -1e30f;
                    continue;
                }
                float est, ub;
                eval_stage1_doc(qt0, qt1, doc, t_eff, est, ub);
                tl_est[doc] = est;
                tl_ub[doc] = ub;
                sd.push(est, doc);
            }

            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int si = 0; si < sd.size; ++si) {
                int doc = sd.buf[si].id;
                float ex = score_doc_exact(qt0, qt1, doc);
                loc_sv += static_cast<int64_t>(n_qtok) * (doc_offsets[doc + 1] - doc_offsets[doc]);
                h.push(ex, doc);
                tl_ub[doc] = -1e30f;  // visited sentinel
            }

            float tau = h.threshold();
            for (int doc = 0; doc < num_docs; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) continue;
                float ub = tl_ub[doc];
                if (ub <= -1e29f) continue;  // already evaluated in seed
                if (ub < tau) {
                    loc_pruned += 1;
                    continue;
                }
                float ex = score_doc_exact(qt0, qt1, doc);
                loc_sv += static_cast<int64_t>(n_qtok) * (doc_offsets[doc + 1] - doc_offsets[doc]);
                h.push(ex, doc);
                tau = h.threshold();
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    int64_t tot_pruned = 0, tot_sv = 0;
    if (workers <= 1) {
        process_q_range(0, Q, tot_pruned, tot_sv);
    } else if (Q == 1) {
        const int n_tasks = std::min(workers, std::max(1, num_docs / 256));
        int qt0 = q_offsets[0], qt1 = q_offsets[1];
        int n_qtok = std::max(1, qt1 - qt0);
        float t_eff = exact_det ? 0.0f : (t_sigma / std::sqrt(static_cast<float>(n_qtok)));

        std::vector<float> est_par(static_cast<size_t>(std::max(1, num_docs)), -1e30f);
        std::vector<float> ub_par(static_cast<size_t>(std::max(1, num_docs)), -1e30f);
        std::vector<ScoreId> partial_seed(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_seed_sz(static_cast<size_t>(n_tasks), 0);

        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK sd;
            sd.init(partial_seed.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) continue;
                float est, ub;
                eval_stage1_doc(qt0, qt1, doc, t_eff, est, ub);
                est_par[doc] = est;
                ub_par[doc] = ub;
                sd.push(est, doc);
            }
            partial_seed_sz[tid] = sd.size;
        });

        std::vector<ScoreId> all_seeds;
        all_seeds.reserve(static_cast<size_t>(n_tasks) * eff_k);
        for (int tid = 0; tid < n_tasks; ++tid) {
            const ScoreId* src = partial_seed.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_seed_sz[tid]; ++j) all_seeds.push_back(src[j]);
        }
        std::sort(all_seeds.begin(), all_seeds.end(), better_than);
        int n_seed = std::min(eff_k, static_cast<int>(all_seeds.size()));
        std::vector<ScoreId> seed_exact(static_cast<size_t>(std::max(1, eff_k)));
        FlatTopK h_seed;
        h_seed.init(seed_exact.data(), eff_k);
        for (int si = 0; si < n_seed; ++si) {
            int doc = all_seeds[si].id;
            float ex = score_doc_exact(qt0, qt1, doc);
            tot_sv += static_cast<int64_t>(n_qtok) * (doc_offsets[doc + 1] - doc_offsets[doc]);
            h_seed.push(ex, doc);
            ub_par[doc] = -1e30f;
        }
        const float seed_tau = h_seed.threshold();
        std::vector<ScoreId> partial_res(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_sz(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);

        run_parallel(n_tasks, [&](int tid) {
            int d0 = (tid * num_docs) / n_tasks, d1 = ((tid + 1) * num_docs) / n_tasks;
            FlatTopK h;
            h.init(partial_res.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            float tau = seed_tau;
            int64_t lp = 0, lsv = 0;
            for (int doc = d0; doc < d1; ++doc) {
                if (doc_offsets[doc] >= doc_offsets[doc + 1]) continue;
                float ub = ub_par[doc];
                if (ub <= -1e29f) continue;
                if (ub < tau) {
                    lp += 1;
                    continue;
                }
                float ex = score_doc_exact(qt0, qt1, doc);
                lsv += static_cast<int64_t>(n_qtok) * (doc_offsets[doc + 1] - doc_offsets[doc]);
                h.push(ex, doc);
                float nt = h.threshold();
                if (nt > tau) tau = nt;
            }
            partial_sz[tid] = h.size; p_pruned[tid] = lp; p_sv[tid] = lsv;
        });

        std::vector<ScoreId> merged;
        merged.reserve(static_cast<size_t>(h_seed.size) + static_cast<size_t>(n_tasks) * eff_k);
        for (int i = 0; i < h_seed.size; ++i) merged.push_back(h_seed.buf[i]);
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
            const ScoreId* src = partial_res.data() + static_cast<size_t>(tid) * eff_k;
            for (int j = 0; j < partial_sz[tid]; ++j) merged.push_back(src[j]);
        }
        finalize_topk(merged.data(), static_cast<int>(merged.size()), eff_k, top_k, out_idx, out_sc);
    } else {
        const int n_tasks = std::min(workers, Q);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int q0 = (tid * Q) / n_tasks, q1 = ((tid + 1) * Q) / n_tasks;
            if (q0 < q1) process_q_range(q0, q1, p_pruned[tid], p_sv[tid]);
        });
        for (int tid = 0; tid < n_tasks; ++tid) {
            tot_pruned += p_pruned[tid]; tot_sv += p_sv[tid];
        }
    }
    if (out_stats != nullptr) {
        out_stats[0] = tot_pruned;
        out_stats[1] = tot_sv;
    }
}

}  // extern "C"
