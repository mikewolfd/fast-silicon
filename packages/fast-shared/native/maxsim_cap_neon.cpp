// Exact Zero-Sqrt MESC Spherical-Cap MaxSim Pruner (ARM64 NEON + Portable C++17 Fallback).
//
// Hardened standalone kernel promoted from Paper #7 (`maxsim_cap_neon_v3.cpp`, Blind Review PASS):
//   1. Exact cancellation-free chord-radius spherical-cap bound with zero-sqrt 4-FLOP predicate.
//   2. Dynamic std::vector<ScoreId> buffers everywhere (zero fixed top_k / thread stack arrays).
//   3. Guards empty documents (c_beg >= c_end, w0 >= w1), Q <= 0, top_k <= 0, num_docs <= 0,
//      zero-norm queries (q_norm == 0), and non-finite (NaN / +-Inf) scores across every loop.
//   4. 64-bit split arithmetic in parallel work partitioning (zero int32 overflow on large corpora).
//   5. Dimension-scaled conservative FP16 dot slack (`max(4e-6f, 2e-7f * D)`) for high-D portable safety.
//   6. Strict `verify_one_cap` validation before enabling the 1-cap fast path.
//   7. Portable C++17 fallback (IEEE-754 fp16 decode + scalar dot products + std::thread)
//      for non-ARM64 / non-Apple platforms or when compiled with -DMESC_FORCE_PORTABLE=1.

#if !defined(MESC_FORCE_PORTABLE) && (defined(__aarch64__) || defined(_M_ARM64))
#define MESC_USE_ARM64_NEON 1
#include <arm_neon.h>
#else
#define MESC_USE_ARM64_NEON 0
#endif

#if MESC_USE_ARM64_NEON && defined(__ARM_FEATURE_DOTPROD)
#define MESC_USE_NEON_DOTPROD 1
#else
#define MESC_USE_NEON_DOTPROD 0
#endif

#if MESC_USE_ARM64_NEON && (defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__APPLE__))
#define MESC_USE_NEON_FP16 1
#else
#define MESC_USE_NEON_FP16 0
#endif

#if defined(__APPLE__) && !defined(MESC_FORCE_PORTABLE)
#define MESC_USE_APPLE_GCD 1
#include <dispatch/dispatch.h>
#else
#define MESC_USE_APPLE_GCD 0
#include <system_error>
#include <thread>
#endif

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

inline void update_finite_max(float sc, float& mx, bool& has_finite) {
    if (std::isfinite(sc)) {
        if (!has_finite || sc > mx) {
            mx = sc;
            has_finite = true;
        }
    }
}

inline int split_bound(int tid, int n_tasks, int total) {
    return static_cast<int>(
        (static_cast<int64_t>(tid) * static_cast<int64_t>(total)) / static_cast<int64_t>(n_tasks)
    );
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
        if (cap <= 0 || !std::isfinite(sc)) return;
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

#if !MESC_USE_NEON_FP16
// Exact IEEE-754 binary16 -> binary32 bit conversion for portable non-ARM64 targets.
inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            uint32_t f_exp = (exp + (127u - 15u)) << 23;
            bits = sign | f_exp | (mant << 13);
        }
    } else if (exp == 31u) {
        // Inf or NaN
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t f_exp = (exp + (127u - 15u)) << 23;
        bits = sign | f_exp | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}
#endif

inline int32_t dot_i8_1q(const int8_t* __restrict__ q, const int8_t* __restrict__ d, int D) {
#if MESC_USE_NEON_DOTPROD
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
#else
    int32_t acc = 0;
    for (int k = 0; k < D; ++k) {
        acc += static_cast<int32_t>(q[k]) * static_cast<int32_t>(d[k]);
    }
    return acc;
#endif
}

inline void dot_i8_4q(
    const int8_t* __restrict__ q0, const int8_t* __restrict__ q1,
    const int8_t* __restrict__ q2, const int8_t* __restrict__ q3,
    const int8_t* __restrict__ d, int D, int32_t out[4]
) {
#if MESC_USE_NEON_DOTPROD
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
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int k = 0; k < D; ++k) {
        int32_t dv = static_cast<int32_t>(d[k]);
        s0 += static_cast<int32_t>(q0[k]) * dv;
        s1 += static_cast<int32_t>(q1[k]) * dv;
        s2 += static_cast<int32_t>(q2[k]) * dv;
        s3 += static_cast<int32_t>(q3[k]) * dv;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
#endif
}

inline float dot_f32_f16_1q(const float* __restrict__ q, const uint16_t* __restrict__ d_u16, int D) {
#if MESC_USE_NEON_FP16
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
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k = 0;
    for (; k + 4 <= D; k += 4) {
        a0 += q[k + 0] * fp16_bits_to_f32(d_u16[k + 0]);
        a1 += q[k + 1] * fp16_bits_to_f32(d_u16[k + 1]);
        a2 += q[k + 2] * fp16_bits_to_f32(d_u16[k + 2]);
        a3 += q[k + 3] * fp16_bits_to_f32(d_u16[k + 3]);
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (; k < D; ++k) acc += q[k] * fp16_bits_to_f32(d_u16[k]);
    return acc;
#endif
}

// Exact zero-sqrt 4-FLOP spherical-cap pruning predicate.
// Prunes iff s_hi * cos(alpha) + sqrt((1 - s_hi^2) * sin^2(alpha)) < tau_u - diff_slack.
inline bool cap_pruned_nosqrt(
    float s_raw,
    float ca,
    float sa2,
    float tau_u,
    float s_eps,
    float diff_slack = 3.0e-6f
) {
    if (!std::isfinite(s_raw) || !std::isfinite(ca) || !std::isfinite(sa2) || !std::isfinite(tau_u)) {
        return false;
    }
    if (tau_u <= 0.0f) return false;
    float s_hi = s_raw + s_eps;
    if (s_hi < -1.0f) s_hi = -1.0f;
    if (s_hi >= ca) return false;
    float diff = tau_u - s_hi * ca - diff_slack;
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

inline void fill_empty_topk(int Q, int top_k, int32_t* out_idx, float* out_sc) {
    const size_t total = static_cast<size_t>(Q) * static_cast<size_t>(top_k);
    for (size_t i = 0; i < total; ++i) {
        out_idx[i] = -1;
        out_sc[i] = -1e30f;
    }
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
#if MESC_USE_APPLE_GCD
    struct Ctx { Fn* f; };
    Ctx ctx{&fn};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        &ctx,
        [](void* p, size_t idx) { (*static_cast<Ctx*>(p)->f)(static_cast<int>(idx)); }
    );
#else
    struct ThreadJoinGuard {
        std::vector<std::thread> workers;
        ~ThreadJoinGuard() {
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
        }
    };
    ThreadJoinGuard guard;
    guard.workers.reserve(static_cast<size_t>(n_tasks - 1));
    int spawned_up_to = 1;
    for (int tid = 1; tid < n_tasks; ++tid) {
        try {
            guard.workers.emplace_back([&fn, tid]() { fn(tid); });
            spawned_up_to = tid + 1;
        } catch (const std::system_error&) {
            break;
        }
    }
    fn(0);
    for (int tid = spawned_up_to; tid < n_tasks; ++tid) {
        fn(tid);
    }
#endif
}

thread_local std::vector<float> tl_cap_s;
thread_local std::vector<ScoreId> tl_seed;
thread_local std::vector<ScoreId> tl_topk;

}  // namespace

extern "C" {

const char* mesc_kernel_isa() {
#if MESC_USE_NEON_DOTPROD && MESC_USE_NEON_FP16
    return "neon";
#else
    return "portable_cpp";
#endif
}

// Fail-closed MESC pruner auto-gate:
// Requires ALL of:
//   - num_queries == 1 (Q=1 interactive; never batched)
//   - n_threads == 1   (T=1 single-threaded; never multi-threaded)
//   - q_toks == 1      (single-vector query; never multi-token ColBERT)
//   - mean_subvecs >= 4.0f (multi-chunk passages)
//   - 0.0f <= med_alpha_mesc_deg <= 16.0f (tight contextual cap geometry)
//   - corpus_bytes > l2_cache_bytes (exceeds L2 so DRAM savings beat cap scan)
int mesc_should_use_cap_pruning(
    int num_queries,
    int n_threads,
    int q_toks,
    float mean_subvecs,
    float med_alpha_mesc_deg,
    int64_t corpus_bytes,
    int64_t l2_cache_bytes
) {
    if (num_queries != 1) return 0;
    if (n_threads != 1) return 0;
    if (q_toks != 1) return 0;
    if (!std::isfinite(mean_subvecs) || mean_subvecs < 4.0f) return 0;
    if (!std::isfinite(med_alpha_mesc_deg) || med_alpha_mesc_deg < 0.0f || med_alpha_mesc_deg > 16.0f) return 0;
    if (l2_cache_bytes < 0 || corpus_bytes <= l2_cache_bytes) return 0;
    return 1;
}

// ---------------------------------------------------------------------------
// Matched Unpruned Baselines (INT8 and FP16)
// ---------------------------------------------------------------------------

void mesc_baseline_int8_doc_topk(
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
    if (num_docs <= 0 || D <= 0) {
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
                bool hf0 = false, hf1 = false, hf2 = false, hf3 = false;
                for (int wi = w0; wi < w1; ++wi) {
                    int32_t d4[4];
                    dot_i8_4q(qr0, qr1, qr2, qr3, d_i8 + static_cast<size_t>(wi) * D, D, d4);
                    const float dsc = d_sc[wi];
                    update_finite_max(static_cast<float>(d4[0]) * (qs0 * dsc), m0, hf0);
                    update_finite_max(static_cast<float>(d4[1]) * (qs1 * dsc), m1, hf1);
                    update_finite_max(static_cast<float>(d4[2]) * (qs2 * dsc), m2, hf2);
                    update_finite_max(static_cast<float>(d4[3]) * (qs3 * dsc), m3, hf3);
                }
                if (hf0) h0.push(m0, doc);
                if (hf1) h1.push(m1, doc);
                if (hf2) h2.push(m2, doc);
                if (hf3) h3.push(m3, doc);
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
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    update_finite_max(sc, mx, has_finite);
                }
                if (has_finite) h.push(mx, doc);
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
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK h;
            h.init(partial.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    update_finite_max(sc, mx, has_finite);
                }
                if (has_finite) h.push(mx, doc);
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
            int q0 = split_bound(tid, n_tasks, qb) * 4;
            int q1 = std::min(Q, split_bound(tid + 1, n_tasks, qb) * 4);
            if (q0 < q1) run_q_range(q0, q1);
        });
    }
}

void mesc_baseline_fp16_doc_topk(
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
    if (num_docs <= 0 || D <= 0) {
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
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    update_finite_max(sc, mx, has_finite);
                }
                if (has_finite) h.push(mx, doc);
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
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK h;
            h.init(partial.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int w0 = doc_offsets[doc], w1 = doc_offsets[doc + 1];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    update_finite_max(sc, mx, has_finite);
                }
                if (has_finite) h.push(mx, doc);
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
            int q0 = split_bound(tid, n_tasks, Q);
            int q1 = split_bound(tid + 1, n_tasks, Q);
            if (q0 < q1) run_q_range(q0, q1);
        });
    }
}

// ---------------------------------------------------------------------------
// Exact Zero-Sqrt Spherical-Cap Pruned Kernels (INT8 -> INT8 and INT8 -> FP16)
// ---------------------------------------------------------------------------

void mesc_pruned_i8cap_int8_doc_topk(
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
    if (num_docs <= 0 || D <= 0 || num_caps < 0) {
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

            float* cs0 = tl_cap_s.data() + static_cast<size_t>(0) * std::max(1, num_caps);
            float* cs1 = tl_cap_s.data() + static_cast<size_t>(1) * std::max(1, num_caps);
            float* cs2 = tl_cap_s.data() + static_cast<size_t>(2) * std::max(1, num_caps);
            float* cs3 = tl_cap_s.data() + static_cast<size_t>(3) * std::max(1, num_caps);

            FlatTopK s0, s1, s2, s3;
            s0.init(tl_seed.data() + 0 * eff_k, eff_k);
            s1.init(tl_seed.data() + 1 * eff_k, eff_k);
            s2.init(tl_seed.data() + 2 * eff_k, eff_k);
            s3.init(tl_seed.data() + 3 * eff_k, eff_k);

            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    int32_t d4[4];
                    dot_i8_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(doc) * D, D, d4);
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
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    float p0 = -1e30f, p1 = -1e30f, p2 = -1e30f, p3 = -1e30f;
                    bool hc0 = false, hc1 = false, hc2 = false, hc3 = false;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        int32_t d4[4];
                        dot_i8_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(ci) * D, D, d4);
                        const float csc = cap_sc_unit[ci];
                        float v0 = static_cast<float>(d4[0]) * (qu0 * csc);
                        float v1 = static_cast<float>(d4[1]) * (qu1 * csc);
                        float v2 = static_cast<float>(d4[2]) * (qu2 * csc);
                        float v3 = static_cast<float>(d4[3]) * (qu3 * csc);
                        cs0[ci] = v0; cs1[ci] = v1; cs2[ci] = v2; cs3[ci] = v3;
                        update_finite_max(v0, p0, hc0);
                        update_finite_max(v1, p1, hc1);
                        update_finite_max(v2, p2, hc2);
                        update_finite_max(v3, p3, hc3);
                    }
                    if (hc0) s0.push(p0, doc);
                    if (hc1) s1.push(p1, doc);
                    if (hc2) s2.push(p2, doc);
                    if (hc3) s3.push(p3, doc);
                }
            }

            const FlatTopK* seeds[4] = {&s0, &s1, &s2, &s3};
            float* cs_arr[4] = {cs0, cs1, cs2, cs3};
            for (int lane = 0; lane < 4; ++lane) {
                const int qidx = qi + lane;
                const int8_t* qr = q_i8 + static_cast<size_t>(qidx) * D;
                const float qs = q_sc[qidx];
                const float qell = q_norm[qidx] * ell_max;
                const bool can_prune = std::isfinite(qell) && (qell > 1e-12f);
                const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
                float* cs = cs_arr[lane];
                FlatTopK h;
                h.init(tl_topk.data(), eff_k);

                const FlatTopK& sd = *seeds[lane];
                for (int si = 0; si < sd.size; ++si) {
                    int doc = sd.buf[si].id;
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                    if (w0 >= w1) continue;
                    float mx = -1e30f;
                    bool has_finite = false;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        update_finite_max(sc, mx, has_finite);
                    }
                    loc_sv += (w1 - w0);
                    if (has_finite) h.push(mx, doc);
                    for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
                }

                float tau_u = (h.threshold() - 1e-6f) * inv_qell;
                if (is_one_cap) {
                    for (int doc = 0; doc < num_docs; ++doc) {
                        int w0 = cap_sub_offsets[doc], w1 = cap_sub_offsets[doc + 1];
                        if (w0 >= w1) continue;
                        float sr = cs[doc];
                        if (sr < -50.0f) continue;
                        if (can_prune && cap_pruned_nosqrt(sr, cap_cos[doc], cap_sin2[doc], tau_u, kSEps)) {
                            loc_pruned += 1;
                            continue;
                        }
                        float mx = -1e30f;
                        bool has_finite = false;
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                            update_finite_max(sc, mx, has_finite);
                        }
                        loc_sv += (w1 - w0);
                        if (has_finite) {
                            h.push(mx, doc);
                            tau_u = (h.threshold() - 1e-6f) * inv_qell;
                        }
                    }
                } else {
                    for (int doc = 0; doc < num_docs; ++doc) {
                        int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                        if (c_beg >= c_end) continue;
                        if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                        if (cs[c_beg] < -50.0f) continue;
                        bool any_live = false;
                        bool has_finite = false;
                        float mx = -1e30f;
                        for (int ci = c_beg; ci < c_end; ++ci) {
                            int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                            if (w0 >= w1) continue;
                            if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                            any_live = true;
                            for (int wi = w0; wi < w1; ++wi) {
                                float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                                update_finite_max(sc, mx, has_finite);
                            }
                            loc_sv += (w1 - w0);
                        }
                        if (!any_live) {
                            loc_pruned += 1;
                        } else if (has_finite) {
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
            const bool can_prune = std::isfinite(qell) && (qell > 1e-12f);
            const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
            float* cs = tl_cap_s.data();
            FlatTopK sd;
            sd.init(tl_seed.data(), eff_k);

            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(doc) * D, D)) * (qu * cap_sc_unit[doc]);
                    cs[doc] = v0;
                    sd.push(v0, doc);
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    float p0 = -1e30f;
                    bool hc0 = false;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                        cs[ci] = v0;
                        update_finite_max(v0, p0, hc0);
                    }
                    if (hc0) sd.push(p0, doc);
                }
            }

            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int si = 0; si < sd.size; ++si) {
                int doc = sd.buf[si].id;
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                    update_finite_max(sc, mx, has_finite);
                }
                loc_sv += (w1 - w0);
                if (has_finite) h.push(mx, doc);
                for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
            }

            float tau_u = (h.threshold() - 1e-6f) * inv_qell;
            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int w0 = cap_sub_offsets[doc], w1 = cap_sub_offsets[doc + 1];
                    if (w0 >= w1) continue;
                    float sr = cs[doc];
                    if (sr < -50.0f) continue;
                    if (can_prune && cap_pruned_nosqrt(sr, cap_cos[doc], cap_sin2[doc], tau_u, kSEps)) {
                        loc_pruned += 1;
                        continue;
                    }
                    float mx = -1e30f;
                    bool has_finite = false;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        update_finite_max(sc, mx, has_finite);
                    }
                    loc_sv += (w1 - w0);
                    if (has_finite) {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - 1e-6f) * inv_qell;
                    }
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    if (cs[c_beg] < -50.0f) continue;
                    bool any_live = false;
                    bool has_finite = false;
                    float mx = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                        if (w0 >= w1) continue;
                        if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                        any_live = true;
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                            update_finite_max(sc, mx, has_finite);
                        }
                        loc_sv += (w1 - w0);
                    }
                    if (!any_live) {
                        loc_pruned += 1;
                    } else if (has_finite) {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - 1e-6f) * inv_qell;
                    }
                }
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    int64_t tot_pruned = 0, tot_sv = 0;
    const int W = (num_caps > 0) ? cap_sub_offsets[num_caps] : 0;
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
        const bool can_prune = std::isfinite(qell) && (qell > 1e-12f);
        const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
        run_parallel(n_tasks, [&](int tid) {
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK sd;
            sd.init(partial_seed.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                float p0 = -1e30f;
                bool hc0 = false;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                    cap_s_par[ci] = v0;
                    update_finite_max(v0, p0, hc0);
                }
                if (hc0) sd.push(p0, doc);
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
            if (w0 >= w1) continue;
            float mx = -1e30f;
            bool has_finite = false;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                update_finite_max(sc, mx, has_finite);
            }
            tot_sv += (w1 - w0);
            if (has_finite) h_seed.push(mx, doc);
            for (int ci = c_beg; ci < c_end; ++ci) cap_s_par[ci] = -100.0f;
        }
        const float seed_tau_u = (h_seed.threshold() - 1e-6f) * inv_qell;
        std::vector<ScoreId> partial_res(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_sz(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK h;
            h.init(partial_res.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            float tau_u = seed_tau_u;
            int64_t lp = 0, lsv = 0;
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                if (cap_s_par[c_beg] < -50.0f) continue;
                bool any_live = false;
                bool has_finite = false;
                float mx = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                    if (w0 >= w1) continue;
                    if (can_prune && cap_pruned_nosqrt(cap_s_par[ci], cap_cos[ci], cap_sin2[ci], tau_u, kSEps)) continue;
                    any_live = true;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = static_cast<float>(dot_i8_1q(qr, d_i8 + static_cast<size_t>(wi) * D, D)) * (qs * d_sc[wi]);
                        update_finite_max(sc, mx, has_finite);
                    }
                    lsv += (w1 - w0);
                }
                if (!any_live) {
                    lp += 1;
                } else if (has_finite) {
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
            int q0 = split_bound(tid, n_tasks, qb) * 4;
            int q1 = std::min(Q, split_bound(tid + 1, n_tasks, qb) * 4);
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

void mesc_pruned_i8cap_fp16_doc_topk(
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
    if (num_docs <= 0 || D <= 0 || num_caps < 0) {
        fill_empty_topk(Q, top_k, out_idx, out_sc);
        if (out_stats != nullptr) { out_stats[0] = 0; out_stats[1] = 0; }
        return;
    }
    const int eff_k = std::min(top_k, num_docs);
    const int workers = std::max(1, n_threads);
    const bool is_one_cap = verify_one_cap(doc_cap_offsets, num_docs, num_caps);
    // Dimension-scaled conservative slack absorbs high-D portable scalar vs FMA FP32 rounding.
    const float fp16_slack = std::max(4.0e-6f, 2.0e-7f * static_cast<float>(std::max(1, D)));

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
            float* cs0 = tl_cap_s.data() + static_cast<size_t>(0) * std::max(1, num_caps);
            float* cs1 = tl_cap_s.data() + static_cast<size_t>(1) * std::max(1, num_caps);
            float* cs2 = tl_cap_s.data() + static_cast<size_t>(2) * std::max(1, num_caps);
            float* cs3 = tl_cap_s.data() + static_cast<size_t>(3) * std::max(1, num_caps);
            FlatTopK s0, s1, s2, s3;
            s0.init(tl_seed.data() + 0 * eff_k, eff_k);
            s1.init(tl_seed.data() + 1 * eff_k, eff_k);
            s2.init(tl_seed.data() + 2 * eff_k, eff_k);
            s3.init(tl_seed.data() + 3 * eff_k, eff_k);

            for (int doc = 0; doc < num_docs; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                float p0 = -1e30f, p1 = -1e30f, p2 = -1e30f, p3 = -1e30f;
                bool hc0 = false, hc1 = false, hc2 = false, hc3 = false;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    int32_t d4[4];
                    dot_i8_4q(qr0, qr1, qr2, qr3, cap_i8 + static_cast<size_t>(ci) * D, D, d4);
                    const float csc = cap_sc_unit[ci];
                    float v0 = static_cast<float>(d4[0]) * (qu0 * csc);
                    float v1 = static_cast<float>(d4[1]) * (qu1 * csc);
                    float v2 = static_cast<float>(d4[2]) * (qu2 * csc);
                    float v3 = static_cast<float>(d4[3]) * (qu3 * csc);
                    cs0[ci] = v0; cs1[ci] = v1; cs2[ci] = v2; cs3[ci] = v3;
                    update_finite_max(v0, p0, hc0);
                    update_finite_max(v1, p1, hc1);
                    update_finite_max(v2, p2, hc2);
                    update_finite_max(v3, p3, hc3);
                }
                if (hc0) s0.push(p0, doc);
                if (hc1) s1.push(p1, doc);
                if (hc2) s2.push(p2, doc);
                if (hc3) s3.push(p3, doc);
            }

            const FlatTopK* seeds[4] = {&s0, &s1, &s2, &s3};
            float* cs_arr[4] = {cs0, cs1, cs2, cs3};
            for (int lane = 0; lane < 4; ++lane) {
                const int qidx = qi + lane;
                const float* qf = q_f32 + static_cast<size_t>(qidx) * D;
                const float qell = q_f32_norm[qidx] * ell_max;
                const float seps = q_quant_err[qidx] + 3.0e-5f;
                const bool can_prune = std::isfinite(qell) && (qell > 1e-12f) && std::isfinite(seps);
                const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
                float* cs = cs_arr[lane];
                FlatTopK h;
                h.init(tl_topk.data(), eff_k);
                const FlatTopK& sd = *seeds[lane];
                for (int si = 0; si < sd.size; ++si) {
                    int doc = sd.buf[si].id;
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                    if (w0 >= w1) continue;
                    float mx = -1e30f;
                    bool has_finite = false;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        update_finite_max(sc, mx, has_finite);
                    }
                    loc_sv += (w1 - w0);
                    if (has_finite) h.push(mx, doc);
                    for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
                }
                float tau_u = (h.threshold() - fp16_slack) * inv_qell;
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    if (cs[c_beg] < -50.0f) continue;
                    bool any_live = false;
                    bool has_finite = false;
                    float mx = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                        if (w0 >= w1) continue;
                        if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps, fp16_slack)) continue;
                        any_live = true;
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                            update_finite_max(sc, mx, has_finite);
                        }
                        loc_sv += (w1 - w0);
                    }
                    if (!any_live) {
                        loc_pruned += 1;
                    } else if (has_finite) {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - fp16_slack) * inv_qell;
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
            const float seps = q_quant_err[qi] + 3.0e-5f;
            const bool can_prune = std::isfinite(qell) && (qell > 1e-12f) && std::isfinite(seps);
            const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
            float* cs = tl_cap_s.data();
            FlatTopK sd;
            sd.init(tl_seed.data(), eff_k);

            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    if (cap_sub_offsets[doc] >= cap_sub_offsets[doc + 1]) continue;
                    float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(doc) * D, D)) * (qu * cap_sc_unit[doc]);
                    cs[doc] = v0;
                    sd.push(v0, doc);
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    float p0 = -1e30f;
                    bool hc0 = false;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                        cs[ci] = v0;
                        update_finite_max(v0, p0, hc0);
                    }
                    if (hc0) sd.push(p0, doc);
                }
            }

            FlatTopK h;
            h.init(tl_topk.data(), eff_k);
            for (int si = 0; si < sd.size; ++si) {
                int doc = sd.buf[si].id;
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                int w0 = cap_sub_offsets[c_beg], w1 = cap_sub_offsets[c_end];
                if (w0 >= w1) continue;
                float mx = -1e30f;
                bool has_finite = false;
                for (int wi = w0; wi < w1; ++wi) {
                    float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                    update_finite_max(sc, mx, has_finite);
                }
                loc_sv += (w1 - w0);
                if (has_finite) h.push(mx, doc);
                for (int ci = c_beg; ci < c_end; ++ci) cs[ci] = -100.0f;
            }
            float tau_u = (h.threshold() - fp16_slack) * inv_qell;
            if (is_one_cap) {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int w0 = cap_sub_offsets[doc], w1 = cap_sub_offsets[doc + 1];
                    if (w0 >= w1) continue;
                    float sr = cs[doc];
                    if (sr < -50.0f) continue;
                    if (can_prune && cap_pruned_nosqrt(sr, cap_cos[doc], cap_sin2[doc], tau_u, seps, fp16_slack)) {
                        loc_pruned += 1;
                        continue;
                    }
                    float mx = -1e30f;
                    bool has_finite = false;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        update_finite_max(sc, mx, has_finite);
                    }
                    loc_sv += (w1 - w0);
                    if (has_finite) {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - fp16_slack) * inv_qell;
                    }
                }
            } else {
                for (int doc = 0; doc < num_docs; ++doc) {
                    int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                    if (c_beg >= c_end) continue;
                    if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                    if (cs[c_beg] < -50.0f) continue;
                    bool any_live = false;
                    bool has_finite = false;
                    float mx = -1e30f;
                    for (int ci = c_beg; ci < c_end; ++ci) {
                        int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                        if (w0 >= w1) continue;
                        if (can_prune && cap_pruned_nosqrt(cs[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps, fp16_slack)) continue;
                        any_live = true;
                        for (int wi = w0; wi < w1; ++wi) {
                            float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                            update_finite_max(sc, mx, has_finite);
                        }
                        loc_sv += (w1 - w0);
                    }
                    if (!any_live) {
                        loc_pruned += 1;
                    } else if (has_finite) {
                        h.push(mx, doc);
                        tau_u = (h.threshold() - fp16_slack) * inv_qell;
                    }
                }
            }
            finalize_topk(h.buf, h.size, eff_k, top_k, out_idx + static_cast<size_t>(qi) * top_k, out_sc + static_cast<size_t>(qi) * top_k);
        }
    };

    int64_t tot_pruned = 0, tot_sv = 0;
    const int W = (num_caps > 0) ? cap_sub_offsets[num_caps] : 0;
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
        const float seps = q_quant_err[0] + 3.0e-5f;
        const bool can_prune = std::isfinite(qell) && (qell > 1e-12f) && std::isfinite(seps);
        const float inv_qell = can_prune ? (1.0f / qell) : 0.0f;
        run_parallel(n_tasks, [&](int tid) {
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK sd;
            sd.init(partial_seed.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                float p0 = -1e30f;
                bool hc0 = false;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    float v0 = static_cast<float>(dot_i8_1q(qr, cap_i8 + static_cast<size_t>(ci) * D, D)) * (qu * cap_sc_unit[ci]);
                    cap_s_par[ci] = v0;
                    update_finite_max(v0, p0, hc0);
                }
                if (hc0) sd.push(p0, doc);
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
            if (w0 >= w1) continue;
            float mx = -1e30f;
            bool has_finite = false;
            for (int wi = w0; wi < w1; ++wi) {
                float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                update_finite_max(sc, mx, has_finite);
            }
            tot_sv += (w1 - w0);
            if (has_finite) h_seed.push(mx, doc);
            for (int ci = c_beg; ci < c_end; ++ci) cap_s_par[ci] = -100.0f;
        }
        const float seed_tau_u = (h_seed.threshold() - fp16_slack) * inv_qell;
        std::vector<ScoreId> partial_res(static_cast<size_t>(n_tasks) * std::max(1, eff_k));
        std::vector<int> partial_sz(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_pruned(static_cast<size_t>(n_tasks), 0);
        std::vector<int64_t> p_sv(static_cast<size_t>(n_tasks), 0);
        run_parallel(n_tasks, [&](int tid) {
            int d0 = split_bound(tid, n_tasks, num_docs);
            int d1 = split_bound(tid + 1, n_tasks, num_docs);
            FlatTopK h;
            h.init(partial_res.data() + static_cast<size_t>(tid) * eff_k, eff_k);
            float tau_u = seed_tau_u;
            int64_t lp = 0, lsv = 0;
            for (int doc = d0; doc < d1; ++doc) {
                int c_beg = doc_cap_offsets[doc], c_end = doc_cap_offsets[doc + 1];
                if (c_beg >= c_end) continue;
                if (cap_sub_offsets[c_beg] >= cap_sub_offsets[c_end]) continue;
                if (cap_s_par[c_beg] < -50.0f) continue;
                bool any_live = false;
                bool has_finite = false;
                float mx = -1e30f;
                for (int ci = c_beg; ci < c_end; ++ci) {
                    int w0 = cap_sub_offsets[ci], w1 = cap_sub_offsets[ci + 1];
                    if (w0 >= w1) continue;
                    if (can_prune && cap_pruned_nosqrt(cap_s_par[ci], cap_cos[ci], cap_sin2[ci], tau_u, seps, fp16_slack)) continue;
                    any_live = true;
                    for (int wi = w0; wi < w1; ++wi) {
                        float sc = dot_f32_f16_1q(qf, d_f16_u16 + static_cast<size_t>(wi) * D, D);
                        update_finite_max(sc, mx, has_finite);
                    }
                    lsv += (w1 - w0);
                }
                if (!any_live) {
                    lp += 1;
                } else if (has_finite) {
                    h.push(mx, doc);
                    float nu = (h.threshold() - fp16_slack) * inv_qell;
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
            int q0 = split_bound(tid, n_tasks, qb) * 4;
            int q1 = std::min(Q, split_bound(tid + 1, n_tasks, qb) * 4);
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

}  // extern "C"
