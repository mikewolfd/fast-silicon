// Thread-safe FP32 BGE-small-en-v1.5 CPU encoder:
// - Zero global mutable scratch buffers (per-handle leased workspaces strictly capped <= 128 MiB).
// - FP32 Apple Accelerate AMX cblas_sgemm (Dead-End Row 34: never hand-roll INT8 matvec over AMX).
// - Batched packed-token GEMMs + lossless blocked AMX cblas_sgemm SDPA (Br=64, Bc=128) + GCD dispatch_apply_f.
// - Portable Linux C++17 / optional OpenBLAS / persistent spin-then-park thread pool fallback.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define BGE_ARCH_ARM64 1
#else
#define BGE_ARCH_ARM64 0
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define BGE_ARCH_AVX2 1
#else
#define BGE_ARCH_AVX2 0
#endif

#if defined(__APPLE__) && (!defined(BGE_DISABLE_ACCELERATE) || !BGE_DISABLE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#define BGE_USE_ACCELERATE 1
#else
#define BGE_USE_ACCELERATE 0
#endif

#if !BGE_USE_ACCELERATE && defined(BGE_USE_OPENBLAS) && BGE_USE_OPENBLAS
#include <cblas.h>
extern "C" void openblas_set_num_threads(int num_threads);
#define BGE_HAS_OPENBLAS 1
#else
#define BGE_HAS_OPENBLAS 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BGE_PUBLIC __attribute__((visibility("default")))
#else
#define BGE_PUBLIC
#endif

#include "bge_cpu_query.h"

namespace {

static constexpr int kNumLayers = 12;
static constexpr int kHidden = 384;
static constexpr int kNumHeads = 12;
static constexpr int kHeadDim = 32;
static constexpr int kInter = 1536;
static constexpr int kQkvDim = 1152;
static constexpr float kLnEps = 1e-12f;
static constexpr float kInvSqrt32 = 0.17677669529663687f;

static constexpr uint64_t kMaxWsBytes = 128ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kTargetSingleWsBytes = 64ULL * 1024ULL * 1024ULL;

static constexpr int kAmxSdpaMinS = 33;
static constexpr int kAmxSdpaBr = 64;
static constexpr int kAmxSdpaBc = 128;
static constexpr size_t kAmxSdpaSBaseFloats = static_cast<size_t>(kAmxSdpaBr) * kAmxSdpaBc; // 8192
static constexpr size_t kAmxSdpaMlFloats = 128ULL; // m_row[64] + l_row[64]
static constexpr size_t kAmxSdpaOFloats = static_cast<size_t>(kAmxSdpaBr) * kHeadDim;      // 2048

static inline size_t round_up_128(size_t bytes) {
    if (bytes < 128ULL) bytes = 128ULL;
    return (bytes + 127ULL) & ~127ULL;
}

static inline size_t sdpa_worker_floats(int max_sl) {
    size_t s_floats = kAmxSdpaSBaseFloats;
    const size_t need_s = (static_cast<size_t>(max_sl > 1 ? max_sl : 1) + 31ULL) & ~31ULL;
    if (need_s > s_floats) s_floats = need_s;
    const size_t total = s_floats + kAmxSdpaMlFloats + kAmxSdpaOFloats;
    return (total + 31ULL) & ~31ULL;
}

static inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

#if !BGE_USE_ACCELERATE
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ volatile("yield" ::: "memory");
#endif
}
#endif

// ---------------------------------------------------------------------------
// Hardware thread count detection (P-cores on macOS, cgroup-aware on Linux)
// ---------------------------------------------------------------------------
#if defined(__linux__)
static int parse_cgroup_v2_file(const char* path) {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char buf[128];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    if (n == 0 || std::strncmp(buf, "max", 3) == 0) return 0;
    long long quota = 0, period = 0;
    if (std::sscanf(buf, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0) {
        long long lim = (quota + period - 1) / period;
        if (lim < 1) lim = 1;
        if (lim > 64) lim = 64;
        return static_cast<int>(lim);
    }
    return 0;
}

static int parse_cgroup_v1_files(const char* q_path, const char* p_path) {
    std::FILE* fq = std::fopen(q_path, "r");
    if (!fq) return 0;
    long long quota = -1;
    const int rq = std::fscanf(fq, "%lld", &quota);
    std::fclose(fq);
    if (rq != 1 || quota <= 0) return 0;
    std::FILE* fp = std::fopen(p_path, "r");
    if (!fp) return 0;
    long long period = 0;
    const int rp = std::fscanf(fp, "%lld", &period);
    std::fclose(fp);
    if (rp != 1 || period <= 0) return 0;
    long long lim = (quota + period - 1) / period;
    if (lim < 1) lim = 1;
    if (lim > 64) lim = 64;
    return static_cast<int>(lim);
}

static int detect_cgroup_limit() {
    int best = 0;
    auto consider = [&](int lim) {
        if (lim > 0 && (best == 0 || lim < best)) best = lim;
    };
    consider(parse_cgroup_v2_file("/sys/fs/cgroup/cpu.max"));
    std::FILE* fself = std::fopen("/proc/self/cgroup", "r");
    if (fself) {
        char line[512];
        while (std::fgets(line, sizeof(line), fself)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                char* rel = line + 3;
                while (*rel == '/') ++rel;
                size_t len = std::strlen(rel);
                while (len > 0 && (rel[len - 1] == '\n' || rel[len - 1] == '\r')) rel[--len] = '\0';
                if (len > 0 && len < 400) {
                    char path[512];
                    std::snprintf(path, sizeof(path), "/sys/fs/cgroup/%s/cpu.max", rel);
                    consider(parse_cgroup_v2_file(path));
                }
                break;
            }
        }
        std::fclose(fself);
    }
    consider(parse_cgroup_v1_files(
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    ));
    return best;
}
#else
static int detect_cgroup_limit() { return 0; }
#endif

static int detect_threads() {
    int threads = 0;
#if defined(__APPLE__)
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        threads = pcores;
    }
#endif
    if (threads <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        threads = hw > 0u ? static_cast<int>(hw) : 4;
    }
    const int cg = detect_cgroup_limit();
    if (cg > 0 && cg < threads) threads = cg;
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    return threads;
}

// ---------------------------------------------------------------------------
// Parallel dispatch: GCD dispatch_apply_f on macOS, spin-then-park pool on Linux
// ---------------------------------------------------------------------------
static thread_local bool g_bge_in_parallel = false;

#if !BGE_USE_ACCELERATE
struct alignas(64) BgeWorkerSlot {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<uint64_t> done_gen{0};
    std::atomic<bool> worker_parked{false};
    std::atomic<bool> main_waiting{false};
    std::atomic<bool> stop{false};
    uint64_t host_gen = 0;
    std::thread th;
};

struct BgePersistentPool {
    std::mutex dispatch_mu;
    std::vector<BgeWorkerSlot*> slots;
    void (*cur_fn)(void*, int) = nullptr;
    void* cur_ctx = nullptr;
    pid_t owner_pid = 0;

    static constexpr int kWorkerSpinIters = 12000;
    static constexpr int kMainSpinIters = 20000;

    explicit BgePersistentPool(int init_workers) : owner_pid(getpid()) {
        const int target = init_workers < 0 ? 0 : (init_workers > 63 ? 63 : init_workers);
        slots.reserve(static_cast<size_t>(target));
        for (int w = 0; w < target; ++w) spawn_one(w);
    }

    void spawn_one(int worker_id) {
        auto* sl = new BgeWorkerSlot();
        slots.push_back(sl);
        sl->th = std::thread([this, sl, worker_id]() { worker_loop(sl, worker_id); });
    }

    void ensure_workers(int needed) {
        if (needed <= static_cast<int>(slots.size())) return;
        const int target = needed > 63 ? 63 : needed;
        while (static_cast<int>(slots.size()) < target) {
            spawn_one(static_cast<int>(slots.size()));
        }
    }

    void worker_loop(BgeWorkerSlot* sl, int worker_id) {
        uint64_t seen_gen = 0;
        while (true) {
            uint64_t g = sl->job_gen.load(std::memory_order_acquire);
            if (g == seen_gen && !sl->stop.load(std::memory_order_acquire)) {
                for (int s = 0; s < kWorkerSpinIters; ++s) {
                    cpu_relax();
                    g = sl->job_gen.load(std::memory_order_acquire);
                    if (g != seen_gen || sl->stop.load(std::memory_order_acquire)) break;
                }
            }
            if (g == seen_gen && !sl->stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sl->mu);
                sl->worker_parked.store(true, std::memory_order_seq_cst);
                sl->cv_work.wait(lk, [&]() {
                    return sl->stop.load(std::memory_order_seq_cst) ||
                           sl->job_gen.load(std::memory_order_seq_cst) != seen_gen;
                });
                sl->worker_parked.store(false, std::memory_order_release);
                g = sl->job_gen.load(std::memory_order_acquire);
            }
            if (sl->stop.load(std::memory_order_acquire)) return;
            seen_gen = g;
            void (*fn)(void*, int) = cur_fn;
            void* ctx = cur_ctx;
            g_bge_in_parallel = true;
            fn(ctx, worker_id + 1);
            g_bge_in_parallel = false;
            sl->done_gen.store(seen_gen, std::memory_order_seq_cst);
            if (sl->main_waiting.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(sl->mu);
                sl->cv_done.notify_one();
            }
        }
    }

    void run(int n_tasks, void (*fn)(void*, int), void* ctx) {
        std::lock_guard<std::mutex> call_lk(dispatch_mu);
        const int want_workers = (n_tasks - 1 > 63) ? 63 : (n_tasks - 1);
        ensure_workers(want_workers);
        const int n_active = (want_workers < static_cast<int>(slots.size()))
                                 ? want_workers
                                 : static_cast<int>(slots.size());
        if (n_active <= 0) {
            g_bge_in_parallel = true;
            for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
            g_bge_in_parallel = false;
            return;
        }
        cur_fn = fn;
        cur_ctx = ctx;
        for (int w = 0; w < n_active; ++w) {
            BgeWorkerSlot* sl = slots[static_cast<size_t>(w)];
            const uint64_t next_g = ++sl->host_gen;
            sl->job_gen.store(next_g, std::memory_order_seq_cst);
            if (sl->worker_parked.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(sl->mu);
                sl->cv_work.notify_one();
            }
        }
        g_bge_in_parallel = true;
        fn(ctx, 0);
        for (int t = n_active + 1; t < n_tasks; ++t) fn(ctx, t);
        g_bge_in_parallel = false;

        for (int w = 0; w < n_active; ++w) {
            BgeWorkerSlot* sl = slots[static_cast<size_t>(w)];
            const uint64_t want_g = sl->host_gen;
            if (sl->done_gen.load(std::memory_order_acquire) == want_g) continue;
            bool done = false;
            for (int s = 0; s < kMainSpinIters; ++s) {
                if (sl->done_gen.load(std::memory_order_acquire) == want_g) {
                    done = true;
                    break;
                }
                cpu_relax();
            }
            if (!done) {
                std::unique_lock<std::mutex> lk(sl->mu);
                sl->main_waiting.store(true, std::memory_order_seq_cst);
                sl->cv_done.wait(lk, [&]() { return sl->done_gen.load(std::memory_order_seq_cst) == want_g; });
                sl->main_waiting.store(false, std::memory_order_release);
            }
        }
    }
};

static pthread_mutex_t g_pool_init_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;
static std::atomic<BgePersistentPool*> g_pool{nullptr};

static void bge_atfork_prepare() {
    pthread_mutex_lock(&g_pool_init_mu);
    BgePersistentPool* pool = g_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        pool->dispatch_mu.lock();
        for (BgeWorkerSlot* sl : pool->slots) sl->mu.lock();
    }
}

static void bge_atfork_parent() {
    BgePersistentPool* pool = g_pool.load(std::memory_order_acquire);
    if (pool != nullptr) {
        for (size_t i = pool->slots.size(); i > 0; --i) pool->slots[i - 1]->mu.unlock();
        pool->dispatch_mu.unlock();
    }
    pthread_mutex_unlock(&g_pool_init_mu);
}

static void bge_atfork_child() {
    g_pool.store(nullptr, std::memory_order_release);
    g_bge_in_parallel = false;
    pthread_mutex_unlock(&g_pool_init_mu);
}

static void register_atfork() {
    pthread_atfork(bge_atfork_prepare, bge_atfork_parent, bge_atfork_child);
}

static BgePersistentPool* get_pool(int min_workers) {
    pthread_once(&g_atfork_once, register_atfork);
    const pid_t self_pid = getpid();
    BgePersistentPool* pool = g_pool.load(std::memory_order_acquire);
    if (pool != nullptr && pool->owner_pid == self_pid) return pool;
    pthread_mutex_lock(&g_pool_init_mu);
    pool = g_pool.load(std::memory_order_relaxed);
    if (pool == nullptr || pool->owner_pid != self_pid) {
        const int def_w = detect_threads() - 1;
        const int init_w = (min_workers > def_w) ? min_workers : def_w;
        pool = new BgePersistentPool(init_w > 0 ? init_w : 1);
        g_pool.store(pool, std::memory_order_release);
    }
    pthread_mutex_unlock(&g_pool_init_mu);
    return pool;
}
#endif

static inline void bge_parallel_for(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 1) {
        if (n_tasks == 1) fn(ctx, 0);
        return;
    }
    if (g_bge_in_parallel) {
        for (int t = 0; t < n_tasks; ++t) fn(ctx, t);
        return;
    }
#if BGE_USE_ACCELERATE
    struct GcdWrap {
        void (*fn)(void*, int);
        void* ctx;
    } w{fn, ctx};
    dispatch_apply_f(
        static_cast<size_t>(n_tasks),
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        &w,
        [](void* raw, size_t idx) noexcept {
            const auto* wp = static_cast<const GcdWrap*>(raw);
            g_bge_in_parallel = true;
            wp->fn(wp->ctx, static_cast<int>(idx));
            g_bge_in_parallel = false;
        }
    );
#else
    BgePersistentPool* pool = get_pool(n_tasks - 1);
    pool->run(n_tasks, fn, ctx);
#endif
}

// ---------------------------------------------------------------------------
// 128-byte aligned monotonic buffer with exact byte accounting
// ---------------------------------------------------------------------------
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;
    size_t alloc_bytes = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { clear(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count), alloc_bytes(o.alloc_bytes) {
        o.ptr = nullptr;
        o.count = 0;
        o.alloc_bytes = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            clear();
            ptr = o.ptr;
            count = o.count;
            alloc_bytes = o.alloc_bytes;
            o.ptr = nullptr;
            o.count = 0;
            o.alloc_bytes = 0;
        }
        return *this;
    }

    void clear() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        count = 0;
        alloc_bytes = 0;
    }

    void resize(size_t n) {
        if (n <= count && ptr != nullptr) return;
        clear();
        if (n == 0) return;
        const size_t bytes = round_up_128(n * sizeof(T));
        void* p = nullptr;
        if (posix_memalign(&p, 128, bytes) != 0 || !p) {
            std::abort();
        }
        ptr = static_cast<T*>(p);
        count = bytes / sizeof(T);
        alloc_bytes = bytes;
    }

    uint64_t bytes() const { return static_cast<uint64_t>(alloc_bytes); }
};

// ---------------------------------------------------------------------------
// FP32 GEMM: Apple Accelerate AMX > OpenBLAS > Portable tiled SIMD C++17
// ---------------------------------------------------------------------------
#if !BGE_USE_ACCELERATE

static inline float dot_f32_portable(const float* a, const float* b, int K) {
#if BGE_ARCH_ARM64
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k + 0), vld1q_f32(b + k + 0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8), vld1q_f32(b + k + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; k + 4 <= K; k += 4) {
        sum = vfmaq_f32(sum, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float out = vaddvq_f32(sum);
    for (; k < K; ++k) out += a[k] * b[k];
    return out;
#elif BGE_ARCH_AVX2
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1);
    }
    __m256 sum = _mm256_add_ps(s0, s1);
    for (; k + 8 <= K; k += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), sum);
    }
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    float out = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    for (; k < K; ++k) out += a[k] * b[k];
    return out;
#else
    float out = 0.0f;
    for (int k = 0; k < K; ++k) out += a[k] * b[k];
    return out;
#endif
}

static inline void gemm_nt_range(
    int m0, int m1, int N, int K,
    float alpha, const float* A, int lda, const float* B, int ldb,
    float beta, float* C, int ldc
) {
    // 4x4 register-blocked inner loop over rows of A and rows of B (B is transposed).
    int i = m0;
    for (; i + 4 <= m1; i += 4) {
        const float* a0 = A + static_cast<size_t>(i + 0) * lda;
        const float* a1 = A + static_cast<size_t>(i + 1) * lda;
        const float* a2 = A + static_cast<size_t>(i + 2) * lda;
        const float* a3 = A + static_cast<size_t>(i + 3) * lda;
        float* c0 = C + static_cast<size_t>(i + 0) * ldc;
        float* c1 = C + static_cast<size_t>(i + 1) * ldc;
        float* c2 = C + static_cast<size_t>(i + 2) * ldc;
        float* c3 = C + static_cast<size_t>(i + 3) * ldc;

        int j = 0;
        for (; j + 4 <= N; j += 4) {
            const float* b0 = B + static_cast<size_t>(j + 0) * ldb;
            const float* b1 = B + static_cast<size_t>(j + 1) * ldb;
            const float* b2 = B + static_cast<size_t>(j + 2) * ldb;
            const float* b3 = B + static_cast<size_t>(j + 3) * ldb;
#if BGE_ARCH_ARM64
            float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f), acc02 = vdupq_n_f32(0.0f), acc03 = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f), acc12 = vdupq_n_f32(0.0f), acc13 = vdupq_n_f32(0.0f);
            float32x4_t acc20 = vdupq_n_f32(0.0f), acc21 = vdupq_n_f32(0.0f), acc22 = vdupq_n_f32(0.0f), acc23 = vdupq_n_f32(0.0f);
            float32x4_t acc30 = vdupq_n_f32(0.0f), acc31 = vdupq_n_f32(0.0f), acc32 = vdupq_n_f32(0.0f), acc33 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                const float32x4_t vb0 = vld1q_f32(b0 + k);
                const float32x4_t vb1 = vld1q_f32(b1 + k);
                const float32x4_t vb2 = vld1q_f32(b2 + k);
                const float32x4_t vb3 = vld1q_f32(b3 + k);
                acc00 = vfmaq_f32(acc00, va0, vb0); acc01 = vfmaq_f32(acc01, va0, vb1);
                acc02 = vfmaq_f32(acc02, va0, vb2); acc03 = vfmaq_f32(acc03, va0, vb3);
                acc10 = vfmaq_f32(acc10, va1, vb0); acc11 = vfmaq_f32(acc11, va1, vb1);
                acc12 = vfmaq_f32(acc12, va1, vb2); acc13 = vfmaq_f32(acc13, va1, vb3);
                acc20 = vfmaq_f32(acc20, va2, vb0); acc21 = vfmaq_f32(acc21, va2, vb1);
                acc22 = vfmaq_f32(acc22, va2, vb2); acc23 = vfmaq_f32(acc23, va2, vb3);
                acc30 = vfmaq_f32(acc30, va3, vb0); acc31 = vfmaq_f32(acc31, va3, vb1);
                acc32 = vfmaq_f32(acc32, va3, vb2); acc33 = vfmaq_f32(acc33, va3, vb3);
            }
            float r[4][4] = {
                {vaddvq_f32(acc00), vaddvq_f32(acc01), vaddvq_f32(acc02), vaddvq_f32(acc03)},
                {vaddvq_f32(acc10), vaddvq_f32(acc11), vaddvq_f32(acc12), vaddvq_f32(acc13)},
                {vaddvq_f32(acc20), vaddvq_f32(acc21), vaddvq_f32(acc22), vaddvq_f32(acc23)},
                {vaddvq_f32(acc30), vaddvq_f32(acc31), vaddvq_f32(acc32), vaddvq_f32(acc33)},
            };
            for (; k < K; ++k) {
                const float fa[4] = {a0[k], a1[k], a2[k], a3[k]};
                const float fb[4] = {b0[k], b1[k], b2[k], b3[k]};
                for (int ri = 0; ri < 4; ++ri)
                    for (int rj = 0; rj < 4; ++rj)
                        r[ri][rj] += fa[ri] * fb[rj];
            }
#else
            float r[4][4] = {{0}};
            for (int k = 0; k < K; ++k) {
                const float fa0 = a0[k], fa1 = a1[k], fa2 = a2[k], fa3 = a3[k];
                const float fb0 = b0[k], fb1 = b1[k], fb2 = b2[k], fb3 = b3[k];
                r[0][0] += fa0 * fb0; r[0][1] += fa0 * fb1; r[0][2] += fa0 * fb2; r[0][3] += fa0 * fb3;
                r[1][0] += fa1 * fb0; r[1][1] += fa1 * fb1; r[1][2] += fa1 * fb2; r[1][3] += fa1 * fb3;
                r[2][0] += fa2 * fb0; r[2][1] += fa2 * fb1; r[2][2] += fa2 * fb2; r[2][3] += fa2 * fb3;
                r[3][0] += fa3 * fb0; r[3][1] += fa3 * fb1; r[3][2] += fa3 * fb2; r[3][3] += fa3 * fb3;
            }
#endif
            float* cs[4] = {c0 + j, c1 + j, c2 + j, c3 + j};
            if (beta == 0.0f) {
                for (int ri = 0; ri < 4; ++ri) {
                    cs[ri][0] = alpha * r[ri][0];
                    cs[ri][1] = alpha * r[ri][1];
                    cs[ri][2] = alpha * r[ri][2];
                    cs[ri][3] = alpha * r[ri][3];
                }
            } else {
                for (int ri = 0; ri < 4; ++ri) {
                    cs[ri][0] = alpha * r[ri][0] + beta * cs[ri][0];
                    cs[ri][1] = alpha * r[ri][1] + beta * cs[ri][1];
                    cs[ri][2] = alpha * r[ri][2] + beta * cs[ri][2];
                    cs[ri][3] = alpha * r[ri][3] + beta * cs[ri][3];
                }
            }
        }
        for (; j < N; ++j) {
            const float* bj = B + static_cast<size_t>(j) * ldb;
            const float s0 = alpha * dot_f32_portable(a0, bj, K);
            const float s1 = alpha * dot_f32_portable(a1, bj, K);
            const float s2 = alpha * dot_f32_portable(a2, bj, K);
            const float s3 = alpha * dot_f32_portable(a3, bj, K);
            if (beta == 0.0f) {
                c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
            } else {
                c0[j] = s0 + beta * c0[j]; c1[j] = s1 + beta * c1[j];
                c2[j] = s2 + beta * c2[j]; c3[j] = s3 + beta * c3[j];
            }
        }
    }
    for (; i < m1; ++i) {
        const float* ai = A + static_cast<size_t>(i) * lda;
        float* ci = C + static_cast<size_t>(i) * ldc;
        for (int j = 0; j < N; ++j) {
            const float s = alpha * dot_f32_portable(ai, B + static_cast<size_t>(j) * ldb, K);
            ci[j] = (beta == 0.0f) ? s : (s + beta * ci[j]);
        }
    }
}

static inline void gemm_nn_range(
    int m0, int m1, int N, int K,
    float alpha, const float* A, int lda, const float* B, int ldb,
    float beta, float* C, int ldc
) {
    for (int i = m0; i < m1; ++i) {
        const float* ai = A + static_cast<size_t>(i) * lda;
        float* ci = C + static_cast<size_t>(i) * ldc;
        if (beta == 0.0f) {
            std::memset(ci, 0, static_cast<size_t>(N) * sizeof(float));
        } else if (beta != 1.0f) {
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
        for (int k = 0; k < K; ++k) {
            const float w = alpha * ai[k];
            const float* bk = B + static_cast<size_t>(k) * ldb;
#if BGE_ARCH_ARM64
            const float32x4_t vw = vdupq_n_f32(w);
            int j = 0;
            for (; j + 8 <= N; j += 8) {
                vst1q_f32(ci + j, vfmaq_f32(vld1q_f32(ci + j), vld1q_f32(bk + j), vw));
                vst1q_f32(ci + j + 4, vfmaq_f32(vld1q_f32(ci + j + 4), vld1q_f32(bk + j + 4), vw));
            }
            for (; j + 4 <= N; j += 4) {
                vst1q_f32(ci + j, vfmaq_f32(vld1q_f32(ci + j), vld1q_f32(bk + j), vw));
            }
            for (; j < N; ++j) ci[j] += w * bk[j];
#elif BGE_ARCH_AVX2
            const __m256 vw = _mm256_set1_ps(w);
            int j = 0;
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(_mm256_loadu_ps(bk + j), vw, _mm256_loadu_ps(ci + j)));
            }
            for (; j < N; ++j) ci[j] += w * bk[j];
#else
            for (int j = 0; j < N; ++j) ci[j] += w * bk[j];
#endif
        }
    }
}

#if !BGE_HAS_OPENBLAS
struct PortableGemmCtx {
    int M, N, K;
    float alpha, beta;
    const float* A;
    int lda;
    const float* B;
    int ldb;
    float* C;
    int ldc;
    int n_tasks;
    bool trans_b;
};

static void portable_gemm_worker(void* raw, int tid) {
    const auto* c = static_cast<const PortableGemmCtx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int m0 = tid * chunk;
    int m1 = m0 + chunk;
    if (m1 > c->M) m1 = c->M;
    if (m0 >= m1) return;
    if (c->trans_b) {
        gemm_nt_range(m0, m1, c->N, c->K, c->alpha, c->A, c->lda, c->B, c->ldb, c->beta, c->C, c->ldc);
    } else {
        gemm_nn_range(m0, m1, c->N, c->K, c->alpha, c->A, c->lda, c->B, c->ldb, c->beta, c->C, c->ldc);
    }
}
#endif // !BGE_HAS_OPENBLAS
#endif // !BGE_USE_ACCELERATE

#if BGE_HAS_OPENBLAS
static std::mutex g_openblas_mu;
static int g_openblas_last_threads = -1;
#endif

static inline void bge_sgemm_nt(
    bool parallel, int eff_threads,
    int M, int N, int K,
    float alpha, const float* A, int lda, const float* B, int ldb,
    float beta, float* C, int ldc
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if BGE_USE_ACCELERATE
    (void)parallel;
    (void)eff_threads;
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
    );
#elif BGE_HAS_OPENBLAS
    // Never call OpenBLAS inside BgePersistentPool workers (prevents nested pool
    // oversubscription and OpenBLAS internal buffer exhaustion); route inner/SDPA
    // tiles directly to local single-threaded SIMD gemm_nt_range.
    if (!parallel || g_bge_in_parallel) {
        gemm_nt_range(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        const int target_t = (eff_threads > 0) ? eff_threads : 1;
        std::lock_guard<std::mutex> lk(g_openblas_mu);
        if (g_openblas_last_threads != target_t) {
            openblas_set_num_threads(target_t);
            g_openblas_last_threads = target_t;
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
        );
    }
#else
    if (parallel && !g_bge_in_parallel && eff_threads > 1 && M >= 4 &&
        static_cast<uint64_t>(M) * static_cast<uint64_t>(N) >= 16384ULL) {
        const int nt = (eff_threads < M) ? eff_threads : M;
        PortableGemmCtx ctx{M, N, K, alpha, beta, A, lda, B, ldb, C, ldc, nt, true};
        bge_parallel_for(nt, portable_gemm_worker, &ctx);
    } else {
        gemm_nt_range(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
#endif
}

static inline void bge_sgemm_nn(
    bool parallel, int eff_threads,
    int M, int N, int K,
    float alpha, const float* A, int lda, const float* B, int ldb,
    float beta, float* C, int ldc
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if BGE_USE_ACCELERATE
    (void)parallel;
    (void)eff_threads;
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
    );
#elif BGE_HAS_OPENBLAS
    if (!parallel || g_bge_in_parallel) {
        gemm_nn_range(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        const int target_t = (eff_threads > 0) ? eff_threads : 1;
        std::lock_guard<std::mutex> lk(g_openblas_mu);
        if (g_openblas_last_threads != target_t) {
            openblas_set_num_threads(target_t);
            g_openblas_last_threads = target_t;
        }
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
        );
    }
#else
    if (parallel && !g_bge_in_parallel && eff_threads > 1 && M >= 4 &&
        static_cast<uint64_t>(M) * static_cast<uint64_t>(N) >= 16384ULL) {
        const int nt = (eff_threads < M) ? eff_threads : M;
        PortableGemmCtx ctx{M, N, K, alpha, beta, A, lda, B, ldb, C, ldc, nt, false};
        bge_parallel_for(nt, portable_gemm_worker, &ctx);
    } else {
        gemm_nn_range(0, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
#endif
}

// ---------------------------------------------------------------------------
// High-accuracy vectorized math (degree-6 fast_expf ~1 ULP + A&S 7.1.26 erf)
// ---------------------------------------------------------------------------
static inline float fast_expf_scalar(float x) {
    if (!(x >= -87.0f)) return (x < -87.0f) ? 0.0f : x;
    if (x > 88.0f) x = 88.0f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi = 0.693145751953125f;
    constexpr float ln2_lo = 1.4286067653301870e-6f;
    const float kf = std::floor(x * inv_ln2 + 0.5f);
    const int k = static_cast<int>(kf);
    const float r = (x - kf * ln2_hi) - kf * ln2_lo;
    const float r2 = r * r;
    const float p = 1.0f + r + r2 * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f))));
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float sc = 0.0f;
    std::memcpy(&sc, &bits, sizeof(sc));
    return p * sc;
}

#if BGE_ARCH_ARM64
static inline float32x4_t neon_fast_expf(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.0f);
    const float32x4_t hi = vdupq_n_f32(88.0f);
    const uint32x4_t underflow = vcltq_f32(x, lo);
    x = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);
    const float32x4_t kf = vrndmq_f32(vaddq_f32(vmulq_f32(x, inv_ln2), vdupq_n_f32(0.5f)));
    const int32x4_t k = vcvtq_s32_f32(kf);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.008333334f), r, vdupq_n_f32(0.0013888889f));
    p = vfmaq_f32(vdupq_n_f32(0.041666668f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), r2, p);
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(bits));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), res);
}

static inline void neon_scale_row_32(const float* src, float s, float* dst) {
    const float32x4_t vs = vdupq_n_f32(s);
    vst1q_f32(dst + 0, vmulq_f32(vld1q_f32(src + 0), vs));
    vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(src + 4), vs));
    vst1q_f32(dst + 8, vmulq_f32(vld1q_f32(src + 8), vs));
    vst1q_f32(dst + 12, vmulq_f32(vld1q_f32(src + 12), vs));
    vst1q_f32(dst + 16, vmulq_f32(vld1q_f32(src + 16), vs));
    vst1q_f32(dst + 20, vmulq_f32(vld1q_f32(src + 20), vs));
    vst1q_f32(dst + 24, vmulq_f32(vld1q_f32(src + 24), vs));
    vst1q_f32(dst + 28, vmulq_f32(vld1q_f32(src + 28), vs));
}
#endif

static inline void scale_row_32(const float* src, float s, float* dst) {
#if BGE_ARCH_ARM64
    neon_scale_row_32(src, s, dst);
#else
    for (int d = 0; d < 32; ++d) dst[d] = src[d] * s;
#endif
}

static inline void scale_row_32_inplace(float* row, float s) {
    scale_row_32(row, s, row);
}

// ---------------------------------------------------------------------------
// LayerNorm (+ optional residual + optional bias) for D=384
// ---------------------------------------------------------------------------
static inline void layernorm_res_bias_rows(
    const float* x,
    const float* __restrict__ bias,
    const float* res,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* y,
    int rows
) {
    for (int s = 0; s < rows; ++s) {
        const float* xp = x + static_cast<size_t>(s) * kHidden;
        const float* rp = res ? (res + static_cast<size_t>(s) * kHidden) : nullptr;
        float* yp = y + static_cast<size_t>(s) * kHidden;
#if BGE_ARCH_ARM64
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        float32x4_t sum2 = vdupq_n_f32(0.0f);
        float32x4_t sum3 = vdupq_n_f32(0.0f);
        if (bias && rp) {
            for (int c = 0; c < kHidden; c += 16) {
                float32x4_t v0 = vaddq_f32(vaddq_f32(vld1q_f32(xp + c + 0), vld1q_f32(bias + c + 0)), vld1q_f32(rp + c + 0));
                float32x4_t v1 = vaddq_f32(vaddq_f32(vld1q_f32(xp + c + 4), vld1q_f32(bias + c + 4)), vld1q_f32(rp + c + 4));
                float32x4_t v2 = vaddq_f32(vaddq_f32(vld1q_f32(xp + c + 8), vld1q_f32(bias + c + 8)), vld1q_f32(rp + c + 8));
                float32x4_t v3 = vaddq_f32(vaddq_f32(vld1q_f32(xp + c + 12), vld1q_f32(bias + c + 12)), vld1q_f32(rp + c + 12));
                vst1q_f32(yp + c + 0, v0); vst1q_f32(yp + c + 4, v1);
                vst1q_f32(yp + c + 8, v2); vst1q_f32(yp + c + 12, v3);
                sum0 = vaddq_f32(sum0, v0); sum1 = vaddq_f32(sum1, v1);
                sum2 = vaddq_f32(sum2, v2); sum3 = vaddq_f32(sum3, v3);
            }
        } else if (rp) {
            for (int c = 0; c < kHidden; c += 16) {
                float32x4_t v0 = vaddq_f32(vld1q_f32(xp + c + 0), vld1q_f32(rp + c + 0));
                float32x4_t v1 = vaddq_f32(vld1q_f32(xp + c + 4), vld1q_f32(rp + c + 4));
                float32x4_t v2 = vaddq_f32(vld1q_f32(xp + c + 8), vld1q_f32(rp + c + 8));
                float32x4_t v3 = vaddq_f32(vld1q_f32(xp + c + 12), vld1q_f32(rp + c + 12));
                vst1q_f32(yp + c + 0, v0); vst1q_f32(yp + c + 4, v1);
                vst1q_f32(yp + c + 8, v2); vst1q_f32(yp + c + 12, v3);
                sum0 = vaddq_f32(sum0, v0); sum1 = vaddq_f32(sum1, v1);
                sum2 = vaddq_f32(sum2, v2); sum3 = vaddq_f32(sum3, v3);
            }
        } else {
            for (int c = 0; c < kHidden; c += 16) {
                float32x4_t v0 = vld1q_f32(xp + c + 0);
                float32x4_t v1 = vld1q_f32(xp + c + 4);
                float32x4_t v2 = vld1q_f32(xp + c + 8);
                float32x4_t v3 = vld1q_f32(xp + c + 12);
                if (bias) {
                    v0 = vaddq_f32(v0, vld1q_f32(bias + c + 0));
                    v1 = vaddq_f32(v1, vld1q_f32(bias + c + 4));
                    v2 = vaddq_f32(v2, vld1q_f32(bias + c + 8));
                    v3 = vaddq_f32(v3, vld1q_f32(bias + c + 12));
                }
                vst1q_f32(yp + c + 0, v0); vst1q_f32(yp + c + 4, v1);
                vst1q_f32(yp + c + 8, v2); vst1q_f32(yp + c + 12, v3);
                sum0 = vaddq_f32(sum0, v0); sum1 = vaddq_f32(sum1, v1);
                sum2 = vaddq_f32(sum2, v2); sum3 = vaddq_f32(sum3, v3);
            }
        }
        const float mean = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3))) * (1.0f / static_cast<float>(kHidden));
        const float32x4_t vmean = vdupq_n_f32(mean);
        float32x4_t sq0 = vdupq_n_f32(0.0f);
        float32x4_t sq1 = vdupq_n_f32(0.0f);
        float32x4_t sq2 = vdupq_n_f32(0.0f);
        float32x4_t sq3 = vdupq_n_f32(0.0f);
        for (int c = 0; c < kHidden; c += 16) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(yp + c + 0), vmean);
            float32x4_t d1 = vsubq_f32(vld1q_f32(yp + c + 4), vmean);
            float32x4_t d2 = vsubq_f32(vld1q_f32(yp + c + 8), vmean);
            float32x4_t d3 = vsubq_f32(vld1q_f32(yp + c + 12), vmean);
            vst1q_f32(yp + c + 0, d0); vst1q_f32(yp + c + 4, d1);
            vst1q_f32(yp + c + 8, d2); vst1q_f32(yp + c + 12, d3);
            sq0 = vfmaq_f32(sq0, d0, d0); sq1 = vfmaq_f32(sq1, d1, d1);
            sq2 = vfmaq_f32(sq2, d2, d2); sq3 = vfmaq_f32(sq3, d3, d3);
        }
        const float sum_sq = vaddvq_f32(vaddq_f32(vaddq_f32(sq0, sq1), vaddq_f32(sq2, sq3)));
        const float inv_std = 1.0f / std::sqrt(sum_sq * (1.0f / static_cast<float>(kHidden)) + kLnEps);
        const float32x4_t vinv = vdupq_n_f32(inv_std);
        for (int c = 0; c < kHidden; c += 8) {
            float32x4_t n0 = vmulq_f32(vld1q_f32(yp + c + 0), vinv);
            float32x4_t n1 = vmulq_f32(vld1q_f32(yp + c + 4), vinv);
            vst1q_f32(yp + c + 0, vfmaq_f32(vld1q_f32(b + c + 0), n0, vld1q_f32(w + c + 0)));
            vst1q_f32(yp + c + 4, vfmaq_f32(vld1q_f32(b + c + 4), n1, vld1q_f32(w + c + 4)));
        }
#else
        float sum = 0.0f;
        for (int c = 0; c < kHidden; ++c) {
            float v = xp[c];
            if (bias) v += bias[c];
            if (rp) v += rp[c];
            yp[c] = v;
            sum += v;
        }
        const float mean = sum * (1.0f / static_cast<float>(kHidden));
        float sum_sq = 0.0f;
        for (int c = 0; c < kHidden; ++c) {
            const float d = yp[c] - mean;
            yp[c] = d;
            sum_sq += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(sum_sq * (1.0f / static_cast<float>(kHidden)) + kLnEps);
        for (int c = 0; c < kHidden; ++c) {
            yp[c] = yp[c] * inv_std * w[c] + b[c];
        }
#endif
    }
}

struct LnRowsCtx {
    const float* x;
    const float* bias;
    const float* res;
    const float* w;
    const float* b;
    float* y;
    int rows;
    int n_tasks;
};

static void ln_rows_worker(void* raw, int tid) {
    const auto* c = static_cast<const LnRowsCtx*>(raw);
    const int chunk = (c->rows + c->n_tasks - 1) / c->n_tasks;
    const int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r1 > c->rows) r1 = c->rows;
    if (r0 < r1) {
        const size_t off = static_cast<size_t>(r0) * kHidden;
        layernorm_res_bias_rows(
            c->x + off,
            c->bias,
            c->res ? (c->res + off) : nullptr,
            c->w,
            c->b,
            c->y + off,
            r1 - r0
        );
    }
}

static inline void layernorm_res_bias_parallel(
    const float* x, const float* bias, const float* res,
    const float* w, const float* b, float* y,
    int rows, int eff_threads
) {
    if (eff_threads > 1 && rows >= 32) {
        const int nt = (eff_threads < rows) ? eff_threads : rows;
        LnRowsCtx ctx{x, bias, res, w, b, y, rows, nt};
        bge_parallel_for(nt, ln_rows_worker, &ctx);
    } else {
        layernorm_res_bias_rows(x, bias, res, w, b, y, rows);
    }
}

// ---------------------------------------------------------------------------
// Fused Bias + Exact GELU (0.5 * x * (1 + erf(x / sqrt(2)))) for UP [rows, 1536]
// ---------------------------------------------------------------------------
static inline void bias_gelu_rows(float* __restrict__ data, const float* __restrict__ bias, int rows) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
#if BGE_ARCH_ARM64
    const float32x4_t v_inv_s2 = vdupq_n_f32(kInvSqrt2);
    const float32x4_t v_p = vdupq_n_f32(0.3275911f);
    const float32x4_t v_a5 = vdupq_n_f32(1.061405429f);
    const float32x4_t v_a4 = vdupq_n_f32(-1.453152027f);
    const float32x4_t v_a3 = vdupq_n_f32(1.421413741f);
    const float32x4_t v_a2 = vdupq_n_f32(-0.284496736f);
    const float32x4_t v_a1 = vdupq_n_f32(0.254829592f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    for (int r = 0; r < rows; ++r) {
        float* row = data + static_cast<size_t>(r) * kInter;
        for (int c = 0; c < kInter; c += 4) {
            const float32x4_t vx = vaddq_f32(vld1q_f32(row + c), vld1q_f32(bias + c));
            const float32x4_t vax = vabsq_f32(vmulq_f32(vx, v_inv_s2));
            const float32x4_t vexp = neon_fast_expf(vnegq_f32(vmulq_f32(vax, vax)));
            const float32x4_t t = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, vax));
            float32x4_t poly = vfmaq_f32(v_a4, v_a5, t);
            poly = vfmaq_f32(v_a3, poly, t);
            poly = vfmaq_f32(v_a2, poly, t);
            poly = vfmaq_f32(v_a1, poly, t);
            const float32x4_t mag = vfmsq_f32(v_one, vmulq_f32(poly, t), vexp);
            const uint32x4_t neg_mask = vcltzq_f32(vx);
            const float32x4_t erf_v = vbslq_f32(neg_mask, vnegq_f32(mag), mag);
            const float32x4_t out = vmulq_f32(vx, vmulq_f32(v_half, vaddq_f32(v_one, erf_v)));
            vst1q_f32(row + c, out);
        }
    }
#else
    for (int r = 0; r < rows; ++r) {
        float* row = data + static_cast<size_t>(r) * kInter;
        for (int c = 0; c < kInter; ++c) {
            const float x = row[c] + bias[c];
            const float ax = std::fabs(x * kInvSqrt2);
            const float ex = fast_expf_scalar(-(ax * ax));
            const float t = 1.0f / (1.0f + 0.3275911f * ax);
            const float mag = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * ex;
            const float erf_v = (x >= 0.0f) ? mag : -mag;
            row[c] = x * (0.5f * (1.0f + erf_v));
        }
    }
#endif
}

struct BiasGeluCtx {
    float* data;
    const float* bias;
    int rows;
    int n_tasks;
};

static void bias_gelu_worker(void* raw, int tid) {
    const auto* c = static_cast<const BiasGeluCtx*>(raw);
    const int chunk = (c->rows + c->n_tasks - 1) / c->n_tasks;
    const int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r1 > c->rows) r1 = c->rows;
    if (r0 < r1) {
        bias_gelu_rows(c->data + static_cast<size_t>(r0) * kInter, c->bias, r1 - r0);
    }
}

static inline void bias_gelu_parallel(float* data, const float* bias, int rows, int eff_threads) {
    if (eff_threads > 1 && rows >= 8) {
        const int nt = (eff_threads < rows) ? eff_threads : rows;
        BiasGeluCtx ctx{data, bias, rows, nt};
        bge_parallel_for(nt, bias_gelu_worker, &ctx);
    } else {
        bias_gelu_rows(data, bias, rows);
    }
}

struct BiasAddRowsCtx {
    float* data;
    const float* bias;
    int rows;
    int cols;
    int n_tasks;
};

static void bias_add_rows_range(float* data, const float* bias, int r0, int r1, int cols) {
    for (int r = r0; r < r1; ++r) {
        float* row = data + static_cast<size_t>(r) * cols;
#if BGE_ARCH_ARM64
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            vst1q_f32(row + c, vaddq_f32(vld1q_f32(row + c), vld1q_f32(bias + c)));
            vst1q_f32(row + c + 4, vaddq_f32(vld1q_f32(row + c + 4), vld1q_f32(bias + c + 4)));
        }
        for (; c + 4 <= cols; c += 4) {
            vst1q_f32(row + c, vaddq_f32(vld1q_f32(row + c), vld1q_f32(bias + c)));
        }
        for (; c < cols; ++c) row[c] += bias[c];
#else
        for (int c = 0; c < cols; ++c) row[c] += bias[c];
#endif
    }
}

static void bias_add_rows_worker(void* raw, int tid) {
    const auto* c = static_cast<const BiasAddRowsCtx*>(raw);
    const int chunk = (c->rows + c->n_tasks - 1) / c->n_tasks;
    const int r0 = tid * chunk;
    int r1 = r0 + chunk;
    if (r1 > c->rows) r1 = c->rows;
    if (r0 < r1) bias_add_rows_range(c->data, c->bias, r0, r1, c->cols);
}

static inline void bias_add_rows_parallel(float* data, const float* bias, int rows, int cols, int eff_threads) {
    if (eff_threads > 1 && rows >= 32) {
        const int nt = (eff_threads < rows) ? eff_threads : rows;
        BiasAddRowsCtx ctx{data, bias, rows, cols, nt};
        bge_parallel_for(nt, bias_add_rows_worker, &ctx);
    } else {
        bias_add_rows_range(data, bias, 0, rows, cols);
    }
}

// ---------------------------------------------------------------------------
// Embeddings gather + LayerNorm
// ---------------------------------------------------------------------------
struct EmbedGatherLnCtx {
    const float* wt0;
    const float* pos;
    const float* emb_ln_w;
    const float* emb_ln_b;
    const int32_t* tok_ids;
    const int32_t* tok_pos;
    float* tmp;
    float* h_out;
    int vocab_size;
    int max_pos;
    int unk_id;
    int M;
    int n_tasks;
};

static void embed_gather_ln_worker(void* raw, int tid) {
    const auto* c = static_cast<const EmbedGatherLnCtx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int t0 = tid * chunk;
    int t1 = t0 + chunk;
    if (t1 > c->M) t1 = c->M;
    for (int t = t0; t < t1; ++t) {
        int id = c->tok_ids[t];
        if (static_cast<unsigned>(id) >= static_cast<unsigned>(c->vocab_size)) id = c->unk_id;
        int p = c->tok_pos[t];
        if (p < 0) p = 0;
        else if (p >= c->max_pos) p = c->max_pos - 1;
        const float* wt = c->wt0 + static_cast<size_t>(id) * kHidden;
        const float* wp = c->pos + static_cast<size_t>(p) * kHidden;
        float* dst = c->tmp + static_cast<size_t>(t) * kHidden;
#if BGE_ARCH_ARM64
        for (int d = 0; d < kHidden; d += 8) {
            vst1q_f32(dst + d, vaddq_f32(vld1q_f32(wt + d), vld1q_f32(wp + d)));
            vst1q_f32(dst + d + 4, vaddq_f32(vld1q_f32(wt + d + 4), vld1q_f32(wp + d + 4)));
        }
#else
        for (int d = 0; d < kHidden; ++d) dst[d] = wt[d] + wp[d];
#endif
    }
    if (t0 < t1) {
        const size_t off = static_cast<size_t>(t0) * kHidden;
        layernorm_res_bias_rows(
            c->tmp + off, nullptr, nullptr, c->emb_ln_w, c->emb_ln_b, c->h_out + off, t1 - t0
        );
    }
}

// ---------------------------------------------------------------------------
// Fused Bias + De-interleave QKV[M, 1152] -> contiguous per-(seq, head) [S, 32]
// ---------------------------------------------------------------------------
struct QkvUnpackCtx {
    const float* qkv;
    const float* b_qkv;
    const int32_t* tok_seq;
    const int32_t* tok_pos_local;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    float* q_bh;
    float* k_bh;
    float* v_bh;
    int M;
    int n_tasks;
};

static inline void copy_add_32(const float* __restrict__ src, const float* __restrict__ bias, float* __restrict__ dst) {
#if BGE_ARCH_ARM64
    vst1q_f32(dst + 0, vaddq_f32(vld1q_f32(src + 0), vld1q_f32(bias + 0)));
    vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(src + 4), vld1q_f32(bias + 4)));
    vst1q_f32(dst + 8, vaddq_f32(vld1q_f32(src + 8), vld1q_f32(bias + 8)));
    vst1q_f32(dst + 12, vaddq_f32(vld1q_f32(src + 12), vld1q_f32(bias + 12)));
    vst1q_f32(dst + 16, vaddq_f32(vld1q_f32(src + 16), vld1q_f32(bias + 16)));
    vst1q_f32(dst + 20, vaddq_f32(vld1q_f32(src + 20), vld1q_f32(bias + 20)));
    vst1q_f32(dst + 24, vaddq_f32(vld1q_f32(src + 24), vld1q_f32(bias + 24)));
    vst1q_f32(dst + 28, vaddq_f32(vld1q_f32(src + 28), vld1q_f32(bias + 28)));
#else
    for (int d = 0; d < 32; ++d) dst[d] = src[d] + bias[d];
#endif
}

static void qkv_unpack_worker(void* raw, int tid) {
    const auto* c = static_cast<const QkvUnpackCtx*>(raw);
    const int chunk = (c->M + c->n_tasks - 1) / c->n_tasks;
    const int t0 = tid * chunk;
    int t1 = t0 + chunk;
    if (t1 > c->M) t1 = c->M;
    const float* bq = c->b_qkv;
    const float* bk = c->b_qkv + kHidden;
    const float* bv = c->b_qkv + 2 * kHidden;
    for (int t = t0; t < t1; ++t) {
        const int b = c->tok_seq[t];
        const int loc = c->tok_pos_local[t];
        const int off = c->seq_offs[b];
        const int sl = c->seq_lens[b];
        const float* row = c->qkv + static_cast<size_t>(t) * kQkvDim;
        const size_t seq_base = static_cast<size_t>(off) * kNumHeads;
        for (int h = 0; h < kNumHeads; ++h) {
            const size_t dst_off = (seq_base + static_cast<size_t>(h) * sl + loc) * kHeadDim;
            copy_add_32(row + h * kHeadDim, bq + h * kHeadDim, c->q_bh + dst_off);
        }
        for (int h = 0; h < kNumHeads; ++h) {
            const size_t dst_off = (seq_base + static_cast<size_t>(h) * sl + loc) * kHeadDim;
            copy_add_32(row + kHidden + h * kHeadDim, bk + h * kHeadDim, c->k_bh + dst_off);
        }
        for (int h = 0; h < kNumHeads; ++h) {
            const size_t dst_off = (seq_base + static_cast<size_t>(h) * sl + loc) * kHeadDim;
            copy_add_32(row + 2 * kHidden + h * kHeadDim, bv + h * kHeadDim, c->v_bh + dst_off);
        }
    }
}

// ---------------------------------------------------------------------------
// Blocked AMX cblas_sgemm SDPA (Br=64, Bc=128, hd=32) + direct small-S SDPA
// ---------------------------------------------------------------------------
static inline void sdpa_online_softmax_rows(
    float* __restrict__ S_tile,
    float* __restrict__ m_row,
    float* __restrict__ l_row,
    float* __restrict__ O_tile,
    int n_rows,
    int bc,
    bool first_blk
) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < n_rows; ++r) {
        float* srow = S_tile + static_cast<size_t>(r) * bc;
#if BGE_ARCH_ARM64
        float32x4_t vmx = vdupq_n_f32(neg_inf);
        int c = 0;
        for (; c + 4 <= bc; c += 4) vmx = vmaxq_f32(vmx, vld1q_f32(srow + c));
        float mx = vmaxvq_f32(vmx);
        for (; c < bc; ++c) {
            if (srow[c] > mx) mx = srow[c];
        }
#else
        float mx = neg_inf;
        for (int c = 0; c < bc; ++c) {
            if (srow[c] > mx) mx = srow[c];
        }
#endif
        const float m_old = m_row[r];
        const bool had_prior = (!first_blk && l_row[r] > 0.0f);
        const float m_new = had_prior ? ((mx > m_old) ? mx : m_old) : mx;
        const float alpha = (had_prior && m_new > m_old) ? fast_expf_scalar(m_old - m_new) : 1.0f;
        m_row[r] = m_new;

        float sp = 0.0f;
#if BGE_ARCH_ARM64
        const float32x4_t vm = vdupq_n_f32(m_new);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 4 <= bc; j += 4) {
            const float32x4_t e = neon_fast_expf(vsubq_f32(vld1q_f32(srow + j), vm));
            vst1q_f32(srow + j, e);
            vsum = vaddq_f32(vsum, e);
        }
        sp = vaddvq_f32(vsum);
        for (; j < bc; ++j) {
            const float e = fast_expf_scalar(srow[j] - m_new);
            srow[j] = e;
            sp += e;
        }
#else
        for (int j = 0; j < bc; ++j) {
            const float e = fast_expf_scalar(srow[j] - m_new);
            srow[j] = e;
            sp += e;
        }
#endif
        if (had_prior) {
            if (alpha != 1.0f) {
                float* orow = O_tile + static_cast<size_t>(r) * kHeadDim;
                scale_row_32_inplace(orow, alpha);
            }
            l_row[r] = l_row[r] * alpha + sp;
        } else {
            l_row[r] = sp;
        }
    }
}

static inline float dot32_f32(const float* __restrict__ a, const float* __restrict__ b) {
#if BGE_ARCH_ARM64
    float32x4_t s0 = vmulq_f32(vld1q_f32(a + 0), vld1q_f32(b + 0));
    float32x4_t s1 = vmulq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t s2 = vmulq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t s3 = vmulq_f32(vld1q_f32(a + 12), vld1q_f32(b + 12));
    s0 = vfmaq_f32(s0, vld1q_f32(a + 16), vld1q_f32(b + 16));
    s1 = vfmaq_f32(s1, vld1q_f32(a + 20), vld1q_f32(b + 20));
    s2 = vfmaq_f32(s2, vld1q_f32(a + 24), vld1q_f32(b + 24));
    s3 = vfmaq_f32(s3, vld1q_f32(a + 28), vld1q_f32(b + 28));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
    for (int d = 0; d < 32; ++d) acc += a[d] * b[d];
    return acc;
#endif
}

static void sdpa_head_direct_d32(
    const float* __restrict__ Q_h,
    const float* __restrict__ K_h,
    const float* __restrict__ V_h,
    float* __restrict__ att_out_seq,
    int sl,
    int head_off,
    bool cls_masked,
    float* __restrict__ scores_buf
) {
    const int k_start = cls_masked ? 1 : 0;
    const int k_cnt = sl - k_start;
    if (k_cnt <= 0) {
        for (int i = 0; i < sl; ++i) {
            std::memset(att_out_seq + static_cast<size_t>(i) * kHidden + head_off, 0, kHeadDim * sizeof(float));
        }
        return;
    }
    for (int i = 0; i < sl; ++i) {
        const float* qi = Q_h + static_cast<size_t>(i) * kHeadDim;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = k_start; j < sl; ++j) {
            const float sc = dot32_f32(qi, K_h + static_cast<size_t>(j) * kHeadDim) * kInvSqrt32;
            scores_buf[j - k_start] = sc;
            if (sc > mx) mx = sc;
        }
        float sp = 0.0f;
#if BGE_ARCH_ARM64
        const float32x4_t vm = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 4 <= k_cnt; j += 4) {
            const float32x4_t e = neon_fast_expf(vsubq_f32(vld1q_f32(scores_buf + j), vm));
            vst1q_f32(scores_buf + j, e);
            vsum = vaddq_f32(vsum, e);
        }
        sp = vaddvq_f32(vsum);
        for (; j < k_cnt; ++j) {
            const float e = fast_expf_scalar(scores_buf[j] - mx);
            scores_buf[j] = e;
            sp += e;
        }
        const float inv_s = (sp > 0.0f) ? (1.0f / sp) : 0.0f;
        float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f), o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
        float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f), o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
        for (int k = 0; k < k_cnt; ++k) {
            const float32x4_t vw = vdupq_n_f32(scores_buf[k] * inv_s);
            const float* vp = V_h + static_cast<size_t>(k_start + k) * kHeadDim;
            o0 = vfmaq_f32(o0, vld1q_f32(vp + 0), vw);
            o1 = vfmaq_f32(o1, vld1q_f32(vp + 4), vw);
            o2 = vfmaq_f32(o2, vld1q_f32(vp + 8), vw);
            o3 = vfmaq_f32(o3, vld1q_f32(vp + 12), vw);
            o4 = vfmaq_f32(o4, vld1q_f32(vp + 16), vw);
            o5 = vfmaq_f32(o5, vld1q_f32(vp + 20), vw);
            o6 = vfmaq_f32(o6, vld1q_f32(vp + 24), vw);
            o7 = vfmaq_f32(o7, vld1q_f32(vp + 28), vw);
        }
        float* dst = att_out_seq + static_cast<size_t>(i) * kHidden + head_off;
        vst1q_f32(dst + 0, o0); vst1q_f32(dst + 4, o1);
        vst1q_f32(dst + 8, o2); vst1q_f32(dst + 12, o3);
        vst1q_f32(dst + 16, o4); vst1q_f32(dst + 20, o5);
        vst1q_f32(dst + 24, o6); vst1q_f32(dst + 28, o7);
#else
        for (int j = 0; j < k_cnt; ++j) {
            const float e = fast_expf_scalar(scores_buf[j] - mx);
            scores_buf[j] = e;
            sp += e;
        }
        const float inv_s = (sp > 0.0f) ? (1.0f / sp) : 0.0f;
        float o[32] = {0.0f};
        for (int k = 0; k < k_cnt; ++k) {
            const float w = scores_buf[k] * inv_s;
            const float* vp = V_h + static_cast<size_t>(k_start + k) * kHeadDim;
            for (int d = 0; d < 32; ++d) o[d] += w * vp[d];
        }
        std::memcpy(att_out_seq + static_cast<size_t>(i) * kHidden + head_off, o, kHeadDim * sizeof(float));
#endif
    }
}

static void sdpa_qblock_amx_d32(
    const float* __restrict__ Q_h,
    const float* __restrict__ K_h,
    const float* __restrict__ V_h,
    float* __restrict__ att_out_seq,
    int sl,
    int head_off,
    bool cls_masked,
    int q0,
    int br,
    float* __restrict__ worker_buf,
    size_t s_tile_cap
) {
    float* S_tile = worker_buf;
    float* m_row = S_tile + s_tile_cap;
    float* l_row = m_row + 64;
    float* O_tile = m_row + kAmxSdpaMlFloats;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int r = 0; r < br; ++r) {
        m_row[r] = neg_inf;
        l_row[r] = 0.0f;
    }

    const int k_start = cls_masked ? 1 : 0;
    const float* Q_blk = Q_h + static_cast<size_t>(q0) * kHeadDim;
    bool first_blk = true;

    for (int k0 = k_start; k0 < sl; k0 += kAmxSdpaBc) {
        const int bc = (sl - k0 < kAmxSdpaBc) ? (sl - k0) : kAmxSdpaBc;
        const float* K_blk = K_h + static_cast<size_t>(k0) * kHeadDim;
        const float* V_blk = V_h + static_cast<size_t>(k0) * kHeadDim;

        bge_sgemm_nt(
            /*parallel=*/false, 1,
            br, bc, kHeadDim,
            kInvSqrt32, Q_blk, kHeadDim, K_blk, kHeadDim,
            0.0f, S_tile, bc
        );

        sdpa_online_softmax_rows(S_tile, m_row, l_row, O_tile, br, bc, first_blk);

        bge_sgemm_nn(
            /*parallel=*/false, 1,
            br, kHeadDim, bc,
            1.0f, S_tile, bc, V_blk, kHeadDim,
            first_blk ? 0.0f : 1.0f, O_tile, kHeadDim
        );
        first_blk = false;
    }

    if (first_blk) {
        for (int r = 0; r < br; ++r) {
            std::memset(att_out_seq + static_cast<size_t>(q0 + r) * kHidden + head_off, 0, kHeadDim * sizeof(float));
        }
        return;
    }
    for (int r = 0; r < br; ++r) {
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        scale_row_32(
            O_tile + static_cast<size_t>(r) * kHeadDim,
            inv_l,
            att_out_seq + static_cast<size_t>(q0 + r) * kHidden + head_off
        );
    }
}

struct SdpaTask {
    int32_t b;
    int32_t h;
    int32_t q0;
    int32_t br;
    uint8_t use_amx;
};

struct SdpaPackedCtx {
    const float* q_bh;
    const float* k_bh;
    const float* v_bh;
    float* att_out;
    float* sdpa_tiles;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    const uint8_t* seq_cls_masked;
    const SdpaTask* tasks;
    size_t worker_stride;
    size_t s_tile_cap;
    int total_tasks;
    std::atomic<int> next_task;

    SdpaPackedCtx(
        const float* q_, const float* k_, const float* v_,
        float* att_, float* tiles_,
        const int32_t* offs_, const int32_t* lens_, const uint8_t* masked_,
        const SdpaTask* tasks_, size_t wstride_, size_t scap_, int total_
    ) : q_bh(q_), k_bh(k_), v_bh(v_), att_out(att_), sdpa_tiles(tiles_),
        seq_offs(offs_), seq_lens(lens_), seq_cls_masked(masked_),
        tasks(tasks_), worker_stride(wstride_), s_tile_cap(scap_),
        total_tasks(total_), next_task(0) {}
};

static void sdpa_packed_worker(void* raw, int tid) {
    auto* c = static_cast<SdpaPackedCtx*>(raw);
    float* worker_buf = c->sdpa_tiles + static_cast<size_t>(tid) * c->worker_stride;
    while (true) {
        const int task_id = c->next_task.fetch_add(1, std::memory_order_relaxed);
        if (task_id >= c->total_tasks) break;
        const SdpaTask& tk = c->tasks[task_id];
        const int b = tk.b;
        const int off = c->seq_offs[b];
        const int sl = c->seq_lens[b];
        const bool cls_masked = (c->seq_cls_masked[b] != 0);
        const size_t h_base = (static_cast<size_t>(off) * kNumHeads + static_cast<size_t>(tk.h) * sl) * kHeadDim;
        const float* Q_h = c->q_bh + h_base;
        const float* K_h = c->k_bh + h_base;
        const float* V_h = c->v_bh + h_base;
        float* att_seq = c->att_out + static_cast<size_t>(off) * kHidden;
        if (tk.use_amx) {
            sdpa_qblock_amx_d32(
                Q_h, K_h, V_h, att_seq, sl, tk.h * kHeadDim, cls_masked,
                tk.q0, tk.br, worker_buf, c->s_tile_cap
            );
        } else {
            sdpa_head_direct_d32(
                Q_h, K_h, V_h, att_seq, sl, tk.h * kHeadDim, cls_masked, worker_buf
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Layer 11 CLS-only attention: Q_cls[C, 384], KV[M, 768] -> att_cls[C, 384]
// ---------------------------------------------------------------------------
struct ClsAttnCtx {
    const float* q_cls;
    const float* kv;
    const int32_t* seq_offs;
    const int32_t* seq_lens;
    const uint8_t* seq_cls_masked;
    float* att_cls;
    float* sdpa_tiles;
    size_t worker_stride;
    int C;
    int total_tasks;
    std::atomic<int> next_task;

    ClsAttnCtx(
        const float* q_, const float* kv_,
        const int32_t* offs_, const int32_t* lens_, const uint8_t* masked_,
        float* att_, float* tiles_, size_t wstride_, int C_
    ) : q_cls(q_), kv(kv_), seq_offs(offs_), seq_lens(lens_), seq_cls_masked(masked_),
        att_cls(att_), sdpa_tiles(tiles_), worker_stride(wstride_),
        C(C_), total_tasks(C_ * kNumHeads), next_task(0) {}
};

static void cls_attn_worker(void* raw, int tid) {
    auto* c = static_cast<ClsAttnCtx*>(raw);
    float* scores = c->sdpa_tiles + static_cast<size_t>(tid) * c->worker_stride;
    while (true) {
        const int task_id = c->next_task.fetch_add(1, std::memory_order_relaxed);
        if (task_id >= c->total_tasks) break;
        const int b = task_id / kNumHeads;
        const int h = task_id % kNumHeads;
        const int h_off = h * kHeadDim;
        const int off = c->seq_offs[b];
        const int sl = c->seq_lens[b];
        const int k_start = (c->seq_cls_masked[b] != 0) ? 1 : 0;
        const int k_cnt = sl - k_start;
        float* dst = c->att_cls + static_cast<size_t>(b) * kHidden + h_off;
        if (k_cnt <= 0) {
            std::memset(dst, 0, kHeadDim * sizeof(float));
            continue;
        }
        const float* qp = c->q_cls + static_cast<size_t>(b) * kHidden + h_off;
        float mx = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < k_cnt; ++k) {
            const float* kp = c->kv + static_cast<size_t>(off + k_start + k) * (2 * kHidden) + h_off;
            const float sc = dot32_f32(qp, kp) * kInvSqrt32;
            scores[k] = sc;
            if (sc > mx) mx = sc;
        }
        float sp = 0.0f;
#if BGE_ARCH_ARM64
        const float32x4_t vm = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 4 <= k_cnt; k += 4) {
            const float32x4_t e = neon_fast_expf(vsubq_f32(vld1q_f32(scores + k), vm));
            vst1q_f32(scores + k, e);
            vsum = vaddq_f32(vsum, e);
        }
        sp = vaddvq_f32(vsum);
        for (; k < k_cnt; ++k) {
            const float e = fast_expf_scalar(scores[k] - mx);
            scores[k] = e;
            sp += e;
        }
        const float inv_s = (sp > 0.0f) ? (1.0f / sp) : 0.0f;
        float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f), o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
        float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f), o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
        for (int j = 0; j < k_cnt; ++j) {
            const float32x4_t vw = vdupq_n_f32(scores[j] * inv_s);
            const float* vp = c->kv + static_cast<size_t>(off + k_start + j) * (2 * kHidden) + kHidden + h_off;
            o0 = vfmaq_f32(o0, vld1q_f32(vp + 0), vw);
            o1 = vfmaq_f32(o1, vld1q_f32(vp + 4), vw);
            o2 = vfmaq_f32(o2, vld1q_f32(vp + 8), vw);
            o3 = vfmaq_f32(o3, vld1q_f32(vp + 12), vw);
            o4 = vfmaq_f32(o4, vld1q_f32(vp + 16), vw);
            o5 = vfmaq_f32(o5, vld1q_f32(vp + 20), vw);
            o6 = vfmaq_f32(o6, vld1q_f32(vp + 24), vw);
            o7 = vfmaq_f32(o7, vld1q_f32(vp + 28), vw);
        }
        vst1q_f32(dst + 0, o0); vst1q_f32(dst + 4, o1);
        vst1q_f32(dst + 8, o2); vst1q_f32(dst + 12, o3);
        vst1q_f32(dst + 16, o4); vst1q_f32(dst + 20, o5);
        vst1q_f32(dst + 24, o6); vst1q_f32(dst + 28, o7);
#else
        for (int k = 0; k < k_cnt; ++k) {
            const float e = fast_expf_scalar(scores[k] - mx);
            scores[k] = e;
            sp += e;
        }
        const float inv_s = (sp > 0.0f) ? (1.0f / sp) : 0.0f;
        float o[32] = {0.0f};
        for (int j = 0; j < k_cnt; ++j) {
            const float w = scores[j] * inv_s;
            const float* vp = c->kv + static_cast<size_t>(off + k_start + j) * (2 * kHidden) + kHidden + h_off;
            for (int d = 0; d < 32; ++d) o[d] += w * vp[d];
        }
        std::memcpy(dst, o, kHeadDim * sizeof(float));
#endif
    }
}

// ---------------------------------------------------------------------------
// Per-handle Model Weights & Thread-Safe <= 128 MiB Workspace Pool
// ---------------------------------------------------------------------------
struct BgeLayer {
    // Under Accelerate/OpenBLAS, weights are stored pre-transposed [K, N] for faster NN cblas_sgemm
    // (Layer 11 splits w_qkv into w_q [384, 384] and w_kv [384, 768] for zero-copy NN CLS path).
    // Under portable pure-C++ fallback, weights remain [N, K] row-major for contiguous NT dot products.
    std::vector<float> w_qkv;
    std::vector<float> w_kv_l11;
    std::vector<float> b_qkv;
    std::vector<float> w_o;
    std::vector<float> b_o;
    std::vector<float> ln1_w;
    std::vector<float> ln1_b;
    std::vector<float> w_up;
    std::vector<float> b_up;
    std::vector<float> w_dn;
    std::vector<float> b_dn;
    std::vector<float> ln2_w;
    std::vector<float> ln2_b;
};

#if BGE_USE_ACCELERATE || BGE_HAS_OPENBLAS
static void transpose_nk_to_kn(const float* src, int N, int K, std::vector<float>& dst) {
    dst.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) {
        const float* srow = src + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            dst[static_cast<size_t>(k) * N + n] = srow[k];
        }
    }
}
#endif

static inline void bge_linear(
    int eff_threads,
    int M, int N, int K,
    const float* X,
    const float* W_stored,
    float* Y
) {
#if BGE_USE_ACCELERATE || BGE_HAS_OPENBLAS
    bge_sgemm_nn(/*parallel=*/true, eff_threads, M, N, K, 1.0f, X, K, W_stored, N, 0.0f, Y, N);
#else
    bge_sgemm_nt(/*parallel=*/true, eff_threads, M, N, K, 1.0f, X, K, W_stored, K, 0.0f, Y, N);
#endif
}

struct BgeWorkspace {
    int cap_m = 0;
    AlignedBuf<float> h;             // [M, 384]
    AlignedBuf<float> buf_wide;      // [M, 1536] (qkv, att_out, up, L11 KV + Q_cls)
    AlignedBuf<float> q_bh;          // [M, 384]  (also emb_tmp, ao, dn, L11 h_cls)
    AlignedBuf<float> k_bh;          // [M, 384]  (also L11 ao_cls, dn_cls)
    AlignedBuf<float> v_bh;          // [M, 384]
    AlignedBuf<float> sdpa_tiles;    // [nt_sdpa, worker_floats]
    AlignedBuf<int32_t> tok_ids;     // [M]
    AlignedBuf<int32_t> tok_pos;     // [M] (true position_id in [0, max_pos))
    AlignedBuf<int32_t> tok_seq;     // [M] (sequence index b in [0, C))
    AlignedBuf<int32_t> tok_loc;     // [M] (local index within sequence b in [0, sl))
    AlignedBuf<int32_t> seq_offs;    // [M] (upper bound for C <= M)
    AlignedBuf<int32_t> seq_lens;    // [M]
    AlignedBuf<int32_t> seq_orig;    // [M]
    AlignedBuf<uint8_t> seq_masked;  // [M]

    void ensure(int M, int nt_sdpa, int max_sl) {
        if (M > cap_m) {
            const size_t mu = static_cast<size_t>(M);
            h.resize(mu * kHidden);
            buf_wide.resize(mu * kInter);
            q_bh.resize(mu * kHidden);
            k_bh.resize(mu * kHidden);
            v_bh.resize(mu * kHidden);
            tok_ids.resize(mu);
            tok_pos.resize(mu);
            tok_seq.resize(mu);
            tok_loc.resize(mu);
            seq_offs.resize(mu);
            seq_lens.resize(mu);
            seq_orig.resize(mu);
            seq_masked.resize(mu);
            cap_m = M;
        }
        const size_t wf = sdpa_worker_floats(max_sl);
        const size_t nt = static_cast<size_t>(nt_sdpa > 1 ? nt_sdpa : 1);
        sdpa_tiles.resize(nt * wf);
    }

    uint64_t bytes() const {
        return h.bytes() + buf_wide.bytes() + q_bh.bytes() + k_bh.bytes() + v_bh.bytes()
             + sdpa_tiles.bytes()
             + tok_ids.bytes() + tok_pos.bytes() + tok_seq.bytes() + tok_loc.bytes()
             + seq_offs.bytes() + seq_lens.bytes() + seq_orig.bytes() + seq_masked.bytes();
    }
};

struct BgeModel;

struct BgeWsLease {
    BgeModel* model = nullptr;
    BgeWorkspace* ws = nullptr;
    uint64_t reserved_bytes = 0;
    bool allow_retain = true;

    BgeWsLease() = default;
    BgeWsLease(BgeModel* m, BgeWorkspace* w, uint64_t res, bool retain)
        : model(m), ws(w), reserved_bytes(res), allow_retain(retain) {}
    BgeWsLease(BgeWsLease&& o) noexcept
        : model(o.model), ws(o.ws), reserved_bytes(o.reserved_bytes), allow_retain(o.allow_retain) {
        o.model = nullptr;
        o.ws = nullptr;
        o.reserved_bytes = 0;
    }
    BgeWsLease& operator=(BgeWsLease&& o) noexcept {
        if (this != &o) {
            release();
            model = o.model;
            ws = o.ws;
            reserved_bytes = o.reserved_bytes;
            allow_retain = o.allow_retain;
            o.model = nullptr;
            o.ws = nullptr;
            o.reserved_bytes = 0;
        }
        return *this;
    }
    ~BgeWsLease() { release(); }
    void release();
    BgeWsLease(const BgeWsLease&) = delete;
    BgeWsLease& operator=(const BgeWsLease&) = delete;
};

struct BgeModel {
    int vocab_size = 0;
    int max_pos = 0;
    int unk_id = 0;
    std::vector<float> wt0;
    std::vector<float> pos;
    std::vector<float> emb_ln_w;
    std::vector<float> emb_ln_b;
    std::vector<BgeLayer> layers;

    int max_cached_ws = 16;
    mutable std::mutex ws_mu;
    std::condition_variable ws_cv;
    std::vector<BgeWorkspace*> free_ws;
    uint64_t active_ws_bytes = 0;
    uint64_t cached_ws_bytes_sum = 0;
    uint64_t peak_ws_bytes = 0;

    ~BgeModel() {
        for (BgeWorkspace* ws : free_ws) delete ws;
        free_ws.clear();
        cached_ws_bytes_sum = 0;
    }

    struct WsGroupBytes {
        uint64_t tok = 0;
        uint64_t sdpa = 0;
        uint64_t total() const { return tok + sdpa; }
    };

    static WsGroupBytes want_ws_groups(int cap_m, int eff_threads, int max_sl) {
        const size_t mu = static_cast<size_t>(cap_m > 1 ? cap_m : 1);
        const size_t nt = static_cast<size_t>(eff_threads > 1 ? eff_threads : 1);
        const size_t wf = sdpa_worker_floats(max_sl);
        WsGroupBytes g;
        g.tok = static_cast<uint64_t>(
            round_up_128(mu * kHidden * sizeof(float)) * 4ULL +
            round_up_128(mu * kInter * sizeof(float)) +
            round_up_128(mu * sizeof(int32_t)) * 7ULL +
            round_up_128(mu * sizeof(uint8_t))
        );
        g.sdpa = static_cast<uint64_t>(round_up_128(nt * wf * sizeof(float)));
        return g;
    }

    static uint64_t post_resize_ws_bytes(const BgeWorkspace* cur, const WsGroupBytes& want) {
        const uint64_t cur_sdpa = cur->sdpa_tiles.bytes();
        const uint64_t cur_total = cur->bytes();
        const uint64_t cur_tok = (cur_total > cur_sdpa) ? (cur_total - cur_sdpa) : 0ULL;
        return std::max(cur_tok, want.tok) + std::max(cur_sdpa, want.sdpa);
    }

    static uint64_t est_ws_bytes(int cap_m, int eff_threads, int max_sl) {
        return want_ws_groups(cap_m, eff_threads, max_sl).total();
    }

    void evict_idle_locked(std::vector<BgeWorkspace*>& to_delete) {
        while (!free_ws.empty() && active_ws_bytes + cached_ws_bytes_sum > kMaxWsBytes) {
            size_t victim = 0;
            uint64_t v_bytes = free_ws[0]->bytes();
            for (size_t i = 1; i < free_ws.size(); ++i) {
                const uint64_t b = free_ws[i]->bytes();
                if (b > v_bytes) {
                    v_bytes = b;
                    victim = i;
                }
            }
            BgeWorkspace* d = free_ws[victim];
            free_ws[victim] = free_ws.back();
            free_ws.pop_back();
            cached_ws_bytes_sum = (cached_ws_bytes_sum > v_bytes) ? (cached_ws_bytes_sum - v_bytes) : 0ULL;
            to_delete.push_back(d);
        }
    }

    BgeWorkspace* pop_free_ws_locked(
        int want_m,
        const WsGroupBytes& want,
        uint64_t* out_post_bytes
    ) {
        *out_post_bytes = 0ULL;
        if (free_ws.empty()) return nullptr;
        const uint64_t want_total = want.total();
        size_t best_fit = free_ws.size();
        size_t largest = free_ws.size();
        uint64_t best_fit_post = 0ULL;
        uint64_t largest_post = 0ULL;

        for (size_t i = 0; i < free_ws.size(); ++i) {
            const BgeWorkspace* cur = free_ws[i];
            const uint64_t post_b = post_resize_ws_bytes(cur, want);
            if (post_b > kMaxWsBytes && want_total <= kMaxWsBytes) continue;
            if (active_ws_bytes > 0ULL && active_ws_bytes + post_b > kMaxWsBytes) continue;
            if (cur->cap_m >= want_m) {
                if (best_fit == free_ws.size() || cur->cap_m < free_ws[best_fit]->cap_m) {
                    best_fit = i;
                    best_fit_post = post_b;
                }
            }
            if (largest == free_ws.size() || cur->cap_m > free_ws[largest]->cap_m) {
                largest = i;
                largest_post = post_b;
            }
        }
        const bool use_bf = (best_fit < free_ws.size());
        const size_t pick = use_bf ? best_fit : largest;
        if (pick >= free_ws.size()) return nullptr;
        BgeWorkspace* ws = free_ws[pick];
        const uint64_t b = ws->bytes();
        free_ws[pick] = free_ws.back();
        free_ws.pop_back();
        cached_ws_bytes_sum = (cached_ws_bytes_sum > b) ? (cached_ws_bytes_sum - b) : 0ULL;
        *out_post_bytes = use_bf ? best_fit_post : largest_post;
        return ws;
    }

    BgeWsLease acquire_ws_lease(int want_m, int eff_threads, int max_sl, bool allow_retain) {
        const WsGroupBytes want = want_ws_groups(want_m, eff_threads, max_sl);
        const uint64_t need_bytes = want.total();
        std::vector<BgeWorkspace*> to_delete;
        BgeWorkspace* ws = nullptr;
        uint64_t reserved = need_bytes;
        {
            std::unique_lock<std::mutex> lk(ws_mu);
            if (!g_bge_in_parallel) {
                ws_cv.wait(lk, [&]() {
                    return active_ws_bytes == 0ULL || active_ws_bytes + need_bytes <= kMaxWsBytes;
                });
            }
            to_delete.reserve(free_ws.size());
            if (allow_retain) {
                uint64_t post_bytes = 0ULL;
                ws = pop_free_ws_locked(want_m, want, &post_bytes);
                if (ws) reserved = post_bytes;
            }
            if (!ws) ws = new BgeWorkspace();
            active_ws_bytes += reserved;
            evict_idle_locked(to_delete);
            const uint64_t tot = active_ws_bytes + cached_ws_bytes_sum;
            if (tot > peak_ws_bytes) peak_ws_bytes = tot;
        }
        for (BgeWorkspace* d : to_delete) delete d;
        return BgeWsLease(this, ws, reserved, allow_retain);
    }

    void update_ws_actual(const BgeWorkspace* ws, uint64_t* reserved_bytes, bool allow_shrink = false) {
        if (!ws || !reserved_bytes) return;
        const uint64_t actual = ws->bytes();
        if (actual == *reserved_bytes) return;
        if (actual < *reserved_bytes && !allow_shrink) return;
        std::vector<BgeWorkspace*> to_delete;
        bool reduced = false;
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            if (actual > *reserved_bytes) {
                to_delete.reserve(free_ws.size());
                active_ws_bytes += (actual - *reserved_bytes);
                evict_idle_locked(to_delete);
            } else {
                const uint64_t diff = *reserved_bytes - actual;
                active_ws_bytes = (active_ws_bytes > diff) ? (active_ws_bytes - diff) : 0ULL;
                reduced = true;
            }
            *reserved_bytes = actual;
            const uint64_t tot = active_ws_bytes + cached_ws_bytes_sum;
            if (tot > peak_ws_bytes) peak_ws_bytes = tot;
        }
        if (reduced) ws_cv.notify_all();
        for (BgeWorkspace* d : to_delete) delete d;
    }

    void release_ws_lease(BgeWorkspace* ws, uint64_t reserved_bytes, bool allow_retain) {
        if (!ws) return;
        const uint64_t actual_bytes = ws->bytes();
        bool should_delete = (!allow_retain || ws->cap_m <= 0 || ws->cap_m > 4096 || actual_bytes > kMaxWsBytes);
        {
            std::lock_guard<std::mutex> lk(ws_mu);
            active_ws_bytes = (active_ws_bytes > reserved_bytes) ? (active_ws_bytes - reserved_bytes) : 0ULL;
            if (!should_delete) {
                if (static_cast<int>(free_ws.size()) >= max_cached_ws ||
                    active_ws_bytes + cached_ws_bytes_sum + actual_bytes > kMaxWsBytes) {
                    should_delete = true;
                } else {
                    free_ws.push_back(ws);
                    cached_ws_bytes_sum += actual_bytes;
                }
            }
        }
        ws_cv.notify_all();
        if (should_delete) delete ws;
    }
};

void BgeWsLease::release() {
    if (ws && model) {
        model->release_ws_lease(ws, reserved_bytes, allow_retain);
        ws = nullptr;
        reserved_bytes = 0;
    }
}

static int choose_mcap_locked(uint64_t avail, int eff_threads, int max_sl) {
    const uint64_t target = (avail < kTargetSingleWsBytes) ? avail : kTargetSingleWsBytes;
    static constexpr int kCaps[] = {4096, 2048, 1024, 512, 256, 128, 64, 32};
    for (int cand : kCaps) {
        if (BgeModel::est_ws_bytes(cand, eff_threads, max_sl) <= target) {
            return cand;
        }
    }
    int cap = 32;
    while (cap > 1 && BgeModel::est_ws_bytes(cap, eff_threads, max_sl) > target) {
        cap >>= 1;
    }
    return cap < 1 ? 1 : cap;
}

// ---------------------------------------------------------------------------
// Core packed-chunk forward pass (BGE-small 12L FP32 AMX + GCD + CLS Layer 11)
// ---------------------------------------------------------------------------
struct SeqDesc {
    int32_t orig_idx;
    size_t tok_start;  // offset in flat tok_ids_all / tok_pos_all
    int32_t len;
    uint8_t cls_masked;
};

static int forward_packed_chunk(
    BgeModel* m,
    BgeWsLease& lease,
    const int32_t* tok_ids_all,
    const int32_t* tok_pos_all, // nullptr -> implicit 0..len-1
    const SeqDesc* chunk_seqs,
    int C,
    int M,
    int max_sl,
    int eff_threads,
    bool allow_shrink,
    float* out_vecs
) {
    if (C <= 0 || M <= 0) return 0;
    BgeWorkspace* ws = lease.ws;

    // Precompute upper bound on SDPA tasks per layer to size worker scratch cleanly.
    int total_sdpa_tasks = 0;
    for (int b = 0; b < C; ++b) {
        const int sl = chunk_seqs[b].len;
        if (sl < kAmxSdpaMinS) {
            total_sdpa_tasks += kNumHeads;
        } else {
            const int n_qb = (sl + kAmxSdpaBr - 1) / kAmxSdpaBr;
            total_sdpa_tasks += kNumHeads * n_qb;
        }
    }
    const int max_workers = std::min(eff_threads, std::max(total_sdpa_tasks, C * kNumHeads));
    ws->ensure(M, max_workers, max_sl);
    m->update_ws_actual(ws, &lease.reserved_bytes, allow_shrink);

    const size_t w_stride = sdpa_worker_floats(max_sl);
    const size_t s_tile_cap = w_stride - kAmxSdpaMlFloats - kAmxSdpaOFloats;

    // Pack token metadata for this chunk.
    int cur = 0;
    for (int b = 0; b < C; ++b) {
        const SeqDesc& sd = chunk_seqs[b];
        ws->seq_offs.ptr[b] = cur;
        ws->seq_lens.ptr[b] = sd.len;
        ws->seq_orig.ptr[b] = sd.orig_idx;
        ws->seq_masked.ptr[b] = sd.cls_masked;
        const int32_t* src_tok = tok_ids_all + sd.tok_start;
        const int32_t* src_pos = tok_pos_all ? (tok_pos_all + sd.tok_start) : nullptr;
        for (int p = 0; p < sd.len; ++p) {
            ws->tok_ids.ptr[cur + p] = src_tok[p];
            ws->tok_pos.ptr[cur + p] = src_pos ? src_pos[p] : p;
            ws->tok_seq.ptr[cur + p] = b;
            ws->tok_loc.ptr[cur + p] = p;
        }
        cur += sd.len;
    }

    // Build reusable SDPA task list for layers 0..10.
    std::vector<SdpaTask> sdpa_tasks;
    sdpa_tasks.reserve(static_cast<size_t>(total_sdpa_tasks));
    for (int b = 0; b < C; ++b) {
        const int sl = ws->seq_lens.ptr[b];
        if (sl < kAmxSdpaMinS) {
            for (int h = 0; h < kNumHeads; ++h) {
                sdpa_tasks.push_back(SdpaTask{b, h, 0, sl, 0u});
            }
        } else {
            for (int h = 0; h < kNumHeads; ++h) {
                for (int q0 = 0; q0 < sl; q0 += kAmxSdpaBr) {
                    const int rem = sl - q0;
                    const int br = (rem < kAmxSdpaBr) ? rem : kAmxSdpaBr;
                    sdpa_tasks.push_back(SdpaTask{b, h, q0, br, 1u});
                }
            }
        }
    }

    // 1. Embeddings gather + LayerNorm -> ws->h [M, 384]
    {
        const int nt = (eff_threads > 1 && M >= 32) ? std::min(eff_threads, M) : 1;
        EmbedGatherLnCtx ectx{
            m->wt0.data(), m->pos.data(), m->emb_ln_w.data(), m->emb_ln_b.data(),
            ws->tok_ids.ptr, ws->tok_pos.ptr,
            ws->q_bh.ptr, ws->h.ptr,
            m->vocab_size, m->max_pos, m->unk_id, M, nt
        };
        if (nt > 1) bge_parallel_for(nt, embed_gather_ln_worker, &ectx);
        else embed_gather_ln_worker(&ectx, 0);
    }

    // 2. Layers 0..10 (full bidirectional transformer encoder)
    for (int l = 0; l < kNumLayers - 1; ++l) {
        const BgeLayer& L = m->layers[static_cast<size_t>(l)];

        // 2a. QKV[M, 1152] = h[M, 384] @ W_qkv^T (into ws->buf_wide)
        bge_linear(eff_threads, M, kQkvDim, kHidden, ws->h.ptr, L.w_qkv.data(), ws->buf_wide.ptr);

        // 2b. Fused bias + de-interleave -> contiguous q_bh, k_bh, v_bh
        {
            const int nt = (eff_threads > 1 && M >= 16) ? std::min(eff_threads, M) : 1;
            QkvUnpackCtx uctx{
                ws->buf_wide.ptr, L.b_qkv.data(),
                ws->tok_seq.ptr, ws->tok_loc.ptr,
                ws->seq_offs.ptr, ws->seq_lens.ptr,
                ws->q_bh.ptr, ws->k_bh.ptr, ws->v_bh.ptr,
                M, nt
            };
            if (nt > 1) bge_parallel_for(nt, qkv_unpack_worker, &uctx);
            else qkv_unpack_worker(&uctx, 0);
        }

        // 2c. Blocked AMX cblas_sgemm SDPA -> att_out in ws->buf_wide[0 .. M*384)
        {
            const int n_tasks_sdpa = static_cast<int>(sdpa_tasks.size());
            const int nt = (eff_threads > 1 && n_tasks_sdpa > 1 && M >= 8)
                               ? std::min(eff_threads, n_tasks_sdpa)
                               : 1;
            SdpaPackedCtx sctx(
                ws->q_bh.ptr, ws->k_bh.ptr, ws->v_bh.ptr,
                ws->buf_wide.ptr, ws->sdpa_tiles.ptr,
                ws->seq_offs.ptr, ws->seq_lens.ptr, ws->seq_masked.ptr,
                sdpa_tasks.data(), w_stride, s_tile_cap, n_tasks_sdpa
            );
            if (nt > 1) bge_parallel_for(nt, sdpa_packed_worker, &sctx);
            else sdpa_packed_worker(&sctx, 0);
        }

        // 2d. Output projection + bias + residual + LN1 -> ws->h (in-place)
        // ao written to ws->q_bh (dead after SDPA).
        bge_linear(eff_threads, M, kHidden, kHidden, ws->buf_wide.ptr, L.w_o.data(), ws->q_bh.ptr);
        layernorm_res_bias_parallel(
            ws->q_bh.ptr, L.b_o.data(), ws->h.ptr, L.ln1_w.data(), L.ln1_b.data(), ws->h.ptr,
            M, eff_threads
        );

        // 2e. FFN Up[M, 1536] -> fused bias + GELU -> FFN Dn[M, 384] -> bias + res + LN2 -> ws->h
        bge_linear(eff_threads, M, kInter, kHidden, ws->h.ptr, L.w_up.data(), ws->buf_wide.ptr);
        bias_gelu_parallel(ws->buf_wide.ptr, L.b_up.data(), M, eff_threads);

        bge_linear(eff_threads, M, kHidden, kInter, ws->buf_wide.ptr, L.w_dn.data(), ws->q_bh.ptr);
        layernorm_res_bias_parallel(
            ws->q_bh.ptr, L.b_dn.data(), ws->h.ptr, L.ln2_w.data(), L.ln2_b.data(), ws->h.ptr,
            M, eff_threads
        );
    }

    // 3. Layer 11 (CLS-only pooling optimization: compute Q/O/FFN strictly for the C CLS tokens!)
    {
        const BgeLayer& L = m->layers[kNumLayers - 1];
        float* h_cls = ws->q_bh.ptr; // [C, 384]
        for (int b = 0; b < C; ++b) {
            std::memcpy(
                h_cls + static_cast<size_t>(b) * kHidden,
                ws->h.ptr + static_cast<size_t>(ws->seq_offs.ptr[b]) * kHidden,
                kHidden * sizeof(float)
            );
        }

        // Disjoint slices inside ws->buf_wide[M * 1536]:
        //   kv_buf  = buf_wide[0 .. M*768)
        //   q_cls   = buf_wide[M*768 .. M*768 + C*384)   (M*768 + C*384 <= M*1152 <= M*1536)
        float* kv_buf = ws->buf_wide.ptr;
        float* q_cls = ws->buf_wide.ptr + static_cast<size_t>(M) * (2 * kHidden);

        // 3a. Q_cls[C, 384] = h_cls[C, 384] @ W_q^T + b_q
        bge_linear(eff_threads, C, kHidden, kHidden, h_cls, L.w_qkv.data(), q_cls);
        bias_add_rows_parallel(q_cls, L.b_qkv.data(), C, kHidden, eff_threads);

        // 3b. KV[M, 768] = h[M, 384] @ W_kv^T + b_kv
        bge_linear(eff_threads, M, 2 * kHidden, kHidden, ws->h.ptr, L.w_kv_l11.data(), kv_buf);
        bias_add_rows_parallel(kv_buf, L.b_qkv.data() + kHidden, M, 2 * kHidden, eff_threads);

        // 3c. CLS Attention -> att_cls in ws->k_bh[0 .. C*384)
        float* att_cls = ws->k_bh.ptr;
        {
            const int total_cls_tasks = C * kNumHeads;
            const int nt = (eff_threads > 1 && total_cls_tasks > 1)
                               ? std::min(eff_threads, total_cls_tasks)
                               : 1;
            ClsAttnCtx cctx(
                q_cls, kv_buf,
                ws->seq_offs.ptr, ws->seq_lens.ptr, ws->seq_masked.ptr,
                att_cls, ws->sdpa_tiles.ptr, w_stride, C
            );
            if (nt > 1) bge_parallel_for(nt, cls_attn_worker, &cctx);
            else cls_attn_worker(&cctx, 0);
        }

        // 3d. O_proj + bias + res + LN1 on C CLS rows (ao_cls in ws->buf_wide[0 .. C*384))
        bge_linear(eff_threads, C, kHidden, kHidden, att_cls, L.w_o.data(), ws->buf_wide.ptr);
        layernorm_res_bias_parallel(
            ws->buf_wide.ptr, L.b_o.data(), h_cls, L.ln1_w.data(), L.ln1_b.data(), h_cls,
            C, eff_threads
        );

        // 3e. FFN Up + GELU + Dn + bias + res + LN2 on C CLS rows
        bge_linear(eff_threads, C, kInter, kHidden, h_cls, L.w_up.data(), ws->buf_wide.ptr);
        bias_gelu_parallel(ws->buf_wide.ptr, L.b_up.data(), C, eff_threads);

        bge_linear(eff_threads, C, kHidden, kInter, ws->buf_wide.ptr, L.w_dn.data(), ws->k_bh.ptr);
        layernorm_res_bias_parallel(
            ws->k_bh.ptr, L.b_dn.data(), h_cls, L.ln2_w.data(), L.ln2_b.data(), h_cls,
            C, eff_threads
        );

        // 3f. Exact FP64-accumulated L2 normalization into out_vecs[orig_idx[b] * 384]
        for (int b = 0; b < C; ++b) {
            const float* src = h_cls + static_cast<size_t>(b) * kHidden;
            float* dst = out_vecs + static_cast<size_t>(ws->seq_orig.ptr[b]) * kHidden;
            double n2 = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                const double v = static_cast<double>(src[d]);
                n2 += v * v;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(n2 + 1e-24));
#if BGE_ARCH_ARM64
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int d = 0; d < kHidden; d += 8) {
                vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), vinv));
                vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(src + d + 4), vinv));
            }
#else
            for (int d = 0; d < kHidden; ++d) dst[d] = src[d] * inv;
#endif
        }
    }

    return 0;
}

// ---------------------------------------------------------------------------
// Budget-aware FFD batch scheduler (strict <= 128 MiB concurrent + cached cap)
// ---------------------------------------------------------------------------
static int forward_descs_batch(
    BgeModel* m,
    const int32_t* tok_ids_all,
    const int32_t* tok_pos_all,
    const std::vector<SeqDesc>& all_seqs,
    int n_threads,
    float* out_vecs
) {
    if (all_seqs.empty()) return 0;
    int eff_threads = (n_threads > 0) ? n_threads : detect_threads();
    if (eff_threads > 64) eff_threads = 64;

    struct Bin {
        std::vector<SeqDesc> seqs;
        int total = 0;
        int max_l = 0;
    };

    std::vector<size_t> pending(all_seqs.size());
    for (size_t i = 0; i < all_seqs.size(); ++i) pending[i] = i;

    while (!pending.empty()) {
        size_t pend_toks = 0;
        int pend_max_sl = 0;
        for (size_t idx : pending) {
            const int sl = all_seqs[idx].len;
            pend_toks += static_cast<size_t>(sl);
            if (sl > pend_max_sl) pend_max_sl = sl;
        }

        const int min_wait_m = static_cast<int>(
            std::min<size_t>(pend_toks, static_cast<size_t>(std::max(64, std::min(pend_max_sl, 512))))
        );
        const uint64_t min_need = BgeModel::est_ws_bytes(min_wait_m, eff_threads, pend_max_sl);

        std::vector<size_t> oversized;
        std::vector<size_t> packable;
        std::vector<Bin> bins;
        BgeWsLease pack_lease;
        std::vector<BgeWorkspace*> to_delete;

        {
            std::unique_lock<std::mutex> lk(m->ws_mu);
            if (!g_bge_in_parallel) {
                m->ws_cv.wait(lk, [&]() {
                    return m->active_ws_bytes == 0ULL ||
                           m->active_ws_bytes + min_need <= kMaxWsBytes;
                });
            }
            const uint64_t avail = (kMaxWsBytes > m->active_ws_bytes)
                                       ? (kMaxWsBytes - m->active_ws_bytes)
                                       : 0ULL;
            const int m_cap = choose_mcap_locked(avail, eff_threads, pend_max_sl);

            oversized.reserve(pending.size());
            packable.reserve(pending.size());
            for (size_t idx : pending) {
                if (all_seqs[idx].len > m_cap) oversized.push_back(idx);
                else packable.push_back(idx);
            }

            if (oversized.empty()) {
                int ws_req = 0;
                if (pend_toks <= static_cast<size_t>(m_cap)) {
                    Bin bin;
                    bin.seqs.reserve(packable.size());
                    for (size_t idx : packable) bin.seqs.push_back(all_seqs[idx]);
                    bin.total = static_cast<int>(pend_toks);
                    bin.max_l = pend_max_sl;
                    ws_req = bin.total;
                    bins.push_back(std::move(bin));
                } else {
                    std::stable_sort(packable.begin(), packable.end(), [&](size_t a, size_t b) {
                        return all_seqs[a].len > all_seqs[b].len;
                    });
                    for (size_t idx : packable) {
                        const SeqDesc& sd = all_seqs[idx];
                        bool placed = false;
                        for (auto& bin : bins) {
                            if (bin.total + sd.len <= m_cap) {
                                bin.seqs.push_back(sd);
                                bin.total += sd.len;
                                if (sd.len > bin.max_l) bin.max_l = sd.len;
                                placed = true;
                                break;
                            }
                        }
                        if (!placed) {
                            Bin nb;
                            nb.seqs.push_back(sd);
                            nb.total = sd.len;
                            nb.max_l = sd.len;
                            bins.push_back(std::move(nb));
                        }
                    }
                    // Largest bin first eliminates mid-batch workspace growth.
                    std::stable_sort(bins.begin(), bins.end(), [](const Bin& a, const Bin& b) {
                        return a.total > b.total;
                    });
                    ws_req = bins.empty() ? 0 : bins[0].total;
                }

                const bool allow_retain = (ws_req <= 4096);
                const BgeModel::WsGroupBytes want_g = BgeModel::want_ws_groups(ws_req, eff_threads, pend_max_sl);
                const uint64_t need_bytes = want_g.total();
                BgeWorkspace* ws = nullptr;
                uint64_t reserved = need_bytes;
                to_delete.reserve(m->free_ws.size());
                if (allow_retain) {
                    uint64_t post_bytes = 0ULL;
                    ws = m->pop_free_ws_locked(ws_req, want_g, &post_bytes);
                    if (ws) reserved = post_bytes;
                }
                if (!ws) ws = new BgeWorkspace();
                m->active_ws_bytes += reserved;
                m->evict_idle_locked(to_delete);
                const uint64_t tot = m->active_ws_bytes + m->cached_ws_bytes_sum;
                if (tot > m->peak_ws_bytes) m->peak_ws_bytes = tot;
                pack_lease = BgeWsLease(m, ws, reserved, allow_retain);
            }
        }
        for (BgeWorkspace* d : to_delete) delete d;

        if (!oversized.empty()) {
            std::stable_sort(oversized.begin(), oversized.end(), [&](size_t a, size_t b) {
                return all_seqs[a].len > all_seqs[b].len;
            });
            const int max_over = all_seqs[oversized[0]].len;
            {
                const bool over_retain = (max_over <= 4096);
                BgeWsLease over_lease = m->acquire_ws_lease(max_over, eff_threads, max_over, over_retain);
                for (size_t oi = 0; oi < oversized.size(); ++oi) {
                    const SeqDesc& sd = all_seqs[oversized[oi]];
                    const bool is_last = (oi + 1 == oversized.size());
                    const int rc = forward_packed_chunk(
                        m, over_lease, tok_ids_all, tok_pos_all, &sd, 1,
                        sd.len, sd.len, eff_threads, is_last, out_vecs
                    );
                    if (rc != 0) return rc;
                }
            }
            pending = std::move(packable);
            continue;
        }

        for (size_t bi = 0; bi < bins.size(); ++bi) {
            const auto& bin = bins[bi];
            const bool is_last = (bi + 1 == bins.size());
            const int rc = forward_packed_chunk(
                m, pack_lease, tok_ids_all, tok_pos_all,
                bin.seqs.data(), static_cast<int>(bin.seqs.size()),
                bin.total, bin.max_l, eff_threads, is_last, out_vecs
            );
            if (rc != 0) return rc;
        }
        pending.clear();
    }
    return 0;
}

static std::shared_ptr<BgeModel> build_model(
    const float* wt0, int vocab_size,
    const float* pos, int max_pos,
    const float* emb_ln_w, const float* emb_ln_b,
    const float* w_qkv_all, const float* b_qkv_all,
    const float* w_o_all, const float* b_o_all,
    const float* ln1_w_all, const float* ln1_b_all,
    const float* w_up_all, const float* b_up_all,
    const float* w_dn_all, const float* b_dn_all,
    const float* ln2_w_all, const float* ln2_b_all
) {
    if (!wt0 || vocab_size <= 0 || !pos || max_pos <= 0 ||
        !emb_ln_w || !emb_ln_b ||
        !w_qkv_all || !b_qkv_all ||
        !w_o_all || !b_o_all ||
        !ln1_w_all || !ln1_b_all ||
        !w_up_all || !b_up_all ||
        !w_dn_all || !b_dn_all ||
        !ln2_w_all || !ln2_b_all) {
        return nullptr;
    }
    auto m = std::make_shared<BgeModel>();
    m->vocab_size = vocab_size;
    m->max_pos = max_pos;
    m->unk_id = (vocab_size > 100) ? 100 : 0;
    m->wt0.assign(wt0, wt0 + static_cast<size_t>(vocab_size) * kHidden);
    m->pos.assign(pos, pos + static_cast<size_t>(max_pos) * kHidden);
    m->emb_ln_w.assign(emb_ln_w, emb_ln_w + kHidden);
    m->emb_ln_b.assign(emb_ln_b, emb_ln_b + kHidden);
    m->layers.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        BgeLayer& L = m->layers[static_cast<size_t>(l)];
        const size_t lu = static_cast<size_t>(l);
        const float* wqkv_src = w_qkv_all + lu * kQkvDim * kHidden;
#if BGE_USE_ACCELERATE || BGE_HAS_OPENBLAS
        if (l < kNumLayers - 1) {
            transpose_nk_to_kn(wqkv_src, kQkvDim, kHidden, L.w_qkv);
        } else {
            transpose_nk_to_kn(wqkv_src, kHidden, kHidden, L.w_qkv);
            transpose_nk_to_kn(wqkv_src + static_cast<size_t>(kHidden) * kHidden, 2 * kHidden, kHidden, L.w_kv_l11);
        }
        transpose_nk_to_kn(w_o_all + lu * kHidden * kHidden, kHidden, kHidden, L.w_o);
        transpose_nk_to_kn(w_up_all + lu * kInter * kHidden, kInter, kHidden, L.w_up);
        transpose_nk_to_kn(w_dn_all + lu * kHidden * kInter, kHidden, kInter, L.w_dn);
#else
        if (l < kNumLayers - 1) {
            L.w_qkv.assign(wqkv_src, wqkv_src + kQkvDim * kHidden);
        } else {
            L.w_qkv.assign(wqkv_src, wqkv_src + kHidden * kHidden);
            L.w_kv_l11.assign(
                wqkv_src + static_cast<size_t>(kHidden) * kHidden,
                wqkv_src + kQkvDim * kHidden
            );
        }
        L.w_o.assign(w_o_all + lu * kHidden * kHidden, w_o_all + (lu + 1) * kHidden * kHidden);
        L.w_up.assign(w_up_all + lu * kInter * kHidden, w_up_all + (lu + 1) * kInter * kHidden);
        L.w_dn.assign(w_dn_all + lu * kHidden * kInter, w_dn_all + (lu + 1) * kHidden * kInter);
#endif
        L.b_qkv.assign(b_qkv_all + lu * kQkvDim, b_qkv_all + (lu + 1) * kQkvDim);
        L.b_o.assign(b_o_all + lu * kHidden, b_o_all + (lu + 1) * kHidden);
        L.ln1_w.assign(ln1_w_all + lu * kHidden, ln1_w_all + (lu + 1) * kHidden);
        L.ln1_b.assign(ln1_b_all + lu * kHidden, ln1_b_all + (lu + 1) * kHidden);
        L.b_up.assign(b_up_all + lu * kInter, b_up_all + (lu + 1) * kInter);
        L.b_dn.assign(b_dn_all + lu * kHidden, b_dn_all + (lu + 1) * kHidden);
        L.ln2_w.assign(ln2_w_all + lu * kHidden, ln2_w_all + (lu + 1) * kHidden);
        L.ln2_b.assign(ln2_b_all + lu * kHidden, ln2_b_all + (lu + 1) * kHidden);
    }
    const int det_t = detect_threads();
    m->max_cached_ws = (det_t > 16) ? det_t : 16;
    return m;
}

// Legacy singleton model handle (immutable weights + per-call leased workspaces; ZERO global scratch).
static std::mutex g_legacy_mu;
static std::shared_ptr<BgeModel> g_legacy_model;

} // namespace

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------
extern "C" {

BGE_PUBLIC void bge_cpu_init(
    const float* wt0, int vocab_size,
    const float* pos, int max_pos,
    const float* emb_ln_w, const float* emb_ln_b,
    const float* w_qkv_all, const float* b_qkv_all,
    const float* w_o_all, const float* b_o_all,
    const float* ln1_w_all, const float* ln1_b_all,
    const float* w_up_all, const float* b_up_all,
    const float* w_dn_all, const float* b_dn_all,
    const float* ln2_w_all, const float* ln2_b_all
) {
    try {
        auto m = build_model(
            wt0, vocab_size, pos, max_pos, emb_ln_w, emb_ln_b,
            w_qkv_all, b_qkv_all, w_o_all, b_o_all, ln1_w_all, ln1_b_all,
            w_up_all, b_up_all, w_dn_all, b_dn_all, ln2_w_all, ln2_b_all
        );
        std::lock_guard<std::mutex> lk(g_legacy_mu);
        g_legacy_model = std::move(m);
    } catch (...) {
    }
}

BGE_PUBLIC double bge_cpu_query(const int32_t* tok_ids, int S, float* out_vec384, int iters) {
    try {
        std::shared_ptr<BgeModel> m;
        {
            std::lock_guard<std::mutex> lk(g_legacy_mu);
            m = g_legacy_model;
        }
        if (!m || !tok_ids || !out_vec384 || S <= 0 || iters <= 0) return -1.0;
        const int sl = std::clamp(S, 1, m->max_pos);
        std::vector<SeqDesc> seqs(1);
        seqs[0] = SeqDesc{0, 0, sl, 0u};
        const double t0 = now_sec();
        for (int it = 0; it < iters; ++it) {
            const int rc = forward_descs_batch(m.get(), tok_ids, nullptr, seqs, 0, out_vec384);
            if (rc != 0) return -1.0;
        }
        return now_sec() - t0;
    } catch (...) {
        return -1.0;
    }
}

BGE_PUBLIC void* bge_cpu_model_create(
    const float* wt0, int vocab_size,
    const float* pos, int max_pos,
    const float* emb_ln_w, const float* emb_ln_b,
    const float* w_qkv_all, const float* b_qkv_all,
    const float* w_o_all, const float* b_o_all,
    const float* ln1_w_all, const float* ln1_b_all,
    const float* w_up_all, const float* b_up_all,
    const float* w_dn_all, const float* b_dn_all,
    const float* ln2_w_all, const float* ln2_b_all
) {
    try {
        auto sp = build_model(
            wt0, vocab_size, pos, max_pos, emb_ln_w, emb_ln_b,
            w_qkv_all, b_qkv_all, w_o_all, b_o_all, ln1_w_all, ln1_b_all,
            w_up_all, b_up_all, w_dn_all, b_dn_all, ln2_w_all, ln2_b_all
        );
        if (!sp) return nullptr;
        return new std::shared_ptr<BgeModel>(std::move(sp));
    } catch (...) {
        return nullptr;
    }
}

BGE_PUBLIC void bge_cpu_model_destroy(void* handle) {
    try {
        if (!handle) return;
        delete static_cast<std::shared_ptr<BgeModel>*>(handle);
    } catch (...) {
    }
}

BGE_PUBLIC int bge_cpu_model_forward_single(
    void* handle,
    const int32_t* tok_ids,
    int seq_len,
    int n_threads,
    float* out_vec384
) {
    try {
        if (!handle || !tok_ids || !out_vec384 || seq_len <= 0) return -1;
        auto* sp = static_cast<std::shared_ptr<BgeModel>*>(handle);
        BgeModel* m = sp->get();
        if (!m) return -1;
        const int sl = std::clamp(seq_len, 1, m->max_pos);
        std::vector<SeqDesc> seqs(1);
        seqs[0] = SeqDesc{0, 0, sl, 0u};
        return forward_descs_batch(m, tok_ids, nullptr, seqs, n_threads, out_vec384);
    } catch (...) {
        return -1;
    }
}

BGE_PUBLIC int bge_cpu_model_forward_batch(
    void* handle,
    const int32_t* tok_ids_concat,
    const int32_t* seq_lens,
    int n_seqs,
    int n_threads,
    float* out_vecs
) {
    try {
        if (!handle || n_seqs < 0) return -1;
        if (n_seqs == 0) return 0;
        if (!tok_ids_concat || !seq_lens || !out_vecs) return -1;
        auto* sp = static_cast<std::shared_ptr<BgeModel>*>(handle);
        BgeModel* m = sp->get();
        if (!m) return -1;

        std::vector<SeqDesc> seqs;
        seqs.reserve(static_cast<size_t>(n_seqs));
        size_t raw_off = 0;
        for (int i = 0; i < n_seqs; ++i) {
            const int raw_len = seq_lens[i];
            if (raw_len <= 0) return -1;
            const int eff_len = std::min(raw_len, m->max_pos);
            seqs.push_back(SeqDesc{i, raw_off, eff_len, 0u});
            raw_off += static_cast<size_t>(raw_len);
        }
        return forward_descs_batch(m, tok_ids_concat, nullptr, seqs, n_threads, out_vecs);
    } catch (...) {
        return -1;
    }
}

BGE_PUBLIC int bge_cpu_model_forward_padded_batch(
    void* handle,
    const int32_t* tok_ids_2d,
    const int32_t* attn_mask,
    int n_seqs,
    int stride_s,
    int n_threads,
    float* out_vecs
) {
    try {
        if (!handle || n_seqs < 0) return -1;
        if (n_seqs == 0) return 0;
        if (!tok_ids_2d || !out_vecs || stride_s <= 0) return -1;
        auto* sp = static_cast<std::shared_ptr<BgeModel>*>(handle);
        BgeModel* m = sp->get();
        if (!m) return -1;

        const int eff_stride = std::min(stride_s, m->max_pos);
        std::vector<int32_t> flat_ids;
        std::vector<int32_t> flat_pos;
        std::vector<SeqDesc> seqs;
        flat_ids.reserve(static_cast<size_t>(n_seqs) * static_cast<size_t>(eff_stride));
        flat_pos.reserve(static_cast<size_t>(n_seqs) * static_cast<size_t>(eff_stride));
        seqs.reserve(static_cast<size_t>(n_seqs));

        for (int b = 0; b < n_seqs; ++b) {
            const int32_t* row_tok = tok_ids_2d + static_cast<size_t>(b) * stride_s;
            const size_t start = flat_ids.size();
            if (!attn_mask) {
                for (int p = 0; p < eff_stride; ++p) {
                    flat_ids.push_back(row_tok[p]);
                    flat_pos.push_back(p);
                }
                seqs.push_back(SeqDesc{b, start, eff_stride, 0u});
            } else {
                const int32_t* row_msk = attn_mask + static_cast<size_t>(b) * stride_s;
                const bool pos0_valid = (row_msk[0] != 0);
                int valid_cnt = 0;
                for (int p = 0; p < eff_stride; ++p) {
                    if (row_msk[p] != 0) ++valid_cnt;
                }
                if (valid_cnt == 0) {
                    // Safe fallback for degenerate all-zero mask: attend to token 0 alone so output stays finite.
                    flat_ids.push_back(row_tok[0]);
                    flat_pos.push_back(0);
                    seqs.push_back(SeqDesc{b, start, 1, 0u});
                } else if (pos0_valid) {
                    for (int p = 0; p < eff_stride; ++p) {
                        if (row_msk[p] != 0) {
                            flat_ids.push_back(row_tok[p]);
                            flat_pos.push_back(p);
                        }
                    }
                    seqs.push_back(SeqDesc{b, start, static_cast<int32_t>(flat_ids.size() - start), 0u});
                } else {
                    // Left-padded / CLS-masked sequence: keep pos 0 as query-only (key 0 masked out in SDPA).
                    flat_ids.push_back(row_tok[0]);
                    flat_pos.push_back(0);
                    for (int p = 1; p < eff_stride; ++p) {
                        if (row_msk[p] != 0) {
                            flat_ids.push_back(row_tok[p]);
                            flat_pos.push_back(p);
                        }
                    }
                    seqs.push_back(SeqDesc{b, start, static_cast<int32_t>(flat_ids.size() - start), 1u});
                }
            }
        }
        return forward_descs_batch(m, flat_ids.data(), flat_pos.data(), seqs, n_threads, out_vecs);
    } catch (...) {
        return -1;
    }
}

BGE_PUBLIC int bge_cpu_default_threads(void) {
    try {
        return detect_threads();
    } catch (...) {
        return 1;
    }
}

BGE_PUBLIC int bge_cpu_amx_compiled(void) {
    return BGE_USE_ACCELERATE;
}

BGE_PUBLIC const char* bge_cpu_backend_name(void) {
#if BGE_USE_ACCELERATE
    return "accelerate_amx_gcd";
#elif BGE_HAS_OPENBLAS
    return "openblas_pool";
#else
    return "portable_cpp_pool";
#endif
}

BGE_PUBLIC const char* bge_cpu_isa_name(void) {
#if BGE_USE_ACCELERATE
    return "arm64_amx";
#elif BGE_ARCH_AVX2
    return "x86_64_avx2_fma";
#elif BGE_ARCH_ARM64
    return "arm64_neon";
#else
    return "scalar";
#endif
}

BGE_PUBLIC uint64_t bge_cpu_max_workspace_bytes(void) {
    return kMaxWsBytes;
}

BGE_PUBLIC uint64_t bge_cpu_model_workspace_bytes(const void* handle) {
    try {
        if (!handle) return 0ULL;
        const auto* sp = static_cast<const std::shared_ptr<BgeModel>*>(handle);
        const BgeModel* m = sp->get();
        if (!m) return 0ULL;
        std::lock_guard<std::mutex> lk(m->ws_mu);
        return m->cached_ws_bytes_sum;
    } catch (...) {
        return 0ULL;
    }
}

BGE_PUBLIC uint64_t bge_cpu_model_active_workspace_bytes(const void* handle) {
    try {
        if (!handle) return 0ULL;
        const auto* sp = static_cast<const std::shared_ptr<BgeModel>*>(handle);
        const BgeModel* m = sp->get();
        if (!m) return 0ULL;
        std::lock_guard<std::mutex> lk(m->ws_mu);
        return m->active_ws_bytes;
    } catch (...) {
        return 0ULL;
    }
}

BGE_PUBLIC uint64_t bge_cpu_model_peak_workspace_bytes(const void* handle) {
    try {
        if (!handle) return 0ULL;
        const auto* sp = static_cast<const std::shared_ptr<BgeModel>*>(handle);
        const BgeModel* m = sp->get();
        if (!m) return 0ULL;
        std::lock_guard<std::mutex> lk(m->ws_mu);
        return m->peak_ws_bytes;
    } catch (...) {
        return 0ULL;
    }
}

BGE_PUBLIC void bge_cpu_model_reset_peak_workspace_bytes(void* handle) {
    try {
        if (!handle) return;
        auto* sp = static_cast<std::shared_ptr<BgeModel>*>(handle);
        BgeModel* m = sp->get();
        if (!m) return;
        std::lock_guard<std::mutex> lk(m->ws_mu);
        m->peak_ws_bytes = m->active_ws_bytes + m->cached_ws_bytes_sum;
    } catch (...) {
    }
}

} // extern "C"
