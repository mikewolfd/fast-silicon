#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* Legacy single-query C ABI (kept 100% backwards compatible; now thread-safe with zero global scratch). */
void bge_cpu_init(
    const float* wt0, int vocab_size,
    const float* pos, int max_pos,
    const float* emb_ln_w, const float* emb_ln_b,
    const float* w_qkv_all, const float* b_qkv_all,
    const float* w_o_all, const float* b_o_all,
    const float* ln1_w_all, const float* ln1_b_all,
    const float* w_up_all, const float* b_up_all,
    const float* w_dn_all, const float* b_dn_all,
    const float* ln2_w_all, const float* ln2_b_all
);

double bge_cpu_query(const int32_t* tok_ids, int S, float* out_vec384, int iters);

/* Thread-safe handle-based batched FP32 Accelerate AMX / portable C++17 C ABI. */
void* bge_cpu_model_create(
    const float* wt0, int vocab_size,
    const float* pos, int max_pos,
    const float* emb_ln_w, const float* emb_ln_b,
    const float* w_qkv_all, const float* b_qkv_all,
    const float* w_o_all, const float* b_o_all,
    const float* ln1_w_all, const float* ln1_b_all,
    const float* w_up_all, const float* b_up_all,
    const float* w_dn_all, const float* b_dn_all,
    const float* ln2_w_all, const float* ln2_b_all
);

void bge_cpu_model_destroy(void* handle);

int bge_cpu_model_forward_single(
    void* handle,
    const int32_t* tok_ids,
    int seq_len,
    int n_threads,
    float* out_vec384
);

int bge_cpu_model_forward_batch(
    void* handle,
    const int32_t* tok_ids_concat,
    const int32_t* seq_lens,
    int n_seqs,
    int n_threads,
    float* out_vecs
);

int bge_cpu_model_forward_padded_batch(
    void* handle,
    const int32_t* tok_ids_2d,
    const int32_t* attn_mask,
    int n_seqs,
    int stride_s,
    int n_threads,
    float* out_vecs
);

/* Introspection & <= 128 MiB workspace cap accounting. */
int bge_cpu_default_threads(void);
int bge_cpu_amx_compiled(void);
const char* bge_cpu_backend_name(void);
const char* bge_cpu_isa_name(void);
uint64_t bge_cpu_max_workspace_bytes(void);
uint64_t bge_cpu_model_workspace_bytes(const void* handle);
uint64_t bge_cpu_model_active_workspace_bytes(const void* handle);
uint64_t bge_cpu_model_peak_workspace_bytes(const void* handle);
void bge_cpu_model_reset_peak_workspace_bytes(void* handle);

#ifdef __cplusplus
}
#endif
