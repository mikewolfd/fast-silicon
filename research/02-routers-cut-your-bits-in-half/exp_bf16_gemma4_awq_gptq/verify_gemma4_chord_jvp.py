#!/usr/bin/env python3
"""Exact analytical mx.jvp verification of Theorem 1(1) / Prop 9.1 chord bound on true-BF16 Gemma-4-E2B.

Eliminates BF16 finite-difference step-quantization noise by computing the exact directional derivative
dz/dt via analytical forward-mode AD (mx.jvp) at 3-point Gauss-Legendre quadrature nodes t in [0, 1].
Updates exp_bf16_gemma4_awq_gptq/gemma4_bf16_results.json in place with chord_bound_bf16_jvp.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bf16_gemma4_and_awq_gptq as exp_a  # noqa: E402

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def main() -> None:
    from fast_gemma4.model import FastGemma4Model

    t0 = time.perf_counter()
    with exp_a.gpu_lock("gemma4_bf16_chord_jvp"):
        model = FastGemma4Model(
            model_dir=exp_a.GEMMA4_BF16_DIR,
            mlp_dtype="quantized",
            use_mpp=False,
            ple_mmap=False,
            local_files_only=True,
        )
        tok = Tokenizer.from_file(str(exp_a.GEMMA4_BF16_DIR / "tokenizer.json"))
        L = model.num_layers
        all_items = exp_a.load_math500_stratified(24)
        eval_batches = exp_a.build_token_batches(
            tok, all_items[16:24], exp_a.format_gemma4_cot_seq, seq_len=128, batch_size=4
        )
        b_chord = eval_batches[0]  # 4 x 128 = 512 tokens

        # Original true-BF16 down_proj weights promoted to FP32 strictly for exact continuous path t in [0,1]
        orig_downs = [model.layers[l]["down_proj"] for l in range(L)]
        w_dn_orig_f32 = [orig_downs[l].weight.astype(mx.float32) for l in range(L)]
        r_g_dn = []
        for l in range(L):
            wg = w_dn_orig_f32[l].reshape(w_dn_orig_f32[l].shape[0], -1, 64)
            r_g_dn.append(mx.max(wg, axis=-1, keepdims=True) - mx.min(wg, axis=-1, keepdims=True))
        mx.eval(w_dn_orig_f32, r_g_dn)

        # Reference logits at t=0 (using exact same FP32-cast down_proj path for zero cast discontinuity)
        cast_downs = [exp_a.CastLinear(w_dn_orig_f32[l]) for l in range(L)]
        for l in range(L):
            model.layers[l]["down_proj"] = cast_downs[l]

        def forward_at_t(t_scalar: mx.array, dW_list: list[mx.array]) -> mx.array:
            # Pure functional weight update along the exact chord W_l(t) = W_l(0) + t * dW_l
            for l_i in range(L):
                cast_downs[l_i].weight = w_dn_orig_f32[l_i] + t_scalar * dW_list[l_i]
            h_out = exp_a.gemma4_forward_hidden_diff(model, b_chord)
            return exp_a.gemma4_project_logits(model, h_out).reshape(-1, model.vocab_size).astype(mx.float32)

        z_ref = exp_a.gemma4_project_logits(model, exp_a.gemma4_forward_hidden_diff(model, b_chord)).reshape(
            -1, model.vocab_size
        ).astype(mx.float32)
        log_p_ref = z_ref - mx.logsumexp(z_ref, axis=-1, keepdims=True)
        p_ref = mx.exp(log_p_ref)
        mx.eval(z_ref, log_p_ref, p_ref)

        gl_x, gl_w = np.polynomial.legendre.leggauss(3)
        t_nodes = 0.5 * (gl_x + 1.0)
        w_nodes = 0.5 * gl_w

        rows = []
        mx.random.seed(2026)
        try:
            for R in (2, 3, 4, 5, 6):
                levels = float((1 << R) - 1)
                dW_list = []
                for l in range(L):
                    u = mx.random.uniform(-0.5, 0.5, shape=w_dn_orig_f32[l].shape).reshape(
                        w_dn_orig_f32[l].shape[0], -1, 64
                    )
                    dW_list.append((u * (r_g_dn[l] / levels)).reshape(w_dn_orig_f32[l].shape))
                mx.eval(dW_list)

                # Exact endpoint t=1
                z_end = forward_at_t(mx.array(1.0, dtype=mx.float32), dW_list)
                log_q_end = z_end - mx.logsumexp(z_end, axis=-1, keepdims=True)
                kl_vec = mx.maximum(mx.sum(p_ref * (log_p_ref - log_q_end), axis=-1), 0.0)
                dz = z_end - z_ref
                osc_vec = mx.max(dz, axis=-1) - mx.min(dz, axis=-1)
                mx.eval(kl_vec, osc_vec)
                exact_kl = float(mx.mean(kl_vec).item())
                w_max = float(mx.max(osc_vec).item())
                w_mean = float(mx.mean(osc_vec).item())

                # Exact analytical JVP (forward-mode AD) at each Gauss-Legendre node t in (0, 1)
                chord_int = 0.0
                for tn, wn in zip(t_nodes, w_nodes):
                    t_arr = mx.array(float(tn), dtype=mx.float32)
                    one_arr = mx.array(1.0, dtype=mx.float32)
                    outs, tangents = mx.jvp(lambda tt: forward_at_t(tt, dW_list), [t_arr], [one_arr])
                    z_t = outs[0]
                    dz_dt = tangents[0]
                    p_t = mx.softmax(z_t, axis=-1)
                    mean_v = mx.sum(p_t * dz_dt, axis=-1, keepdims=True)
                    var_t = mx.sum(p_t * mx.square(dz_dt - mean_v), axis=-1)
                    mx.eval(var_t)
                    chord_int += float(wn) * 0.5 * float(mx.mean(var_t).item())
                    del outs, tangents, z_t, dz_dt, p_t, var_t
                    mx.clear_cache()

                cH = exp_a.sharp_c_H(w_max)
                sharp_bnd = cH * chord_int
                lin_bnd = (1.0 + 0.5 * w_max) * chord_int
                fable_bnd = math.exp(w_max) * chord_int
                row = {
                    "bits": R,
                    "exact_kl": round(exact_kl, 6),
                    "chord_int_base": round(chord_int, 6),
                    "w_max": round(w_max, 4),
                    "w_mean": round(w_mean, 4),
                    "c_H_wmax": round(cH, 4),
                    "sharp_bound": round(sharp_bnd, 6),
                    "linear_bound": round(lin_bnd, 6),
                    "fable_bound": round(fable_bnd, 6),
                    "ratio_sharp_over_exact": round(sharp_bnd / max(exact_kl, 1e-12), 4),
                    "ratio_linear_over_exact": round(lin_bnd / max(exact_kl, 1e-12), 4),
                    "ratio_fable_over_exact": round(fable_bnd / max(exact_kl, 1e-12), 4),
                    "valid": bool(sharp_bnd >= exact_kl * 0.99),
                }
                rows.append(row)
                print(
                    f"[Gemma-4 JVP] R={R}b: exact_KL={exact_kl:.5f} | chord_E={chord_int:.5f} | w_max={w_max:.2f} | "
                    f"Sharp={sharp_bnd:.5f} ({row['ratio_sharp_over_exact']:.2f}x) | "
                    f"Fable={fable_bnd:.3e} ({row['ratio_fable_over_exact']:.2e}x) | valid={row['valid']}",
                    flush=True,
                )
        finally:
            for l in range(L):
                model.layers[l]["down_proj"] = orig_downs[l]

    res_path = exp_a.OUT_DIR / "gemma4_bf16_results.json"
    if res_path.is_file():
        d = json.loads(res_path.read_text())
        d["chord_bound_bf16_jvp"] = rows
        d["chord_jvp_wall_sec"] = round(time.perf_counter() - t0, 2)
        res_path.write_text(json.dumps(d, indent=2))
        print(f"[UPDATED] {res_path} with exact mx.jvp chord_bound_bf16_jvp ({d['chord_jvp_wall_sec']}s)", flush=True)
    else:
        (exp_a.OUT_DIR / "gemma4_chord_jvp.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
