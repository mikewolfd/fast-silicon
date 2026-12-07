#!/usr/bin/env python3
"""Quick 15-second GPU pilot on N=10 stratified MATH-500 problems (2 per level)
to verify:
  1. RollingHybridCache B=10 vs single-seq B=1 greedy parity
  2. Completion / EOS / boxed rate within max_tokens=2048 for
     enable_thinking=False vs enable_thinking=True on Qwen3.5-4B-MLX-4bit.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["FAST_QWEN3_USE_GDN_METAL"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp_track2_qwen_calib"))
import gpu_lock_util as glu

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer
from fast_qwen3.model import FastQwen3Model
from fast_qwen3.rolling import RollingHybridCache, forward_hidden_rolling


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def run_batched_greedy(
    model: FastQwen3Model,
    encoded_prompts: list[list[int]],
    eos_ids: set[int],
    *,
    max_tokens: int = 2048,
    b_slots: int = 10,
) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    n_docs = len(encoded_prompts)
    max_pf = max(len(p) for p in encoded_prompts)
    cap = max_pf + max_tokens + 32
    eff_b = min(b_slots, n_docs)
    cache = RollingHybridCache(model, b_slots=eff_b, cap=cap, gdn_state_mode="fp32")

    pending = sorted(range(n_docs), key=lambda d: (-len(encoded_prompts[d]), d))
    slot_doc = [-1] * eff_b
    slot_next_tok = [-1] * eff_b
    free_slots = list(range(eff_b))
    gen_ids: list[list[int]] = [[] for _ in range(n_docs)]
    hit_eos = [False] * n_docs

    def admit(docs: list[int], slots: list[int]):
        for d, s in zip(docs, slots):
            slot_doc[s] = d
        h_admit = cache.prefill_slots(slots, [encoded_prompts[d] for d in docs], prefill_chunk_size=512)
        logits = model.project_logits(h_admit)
        toks = mx.argmax(logits, axis=-1)
        mx.eval(toks, *cache.state_arrays())
        toks_list = toks.tolist()
        for r, s in enumerate(slots):
            d = slot_doc[s]
            tid = int(toks_list[r])
            gen_ids[d].append(tid)
            if tid in eos_ids:
                hit_eos[d] = True
                slot_doc[s] = -1
                free_slots.append(s)
            elif len(gen_ids[d]) >= max_tokens:
                slot_doc[s] = -1
                free_slots.append(s)
            else:
                slot_next_tok[s] = tid

    init_k = min(len(free_slots), len(pending))
    admit(pending[:init_k], free_slots[:init_k])
    del pending[:init_k]
    del free_slots[:init_k]

    while True:
        if pending and free_slots:
            k = min(len(free_slots), len(pending))
            admit(pending[:k], free_slots[:k])
            del pending[:k]
            del free_slots[:k]
        active = [s for s in range(eff_b) if slot_doc[s] >= 0]
        if not active:
            break
        step_toks = [slot_next_tok[s] for s in active]
        step_pos = [cache.slot_pos[s] for s in active]
        step_valid = [cache.slot_valid_len[s] + 1 for s in active]
        max_v = max(step_valid)
        for s, p, v in zip(active, step_pos, step_valid):
            cache.slot_pos[s] = p + 1
            cache.slot_valid_len[s] = v
        sh = forward_hidden_rolling(
            model,
            cache,
            mx.array(step_toks, dtype=mx.int32)[:, None],
            active,
            step_pos,
            step_valid,
            max_valid=max_v,
        )
        h_2d = sh[:, 0, :]
        logits = model.project_logits(h_2d)
        toks = mx.argmax(logits, axis=-1)
        mx.eval(toks, *cache.state_arrays())
        toks_list = toks.tolist()
        for r, s in enumerate(active):
            d = slot_doc[s]
            tid = int(toks_list[r])
            gen_ids[d].append(tid)
            if tid in eos_ids:
                hit_eos[d] = True
                slot_doc[s] = -1
                free_slots.append(s)
            elif len(gen_ids[d]) >= max_tokens:
                slot_doc[s] = -1
                free_slots.append(s)
            else:
                slot_next_tok[s] = tid

    dt = time.perf_counter() - t0
    out = [{"token_ids": gen_ids[i], "n_tokens": len(gen_ids[i]), "hit_eos": hit_eos[i]} for i in range(n_docs)]
    return out, dt


def main():
    tok = Tokenizer.from_file(str(glu.QWEN35_DIR / "tokenizer.json"))
    eos_ids = {248044, 248046}
    # Load 10 held-out items (2 per level 1..5, skipping first 16 cal items)
    all_strat = glu.load_math500_stratified(66)
    heldout = all_strat[16:66]
    # Take first 10 (2 per level)
    sample = heldout[:10]

    with glu.gpu_lock("pilot_qwen35_thinking_mode"):
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 << 20)
        model, _ = FastQwen3Model.from_pretrained(glu.QWEN35_DIR, enable_fusion=False, load_mtp_tensors=False)
        mx.eval(model.parameters())

        for mode_name, enable_think in [("no_think_cot", False), ("think_mode", True)]:
            prompts = [tok.encode(glu.format_math500_gen_prompt(it, enable_thinking=enable_think)).ids for it in sample]
            outs, dt = run_batched_greedy(model, prompts, eos_ids, max_tokens=2048, b_slots=10)
            tot_tok = sum(o["n_tokens"] for o in outs)
            eos_n = sum(1 for o in outs if o["hit_eos"])
            boxed_n = sum(1 for o in outs if extract_boxed(tok.decode(o["token_ids"])) is not None)
            lens = [o["n_tokens"] for o in outs]
            lvls = [it["level"] for it in sample]
            print(f"[{mode_name}] wall={dt:.2f}s | tok/s={tot_tok/dt:.1f} | eos={eos_n}/10 | boxed={boxed_n}/10 | mean_len={np.mean(lens):.1f} | med_len={np.median(lens):.1f}")
            for it, o in zip(sample, outs):
                txt = tok.decode(o["token_ids"])
                bx = extract_boxed(txt)
                print(f"   L{it['level']} {it['unique_id']:32s} len={o['n_tokens']:4d} eos={int(o['hit_eos'])} pred={str(bx)[:24]:24s} gold={str(it['answer'])[:24]}")
            mx.clear_cache()

        # Quick parity check: B=1 single-seq make_cache vs RollingHybridCache on item 0 (no_think_cot, first 64 tokens)
        p0 = tok.encode(glu.format_math500_gen_prompt(sample[0], enable_thinking=False)).ids
        c1 = model.make_cache(kv_step=256, gdn_state_mode="fp32", batch_size=1)
        h = model.forward_hidden(mx.array([p0], dtype=mx.int32), c1)
        t_seq = []
        for _ in range(64):
            tid = int(mx.argmax(model.project_logits(h[:, -1:, :])[0, 0]).item())
            t_seq.append(tid)
            if tid in eos_ids:
                break
            h = model.forward_hidden(mx.array([[tid]], dtype=mx.int32), c1)
        outs_chk, _ = run_batched_greedy(model, [p0, tok.encode(glu.format_math500_gen_prompt(sample[1], enable_thinking=False)).ids], eos_ids, max_tokens=64, b_slots=2)
        n_cmp = min(len(t_seq), len(outs_chk[0]["token_ids"]))
        mism = sum(1 for a, b in zip(t_seq[:n_cmp], outs_chk[0]["token_ids"][:n_cmp]) if a != b)
        print(f"[PARITY B=2 Rolling vs B=1 Single] matched {n_cmp - mism}/{n_cmp} tokens (mismatches={mism})")


if __name__ == "__main__":
    main()
