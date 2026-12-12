#!/usr/bin/env python3
"""Run the Qwen4 text hardware gate in fresh, sequential MLX processes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
from statistics import mean
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 512
GIB = 1 << 30
PROSE = "Write a short story about a retired lighthouse keeper who receives a letter from the future."
MATH = (
    "Find the smallest positive integer divisible by 12, 18, and 30. Explain briefly."
)


def _prompt_ids(directory):
    from fast_qwen4.tokenizer import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer(directory)

    def chat(text, effort="off"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            reasoning_effort=effort,
        )

    # A public, deterministic corpus with the answer placed before the distractors.
    passage = tokenizer.encode(
        "The permit for the lighthouse restoration has archive code ORCHID-271.\n"
        + "".join(
            f"Log entry {i}: the keeper checked the wind, the tide, and the lamp.\n"
            for i in range(520)
        )
    )
    suffix = chat(
        "What was the archive code for the lighthouse restoration? Give only the code."
    )
    return {
        "prose": chat(PROSE),
        "json": chat(
            'Return JSON only with keys "name", "rank", and "active". Name is Ada, rank is 3, and active is true.'
        ),
        "5k_grounded": passage[: 5000 - len(suffix)] + suffix,
        "low_think_math": chat(MATH, "low"),
        "stop": [tokenizer.eos_token_id, tokenizer.endoftext_id],
    }


def reference_python():
    override = os.environ.get("FAST_QWEN4_REFERENCE_PYTHON")
    if override:
        candidates = [override]
    else:
        candidates = [sys.executable]
        if command := shutil.which("omlx"):
            line = Path(command).open("rb").readline().decode(errors="ignore")
            if line.startswith("#!"):
                argv = shlex.split(line[2:])
                if len(argv) == 1 and Path(argv[0]).is_file():
                    candidates.insert(0, argv[0])
    for python in dict.fromkeys(candidates):
        probe = subprocess.run(
            [
                python,
                "-c",
                "import importlib.util as u; raise SystemExit(u.find_spec('mlx_vlm') is None)",
            ],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            return python
    if override:
        raise RuntimeError("FAST_QWEN4_REFERENCE_PYTHON cannot import mlx_vlm")
    return None


@contextmanager
def _reference(directory, scratch, *, canonical_math=False):
    import importlib.util
    import mlx.core as mx
    from mlx_vlm import utils

    original_config = utils.load_config

    def config(*args, **kwargs):
        raw = original_config(*args, **kwargs)
        raw.pop("model_file", None)
        if raw.get("model_type") == "qwen4_moe":
            raw["model_type"] = "qwen4_exp"
        if raw.get("text_config", {}).get("model_type") == "qwen4_moe":
            raw["text_config"]["model_type"] = "qwen4_exp"
        return raw

    with_context = nullcontext()
    if importlib.util.find_spec("omlx") is not None:
        from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
        from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

        mode = configure_qwen4_exp_runtime(directory, "ssd_mmap")
        if mode != "mmap":
            raise RuntimeError("oMLX did not select disk-backed PLE")
        with_context = _force_qwen4_exp_sanitize_on_load(directory)
    else:
        from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

        manifest = scratch / "ple-store.json"
        build_quantized_ple_manifest(directory, manifest)
        default_config = config

        def config(*args, **kwargs):
            raw = default_config(*args, **kwargs)
            raw["text_config"]["ple_storage"] = {"manifest": str(manifest)}
            return raw

    original_read = utils._load_safetensors

    def text_weights(path):
        # Keep file-backed PLE ranges available to oMLX, but don't load the
        # vision tower's weight arrays. Drop its unused module before eval.
        return {
            name: value
            for name, value in mx.load(path).items()
            if not any(part in name.split(".") for part in ("vision_tower", "visual"))
        }

    load_weights = utils.load_model_weights

    def load_text_weights(model, *args, **kwargs):
        model.vision_tower = None
        return load_weights(model, *args, **kwargs)

    utils.load_config, utils._load_safetensors = config, text_weights
    utils.load_model_weights = load_text_weights
    try:
        with with_context:
            model = utils.load_model(directory, lazy=True)
    finally:
        utils.load_config, utils._load_safetensors = original_config, original_read
        utils.load_model_weights = load_weights
    if canonical_math:
        # oMLX's own test-reference switches (hc_fused, attn_fused, and its
        # patched qsa_fast gathered prefill/decode): its fused BF16 epilogues,
        # MLX 0.32.2 SDPA plan, and BF16-rounded P@V in qsa_fast diverge from
        # canonical mlx_vlm math (hc_fused prose cos=0.967; attn_fused step-1
        # cos=0.9958; gathered QSA 5k_grounded cos=0.9730). Keep all oMLX
        # patches enabled on every speed/memory benchmark trial.
        for name, mod in list(sys.modules.items()):
            if (
                name.endswith((".hc_fused", ".attn_fused"))
                or name in ("hc_fused", "attn_fused")
            ) and hasattr(mod, "_DISABLED"):
                mod._DISABLED = True
        for layer in getattr(model.language_model.model, "layers", ()):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                if hasattr(attn, "_gathered_text_prefill_eligible"):
                    attn._gathered_text_prefill_eligible = lambda *a, **kw: False
                if hasattr(attn, "_gathered_text_decode_eligible"):
                    attn._gathered_text_decode_eligible = lambda *a, **kw: False
    yield model.language_model


def _snapshot(mx):
    shared = str(ROOT / "packages/fast-shared/src")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    from fast_shared.bench import read_process_rusage_v6

    sample = read_process_rusage_v6(os.getpid())
    if sample is None:
        raise RuntimeError("RUSAGE_INFO_V6 is unavailable")
    return {
        "phys_footprint": sample["phys_footprint_bytes"] / GIB,
        "mlx_active": mx.get_active_memory() / GIB,
        "mlx_peak": mx.get_peak_memory() / GIB,
        "mlx_cache": mx.get_cache_memory() / GIB,
    }


class _MemorySampler:
    def __init__(self, mx):
        from threading import Event, Thread

        self.mx = mx
        self.peak = _snapshot(mx)
        self.stop = Event()
        self.thread = Thread(target=self._run)

    def _run(self):
        while not self.stop.wait(0.025):
            self.sample()

    def sample(self):
        for k, v in _snapshot(self.mx).items():
            self.peak[k] = max(self.peak[k], v)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()


def _worker(args):
    import mlx.core as mx
    from importlib.metadata import version

    prompts = json.loads(args.prompts.read_text())
    stop = frozenset(prompts.pop("stop"))
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 << 20)
    if args.worker == "fast":
        from fast_qwen4 import FastQwen4Engine

        opened = FastQwen4Engine(
            args.model_dir, ple_mmap="on", load_mtp=False, prefill_chunk_size=CHUNK
        )
    else:
        opened = _reference(
            args.model_dir,
            args.result.parent,
            canonical_math=args.phase == "parity",
        )

    with opened as model:
        is_fast = args.worker == "fast"
        if not is_fast:
            mx.eval(model.parameters())  # guard: allow-eval
            if args.phase == "parity":
                # Warm up oMLX's compiled MRoPERotaryEmbedding L=1 path once so
                # trial 1 matches trial 2+ (upstream first-call L=1 compile bug).
                warm = model(mx.array([[1]], dtype=mx.int32), cache=model.make_cache())
                mx.eval(warm.logits)  # guard: allow-eval

        def make_cache(ids, steps):
            return (
                model.model.make_cache(len(ids) + steps)
                if is_fast
                else model.make_cache()
            )

        def forward(ids, cache, *, prefill):
            if is_fast:
                if prefill:
                    return model._prefill(ids, cache)
                return model._decode(ids[0], cache)
            if not prefill:
                return model(mx.array([ids], dtype=mx.int32), cache=cache).logits
            for i in range(0, len(ids), CHUNK):
                hidden = model.model(
                    mx.array([ids[i : i + CHUNK]], dtype=mx.int32),
                    cache=cache,
                )[:, -1:]
                mx.eval(hidden)  # guard: allow-eval
            return hidden

        def logits(h, prefill):
            row = (
                model.model.lm_head(h)
                if is_fast
                else model.lm_head(h)
                if prefill
                else h
            )
            return row.reshape(-1)[: args.vocab]

        def sample(ids, limit, *, capture):
            cache = make_cache(ids, limit)
            hidden = forward(ids, cache, prefill=True)
            mx.eval(hidden)  # guard: allow-eval
            start = perf_counter()
            tokens, rows = [], []
            for step in range(limit):
                if capture or not is_fast:
                    row = logits(hidden, step == 0)
                    best = int(mx.argmax(row).item())
                    if capture:
                        rows.append(np.array(row.astype(mx.bfloat16).view(mx.uint16)))
                else:
                    best = int(model.model.lm_head_argmax(hidden)[1].item())
                tokens.append(best)
                if best in stop or step == limit - 1:
                    break
                hidden = forward([best], cache, prefill=False)
            return tokens, rows, perf_counter() - start

        if args.phase == "parity":
            metrics, arrays = {}, {}
            for name, ids in prompts.items():
                tokens, rows, _ = sample(ids, args.tokens, capture=True)
                arrays[name] = np.stack(rows)
                metrics[name] = {"tokens": tokens, "prompt_tokens": len(ids)}
            np.savez(args.result.with_suffix(".npz"), **arrays)
            if is_fast:
                for name in ("prose", "5k_grounded"):
                    direct = metrics[name]["tokens"]
                    expected = direct[:-1] if direct[-1] in stop else direct
                    generated = model.generate(
                        prompts[name],
                        max_tokens=args.tokens,
                        loop_abort=False,
                    )
                    metrics[f"pipelined_{name}"] = generated.token_ids == expected
            if is_fast and not args.no_chat:
                for effort in ("low", "off"):
                    answer = model.chat(
                        [{"role": "user", "content": MATH}],
                        reasoning_effort=effort,
                        max_tokens=512,
                        loop_abort=False,
                    )
                    message = answer.message or {}
                    metrics[f"chat_{effort}"] = {
                        "reasoning": bool(message.get("reasoning_content")),
                        "content": bool(message.get("content")),
                        "finish_reason": answer.finish_reason,
                    }
        else:
            # Warm both text paths without including the first Metal compile.
            sample(prompts["prose"], 8, capture=False)
            mx.synchronize()
            mx.clear_cache()
            steady = _snapshot(mx)
            if is_fast:
                prefill = model._prefill
                start = None

                def measure_prefill(ids, cache):
                    nonlocal start
                    h = prefill(ids, cache)
                    mx.eval(h)  # guard: allow-eval
                    start = perf_counter()
                    return h

                model._prefill = measure_prefill
                try:
                    answer = model.generate(
                        prompts["prose"],
                        max_tokens=args.tokens,
                        loop_abort=False,
                    )
                    seconds = perf_counter() - start
                finally:
                    model._prefill = prefill
                tokens = answer.token_ids
            else:
                tokens, _, seconds = sample(
                    prompts["prose"], args.tokens, capture=False
                )

            ids = prompts["5k_grounded"]
            # Dense and indexed sparse attention have separate Metal kernels.
            # Exercise both before the timed pass.
            warm = forward(ids, make_cache(ids, 1), prefill=True)
            mx.eval(warm)  # guard: allow-eval
            del warm
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            with _MemorySampler(mx) as memory:
                start = perf_counter()
                cache = make_cache(ids, 1)
                hidden = forward(ids, cache, prefill=True)
                mx.eval(hidden)  # guard: allow-eval
                prefill_seconds = perf_counter() - start
            metrics = {
                "decode_tokens": len(tokens),
                "decode_seconds": seconds,
                "decode_tok_s": len(tokens) / seconds,
                "prefill_tokens": len(ids),
                "prefill_seconds": prefill_seconds,
                "prefill_tok_s": len(ids) / prefill_seconds,
                "steady_gib": steady,
                "prefill_peak_gib": memory.peak,
                "fast_b1": is_fast and model.model.can_use_fast_b1_decode(cache),
            }

        metrics["mlx_version"] = version("mlx")
        if not is_fast:
            metrics["mlx_vlm_version"] = version("mlx-vlm")
            from importlib.metadata import PackageNotFoundError

            try:
                metrics["omlx_version"] = version("omlx")
            except PackageNotFoundError:
                metrics["omlx_version"] = None
        args.result.write_text(json.dumps(metrics))


def _sha(tokens):
    return sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest()


def _cosine(a, b):
    fa = (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    fb = (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return float(np.sum(fa * fb) / (np.linalg.norm(fa) * np.linalg.norm(fb)))


def _standalone_decode_floor_tok_s(chip: str) -> float:
    """Bandwidth-aware standalone decode floor used only when no reference pairs exist."""
    chip_l = str(chip or "").lower()
    if "ultra" in chip_l or "max" in chip_l:
        return max(47.0, 43.2 * 1.09)
    if "pro" in chip_l:
        return 40.0
    return 24.0


def evaluate_gate(receipt):
    parity = receipt["parity"]
    trials = [run for run in receipt["trials"] if run["engine"] == "fast"]
    pairs = receipt["pairs"]
    if not trials:
        speed_ok = False
    elif pairs:
        # When paired reference runs exist, gate strictly on paired ratios so chip
        # memory-bandwidth differences do not false-fail an otherwise faster engine.
        speed_ok = mean(p["decode_ratio"] for p in pairs) >= 1.09 and (
            mean(p["prefill_ratio"] for p in pairs) >= 1.00
            or mean(t["prefill_tok_s"] for t in trials) >= 620
        )
    else:
        speed_ok = (
            mean(t["decode_tok_s"] for t in trials)
            >= _standalone_decode_floor_tok_s(receipt.get("chip", ""))
            and mean(t["prefill_tok_s"] for t in trials) >= 620
        )
    acceptance = {
        "self_checks": (
            receipt["chat"]["chat_low"]
            == {"reasoning": True, "content": True, "finish_reason": "stop"}
            and receipt["chat"]["chat_off"]
            == {"reasoning": False, "content": True, "finish_reason": "stop"}
            and all(receipt["pipelined"].values())
            and bool(trials)
            and all(t["fast_b1"] and t["prefill_tokens"] == 5000 for t in trials)
        ),
        "parity": None
        if parity is None
        else all(
            row["token_agreement"] >= 0.999
            and row["min_logit_cosine"] >= 0.9999
            for row in parity.values()
        ),
        "memory": bool(trials)
        and all(
            t["steady_gib"]["mlx_active"] <= 20.5
            and t["prefill_peak_gib"]["phys_footprint"] <= 23
            for t in trials
        ),
        "speed": speed_ok,
    }
    return acceptance


@contextmanager
def _serialized(directory=None):
    del directory
    shared = str(ROOT / "packages" / "fast-shared" / "src")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    from fast_shared.bench import gpu_validation_lock

    with gpu_validation_lock(label="qwen4_hw_gate"):
        yield


def run_gate(directory, *, pairs=4, tokens=128, reference=None, no_chat=False):
    from fast_qwen4.tokenizer import Qwen4Tokenizer

    vocab = Qwen4Tokenizer(directory).mapped_vocab_size
    reference = reference or reference_python()
    scratch_root = ROOT / "artifacts"
    scratch_root.mkdir(exist_ok=True)
    with _serialized(scratch_root), tempfile.TemporaryDirectory(
        prefix="qwen4-gate-",
        dir=scratch_root,
    ) as temp:
        scratch = Path(temp)
        prompts = scratch / "prompts.json"
        inputs = _prompt_ids(directory)
        prompts.write_text(json.dumps(inputs))

        def worker(engine, phase, i):
            result = scratch / f"{engine}-{phase}-{i}.json"
            command = [
                sys.executable if engine == "fast" else reference,
                __file__,
                "--worker",
                engine,
                "--phase",
                phase,
                "--model-dir",
                str(directory),
                "--prompts",
                str(prompts),
                "--result",
                str(result),
                "--tokens",
                str(tokens),
                "--vocab",
                str(vocab),
            ]
            if no_chat:
                command.append("--no-chat")
            print(f"{phase} {i + 1} {engine}", file=sys.stderr, flush=True)
            subprocess.run(command, check=True)
            return json.loads(result.read_text()), result.with_suffix(".npz")

        a, af = worker("fast", "parity", 0)
        parity = None
        if reference:
            b, bf = worker("reference", "parity", 0)
            parity = {}
            with np.load(af) as aa, np.load(bf) as bb:
                for name in aa.files:
                    x, y = a[name]["tokens"], b[name]["tokens"]
                    parity[name] = {
                        "prompt_tokens": a[name]["prompt_tokens"],
                        "prompt_sha256": _sha(inputs[name]),
                        "fast_tokens": len(x),
                        "reference_tokens": len(y),
                        "token_agreement": sum(i == j for i, j in zip(x, y))
                        / max(len(x), len(y)),
                        "min_logit_cosine": min(
                            _cosine(i, j) for i, j in zip(aa[name], bb[name])
                        ),
                        "sha_fast": _sha(x),
                        "sha_reference": _sha(y),
                        "exact_sha_match": _sha(x) == _sha(y),
                    }

        trials, comparisons = [], []
        for pair in range(pairs):
            order = ["fast", "reference"] if pair % 2 == 0 else ["reference", "fast"]
            if not reference:
                order = ["fast"]
            run = {}
            for engine in order:
                values, _ = worker(engine, "speed", pair)
                run[engine] = values
                trials.append({"pair": pair + 1, "engine": engine, **values})
            if reference:
                comparisons.append(
                    {
                        "pair": pair + 1,
                        "decode_ratio": run["fast"]["decode_tok_s"]
                        / run["reference"]["decode_tok_s"],
                        "prefill_ratio": run["fast"]["prefill_tok_s"]
                        / run["reference"]["prefill_tok_s"],
                    }
                )
        receipt = {
            "schema": 1,
            "chip": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "macos": platform.mac_ver()[0],
            "checkpoint_config_sha256": sha256(
                (directory / "config.json").read_bytes()
            ).hexdigest(),
            "prefill_chunk": CHUNK,
            "max_decode_tokens": tokens,
            "reference": "oMLX-compatible mlx_vlm text path" if reference else None,
            "reference_parity_mode": (
                "canonical mlx_vlm (hc_fused, attn_fused, and gathered QSA disabled)"
                if reference
                else None
            ),
            "reference_speed_mode": (
                "default oMLX (hc_fused, attn_fused, and gathered QSA enabled)"
                if reference
                else None
            ),
            "parity": parity,
            "chat": {k: v for k, v in a.items() if k.startswith("chat_")},
            "pipelined": {k: v for k, v in a.items() if k.startswith("pipelined_")},
            "trials": trials,
            "pairs": comparisons,
        }
        from bench_lib.strict import model_identity
        receipt.update(model_identity(directory))
        if not no_chat:
            receipt["acceptance"] = evaluate_gate(receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--worker", choices=("fast", "reference"), help=argparse.SUPPRESS
    )
    parser.add_argument("--phase", choices=("parity", "speed"), help=argparse.SUPPRESS)
    parser.add_argument("--prompts", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--vocab", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-chat", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pairs < 1 or args.tokens < 1:
        parser.error("pairs and tokens must be positive")
    if args.worker:
        _worker(args)
        return 0

    from fast_qwen4.paths import resolve_paths

    report = run_gate(
        resolve_paths().resolve_model_dir(args.model_dir),
        pairs=args.pairs,
        tokens=args.tokens,
        no_chat=args.no_chat,
    )
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")
    return int(False in report.get("acceptance", {}).values())


if __name__ == "__main__":
    raise SystemExit(main())
