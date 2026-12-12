"""Pure-CPU tests for multi-ISA C++17 Q8_0 tiled EmbeddingGemma-2 query encoder.

Covers:
  1. Zero-MLX import and runtime guarantee (clean subprocess check).
  2. Backend resolution & hardware XCR0/CPUID safety matrix + env overrides.
  3. Synthetic parity across all available host backends (tiled SIMD, unblocked_q8,
     portable_cpp) vs exact NumPy FP32 & Q8_0 references, arbitrary L in {2, 4, 6},
     Matryoshka dimension slicing, SWA sliding-window masking, and multi-thread invariance.
  4. Cross-compile with -Wall -Wextra -Werror, ZERO weak COMDAT symbols in avx512_vnni.o,
     and objdump disassembly verifying `vpdpbusd` + `zmm` in avx512_vnni and `vfmadd231ps` +
     `vpmovsxbd` + `ymm` (zero zmm) in avx2.
  5. Real 24-layer EmbeddingGemma-2 weights parity (`min_cos >= 0.99990`, `mean_cos >= 0.99994`)
     across 16 real search queries + short `ref_vecs_64.npz` fixtures (auto-skipped if weights absent).
  6. Live x86_64 / macOS Rosetta 2 (`ROSETTA_ADVERTISE_AVX=1`) `avx2` parity on synthetic AND
     real 24-layer EmbeddingGemma-2 weights (`min_cos >= 0.99990`, `mean_cos >= 0.99994`).
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from fast_shared import cpu_kernels as ck
from fast_shared import eg2_cpu_query as eq

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_WEIGHTS_NPZ = Path.home() / ".cache" / "fast-embeddinggemma-2" / "artifacts" / "weights" / "embeddinggemma_2_f16.npz"
REAL_TOKENIZER_JSON = Path.home() / ".cache" / "fast-embeddinggemma-2" / "artifacts" / "tokenizer" / "tokenizer.json"
REF_VECS_64_NPZ = REPO_ROOT / "packages" / "fast-embeddinggemma-2" / "tests" / "fixtures" / "ref_vecs_64.npz"

REAL_SEARCH_QUERIES: tuple[str, ...] = (
    "task: search result | query: how does AVX2 FMA tiling reduce DRAM bandwidth for quantized matmul?",
    "task: search result | query: best practices for PostgreSQL vacuum tuning on high write workloads",
    "task: search result | query: difference between rotary positional embeddings and ALiBi attention",
    "task: search result | query: how to configure Linux cgroup v2 cpu.max limits in Docker containers",
    "task: search result | query: explain sliding window attention versus full bidirectional self-attention",
    "task: search result | query: what causes register spills in x86_64 SIMD GEMM microkernels?",
    "task: search result | query: comparing BM25 lexical retrieval with dense bi-encoder hybrid search",
    "task: search result | query: symptoms and treatment of vitamin D deficiency in adults",
    "task: search result | query: how to make sourdough starter from rye flour and filtered water",
    "task: search result | query: Federal Reserve interest rate decision impact on treasury yields",
    "task: search result | query: Python ctypes memory alignment requirements for 512-bit AVX-512 loads",
    "task: search result | query: troubleshooting DNS resolution timeouts on Ubuntu 24.04 systemd-resolved",
    "task: search result | query: Matryoshka representation learning dimensionality truncation trade-offs",
    "task: search result | query: architectural differences between AMD Zen 3 and Zen 4 vector pipelines",
    "task: search result | query: how does pthread_atfork prevent deadlocks after os.fork in worker pools?",
    "task: search result | query: top hiking trails near Banff National Park in late September",
)


def _rosetta_available() -> bool:
    if platform.system() != "Darwin" or platform.machine().lower() != "arm64":
        return False
    if shutil.which("arch") is None:
        return False
    proc = subprocess.run(
        ["arch", "-x86_64", "/usr/bin/uname", "-m"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "x86_64"


def _load_real_query_and_fixture_seqs() -> tuple[list[list[int]], list[list[int]], np.ndarray]:
    """Return `(query_seqs_16, ref_short_seqs, ref_v_f16_short)` using real tokenizer & ref_vecs_64.npz."""
    rz = np.load(REF_VECS_64_NPZ)
    ids_all, lens_all, v_f16 = rz["ids"], rz["lens"], rz["v_f16"]
    short_idx = np.where(lens_all <= 128)[0]
    ref_short_seqs = [ids_all[int(i), : int(lens_all[int(i)])].tolist() for i in short_idx]
    ref_v_f16_short = np.asarray(v_f16[short_idx], dtype=np.float32)

    query_seqs: list[list[int]] = []
    if REAL_TOKENIZER_JSON.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tok = Tokenizer.from_file(str(REAL_TOKENIZER_JSON))
            for q in REAL_SEARCH_QUERIES:
                ids = list(tok.encode(q).ids)
                if ids:
                    query_seqs.append(ids)
        except Exception:
            query_seqs = []

    if len(query_seqs) < 16:
        # Fallback: 16 realistic query-length token slices from ref_vecs_64.npz
        query_seqs = []
        for i in range(16):
            sl = min(int(lens_all[i]), 16 + (i % 5) * 8)
            query_seqs.append(ids_all[i, :sl].tolist())

    return query_seqs, ref_short_seqs, ref_v_f16_short


# ---------------------------------------------------------------------------
# 1. Zero-MLX import and runtime check
# ---------------------------------------------------------------------------


def test_zero_mlx_import_and_runtime() -> None:
    code = "\n".join(
        [
            "import sys, numpy as np",
            "import fast_shared.eg2_cpu_query as eq",
            "assert 'mlx' not in sys.modules, 'mlx imported eagerly!'",
            "cfg = eq.make_eg2_config(2, hidden_size=64, intermediate_size=128, swa_head_dim=32, full_head_dim=64, embed_dim=64)",
            "sd = eq.make_synthetic_state_dict(cfg, seed=11)",
            "with eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend='auto', n_threads=2) as enc:",
            "    out = enc.encode_hidden(np.ones((8, 64), dtype=np.float32))",
            "    assert out.shape == (64,) and abs(float(np.linalg.norm(out)) - 1.0) < 1e-4",
            "assert 'mlx' not in sys.modules, 'mlx imported at runtime!'",
            "print('EG2_ZERO_MLX_OK')",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "EG2_ZERO_MLX_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Backend resolution & hardware safety guards
# ---------------------------------------------------------------------------


def test_backend_resolution_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(eq.EG2_BACKEND_ENV, raising=False)

    isa_zen4 = {
        "machine": "x86_64",
        "x86_xcr0_avx": True,
        "x86_xcr0_avx512": True,
        "x86_fma": True,
        "x86_avx2": True,
        "x86_avx512_vnni": True,
    }
    assert eq.resolve_eg2_backend("auto", isa_info=isa_zen4) == "avx512_vnni"
    assert eq.resolve_eg2_backend("avx2", isa_info=isa_zen4) == "avx2"
    assert eq.resolve_eg2_backend("unblocked_q8", isa_info=isa_zen4) == "unblocked_q8"
    assert eq.resolve_eg2_backend("portable_cpp", isa_info=isa_zen4) == "portable_cpp"

    isa_zen3 = {**isa_zen4, "x86_avx512_vnni": False, "x86_xcr0_avx512": False}
    assert eq.resolve_eg2_backend("auto", isa_info=isa_zen3) == "avx2"
    # Unsafe avx512_vnni request downgrades cleanly to avx2
    assert eq.resolve_eg2_backend("avx512_vnni", isa_info=isa_zen3) == "avx2"

    # XCR0 blocks AVX-512 even if CPUID flags present
    isa_xcr0_no512 = {**isa_zen4, "x86_xcr0_avx512": False}
    assert eq.resolve_eg2_backend("auto", isa_info=isa_xcr0_no512) == "avx2"
    assert eq.resolve_eg2_backend("avx512_vnni", isa_info=isa_xcr0_no512) == "avx2"

    # XCR0 blocks all AVX -> portable_cpp
    isa_no_avx = {**isa_zen4, "x86_xcr0_avx": False, "x86_xcr0_avx512": False}
    assert eq.resolve_eg2_backend("auto", isa_info=isa_no_avx) == "portable_cpp"
    assert eq.resolve_eg2_backend("avx2", isa_info=isa_no_avx) == "portable_cpp"

    # ARM64 dotprod vs non-dotprod
    assert eq.resolve_eg2_backend("auto", isa_info={"machine": "arm64", "arm_dotprod": True}) == "neon"
    assert eq.resolve_eg2_backend("auto", isa_info={"machine": "arm64", "arm_dotprod": False}) == "portable_cpp"

    # Env override
    monkeypatch.setenv(eq.EG2_BACKEND_ENV, "unblocked_q8")
    assert eq.resolve_eg2_backend("auto", isa_info=isa_zen4) == "unblocked_q8"

    with pytest.raises(ValueError):
        eq.resolve_eg2_backend("bogus_backend")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Synthetic multi-backend parity (L in {2, 4, 6}, SWA window, Matryoshka, threads)
# ---------------------------------------------------------------------------


def _host_testable_backends() -> list[str]:
    isa = ck.detect_cpu_isa()
    mach = str(isa.get("machine", "")).lower()
    backends = ["portable_cpp", "unblocked_q8"]
    if mach in ("arm64", "aarch64") and isa.get("arm_dotprod"):
        backends.append("neon")
    elif mach in ("x86_64", "amd64"):
        if isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_xcr0_avx"):
            backends.append("avx2")
        if isa.get("x86_avx512_vnni") and isa.get("x86_fma") and isa.get("x86_xcr0_avx512"):
            backends.append("avx512_vnni")
    return backends


def _quantize_state_dict_q8_np(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if v.ndim == 2 and k != "emb_proj" and (v.shape[1] % 32) == 0:
            b = v.astype(np.float32).reshape(-1, 32)
            mx = np.max(np.abs(b), axis=1, keepdims=True)
            sc = mx / np.float32(127.0)
            q = np.clip(np.rint(b / np.where(sc > 0.0, sc, np.float32(1.0))), -127.0, 127.0)
            out[k] = (q * sc).reshape(v.shape).astype(np.float32)
        else:
            out[k] = v
    return out


def _make_well_conditioned_synthetic_sd(cfg: eq.Eg2ModelConfig, *, seed: int) -> dict[str, np.ndarray]:
    """Synthetic weights with realistic bounded weights and residual-branch gains."""
    sd = eq.make_synthetic_state_dict(cfg, seed=seed)
    rng = np.random.default_rng(seed + 999)
    for k, v in list(sd.items()):
        if v.ndim == 2 and k != "embed_tokens":
            scale = np.float32(1.0 / np.sqrt(v.shape[1]))
            sd[k] = rng.uniform(-scale, scale, size=v.shape).astype(np.float32)
        elif k.endswith(("_pa_ln", "_poff_ln", "_pple_ln")):
            sd[k] = rng.uniform(0.15, 0.30, size=v.shape).astype(np.float32)
        elif k.endswith("_scalar"):
            sd[k] = rng.uniform(0.80, 0.98, size=v.shape).astype(np.float32)
    return sd


@pytest.mark.parametrize("num_layers", [2, 4, 6])
def test_synthetic_parity_all_backends_and_shapes(num_layers: int) -> None:
    cfg = eq.make_eg2_config(
        num_layers,
        hidden_size=128,
        intermediate_size=256,
        num_q_heads=4,
        embed_dim=192,
        swa_head_dim=64,
        full_head_dim=128,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=6,  # exercises SWA window masking cleanly at S >= 16!
    )
    sd = _make_well_conditioned_synthetic_sd(cfg, seed=100 + num_layers)
    sd_q8 = _quantize_state_dict_q8_np(sd)
    rng = np.random.default_rng(200 + num_layers)
    backends = _host_testable_backends()

    for S in (1, 5, 13, 16, 24, 32):
        h = rng.standard_normal((S, cfg.hidden_size), dtype=np.float32) * np.float32(1.5)
        ref_full = eq.reference_forward_hidden_fp32(h, sd, cfg)
        ref_q8 = eq.reference_forward_hidden_fp32(h, sd_q8, cfg)
        ref_matryoshka = eq.reference_forward_hidden_fp32(h, sd, cfg, dimensions=128)

        outputs_by_backend: dict[str, np.ndarray] = {}
        for b in backends:
            with eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend=b, n_threads=3) as enc:
                assert enc.backend == b
                assert enc.weight_bytes > 0
                out_t3 = enc.encode_hidden(h, n_threads=3)
                out_t1 = enc.encode_hidden(h, n_threads=1)
                out_m = enc.encode_hidden(h, dimensions=128, n_threads=3)
                # Single-thread vs multi-thread determinism
                assert float(np.max(np.abs(out_t3 - out_t1))) < 1e-5, f"thread mismatch L={num_layers} S={S} b={b}"
                cos_full = float(np.dot(out_t3, ref_full))
                cos_q8 = float(np.dot(out_t3, ref_q8))
                cos_m = float(np.dot(out_m, ref_matryoshka))
                assert cos_full >= 0.9999, f"L={num_layers} S={S} b={b} cos_full={cos_full}"
                assert cos_q8 >= 0.99999, f"L={num_layers} S={S} b={b} cos_q8={cos_q8}"
                assert cos_m >= 0.9999, f"L={num_layers} S={S} b={b} cos_m={cos_m}"
                outputs_by_backend[b] = out_t3

        # All backends must agree with each other to > 0.99999
        base = outputs_by_backend["portable_cpp"]
        for b, vec in outputs_by_backend.items():
            assert float(np.dot(base, vec)) >= 0.99999, f"cross-backend drift {b} vs portable_cpp"


# ---------------------------------------------------------------------------
# 4. Cross-compile -Werror, ZERO weak COMDAT, and vpdpbusd / avx2 disassembly
# ---------------------------------------------------------------------------


def test_cross_compile_zero_comdat_and_vpdpbusd_disasm(tmp_path: Path) -> None:
    cxx = ck._find_cxx_compiler()
    assert cxx is not None
    sys_name = platform.system()
    host_mach = platform.machine().lower()

    if sys_name == "Darwin" or host_mach in ("arm64", "aarch64"):
        p_arm, _ = eq.build_arm64_eg2_shared_lib(
            cache_dir=tmp_path / "arm_cache",
            cxx=cxx,
            system=sys_name,
            arch="arm64" if sys_name == "Darwin" else host_mach,
            extra_flags=["-Werror"],
            load=(host_mach in ("arm64", "aarch64")),
        )
        assert p_arm.is_file()

    if sys_name == "Darwin" or host_mach in ("x86_64", "amd64"):
        p_x86, _ = eq.build_multi_isa_x86_eg2_shared_lib(
            cache_dir=tmp_path / "x86_cache",
            cxx=cxx,
            system=sys_name,
            arch="x86_64",
            extra_flags=["-Werror"],
            load=(host_mach in ("x86_64", "amd64")),
        )
        assert p_x86.is_file()

        # Compile isolated tier .o files to inspect weak COMDAT & exact ISA mnemonics
        tier_src = tmp_path / "eg2_tier.cpp"
        tier_src.write_text(eq._EG2_TIER_CPP_SOURCE, encoding="utf-8")
        tier_objs: dict[str, Path] = {}
        for tier in eq.EG2_X86_TIERS:
            obj_p = tmp_path / f"eg2_tier_{tier}.o"
            flags = [
                *eq.eg2_compile_flags(tier, shared=False, system=sys_name, arch="x86_64"),
                "-c",
                "-fPIC",
                "-fvisibility=hidden",
                f"-DEG2_TIER_PREFIX=eg2_tier_{tier}_",
                "-Werror",
            ]
            proc = subprocess.run([cxx, *flags, str(tier_src), "-o", str(obj_p)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"Tier {tier} compile failed:\n{proc.stderr}"
            tier_objs[tier] = obj_p

        # Zero weak COMDAT check on avx512_vnni tier .o
        if shutil.which("nm"):
            if sys_name == "Darwin":
                nm = subprocess.run(["nm", "-g", "-m", str(tier_objs["avx512_vnni"])], check=True, capture_output=True, text=True).stdout
                weak_syms = [ln for ln in nm.splitlines() if "weak external" in ln and "undefined" not in ln]
            else:
                nm = subprocess.run(["nm", "--defined-only", str(tier_objs["avx512_vnni"])], check=True, capture_output=True, text=True).stdout
                weak_syms = [
                    ln for ln in nm.splitlines() if (" W " in ln or " V " in ln) and " DW.ref." not in ln
                ]
            assert not weak_syms, f"Weak COMDAT symbols leaked into eg2_tier_avx512_vnni.o: {weak_syms[:10]}"

        # Exact disassembly verification
        if shutil.which("objdump"):
            dis_512 = subprocess.run(["objdump", "-d", str(tier_objs["avx512_vnni"])], check=True, capture_output=True, text=True).stdout
            assert "vpdpbusd" in dis_512, "Missing vpdpbusd instruction in avx512_vnni tier!"
            assert "zmm" in dis_512, "Missing zmm registers in avx512_vnni tier!"

            dis_avx2 = subprocess.run(["objdump", "-d", str(tier_objs["avx2"])], check=True, capture_output=True, text=True).stdout
            assert "vfmadd231ps" in dis_avx2, "Missing vfmadd231ps in avx2 tier!"
            assert "vpmovsxbd" in dis_avx2, "Missing vpmovsxbd in avx2 tier!"
            assert "ymm" in dis_avx2, "Missing ymm registers in avx2 tier!"
            assert "zmm" not in dis_avx2, "zmm leaked into avx2 tier!"
            assert "vpdpbusd" not in dis_avx2, "vpdpbusd leaked into avx2 tier!"

            dis_port = subprocess.run(["objdump", "-d", str(tier_objs["portable_cpp"])], check=True, capture_output=True, text=True).stdout
            assert "ymm" not in dis_port and "zmm" not in dis_port, "AVX register leaked into portable_cpp tier!"


# ---------------------------------------------------------------------------
# 5. Real EmbeddingGemma-2 weights parity (16 search queries + ref_vecs_64)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_WEIGHTS_NPZ.is_file() and REF_VECS_64_NPZ.is_file()),
    reason="Real EmbeddingGemma-2 weights or ref_vecs_64.npz fixture not present on this host",
)
def test_real_embeddinggemma2_weights_parity_16_queries_and_ref_fixtures() -> None:
    query_seqs, ref_short_seqs, ref_v_f16_short = _load_real_query_and_fixture_seqs()
    all_seqs = query_seqs + ref_short_seqs

    v_ref_fp32 = eq.reference_forward_npz_fp32(REAL_WEIGHTS_NPZ, all_seqs)
    best_backend = eq.resolve_eg2_backend("auto")

    for b in (best_backend, "unblocked_q8"):
        with eq.Eg2CpuQueryEncoder.from_npz(REAL_WEIGHTS_NPZ, backend=b, n_threads=4) as enc:
            assert enc.config.num_layers == 24
            assert enc.backend == b
            v_q8 = enc.encode_token_ids(all_seqs, n_threads=4)
            assert v_q8.shape == v_ref_fp32.shape
            cos_all = np.sum(v_q8 * v_ref_fp32, axis=1)
            cos_q = cos_all[: len(query_seqs)]
            cos_fix = cos_all[len(query_seqs) :]
            cos_vs_f16 = np.sum(v_q8[len(query_seqs) :] * ref_v_f16_short, axis=1)
            print(
                f"[REAL_24L_{b}] all min_cos={cos_all.min():.6f} mean_cos={cos_all.mean():.6f} | "
                f"16q min={cos_q.min():.6f} mean={cos_q.mean():.6f} | "
                f"fix min={cos_fix.min():.6f} vs_f16_min={cos_vs_f16.min():.6f} | "
                f"w_mb={enc.weight_bytes / 1e6:.2f}"
            )
            assert float(cos_all.min()) >= 0.99990, f"{b} min_cos={cos_all.min():.6f} < 0.99990"
            assert float(cos_all.mean()) >= 0.99994, f"{b} mean_cos={cos_all.mean():.6f} < 0.99994"
            assert float(cos_vs_f16.min()) >= 0.99990, f"{b} vs v_f16 min_cos={cos_vs_f16.min():.6f} < 0.99990"

    # Also verify truncated L=6 real weights load & parity cleanly
    v_ref_l6 = eq.reference_forward_npz_fp32(REAL_WEIGHTS_NPZ, query_seqs[:4], num_layers=6)
    with eq.Eg2CpuQueryEncoder.from_npz(REAL_WEIGHTS_NPZ, backend=best_backend, num_layers=6, n_threads=4) as enc6:
        v_q8_l6 = enc6.encode_token_ids(query_seqs[:4], n_threads=4)
        cos6 = np.sum(v_q8_l6 * v_ref_l6, axis=1)
        assert float(cos6.min()) >= 0.99990, f"L=6 real weights min_cos={cos6.min():.6f}"


# ---------------------------------------------------------------------------
# 6. Live x86_64 / Rosetta 2 AVX2 runtime dispatch & real-weight parity
# ---------------------------------------------------------------------------


_X86_EG2_RUNNER_CPP = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
const char* eg2_cpu_active_isa_name(void);
int eg2_cpu_probe_x86_isa(uint32_t*, uint32_t*);
void* eg2_cpu_model_load_f16_bundle(const char*, const char*);
void eg2_cpu_model_destroy(void*);
const char* eg2_cpu_model_backend_name(const void*);
uint64_t eg2_cpu_model_weight_bytes(const void*);
int eg2_cpu_model_forward_hidden_batch(void*, const float*, const int32_t*, int, int, int, float*);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: runner <bundle.bin> <backend> <expect_active> <hidden.bin> <out.bin> [n_threads]\n");
        return 2;
    }
    const char* bundle_path = argv[1];
    const char* req_backend = argv[2];
    const char* expect_active = argv[3];
    const char* hidden_path = argv[4];
    const char* out_path = argv[5];
    const int n_threads = (argc > 6) ? std::atoi(argv[6]) : 4;

    uint32_t mask = 0, xcr0 = 0;
    eg2_cpu_probe_x86_isa(&mask, &xcr0);
    const char* active = eg2_cpu_active_isa_name();
    std::printf("ACTIVE=%s MASK=0x%x XCR0=0x%x\n", active, mask, xcr0);
    if (expect_active[0] != '\0' && std::strcmp(active, expect_active) != 0) {
        std::fprintf(stderr, "Active ISA mismatch: got %s expected %s\n", active, expect_active);
        return 10;
    }

    // Safety guard: requesting avx512_vnni when mask lacks bit 2 MUST return nullptr (never SIGILL)
    if ((mask & (1u << 2)) == 0u) {
        void* bad = eg2_cpu_model_load_f16_bundle(bundle_path, "avx512_vnni");
        if (bad != nullptr) {
            eg2_cpu_model_destroy(bad);
            std::fprintf(stderr, "Expected nullptr refusing unsupported avx512_vnni\n");
            return 11;
        }
    }

    void* model = eg2_cpu_model_load_f16_bundle(bundle_path, req_backend);
    if (!model) {
        std::fprintf(stderr, "Failed to load bundle with backend=%s\n", req_backend);
        return 12;
    }
    const char* used_backend = eg2_cpu_model_backend_name(model);
    std::printf("MODEL_BACKEND=%s WEIGHT_BYTES=%llu\n",
                used_backend,
                static_cast<unsigned long long>(eg2_cpu_model_weight_bytes(model)));

    // Read hidden.bin: int32 n_seqs, int32 H, int32 out_dim, int32 lens[n_seqs], float h_concat[sum(lens)*H]
    std::FILE* fh = std::fopen(hidden_path, "rb");
    if (!fh) return 13;
    int32_t hdr[3];
    if (std::fread(hdr, sizeof(int32_t), 3, fh) != 3) return 14;
    const int n_seqs = hdr[0], H = hdr[1], out_dim = hdr[2];
    std::vector<int32_t> lens(n_seqs);
    if (std::fread(lens.data(), sizeof(int32_t), n_seqs, fh) != static_cast<size_t>(n_seqs)) return 15;
    size_t tot_toks = 0;
    for (int i = 0; i < n_seqs; ++i) tot_toks += static_cast<size_t>(lens[i]);
    std::vector<float> h_concat(tot_toks * static_cast<size_t>(H));
    if (std::fread(h_concat.data(), sizeof(float), h_concat.size(), fh) != h_concat.size()) return 16;
    std::fclose(fh);

    std::vector<float> out_vecs(static_cast<size_t>(n_seqs) * static_cast<size_t>(out_dim));
    int rc = eg2_cpu_model_forward_hidden_batch(
        model, h_concat.data(), lens.data(), n_seqs, out_dim, n_threads, out_vecs.data()
    );
    eg2_cpu_model_destroy(model);
    if (rc != 0) {
        std::fprintf(stderr, "forward_hidden_batch failed rc=%d\n", rc);
        return 17;
    }

    std::FILE* fo = std::fopen(out_path, "wb");
    if (!fo) return 18;
    if (std::fwrite(out_vecs.data(), sizeof(float), out_vecs.size(), fo) != out_vecs.size()) return 19;
    std::fclose(fo);
    return 0;
}
"""


def _write_hidden_bin(path: Path, hidden_seqs: list[np.ndarray], out_dim: int) -> None:
    H = int(hidden_seqs[0].shape[1])
    lens = np.asarray([int(s.shape[0]) for s in hidden_seqs], dtype=np.int32)
    h_cat = np.ascontiguousarray(np.concatenate(hidden_seqs, axis=0), dtype=np.float32)
    with path.open("wb") as fp:
        fp.write(struct.pack("<3i", len(hidden_seqs), H, out_dim))
        fp.write(lens.tobytes())
        fp.write(h_cat.tobytes())


def test_rosetta_x86_64_live_avx2_parity_synthetic_and_real_weights(tmp_path: Path) -> None:
    sys_name = platform.system()
    host_mach = platform.machine().lower()
    cxx = ck._find_cxx_compiler()
    assert cxx is not None

    is_native_x86 = host_mach in ("x86_64", "amd64")
    is_rosetta = (not is_native_x86) and _rosetta_available()
    if not (is_native_x86 or is_rosetta):
        pytest.skip("Neither native x86_64 nor macOS Rosetta 2 available")

    lib_path, _ = eq.build_multi_isa_x86_eg2_shared_lib(
        cache_dir=tmp_path / "x86_multi_cache",
        cxx=cxx,
        system=sys_name,
        arch="x86_64",
        load=False,
    )
    runner_src = tmp_path / "eg2_runner.cpp"
    runner_bin = tmp_path / "eg2_runner"
    runner_src.write_text(_X86_EG2_RUNNER_CPP, encoding="utf-8")

    compile_cmd = [cxx, "-O2", "-std=c++17", "-mno-avx"]
    if sys_name == "Darwin":
        compile_cmd.extend(["-arch", "x86_64"])
    compile_cmd.extend([str(runner_src), str(lib_path), f"-Wl,-rpath,{lib_path.parent}"])
    if sys_name == "Linux":
        compile_cmd.append("-pthread")
    compile_cmd.extend(["-o", str(runner_bin)])
    subprocess.run(compile_cmd, check=True)

    def _run_x86(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        cmd = (["arch", "-x86_64", str(runner_bin), *args] if is_rosetta else [str(runner_bin), *args])
        return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    # Part A: Synthetic 4-layer bundle test (runs everywhere, including bare Linux x86_64 CI!)
    syn_cfg = eq.make_eg2_config(
        4, hidden_size=128, intermediate_size=256, num_q_heads=4, embed_dim=192,
        swa_head_dim=64, full_head_dim=128, swa_kv_heads=2, full_kv_heads=1,
    )
    syn_sd_f32 = _make_well_conditioned_synthetic_sd(syn_cfg, seed=77)
    syn_sd = {k: v.astype(np.float16).astype(np.float32) for k, v in syn_sd_f32.items()}
    syn_npz = tmp_path / "syn.npz"
    np.savez(syn_npz, **syn_sd)
    syn_bundle = tmp_path / "syn.f16.bin"
    eq.export_npz_to_f16_bundle(syn_npz, syn_bundle)

    rng = np.random.default_rng(77)
    syn_hs = [rng.standard_normal((s, 128), dtype=np.float32) for s in (1, 7, 16, 24)]
    syn_ref = np.stack([eq.reference_forward_hidden_fp32(h, syn_sd, syn_cfg) for h in syn_hs])
    syn_hbin = tmp_path / "syn_h.bin"
    _write_hidden_bin(syn_hbin, syn_hs, syn_cfg.embed_dim)

    env_base = os.environ.copy()
    env_base.pop(eq.EG2_BACKEND_ENV, None)
    if is_rosetta:
        # 1) Default Rosetta (no ROSETTA_ADVERTISE_AVX) -> portable_cpp
        env_noavx = env_base.copy()
        env_noavx.pop("ROSETTA_ADVERTISE_AVX", None)
        out_p = tmp_path / "syn_port.bin"
        p0 = _run_x86([str(syn_bundle), "auto", "portable_cpp", str(syn_hbin), str(out_p), "2"], env_noavx)
        assert p0.returncode == 0, f"Rosetta portable_cpp failed:\n{p0.stdout}\n{p0.stderr}"
        v0 = np.fromfile(out_p, dtype=np.float32).reshape(len(syn_hs), syn_cfg.embed_dim)
        assert float(np.sum(v0 * syn_ref, axis=1).min()) >= 0.9999

        # 2) Rosetta with ROSETTA_ADVERTISE_AVX=1 -> live x86_64 avx2!
        env_avx2 = env_noavx.copy()
        env_avx2["ROSETTA_ADVERTISE_AVX"] = "1"
        out_a2 = tmp_path / "syn_avx2.bin"
        p1 = _run_x86([str(syn_bundle), "avx2", "avx2", str(syn_hbin), str(out_a2), "3"], env_avx2)
        assert p1.returncode == 0, f"Rosetta avx2 failed:\n{p1.stdout}\n{p1.stderr}"
        v1 = np.fromfile(out_a2, dtype=np.float32).reshape(len(syn_hs), syn_cfg.embed_dim)
        assert float(np.sum(v1 * syn_ref, axis=1).min()) >= 0.9999
        assert float(np.sum(v1 * v0, axis=1).min()) >= 0.99999
    else:
        out_auto = tmp_path / "syn_auto.bin"
        p0 = _run_x86([str(syn_bundle), "auto", "", str(syn_hbin), str(out_auto), "3"], env_base)
        assert p0.returncode == 0, f"Native x86_64 auto failed:\n{p0.stdout}\n{p0.stderr}"
        v0 = np.fromfile(out_auto, dtype=np.float32).reshape(len(syn_hs), syn_cfg.embed_dim)
        assert float(np.sum(v0 * syn_ref, axis=1).min()) >= 0.9999

    # Part B: REAL 24-layer EmbeddingGemma-2 weights live x86_64 avx2 parity!
    if REAL_WEIGHTS_NPZ.is_file() and REF_VECS_64_NPZ.is_file():
        query_seqs, ref_short_seqs, ref_v_f16_short = _load_real_query_and_fixture_seqs()
        all_seqs = query_seqs + ref_short_seqs
        v_ref_fp32 = eq.reference_forward_npz_fp32(REAL_WEIGHTS_NPZ, all_seqs)

        # Gather scaled hidden states using exact FP16 embed_tokens from REAL_WEIGHTS_NPZ
        with np.load(REAL_WEIGHTS_NPZ) as z:
            emb_tbl = z["embed_tokens"]
            scale_h = np.float32(np.sqrt(512.0))
            real_hs = [
                np.ascontiguousarray(emb_tbl[np.asarray(seq, dtype=np.int32)].astype(np.float32) * scale_h)
                for seq in all_seqs
            ]

        real_bundle = tmp_path / "real_eg2_24l.f16.bin"
        real_hbin = tmp_path / "real_eg2_h.bin"
        real_out = tmp_path / "real_eg2_avx2.bin"
        eq.export_npz_to_f16_bundle(REAL_WEIGHTS_NPZ, real_bundle)
        _write_hidden_bin(real_hbin, real_hs, 768)

        env_real = env_base.copy()
        if is_rosetta:
            env_real["ROSETTA_ADVERTISE_AVX"] = "1"
        req_b = "avx2" if is_rosetta else "auto"
        exp_a = "avx2" if is_rosetta else ""
        pr = _run_x86([str(real_bundle), req_b, exp_a, str(real_hbin), str(real_out), "4"], env_real)
        assert pr.returncode == 0, f"Live x86_64 real-weight parity failed:\n{pr.stdout}\n{pr.stderr}"
        v_x86 = np.fromfile(real_out, dtype=np.float32).reshape(len(all_seqs), 768)
        cos_all = np.sum(v_x86 * v_ref_fp32, axis=1)
        cos_q = cos_all[: len(query_seqs)]
        cos_fix = cos_all[len(query_seqs) :]
        cos_vs_f16 = np.sum(v_x86[len(query_seqs) :] * ref_v_f16_short, axis=1)
        print(
            f"[ROSETTA_X86_AVX2_REAL_24L] {pr.stdout.strip().replace(chr(10), ' | ')} | "
            f"all min_cos={cos_all.min():.6f} mean_cos={cos_all.mean():.6f} | "
            f"16q min={cos_q.min():.6f} mean={cos_q.mean():.6f} | "
            f"fix min={cos_fix.min():.6f} vs_f16_min={cos_vs_f16.min():.6f}"
        )
        assert float(cos_all.min()) >= 0.99990, f"x86_64 avx2 real min_cos={cos_all.min():.6f} < 0.99990"
        assert float(cos_all.mean()) >= 0.99994, f"x86_64 avx2 real mean_cos={cos_all.mean():.6f} < 0.99994"
        assert float(cos_vs_f16.min()) >= 0.99990, f"x86_64 avx2 vs v_f16 min_cos={cos_vs_f16.min():.6f} < 0.99990"


# ---------------------------------------------------------------------------
# 7. Batched SeqPar + straggler peel: exact 0.0 parity, SWA+Global, bounded RAM, concurrency
# ---------------------------------------------------------------------------


def test_batched_seqpar_exact_zero_diff_uniform_and_mixed_all_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bit-for-bit 0.000e+00 SeqPar parity vs serial B=1 across B=1..32, mixed lengths, SWA+Global, and all ISAs."""
    monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
    cfg = eq.make_eg2_config(
        4,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        embed_dim=96,
        swa_head_dim=32,
        full_head_dim=64,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=512,  # exercises SWA boundary (>512) + Global layer 3
    )
    sd = _make_well_conditioned_synthetic_sd(cfg, seed=404)
    rng = np.random.default_rng(405)
    backends = _host_testable_backends()

    # Pre-generate hidden inputs for uniform B in {1, 2, 4, 8, 16, 32} and mixed (including >512 SWA + RoPE growth)
    uniform_cases = {B: rng.standard_normal((B, 16, cfg.hidden_size), dtype=np.float32) for B in (1, 2, 4, 8, 16, 32)}
    mixed_lens = [1, 5, 17, 32, 64, 128, 600]
    mixed_seqs = [rng.standard_normal((s, cfg.hidden_size), dtype=np.float32) for s in mixed_lens]
    mixed_h_cat = np.ascontiguousarray(np.concatenate(mixed_seqs, axis=0), dtype=np.float32)
    mixed_lens_arr = np.asarray(mixed_lens, dtype=np.int32)

    skewed_lens = [600, 8, 13, 32, 5, 17, 64, 9]
    skewed_seqs = [rng.standard_normal((s, cfg.hidden_size), dtype=np.float32) for s in skewed_lens]
    skewed_h_cat = np.ascontiguousarray(np.concatenate(skewed_seqs, axis=0), dtype=np.float32)
    skewed_lens_arr = np.asarray(skewed_lens, dtype=np.int32)

    for b in backends:
        with eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend=b, n_threads=4) as enc:
            # 1) Uniform B in {1, 2, 4, 8, 16, 32} across n_threads in {1, 2, 4, 8}
            for B, h_batch in uniform_cases.items():
                serial_ref = np.stack([enc.encode_hidden(h_batch[i], n_threads=1) for i in range(B)], axis=0)
                for nt in (1, 2, 4, 8):
                    got = enc.encode_hidden(h_batch, n_threads=nt)
                    assert got.shape == (B, cfg.embed_dim)
                    max_diff = float(np.max(np.abs(got - serial_ref)))
                    assert max_diff == 0.0, f"backend={b} B={B} nt={nt} max_diff={max_diff}"

            # 2) Matryoshka dimension slicing in batched mode
            h8 = uniform_cases[8]
            ref_m = np.stack([enc.encode_hidden(h8[i], dimensions=64, n_threads=1) for i in range(8)], axis=0)
            got_m = enc.encode_hidden(h8, dimensions=64, n_threads=8)
            assert got_m.shape == (8, 64)
            assert float(np.max(np.abs(got_m - ref_m))) == 0.0

            # 3) Variable/mixed lengths [1, 5, 17, 32, 64, 128, 600] (crosses sliding_window=512 & RoPE initial 512!)
            ref_mixed = np.stack([enc.encode_hidden(s, n_threads=4) for s in mixed_seqs], axis=0)
            out_mixed = np.empty((len(mixed_lens), cfg.embed_dim), dtype=np.float32)
            for nt in (1, 4, 8):
                rc = enc._lib.eg2_cpu_model_forward_hidden_batch(
                    enc._handle,
                    mixed_h_cat.ctypes.data,
                    mixed_lens_arr.ctypes.data,
                    len(mixed_lens),
                    cfg.embed_dim,
                    nt,
                    out_mixed.ctypes.data,
                )
                assert rc == 0
                assert float(np.max(np.abs(out_mixed - ref_mixed))) == 0.0, f"mixed mismatch b={b} nt={nt}"

            # 4) Skewed batch (Phase 1 straggler peel + Phase 2 SeqPar)
            ref_skewed = np.stack([enc.encode_hidden(s, n_threads=4) for s in skewed_seqs], axis=0)
            out_skewed = np.empty((len(skewed_lens), cfg.embed_dim), dtype=np.float32)
            rc = enc._lib.eg2_cpu_model_forward_hidden_batch(
                enc._handle,
                skewed_h_cat.ctypes.data,
                skewed_lens_arr.ctypes.data,
                len(skewed_lens),
                cfg.embed_dim,
                8,
                out_skewed.ctypes.data,
            )
            assert rc == 0
            assert float(np.max(np.abs(out_skewed - ref_skewed))) == 0.0

            # 5) Edge cases: B=0 empty batch & invalid seq_len <= 0
            empty_out = enc.encode_hidden(np.empty((0, 8, cfg.hidden_size), dtype=np.float32), n_threads=4)
            assert empty_out.shape == (0, cfg.embed_dim)
            bad_lens = np.asarray([8, 0, 4], dtype=np.int32)
            bad_out = np.empty((3, cfg.embed_dim), dtype=np.float32)
            rc_bad = enc._lib.eg2_cpu_model_forward_hidden_batch(
                enc._handle,
                mixed_h_cat.ctypes.data,
                bad_lens.ctypes.data,
                3,
                cfg.embed_dim,
                4,
                bad_out.ctypes.data,
            )
            assert rc_bad == -1


def test_batched_workspace_reuse_bounded_memory_and_concurrent_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify workspace reuse across calls, non-retention of >512 giant scratch, and concurrent thread safety."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv(eq.EG2_AMX_ENV, "off")

    cfg = eq.make_eg2_config(
        2,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        embed_dim=64,
        swa_head_dim=32,
        full_head_dim=64,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=512,
    )
    sd = _make_well_conditioned_synthetic_sd(cfg, seed=505)
    rng = np.random.default_rng(506)

    with eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=4) as enc:
        h_batch = rng.standard_normal((8, 32, cfg.hidden_size), dtype=np.float32)
        _ = enc.encode_hidden(h_batch[0], n_threads=1)
        single_ws_bytes = enc.workspace_bytes
        assert single_ws_bytes > 0

        # Repeated identical batches reuse cached per-worker workspaces within the
        # <= n_threads bound (on a single batch, thread-scheduling jitter may warm
        # fewer than n_threads workers before subsequent calls reach steady state).
        for _ in range(6):
            _ = enc.encode_hidden(h_batch, n_threads=4)
        ws_warm = enc.workspace_bytes
        assert ws_warm >= single_ws_bytes
        assert ws_warm <= 4 * single_ws_bytes
        assert ws_warm % single_ws_bytes == 0

        for _ in range(5):
            _ = enc.encode_hidden(h_batch, n_threads=4)
            assert enc.workspace_bytes >= ws_warm
            assert enc.workspace_bytes <= 4 * single_ws_bytes
            assert enc.workspace_bytes % single_ws_bytes == 0
        ws_steady = enc.workspace_bytes

        # One-off giant sequence (S=600 > 512) must NOT cannibalize or inflate warm cached pool
        h_giant = rng.standard_normal((600, cfg.hidden_size), dtype=np.float32)
        out_giant = enc.encode_hidden(h_giant, n_threads=4)
        assert out_giant.shape == (cfg.embed_dim,)
        assert enc.workspace_bytes == ws_steady

        # Concurrent external Python threads hitting growing RoPE lengths & mixed batches on the SAME encoder
        inputs = [
            rng.standard_normal((s, cfg.hidden_size), dtype=np.float32)
            for s in (16, 48, 520, 610, 24, 96, 550, 32)
        ]
        refs = [enc.encode_hidden(x, n_threads=1) for x in inputs]

        def _worker(idx: int) -> tuple[int, np.ndarray]:
            if idx % 2 == 0:
                return idx, enc.encode_hidden(inputs[idx], n_threads=4)
            # 3D batch of 4 copies of inputs[idx]
            b4 = np.repeat(inputs[idx][None, :, :], 4, axis=0)
            out4 = enc.encode_hidden(b4, n_threads=4)
            return idx, out4[0]

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_worker, range(len(inputs))))
        for idx, got in results:
            assert float(np.max(np.abs(got - refs[idx]))) == 0.0, f"concurrent mismatch idx={idx}"


def test_batched_edge_cases_s1_giant_peel_token_ids_and_256mib_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover S=1 batches, B=16 S=2048 all-Phase-1 peel, variable-length encode_token_ids, and strict 256 MiB cap."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")

    cfg = eq.make_eg2_config(
        2,
        hidden_size=64,
        intermediate_size=128,
        num_q_heads=4,
        embed_dim=64,
        swa_head_dim=32,
        full_head_dim=64,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=512,
    )
    sd = eq.make_synthetic_state_dict(cfg, seed=606, vocab_size=256)
    rng = np.random.default_rng(607)

    with eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=4) as enc:
        # (a) All seq_lens == 1 across B in {2, 4, 8, 16} and nt in {1, 4, 8}
        for B in (2, 4, 8, 16):
            h_s1 = rng.standard_normal((B, 1, cfg.hidden_size), dtype=np.float32)
            ref_s1 = np.stack([enc.encode_hidden(h_s1[i], n_threads=1) for i in range(B)], axis=0)
            for nt in (1, 4, 8):
                got_s1 = enc.encode_hidden(h_s1, n_threads=nt)
                assert got_s1.shape == (B, cfg.embed_dim)
                assert float(np.max(np.abs(got_s1 - ref_s1))) == 0.0

        # (b) B=16, S=2048: all-Phase-1 peel + zero retained giant scratch + warm cache preserved verbatim
        h_warm = rng.standard_normal((8, 32, cfg.hidden_size), dtype=np.float32)
        _ = enc.encode_hidden(h_warm, n_threads=4)
        ws_after_first = enc.workspace_bytes
        assert ws_after_first > 0

        h_2048 = rng.standard_normal((16, 2048, cfg.hidden_size), dtype=np.float32)
        out_2048 = enc.encode_hidden(h_2048, n_threads=4)
        assert out_2048.shape == (16, cfg.embed_dim)
        assert enc.workspace_bytes == ws_after_first
        for idx in (0, 7, 15):
            ref_one = enc.encode_hidden(h_2048[idx], n_threads=4)
            assert float(np.max(np.abs(out_2048[idx] - ref_one))) == 0.0
        assert enc.workspace_bytes == ws_after_first

        # (c) Synthetic variable-length encode_token_ids (including S=1, mixed, Matryoshka, empty)
        tok_seqs = [
            [3],
            [1, 5, 9, 13, 17],
            rng.integers(0, 256, size=(32,), dtype=np.int32).tolist(),
            rng.integers(0, 256, size=(75,), dtype=np.int32).tolist(),
            [42, 43],
            rng.integers(0, 256, size=(19,), dtype=np.int32).tolist(),
        ]
        # SeqPar path (AMX=off): bit-for-bit 0.0 vs serial B=1
        monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
        ref_tok = np.stack([enc.encode_token_ids(s, n_threads=1) for s in tok_seqs], axis=0)
        got_tok_sp = enc.encode_token_ids(tok_seqs, n_threads=8)
        assert got_tok_sp.shape == (len(tok_seqs), cfg.embed_dim)
        assert float(np.max(np.abs(got_tok_sp - ref_tok))) == 0.0

        ref_tok_m = np.stack([enc.encode_token_ids(s, dimensions=48, n_threads=1) for s in tok_seqs], axis=0)
        got_tok_m_sp = enc.encode_token_ids(tok_seqs, dimensions=48, n_threads=8)
        assert got_tok_m_sp.shape == (len(tok_seqs), 48)
        assert float(np.max(np.abs(got_tok_m_sp - ref_tok_m))) == 0.0

        # Auto path (AMX=auto -> routes B=6 M=134 nt=8 to AccFull on Apple Silicon): lossless cosine parity
        monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
        got_tok_auto = enc.encode_token_ids(tok_seqs, n_threads=8)
        assert got_tok_auto.shape == (len(tok_seqs), cfg.embed_dim)
        cos_tok = np.sum(got_tok_auto.astype(np.float64) * ref_tok.astype(np.float64), axis=1)
        assert float(cos_tok.min()) >= 0.999999

        got_tok_m_auto = enc.encode_token_ids(tok_seqs, dimensions=48, n_threads=8)
        assert got_tok_m_auto.shape == (len(tok_seqs), 48)
        cos_tok_m = np.sum(got_tok_m_auto.astype(np.float64) * ref_tok_m.astype(np.float64), axis=1)
        assert float(cos_tok_m.min()) >= 0.999999

        empty_tok = enc.encode_token_ids([], dimensions=48, n_threads=4)
        assert empty_tok.shape == (0, 48)

    # (d) High-thread (n_threads=64) & strict 256 MiB retained + peak concurrent workspace cap on full 24L EG2 geometry
    cap_bytes = 256 * 1024 * 1024
    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=608) as enc24:
        # 8 * S=256 on 24L EG2 would take ~378 MiB (> 256 MiB) if uncapped; must enforce <= 256 MiB
        h_256 = rng.standard_normal((8, 256, 512), dtype=np.float32)
        out_64t = enc24.encode_hidden(h_256, n_threads=64)
        assert out_64t.shape == (8, 768)
        assert 0 < enc24.workspace_bytes <= cap_bytes
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes
        ref_0 = enc24.encode_hidden(h_256[0], n_threads=8)
        assert float(np.max(np.abs(out_64t[0] - ref_0))) <= 1e-6

        # Concurrent multi-caller S=256 bursts must also strictly respect the 256 MiB concurrent & retained cap
        h_small = rng.standard_normal((2, 256, 512), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(enc24.encode_hidden, h_small[i % 2], n_threads=4) for i in range(6)]
            for f in futs:
                v = f.result()
                assert v.shape == (768,)
        assert 0 < enc24.workspace_bytes <= cap_bytes
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes


# ---------------------------------------------------------------------------
# 8. Lossless Apple Accelerate AMX (AccFull): parity, routing, chunking,
#    concurrency <= 256 MiB cap, and non-Apple -DEG2_DISABLE_ACCELERATE fallback
# ---------------------------------------------------------------------------


def _min_cos64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.ndim == 1:
        a64 = a64[None, :]
        b64 = b64[None, :]
    an = a64 / np.maximum(np.linalg.norm(a64, axis=1, keepdims=True), 1e-12)
    bn = b64 / np.maximum(np.linalg.norm(b64, axis=1, keepdims=True), 1e-12)
    return float(np.min(np.sum(an * bn, axis=1)))


def test_accfull_amx_parity_routing_and_chunk_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AccFull vs SeqPar parity (<= 2e-5, min_cos >= 0.999999), routing, and chunk/S>M_cap boundaries."""
    cfg = eq.make_eg2_config(
        4,
        hidden_size=128,
        intermediate_size=256,
        num_q_heads=4,
        embed_dim=192,
        swa_head_dim=64,
        full_head_dim=128,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=16,  # exercises SWA windowing cleanly alongside global layer 3
    )
    sd = _make_well_conditioned_synthetic_sd(cfg, seed=808)
    rng = np.random.default_rng(809)

    is_darwin_arm64 = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    with (
        eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=8) as enc,
        eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="portable_cpp", n_threads=4) as enc_port,
    ):
        deq_buf_bytes = int(enc._lib.eg2_cpu_acc_dequant_buf_bytes())
        if not is_darwin_arm64:
            assert not enc.amx_compiled
            assert deq_buf_bytes == 0
            pytest.skip("Apple Accelerate AMX AccFull path is macOS Apple Silicon only")

        assert enc.amx_compiled
        assert 0 < deq_buf_bytes <= 8 * 1024 * 1024  # <= 8.00 MiB (hard ceiling <= 12 MiB)
        w_bytes_initial = enc.weight_bytes

        def _run_varlen(
            target_enc: eq.Eg2CpuQueryEncoder,
            seqs: list[np.ndarray],
            *,
            nt: int = 8,
            dim: int | None = None,
        ) -> np.ndarray:
            eff_dim = target_enc.config.embed_dim if dim is None else dim
            h_cat = np.ascontiguousarray(np.concatenate(seqs, axis=0), dtype=np.float32)
            lens = np.asarray([int(s.shape[0]) for s in seqs], dtype=np.int32)
            out = np.empty((len(seqs), eff_dim), dtype=np.float32)
            rc = target_enc._lib.eg2_cpu_model_forward_hidden_batch(
                target_enc._handle, h_cat.ctypes.data, lens.ctypes.data, len(seqs), eff_dim, nt, out.ctypes.data
            )
            assert rc == 0
            return out

        def _assert_acc_vs_seqpar(label: str, seqs: list[np.ndarray], *, nt: int = 8, dim: int | None = None) -> None:
            monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
            v_sp = _run_varlen(enc, seqs, nt=nt, dim=dim)
            monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
            v_acc = _run_varlen(enc, seqs, nt=nt, dim=dim)
            v_acc_solo = np.stack(
                [enc.encode_hidden(s, dimensions=dim, n_threads=nt) for s in seqs],
                axis=0,
            )
            v_port = _run_varlen(enc_port, seqs, nt=4, dim=dim)

            max_abs_sp = float(np.max(np.abs(v_acc - v_sp)))
            min_cos_sp = _min_cos64(v_acc, v_sp)
            max_abs_solo = float(np.max(np.abs(v_acc - v_acc_solo)))
            max_abs_port = float(np.max(np.abs(v_acc - v_port)))
            min_cos_port = _min_cos64(v_acc, v_port)

            assert max_abs_sp <= 2e-5, f"{label}: AccFull vs SeqPar max_abs={max_abs_sp:.3e} > 2e-5"
            assert min_cos_sp >= 0.999999, f"{label}: AccFull vs SeqPar min_cos={min_cos_sp:.9f} < 0.999999"
            assert max_abs_solo <= 1e-6, f"{label}: AccFull packed vs solo max_abs={max_abs_solo:.3e} > 1e-6"
            assert max_abs_port <= 1e-6, f"{label}: AccFull vs exact Q8 portable max_abs={max_abs_port:.3e} > 1e-6"
            assert min_cos_port >= 0.9999999, f"{label}: AccFull vs exact Q8 min_cos={min_cos_port:.9f}"

        # 1) Uniform shapes
        for B, S in ((4, 32), (8, 32), (16, 32), (32, 32)):
            seqs = [rng.standard_normal((S, cfg.hidden_size), dtype=np.float32) for _ in range(B)]
            _assert_acc_vs_seqpar(f"uniform_B{B}_S{S}", seqs, nt=8)

        # 2) Ragged shapes
        for label, lens in (
            ("ragged_m256", [13, 27, 41, 19, 63, 7, 55, 31]),
            ("ragged_m512", [1, 5, 17, 32, 64, 128, 19, 43, 88, 11, 75, 29]),
        ):
            seqs = [rng.standard_normal((s, cfg.hidden_size), dtype=np.float32) for s in lens]
            _assert_acc_vs_seqpar(label, seqs, nt=8)

        # 3) Skewed shapes (including crossing RoPE initial 512)
        for label, lens in (
            ("skewed_300", [300, 8, 13, 32, 5, 17, 64, 9]),
            ("skewed_600", [600, 8, 16, 24, 32, 12, 48, 20]),
        ):
            seqs = [rng.standard_normal((s, cfg.hidden_size), dtype=np.float32) for s in lens]
            _assert_acc_vs_seqpar(label, seqs, nt=8)

        # 4) B=1 S=128+ (including crossing 512)
        for S in (128, 256, 512, 600):
            seqs = [rng.standard_normal((S, cfg.hidden_size), dtype=np.float32)]
            _assert_acc_vs_seqpar(f"B1_S{S}", seqs, nt=8)

        # 5) Chunk-boundary M > M_cap (multi-chunk FFD packing, M > 1024)
        seqs_m1536 = [rng.standard_normal((64, cfg.hidden_size), dtype=np.float32) for _ in range(24)]
        _assert_acc_vs_seqpar("chunk_M1536_uniform", seqs_m1536, nt=8)
        seqs_m1650 = [
            rng.standard_normal((s, cfg.hidden_size), dtype=np.float32)
            for s in (300, 280, 260, 240, 220, 150, 120, 80)
        ]
        _assert_acc_vs_seqpar("chunk_M1650_ragged", seqs_m1650, nt=8)

        # 6) Single sequence S > M_cap (must NEVER split a sequence across attention or leak cross-sequence!)
        seqs_over_mixed = [
            rng.standard_normal((s, cfg.hidden_size), dtype=np.float32)
            for s in (1200, 32, 64, 16, 48)
        ]
        _assert_acc_vs_seqpar("single_S1200_plus_packable", seqs_over_mixed, nt=8)
        seqs_over_pair = [
            rng.standard_normal((s, cfg.hidden_size), dtype=np.float32)
            for s in (1100, 1150)
        ]
        _assert_acc_vs_seqpar("multi_S_gt_Mcap", seqs_over_pair, nt=8)

        # 7) Matryoshka dimension slicing in AccFull mode
        seqs_mrl = [rng.standard_normal((32, cfg.hidden_size), dtype=np.float32) for _ in range(16)]
        _assert_acc_vs_seqpar("matryoshka_dim96", seqs_mrl, nt=8, dim=96)

        # 8) Verify FAST_EMBED_EG2_AMX=auto routing decisions explicitly against on/off
        def _check_auto_matches(label: str, seqs: list[np.ndarray], *, nt: int, expect_amx: bool) -> None:
            monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
            v_off = _run_varlen(enc, seqs, nt=nt)
            monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
            v_on = _run_varlen(enc, seqs, nt=nt)
            monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
            v_auto = _run_varlen(enc, seqs, nt=nt)
            # Ensure on vs off actually differ at the ~1e-6..1e-5 A15 floor so the routing assertion is non-vacuous
            assert float(np.max(np.abs(v_on - v_off))) > 0.0, f"{label}: on and off unexpectedly identical"
            if expect_amx:
                assert float(np.max(np.abs(v_auto - v_on))) == 0.0, f"{label}: auto did not route to AccFull"
            else:
                assert float(np.max(np.abs(v_auto - v_off))) == 0.0, f"{label}: auto did not keep SeqPar"

        _check_auto_matches("route_B16_S32_M512", [rng.standard_normal((32, 128), dtype=np.float32) for _ in range(16)], nt=8, expect_amx=True)
        _check_auto_matches("route_B8_S32_nt8_accfull", [rng.standard_normal((32, 128), dtype=np.float32) for _ in range(8)], nt=8, expect_amx=True)
        _check_auto_matches("route_B32_S8_M256_nt8_accfull", [rng.standard_normal((8, 128), dtype=np.float32) for _ in range(32)], nt=8, expect_amx=True)
        _check_auto_matches("route_B4_S32_nt8", [rng.standard_normal((32, 128), dtype=np.float32) for _ in range(4)], nt=8, expect_amx=True)
        _check_auto_matches("route_B4_S32_nt4_seqpar", [rng.standard_normal((32, 128), dtype=np.float32) for _ in range(4)], nt=4, expect_amx=False)
        _check_auto_matches("route_B1_S64_nt8_accfull", [rng.standard_normal((64, 128), dtype=np.float32)], nt=8, expect_amx=True)
        _check_auto_matches("route_B1_S64_nt4_accfull", [rng.standard_normal((64, 128), dtype=np.float32)], nt=4, expect_amx=True)
        _check_auto_matches("route_B1_S64_nt1_accfull", [rng.standard_normal((64, 128), dtype=np.float32)], nt=1, expect_amx=True)
        _check_auto_matches("route_B1_S63_nt8_neon", [rng.standard_normal((63, 128), dtype=np.float32)], nt=8, expect_amx=False)
        _check_auto_matches("route_B1_S128_nt4", [rng.standard_normal((128, 128), dtype=np.float32)], nt=4, expect_amx=True)
        _check_auto_matches(
            "route_ragged_maxsl64_nt8_accfull",
            [rng.standard_normal((s, 128), dtype=np.float32) for s in (64, 8, 8, 8, 8, 8, 8, 8)],
            nt=8,
            expect_amx=True,
        )
        _check_auto_matches("route_B8_S8_nt8_seqpar", [rng.standard_normal((8, 128), dtype=np.float32) for _ in range(8)], nt=8, expect_amx=False)
        _check_auto_matches("route_B8_S16_nt8_seqpar", [rng.standard_normal((16, 128), dtype=np.float32) for _ in range(8)], nt=8, expect_amx=False)
        _check_auto_matches("route_B4_S16_nt8_seqpar", [rng.standard_normal((16, 128), dtype=np.float32) for _ in range(4)], nt=8, expect_amx=False)
        _check_auto_matches("route_B1_S32_nt8_neon", [rng.standard_normal((32, 128), dtype=np.float32)], nt=8, expect_amx=False)
        _check_auto_matches("route_B1_S32_nt4_neon", [rng.standard_normal((32, 128), dtype=np.float32)], nt=4, expect_amx=False)

        # Zero weight duplication verified
        assert enc.weight_bytes == w_bytes_initial


def test_accfull_and_seqpar_concurrent_256mib_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify concurrent multi-threaded AccFull + SeqPar calls strictly obey <= 256 MiB peak & retained cap."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
    cap_bytes = 256 * 1024 * 1024
    rng = np.random.default_rng(909)

    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=910) as enc24:
        # Prepare a diverse set of concurrent workloads spanning AccFull (M=1024, M=512, M=256, B=1 S=64/256)
        # and SeqPar (B=8 S=16 nt=8, B=16 S=8 nt=8, B=1 S=16).
        workloads: list[tuple[str, np.ndarray, int]] = [
            ("acc_B32_S32", rng.standard_normal((32, 32, 512), dtype=np.float32), 8),
            ("acc_B16_S32", rng.standard_normal((16, 32, 512), dtype=np.float32), 8),
            ("acc_B8_S64", rng.standard_normal((8, 64, 512), dtype=np.float32), 8),
            ("acc_B8_S256", rng.standard_normal((8, 256, 512), dtype=np.float32), 8),
            ("acc_B1_S256", rng.standard_normal((256, 512), dtype=np.float32), 8),
            ("acc_B8_S32", rng.standard_normal((8, 32, 512), dtype=np.float32), 8),
            ("acc_B1_S64", rng.standard_normal((64, 512), dtype=np.float32), 8),
            ("sp_B8_S16", rng.standard_normal((8, 16, 512), dtype=np.float32), 8),
            ("sp_B16_S8", rng.standard_normal((16, 8, 512), dtype=np.float32), 8),
            ("sp_B1_S16", rng.standard_normal((16, 512), dtype=np.float32), 4),
        ]

        # Compute deterministic single-caller references first
        refs = [enc24.encode_hidden(arr, n_threads=nt) for _, arr, nt in workloads]
        assert 0 < enc24.workspace_bytes <= cap_bytes
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes

        # Hammer the SAME 24L encoder with 8 concurrent threads mixing AccFull + SeqPar
        def _run_idx(idx: int) -> tuple[int, np.ndarray]:
            _, arr, nt = workloads[idx]
            return idx, enc24.encode_hidden(arr, n_threads=nt)

        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_run_idx, range(len(workloads))))

        for idx, got in results:
            label = workloads[idx][0]
            ref = refs[idx]
            assert got.shape == ref.shape
            max_abs = float(np.max(np.abs(got - ref)))
            min_cos = _min_cos64(got, ref)
            assert max_abs <= 2e-5, f"concurrent {label}: max_abs={max_abs:.3e}"
            assert min_cos >= 0.999999, f"concurrent {label}: min_cos={min_cos:.9f}"

        # Hard concurrent AND retained workspace cap (including <= 8 MiB dequant scratch!)
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"Peak concurrent+cached workspace {enc24.peak_workspace_bytes / (1024*1024):.1f} MiB > 256 MiB"
        )
        assert 0 < enc24.workspace_bytes <= cap_bytes, (
            f"Retained workspace {enc24.workspace_bytes / (1024*1024):.1f} MiB > 256 MiB"
        )

        # Repeated B=32 S=32 calls must reuse warm workspace without growth
        h32 = workloads[0][1]
        _ = enc24.encode_hidden(h32, n_threads=8)
        ws_warm = enc24.workspace_bytes
        for _ in range(3):
            _ = enc24.encode_hidden(h32, n_threads=8)
        assert enc24.workspace_bytes == ws_warm
        assert enc24.peak_workspace_bytes <= cap_bytes


def test_accfull_seqpar_recycling_and_multibin_ffd_256mib_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression tests for both P1 concurrent <= 256 MiB cap repros:
    (a) Cross-mode AccFull <-> SeqPar workspace recycling (8x S=64 AccFull -> B=11 S=128 SeqPar,
        pure-auto SeqPar -> AccFull, and large-cap S=255/511 SeqPar -> AccFull near 256 MiB), and
    (b) Concurrent multi-bin FFD [600, 500, 500] alongside B=16 S=40 (and unsorted oversized [200, 500]).
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    cap_bytes = 256 * 1024 * 1024
    rng = np.random.default_rng(1911)

    def _run_varlen(
        target_enc: eq.Eg2CpuQueryEncoder,
        seqs: list[np.ndarray],
        *,
        nt: int,
    ) -> np.ndarray:
        eff_dim = target_enc.config.embed_dim
        h_cat = np.ascontiguousarray(np.concatenate(seqs, axis=0), dtype=np.float32)
        lens = np.asarray([int(s.shape[0]) for s in seqs], dtype=np.int32)
        out = np.empty((len(seqs), eff_dim), dtype=np.float32)
        rc = target_enc._lib.eg2_cpu_model_forward_hidden_batch(
            target_enc._handle, h_cat.ctypes.data, lens.ctypes.data, len(seqs), eff_dim, nt, out.ctypes.data
        )
        assert rc == 0
        return out

    # (a1) Cross-mode AccFull -> SeqPar recycling: 8x concurrent S=64 AccFull -> B=11 S=128 SeqPar
    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=911) as enc24:
        h_s64 = rng.standard_normal((64, 512), dtype=np.float32)
        h_b11_s128 = rng.standard_normal((11, 128, 512), dtype=np.float32)

        # Deterministic solo reference for B=11 S=128 under SeqPar
        monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
        ref_b11_first = enc24.encode_hidden(h_b11_s128[0], n_threads=1)
        ref_b11_last = enc24.encode_hidden(h_b11_s128[-1], n_threads=1)

        # Populate free_ws with 8 concurrent S=64 AccFull workspaces (each retains 8 MiB acc_dequant_f32)
        monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
        bar8 = threading.Barrier(8)

        def _warm_s64(_: int) -> np.ndarray:
            bar8.wait(timeout=30.0)
            return enc24.encode_hidden(h_s64, n_threads=4)

        with ThreadPoolExecutor(max_workers=8) as ex:
            _ = list(ex.map(_warm_s64, range(8)))
        assert enc24.peak_workspace_bytes <= cap_bytes

        # Switch to SeqPar and run B=11 S=128 (nt=11): post-resize accounting must include retained acc_dequant_f32
        monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
        got_b11 = enc24.encode_hidden(h_b11_s128, n_threads=11)
        assert got_b11.shape == (11, enc24.config.embed_dim)
        assert float(np.max(np.abs(got_b11[0] - ref_b11_first))) == 0.0
        assert float(np.max(np.abs(got_b11[-1] - ref_b11_last))) == 0.0
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"AccFull->SeqPar recycling breached 256 MiB: {enc24.peak_workspace_bytes / (1024*1024):.2f} MiB"
        )
        assert 0 < enc24.workspace_bytes <= cap_bytes

    # (a2) Pure-auto SeqPar -> AccFull recycling near 256 MiB boundary
    monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=912) as enc24:
        # Pure-auto SeqPar warmups (M < 256, max_sl < 64, and B >= nt -> guaranteed SeqPar without toggling env)
        h_sp_4x63 = rng.standard_normal((4, 63, 512), dtype=np.float32)
        h_sp_8x16 = rng.standard_normal((8, 16, 512), dtype=np.float32)
        _ = enc24.encode_hidden(h_sp_4x63, n_threads=4)
        _ = enc24.encode_hidden(h_sp_8x16, n_threads=8)
        assert 0 < enc24.workspace_bytes <= enc24.peak_workspace_bytes <= cap_bytes

        # Concurrent pure-auto AccFull requests competing near 256 MiB while SeqPar workspaces sit in free_ws
        acc_jobs: list[tuple[str, np.ndarray, int]] = [
            ("auto_S1152", rng.standard_normal((1152, 512), dtype=np.float32), 8),
            ("auto_B8_S32", rng.standard_normal((8, 32, 512), dtype=np.float32), 8),
            ("auto_S64", rng.standard_normal((64, 512), dtype=np.float32), 8),
            ("auto_B4_S48", rng.standard_normal((4, 48, 512), dtype=np.float32), 8),
        ]
        refs_a2 = [enc24.encode_hidden(arr, n_threads=nt) for _, arr, nt in acc_jobs]
        assert enc24.peak_workspace_bytes <= cap_bytes

        for _round in range(2):
            # Re-seed SeqPar workspaces in free_ws before each concurrent AccFull burst
            _ = enc24.encode_hidden(h_sp_4x63, n_threads=4)
            bar4 = threading.Barrier(len(acc_jobs))

            def _run_a2(idx: int) -> tuple[int, np.ndarray]:
                _, arr, nt = acc_jobs[idx]
                bar4.wait(timeout=30.0)
                return idx, enc24.encode_hidden(arr, n_threads=nt)

            with ThreadPoolExecutor(max_workers=len(acc_jobs)) as ex:
                res_a2 = list(ex.map(_run_a2, range(len(acc_jobs))))
            for idx, got in res_a2:
                label = acc_jobs[idx][0]
                ref = refs_a2[idx]
                assert float(np.max(np.abs(got - ref))) <= 2e-5, f"{label}: max_abs mismatch"
                assert _min_cos64(got, ref) >= 0.999999, f"{label}: min_cos mismatch"

        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"Pure-auto SeqPar->AccFull recycling breached 256 MiB: {enc24.peak_workspace_bytes / (1024*1024):.2f} MiB"
        )
        # An S=1152 request can finish last and release the last cached workspace.
        assert enc24.workspace_bytes <= enc24.peak_workspace_bytes

    # (a3) Explicit large-cap SeqPar (S=255/511, AMX=off) -> auto AccFull recycling near 256 MiB boundary
    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=914) as enc24:
        h_sp_2x255 = rng.standard_normal((2, 255, 512), dtype=np.float32)
        h_sp_1x511 = rng.standard_normal((511, 512), dtype=np.float32)
        monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
        _ = enc24.encode_hidden(h_sp_2x255, n_threads=2)
        _ = enc24.encode_hidden(h_sp_1x511, n_threads=1)
        assert 0 < enc24.workspace_bytes <= enc24.peak_workspace_bytes <= cap_bytes

        monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
        acc_jobs_a3: list[tuple[str, np.ndarray, int]] = [
            ("auto_S1152", rng.standard_normal((1152, 512), dtype=np.float32), 8),
            ("auto_B8_S32", rng.standard_normal((8, 32, 512), dtype=np.float32), 8),
            ("auto_S64", rng.standard_normal((64, 512), dtype=np.float32), 8),
            ("auto_B4_S48", rng.standard_normal((4, 48, 512), dtype=np.float32), 8),
        ]
        refs_a3 = [enc24.encode_hidden(arr, n_threads=nt) for _, arr, nt in acc_jobs_a3]
        assert enc24.peak_workspace_bytes <= cap_bytes

        for _round in range(2):
            monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
            _ = enc24.encode_hidden(h_sp_2x255, n_threads=2)
            _ = enc24.encode_hidden(h_sp_1x511, n_threads=1)
            monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
            bar_a3 = threading.Barrier(len(acc_jobs_a3))

            def _run_a3(idx: int) -> tuple[int, np.ndarray]:
                _, arr, nt = acc_jobs_a3[idx]
                bar_a3.wait(timeout=30.0)
                return idx, enc24.encode_hidden(arr, n_threads=nt)

            with ThreadPoolExecutor(max_workers=len(acc_jobs_a3)) as ex:
                res_a3 = list(ex.map(_run_a3, range(len(acc_jobs_a3))))
            for idx, got in res_a3:
                label = acc_jobs_a3[idx][0]
                ref = refs_a3[idx]
                assert float(np.max(np.abs(got - ref))) <= 2e-5, f"a3 {label}: max_abs mismatch"
                assert _min_cos64(got, ref) >= 0.999999, f"a3 {label}: min_cos mismatch"

        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"Large-SeqPar->AccFull recycling breached 256 MiB: {enc24.peak_workspace_bytes / (1024*1024):.2f} MiB"
        )
        # An S=1152 request can finish last and release the last cached workspace.
        assert enc24.workspace_bytes <= enc24.peak_workspace_bytes

    # (b) Concurrent multi-bin FFD [600, 500, 500] alongside B=16 S=40 (and unsorted oversized [200, 500])
    monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=913) as enc24:
        seqs_ffd = [
            rng.standard_normal((600, 512), dtype=np.float32),
            rng.standard_normal((500, 512), dtype=np.float32),
            rng.standard_normal((500, 512), dtype=np.float32),
        ]
        seqs_b16_s40 = [rng.standard_normal((40, 512), dtype=np.float32) for _ in range(16)]
        seqs_over = [
            rng.standard_normal((200, 512), dtype=np.float32),
            rng.standard_normal((500, 512), dtype=np.float32),
        ]

        ref_ffd = _run_varlen(enc24, seqs_ffd, nt=8)
        ref_b16 = _run_varlen(enc24, seqs_b16_s40, nt=8)
        ref_over = _run_varlen(enc24, seqs_over, nt=8)
        assert enc24.peak_workspace_bytes <= cap_bytes

        concurrent_batches: list[tuple[str, list[np.ndarray], np.ndarray]] = [
            ("ffd_600_500_500", seqs_ffd, ref_ffd),
            ("b16_s40", seqs_b16_s40, ref_b16),
            ("over_200_500", seqs_over, ref_over),
            ("b16_s40_peer", seqs_b16_s40, ref_b16),
        ]

        for _round in range(3):
            bar_b = threading.Barrier(len(concurrent_batches))

            def _run_b(idx: int) -> tuple[int, np.ndarray]:
                _, seqs, _ = concurrent_batches[idx]
                bar_b.wait(timeout=30.0)
                return idx, _run_varlen(enc24, seqs, nt=8)

            with ThreadPoolExecutor(max_workers=len(concurrent_batches)) as ex:
                res_b = list(ex.map(_run_b, range(len(concurrent_batches))))

            for idx, got in res_b:
                label, _, ref = concurrent_batches[idx]
                max_abs = float(np.max(np.abs(got - ref)))
                min_cos = _min_cos64(got, ref)
                assert max_abs <= 2e-5, f"{label}: max_abs={max_abs:.3e}"
                assert min_cos >= 0.999999, f"{label}: min_cos={min_cos:.9f}"

        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"Multi-bin FFD concurrency breached 256 MiB: {enc24.peak_workspace_bytes / (1024*1024):.2f} MiB"
        )
        assert 0 < enc24.workspace_bytes <= cap_bytes


def test_non_apple_accelerate_disabled_fallback_compile_and_parity(tmp_path: Path) -> None:
    """Verify -DEG2_DISABLE_ACCELERATE=1 compiles cleanly with -Wall -Wextra -Werror and runs SeqPar cleanly."""
    cxx = ck._find_cxx_compiler()
    assert cxx is not None
    sys_name = platform.system()
    host_mach = platform.machine().lower()

    if sys_name == "Darwin" or host_mach in ("arm64", "aarch64"):
        # 1) Non-Apple fallback compile check: -DEG2_DISABLE_ACCELERATE=1 + -Werror (zero Accelerate link!)
        p_noacc, lib_noacc = eq.build_arm64_eg2_shared_lib(
            cache_dir=tmp_path / "noacc_cache",
            cxx=cxx,
            system=sys_name,
            arch="arm64" if sys_name == "Darwin" else host_mach,
            extra_flags=["-DEG2_DISABLE_ACCELERATE=1", "-Werror"],
            load=(host_mach in ("arm64", "aarch64")),
        )
        assert p_noacc.is_file()
        if sys_name == "Darwin" and shutil.which("otool"):
            ot = subprocess.run(["otool", "-L", str(p_noacc)], check=True, capture_output=True, text=True).stdout
            assert "Accelerate.framework" not in ot, f"Accelerate linked despite EG2_DISABLE_ACCELERATE=1:\n{ot}"

        if lib_noacc is not None:
            assert int(lib_noacc.eg2_cpu_amx_compiled()) == 0
            assert int(lib_noacc.eg2_cpu_acc_dequant_buf_bytes()) == 0

            # Smoke-test forward_hidden_batch on the non-Accelerate library (must match B=1 bit-for-bit!)
            cfg = eq.make_eg2_config(
                2,
                hidden_size=64,
                intermediate_size=128,
                num_q_heads=4,
                embed_dim=64,
                swa_head_dim=32,
                full_head_dim=64,
                swa_kv_heads=2,
                full_kv_heads=1,
            )
            sd = _make_well_conditioned_synthetic_sd(cfg, seed=999)
            rng = np.random.default_rng(1000)
            L, H, E = cfg.num_layers, cfg.hidden_size, cfg.embed_dim
            is_swa = np.asarray([1 if lc.is_swa else 0 for lc in cfg.layers], dtype=np.int32)
            hds = np.asarray([lc.head_dim for lc in cfg.layers], dtype=np.int32)
            nkvs = np.asarray([lc.n_kv_heads for lc in cfg.layers], dtype=np.int32)
            sws = np.asarray([lc.sliding_window for lc in cfg.layers], dtype=np.int32)
            thetas = np.asarray([lc.rope_theta for lc in cfg.layers], dtype=np.float32)
            scalars = np.asarray([float(sd[f"l{li}_scalar"].reshape(-1)[0]) for li in range(L)], dtype=np.float32)
            handle = int(
                lib_noacc.eg2_cpu_model_create(
                    L, H, cfg.intermediate_size, cfg.num_q_heads, E, float(cfg.rms_norm_eps), b"auto",
                    is_swa.ctypes.data, hds.ctypes.data, nkvs.ctypes.data,
                    sws.ctypes.data, thetas.ctypes.data, scalars.ctypes.data,
                )
            )
            assert handle
            try:
                assert lib_noacc.eg2_cpu_model_set_global(
                    handle,
                    sd["ple_proj"].ctypes.data,
                    sd["ple_norm"].ctypes.data,
                    sd["final_norm"].ctypes.data,
                    sd["emb_proj"].ctypes.data,
                ) == 0
                for li in range(L):
                    q = f"l{li}_"
                    assert lib_noacc.eg2_cpu_model_set_layer(
                        handle, li,
                        sd[q + "in_ln"].ctypes.data, sd[q + "qkv"].ctypes.data, sd[q + "qn"].ctypes.data,
                        sd[q + "kn"].ctypes.data, sd[q + "o"].ctypes.data, sd[q + "pa_ln"].ctypes.data,
                        sd[q + "pff_ln"].ctypes.data, sd[q + "gu"].ctypes.data, sd[q + "dn"].ctypes.data,
                        sd[q + "poff_ln"].ctypes.data, sd[q + "pg"].ctypes.data, sd[q + "pp"].ctypes.data,
                        sd[q + "pple_ln"].ctypes.data,
                    ) == 0
                h_batch = rng.standard_normal((16, 32, H), dtype=np.float32)
                lens = np.full((16,), 32, dtype=np.int32)
                out_batch = np.empty((16, E), dtype=np.float32)
                assert lib_noacc.eg2_cpu_model_forward_hidden_batch(
                    handle, h_batch.ctypes.data, lens.ctypes.data, 16, E, 4, out_batch.ctypes.data
                ) == 0
                out_solo = np.empty((E,), dtype=np.float32)
                assert lib_noacc.eg2_cpu_model_forward_hidden(
                    handle, h_batch[0].ctypes.data, 32, E, 1, out_solo.ctypes.data
                ) == 0
                assert float(np.max(np.abs(out_batch[0] - out_solo))) == 0.0
            finally:
                lib_noacc.eg2_cpu_model_destroy(handle)

        # 2) Darwin Accelerate build check with -Wall -Wextra -Werror
        if sys_name == "Darwin":
            p_acc, lib_acc = eq.build_arm64_eg2_shared_lib(
                cache_dir=tmp_path / "acc_cache",
                cxx=cxx,
                system="Darwin",
                arch="arm64",
                extra_flags=["-Werror"],
                load=(host_mach in ("arm64", "aarch64")),
            )
            assert p_acc.is_file()
            if lib_acc is not None:
                assert int(lib_acc.eg2_cpu_amx_compiled()) == 1
                assert int(lib_acc.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# 9. Blocked AMX cblas_sgemm SDPA (GQA-2 + Part A + SWA partial-block masking
#    + long-context S=1024/2048 + concurrent <= 256 MiB workspace cap)
# ---------------------------------------------------------------------------


def test_amx_sdpa_swa_partial_block_masking_and_part_a_b_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify blocked AMX SDPA SWA partial-block masking (W=32 S=128, W=40 S=256, W=512 S=514)
    matches scalar sdpa_head across both Part B (GQA-2, hd=256/512) and Part A (odd grp=1)."""
    is_darwin_arm64 = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if not is_darwin_arm64:
        pytest.skip("Blocked AMX SDPA path is macOS Apple Silicon only")

    rng = np.random.default_rng(2026)

    # (a) Synthetic W=32, S=128 (+ S=160, S=256) with BOTH GQA-2 (Part B) and MHA grp=1 (Part A),
    #     plus real EG2 head dims (swa_hd=256 Br=64, full_hd=512 Br=32) and n_threads=8 (> n_q=4).
    for label, swa_kv, full_kv, swa_hd, full_hd, sw_w, test_lens in (
        ("gqa2_W32_hd64_128", 2, 1, 64, 128, 32, (33, 64, 128, 160, 256)),
        ("gqa2_W32_hd256_512", 2, 1, 256, 512, 32, (128, 256)),
        ("partA_grp1_W32_hd64_128", 4, 4, 64, 128, 32, (64, 128, 256)),
        ("gqa2_W40_multiblk_allmasked", 2, 1, 64, 128, 40, (256, 300)),
        ("partA_grp1_W40_multiblk_allmasked", 4, 4, 64, 128, 40, (256, 300)),
    ):
        cfg = eq.make_eg2_config(
            4,
            hidden_size=128,
            intermediate_size=256,
            num_q_heads=4,
            embed_dim=128,
            swa_head_dim=swa_hd,
            full_head_dim=full_hd,
            swa_kv_heads=swa_kv,
            full_kv_heads=full_kv,
            sliding_window=sw_w,
        )
        sd = _make_well_conditioned_synthetic_sd(cfg, seed=1200 + sw_w + swa_kv + swa_hd)
        with (
            eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=8) as enc,
            eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="portable_cpp", n_threads=4) as enc_port,
        ):
            assert enc.amx_compiled
            assert int(enc._lib.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024
            for S in test_lens:
                h = rng.standard_normal((S, cfg.hidden_size), dtype=np.float32)
                monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
                v_sp = enc.encode_hidden(h, n_threads=8)
                v_port = enc_port.encode_hidden(h, n_threads=4)
                monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
                v_amx_t8 = enc.encode_hidden(h, n_threads=8)
                v_amx_t1 = enc.encode_hidden(h, n_threads=1)
                # Also verify packed B=2 matches solo B=1
                h2 = np.stack([h, rng.standard_normal((S, cfg.hidden_size), dtype=np.float32)], axis=0)
                v_amx_b2 = enc.encode_hidden(h2, n_threads=8)[0]

                max_abs_sp = float(np.max(np.abs(v_amx_t8 - v_sp)))
                min_cos_sp = _min_cos64(v_amx_t8, v_sp)
                max_abs_port = float(np.max(np.abs(v_amx_t8 - v_port)))
                min_cos_port = _min_cos64(v_amx_t8, v_port)
                max_abs_t1 = float(np.max(np.abs(v_amx_t8 - v_amx_t1)))
                max_abs_b2 = float(np.max(np.abs(v_amx_t8 - v_amx_b2)))

                assert np.all(np.isfinite(v_amx_t8)), f"{label} S={S}: non-finite output"
                assert min_cos_sp >= 0.99999, f"{label} S={S}: vs SeqPar min_cos={min_cos_sp:.9f}"
                assert max_abs_sp <= 1e-4, f"{label} S={S}: vs SeqPar max_abs={max_abs_sp:.3e}"
                assert min_cos_port >= 0.999999, f"{label} S={S}: vs portable min_cos={min_cos_port:.9f}"
                assert max_abs_port <= 1e-5, f"{label} S={S}: vs portable max_abs={max_abs_port:.3e}"
                assert max_abs_t1 <= 1e-6, f"{label} S={S}: t8 vs t1 max_abs={max_abs_t1:.3e}"
                assert max_abs_b2 <= 1e-6, f"{label} S={S}: packed B=2 vs solo max_abs={max_abs_b2:.3e}"

    # (b) Non-vacuity checks: verify SWA masking truly differs from W=0 (unmasked full attention)
    #     for both Part B (GQA-2, W=32 S=128) and Part A (grp=1, W=40 S=256 multi-block all-masked).
    for nonvac_label, swa_kv, sw_w, seq_len, seed_nv in (
        ("gqa2_W32_S128", 2, 32, 128, 1337),
        ("partA_grp1_W40_S256", 4, 40, 256, 1338),
    ):
        cfg_sw = eq.make_eg2_config(
            2, hidden_size=128, intermediate_size=256, num_q_heads=4, embed_dim=128,
            swa_head_dim=64, full_head_dim=128, swa_kv_heads=swa_kv, full_kv_heads=swa_kv,
            full_layers=(), sliding_window=sw_w,
        )
        cfg_w0 = eq.make_eg2_config(
            2, hidden_size=128, intermediate_size=256, num_q_heads=4, embed_dim=128,
            swa_head_dim=64, full_head_dim=128, swa_kv_heads=swa_kv, full_kv_heads=swa_kv,
            full_layers=(), sliding_window=0,
        )
        sd_w = _make_well_conditioned_synthetic_sd(cfg_sw, seed=seed_nv)
        h_nv = rng.standard_normal((seq_len, 128), dtype=np.float32) * np.float32(2.0)
        monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
        with (
            eq.Eg2CpuQueryEncoder.from_state_dict(sd_w, cfg_sw, backend="auto", n_threads=8) as enc_sw,
            eq.Eg2CpuQueryEncoder.from_state_dict(sd_w, cfg_w0, backend="auto", n_threads=8) as enc_w0,
            eq.Eg2CpuQueryEncoder.from_state_dict(sd_w, cfg_sw, backend="portable_cpp", n_threads=4) as enc_ref,
        ):
            v_sw = enc_sw.encode_hidden(h_nv, n_threads=8)
            v_w0 = enc_w0.encode_hidden(h_nv, n_threads=8)
            v_ref = enc_ref.encode_hidden(h_nv, n_threads=4)
            assert np.all(np.isfinite(v_sw)), f"{nonvac_label}: non-finite output"
            assert float(np.max(np.abs(v_sw - v_w0))) > 1e-3, f"{nonvac_label}: SWA mask was unexpectedly vacuous!"
            assert float(np.max(np.abs(v_sw - v_ref))) <= 1e-5
            assert _min_cos64(v_sw, v_ref) >= 0.999999


def test_amx_sdpa_parity_s32_to_s2048_mixed_chunk_and_real_24l(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact AMX SDPA parity (min_cos >= 0.99999, max_abs <= 1e-4) across
    S in {32, 64 (B=1 & B>=2 pure auto), 128, 256, 512, 1024, 2048}, mixed <=32/>32 chunks,
    and real 24L EmbeddingGemma-2 weights."""
    is_darwin_arm64 = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if not is_darwin_arm64:
        pytest.skip("Blocked AMX SDPA path is macOS Apple Silicon only")

    rng = np.random.default_rng(2027)

    # (a) Synthetic EG2 head geometry (hd=256 SWA W=512 + hd=512 Full) across S=32..2048
    cfg = eq.make_eg2_config(
        4,
        hidden_size=128,
        intermediate_size=256,
        num_q_heads=4,
        embed_dim=192,
        swa_head_dim=256,
        full_head_dim=512,
        swa_kv_heads=2,
        full_kv_heads=1,
        sliding_window=512,
    )
    sd = _make_well_conditioned_synthetic_sd(cfg, seed=2028)
    with (
        eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=8) as enc,
        eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="portable_cpp", n_threads=4) as enc_port,
    ):
        assert enc.amx_compiled
        assert int(enc._lib.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024

        # S=32 (NEON sdpa_head inside AccFull for B=4/8), S=64 (B=1 & B=2 pure auto),
        # S=128, 256, 512, 514 (W+2 boundary), 1024, 2048 (SWA disjoint skip + boundary mask)
        cases: list[tuple[str, int, int, str]] = [
            ("S32_B4_auto", 4, 32, "auto"),
            ("S32_B8_auto", 8, 32, "auto"),
            ("S64_B2_auto", 2, 64, "auto"),
            ("S64_B1_auto", 1, 64, "auto"),
            ("S128_B1_auto", 1, 128, "auto"),
            ("S256_B1_auto", 1, 256, "auto"),
            ("S512_B1_auto", 1, 512, "auto"),
            ("S514_B1_auto", 1, 514, "auto"),
            ("S1024_B1_auto", 1, 1024, "auto"),
            ("S2048_B1_auto", 1, 2048, "auto"),
        ]
        for label, B, S, amx_mode in cases:
            arr = (
                rng.standard_normal((S, cfg.hidden_size), dtype=np.float32)
                if B == 1
                else rng.standard_normal((B, S, cfg.hidden_size), dtype=np.float32)
            )
            monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
            v_sp = enc.encode_hidden(arr, n_threads=8)
            v_port = enc_port.encode_hidden(arr, n_threads=4)
            monkeypatch.setenv(eq.EG2_AMX_ENV, amx_mode)
            v_amx = enc.encode_hidden(arr, n_threads=8)

            max_abs_sp = float(np.max(np.abs(v_amx - v_sp)))
            min_cos_sp = _min_cos64(v_amx, v_sp)
            max_abs_port = float(np.max(np.abs(v_amx - v_port)))
            min_cos_port = _min_cos64(v_amx, v_port)

            assert min_cos_sp >= 0.99999, f"{label}: vs SeqPar min_cos={min_cos_sp:.9f}"
            assert max_abs_sp <= 1e-4, f"{label}: vs SeqPar max_abs={max_abs_sp:.3e}"
            assert min_cos_port >= 0.999999, f"{label}: vs portable min_cos={min_cos_port:.9f}"
            assert max_abs_port <= 1e-5, f"{label}: vs portable max_abs={max_abs_port:.3e}"

        # Mixed ragged chunk combining sl <= 32 (NEON sdpa_head) and sl > 32 (AMX GQA-2) in one chunk
        mix_lens = [16, 32, 33, 64, 128, 514]
        mix_seqs = [rng.standard_normal((s, cfg.hidden_size), dtype=np.float32) for s in mix_lens]
        h_cat = np.ascontiguousarray(np.concatenate(mix_seqs, axis=0), dtype=np.float32)
        lens_arr = np.asarray(mix_lens, dtype=np.int32)
        out_amx = np.empty((len(mix_lens), cfg.embed_dim), dtype=np.float32)
        out_sp = np.empty((len(mix_lens), cfg.embed_dim), dtype=np.float32)
        monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
        assert enc._lib.eg2_cpu_model_forward_hidden_batch(
            enc._handle, h_cat.ctypes.data, lens_arr.ctypes.data, len(mix_lens), cfg.embed_dim, 8, out_sp.ctypes.data
        ) == 0
        monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
        assert enc._lib.eg2_cpu_model_forward_hidden_batch(
            enc._handle, h_cat.ctypes.data, lens_arr.ctypes.data, len(mix_lens), cfg.embed_dim, 8, out_amx.ctypes.data
        ) == 0
        assert _min_cos64(out_amx, out_sp) >= 0.99999
        assert float(np.max(np.abs(out_amx - out_sp))) <= 1e-4

    # (b) Real 24-layer EmbeddingGemma-2 parity across S in {32, 64, 128, 256, 512, 1024}
    #     Compare against BOTH exact Q8_0 FP32 reference (portable_cpp: min_cos >= 0.9999999,
    #     max_abs <= 1e-5) AND 15-bit activation-quantized SeqPar (confirming any ~1e-5 cosine
    #     gap vs SeqPar is solely SeqPar's own 15-bit activation quantization vs exact Q8).
    if REAL_WEIGHTS_NPZ.is_file():
        with np.load(REAL_WEIGHTS_NPZ) as z:
            emb_tbl = z["embed_tokens"]
            vocab_n = int(emb_tbl.shape[0])
            scale_h = np.float32(np.sqrt(512.0))
            real_inputs: dict[tuple[int, int], np.ndarray] = {}
            for B, S in ((4, 32), (8, 32), (2, 64), (1, 64), (1, 128), (1, 256), (1, 512), (1, 1024)):
                toks = rng.integers(10, min(vocab_n, 50000), size=(B, S), dtype=np.int32)
                arr = np.ascontiguousarray(emb_tbl[toks].astype(np.float32) * scale_h)
                real_inputs[(B, S)] = arr[0] if B == 1 else arr

        with (
            eq.Eg2CpuQueryEncoder.from_npz(REAL_WEIGHTS_NPZ, backend="auto", n_threads=8) as enc24,
            eq.Eg2CpuQueryEncoder.from_npz(REAL_WEIGHTS_NPZ, backend="portable_cpp", n_threads=8) as enc24_port,
        ):
            assert int(enc24._lib.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024
            for (B, S), arr in real_inputs.items():
                monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
                v_sp = enc24.encode_hidden(arr, n_threads=8)
                v_port = enc24_port.encode_hidden(arr, n_threads=8)
                monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
                v_amx = enc24.encode_hidden(arr, n_threads=8)
                min_cos_port = _min_cos64(v_amx, v_port)
                max_abs_port = float(np.max(np.abs(v_amx - v_port)))
                min_cos_sp = _min_cos64(v_amx, v_sp)
                min_cos_sp_port = _min_cos64(v_sp, v_port)
                assert float(np.max(np.abs(v_amx - v_sp))) > 0.0, f"REAL 24L B={B} S={S}: auto did not route to AccFull"
                assert min_cos_port >= 0.9999999, f"REAL 24L B={B} S={S}: vs exact Q8 min_cos={min_cos_port:.9f}"
                assert max_abs_port <= 1e-5, f"REAL 24L B={B} S={S}: vs exact Q8 max_abs={max_abs_port:.3e}"
                assert min_cos_sp >= 0.99995, f"REAL 24L B={B} S={S}: vs SeqPar min_cos={min_cos_sp:.9f}"
                assert abs(min_cos_sp - min_cos_sp_port) <= 1e-6, (
                    f"REAL 24L B={B} S={S}: unexpected AccFull drift beyond SeqPar quant floor "
                    f"(amx_vs_sp={min_cos_sp:.9f}, sp_vs_port={min_cos_sp_port:.9f})"
                )


def test_amx_sdpa_concurrent_long_seq_256mib_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify concurrent long-context (S=64..1024, sdpa_tasks=8 > n_q=4) AccFull + SeqPar calls
    on full 24L EG2 geometry strictly respect <= 256 MiB peak & retained workspace cap."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    monkeypatch.setenv(eq.EG2_AMX_ENV, "auto")
    cap_bytes = 256 * 1024 * 1024
    rng = np.random.default_rng(2029)

    with eq.Eg2CpuQueryEncoder.from_synthetic(num_layers=24, backend="auto", n_threads=8, seed=2030) as enc24:
        is_darwin_arm64 = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
        if is_darwin_arm64:
            assert int(enc24._lib.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024

        workloads: list[tuple[str, np.ndarray, int]] = [
            ("acc_B1_S1024_t8", rng.standard_normal((1024, 512), dtype=np.float32), 8),
            ("acc_B1_S512_t8", rng.standard_normal((512, 512), dtype=np.float32), 8),
            ("acc_B4_S256_t8", rng.standard_normal((4, 256, 512), dtype=np.float32), 8),
            ("acc_B8_S64_t8", rng.standard_normal((8, 64, 512), dtype=np.float32), 8),
            ("acc_B1_S128_t8", rng.standard_normal((128, 512), dtype=np.float32), 8),
            ("acc_B1_S64_t8", rng.standard_normal((64, 512), dtype=np.float32), 8),
            ("acc_B8_S32_t8", rng.standard_normal((8, 32, 512), dtype=np.float32), 8),
            ("sp_B8_S16_t8", rng.standard_normal((8, 16, 512), dtype=np.float32), 8),
        ]
        refs = [enc24.encode_hidden(arr, n_threads=nt) for _, arr, nt in workloads]
        assert 0 < enc24.peak_workspace_bytes <= cap_bytes
        assert 0 < enc24.workspace_bytes <= cap_bytes

        bar = threading.Barrier(len(workloads))

        def _run(idx: int) -> tuple[int, np.ndarray]:
            _, arr, nt = workloads[idx]
            bar.wait(timeout=30.0)
            return idx, enc24.encode_hidden(arr, n_threads=nt)

        with ThreadPoolExecutor(max_workers=len(workloads)) as ex:
            results = list(ex.map(_run, range(len(workloads))))

        for idx, got in results:
            label = workloads[idx][0]
            ref = refs[idx]
            assert got.shape == ref.shape
            assert _min_cos64(got, ref) >= 0.999999, f"concurrent {label}: min_cos mismatch"
            assert float(np.max(np.abs(got - ref))) <= 2e-5, f"concurrent {label}: max_abs mismatch"

        assert 0 < enc24.peak_workspace_bytes <= cap_bytes, (
            f"Peak workspace {enc24.peak_workspace_bytes / (1024*1024):.2f} MiB > 256 MiB"
        )
        assert 0 < enc24.workspace_bytes <= cap_bytes, (
            f"Retained workspace {enc24.workspace_bytes / (1024*1024):.2f} MiB > 256 MiB"
        )


def test_amx_sdpa_wide_hd768_and_odd_grp3_and_single_head_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock parity (min_cos >= 0.999999) for AMX SDPA edge geometries:
    - hd=768 (amx_sdpa_gqa2_br(768) == 16) + hd=1152 (o_cur > o_small worker scratch branch)
    - Odd GQA grp=3 (n_q=6, n_kv=2) Part A (gqa2 == false)
    - Single-head n_q=1, n_kv=1 (grp=1) Part A with multi-block SWA W=40 all-masked rows
    """
    is_darwin_arm64 = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if not is_darwin_arm64:
        pytest.skip("Blocked AMX SDPA path is macOS Apple Silicon only")

    cap_bytes = 256 * 1024 * 1024
    rng = np.random.default_rng(2031)

    edge_configs: list[tuple[str, eq.Eg2ModelConfig, tuple[tuple[int, int], ...]]] = [
        (
            "hd768_gqa2_br16_swa64",
            eq.make_eg2_config(
                2,
                hidden_size=256,
                intermediate_size=512,
                num_q_heads=4,
                embed_dim=128,
                swa_head_dim=768,
                full_head_dim=768,
                swa_kv_heads=2,
                full_kv_heads=2,
                sliding_window=64,
            ),
            ((1, 32), (1, 33), (1, 64), (1, 160), (4, 96)),
        ),
        (
            "hd1152_gqa2_ocur_gt_osmall",
            eq.make_eg2_config(
                2,
                hidden_size=256,
                intermediate_size=512,
                num_q_heads=4,
                embed_dim=128,
                swa_head_dim=256,
                full_head_dim=1152,
                swa_kv_heads=2,
                full_kv_heads=2,
                sliding_window=64,
            ),
            ((1, 64), (1, 96)),
        ),
        (
            "odd_grp3_nq6_nkv2_partA_swa64",
            eq.make_eg2_config(
                2,
                hidden_size=256,
                intermediate_size=512,
                num_q_heads=6,
                embed_dim=128,
                swa_head_dim=256,
                full_head_dim=256,
                swa_kv_heads=2,
                full_kv_heads=2,
                sliding_window=64,
            ),
            ((1, 32), (1, 33), (1, 64), (1, 160), (4, 96)),
        ),
        (
            "single_head_nq1_nkv1_partA_W40",
            eq.make_eg2_config(
                2,
                hidden_size=256,
                intermediate_size=512,
                num_q_heads=1,
                embed_dim=128,
                swa_head_dim=256,
                full_head_dim=256,
                swa_kv_heads=1,
                full_kv_heads=1,
                sliding_window=40,
            ),
            ((1, 32), (1, 33), (1, 64), (1, 160), (1, 256), (4, 96)),
        ),
    ]

    for idx, (label, cfg, shapes) in enumerate(edge_configs):
        sd = _make_well_conditioned_synthetic_sd(cfg, seed=2100 + idx)
        with (
            eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="auto", n_threads=4) as enc,
            eq.Eg2CpuQueryEncoder.from_state_dict(sd, cfg, backend="portable_cpp", n_threads=4) as enc_port,
        ):
            assert enc.amx_compiled
            assert int(enc._lib.eg2_cpu_acc_dequant_buf_bytes()) == 8 * 1024 * 1024
            for B, S in shapes:
                arr = (
                    rng.standard_normal((S, cfg.hidden_size), dtype=np.float32) * np.float32(0.5)
                    if B == 1
                    else rng.standard_normal((B, S, cfg.hidden_size), dtype=np.float32) * np.float32(0.5)
                )
                monkeypatch.setenv(eq.EG2_AMX_ENV, "off")
                v_sp = enc.encode_hidden(arr, n_threads=4)
                v_port = enc_port.encode_hidden(arr, n_threads=4)
                monkeypatch.setenv(eq.EG2_AMX_ENV, "on")
                v_amx = enc.encode_hidden(arr, n_threads=4)
                v_amx_t1 = enc.encode_hidden(arr, n_threads=1)

                assert np.all(np.isfinite(v_amx)), f"{label} B={B} S={S}: non-finite AMX output"
                min_cos_port = _min_cos64(v_amx, v_port)
                max_abs_port = float(np.max(np.abs(v_amx - v_port)))
                min_cos_sp = _min_cos64(v_amx, v_sp)
                max_abs_sp = float(np.max(np.abs(v_amx - v_sp)))
                max_abs_t1 = float(np.max(np.abs(v_amx - v_amx_t1)))

                assert max_abs_sp > 0.0, f"{label} B={B} S={S}: AccFull unexpectedly identical to SeqPar"
                assert min_cos_port >= 0.999999, f"{label} B={B} S={S}: vs portable min_cos={min_cos_port:.9f}"
                assert max_abs_port <= 1e-5, f"{label} B={B} S={S}: vs portable max_abs={max_abs_port:.3e}"
                assert min_cos_sp >= 0.999999, f"{label} B={B} S={S}: vs SeqPar min_cos={min_cos_sp:.9f}"
                assert max_abs_sp <= 5e-5, f"{label} B={B} S={S}: vs SeqPar max_abs={max_abs_sp:.3e}"
                assert max_abs_t1 <= 1e-6, f"{label} B={B} S={S}: t4 vs t1 max_abs={max_abs_t1:.3e}"

            assert 0 < enc.peak_workspace_bytes <= cap_bytes
            assert 0 < enc.workspace_bytes <= cap_bytes
