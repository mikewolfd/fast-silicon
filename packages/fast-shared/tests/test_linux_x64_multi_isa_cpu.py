"""Pure-CPU tests for Linux x64 varying-AVX multi-ISA kernels, persistent pool, cgroup limits, and bitset hooks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib

import numpy as np
import pytest

from fast_shared import cpu_kernels as ck


REPO_ROOT = Path(__file__).resolve().parents[3]
FAST_SHARED_PYPROJECT = REPO_ROOT / "packages" / "fast-shared" / "pyproject.toml"


def _make_pq4d_fixture(
    rng: np.random.Generator,
    *,
    q_n: int = 6,
    n_docs: int = 137,
    dim: int = 128,
) -> dict[str, np.ndarray]:
    q_c_rot = rng.standard_normal((q_n, dim), dtype=np.float32)
    q_const = rng.uniform(-0.5, 0.5, size=(q_n,)).astype(np.float32)
    codebook = rng.standard_normal((16, 4), dtype=np.float32) * np.float32(0.35)
    codes_u8 = rng.integers(0, 256, size=(n_docs, dim // 8), dtype=np.uint8)
    packed = ck.pack_pq4d_c16_fastscan_blocks(codes_u8)
    scale_bias = np.empty((n_docs, 2), dtype=np.float16)
    scale_bias[:, 0] = rng.uniform(0.5, 1.5, size=(n_docs,)).astype(np.float16)
    scale_bias[:, 1] = rng.uniform(-0.4, 0.4, size=(n_docs,)).astype(np.float16)
    return {
        "q_c_rot": q_c_rot,
        "q_const": q_const,
        "codebook": codebook,
        "codes_u8": codes_u8,
        "packed": packed,
        "scale_bias": scale_bias,
    }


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


# ---------------------------------------------------------------------------
# 1. Packaging & MLX-free import guarantees
# ---------------------------------------------------------------------------


def test_pyproject_gates_mlx_and_import_stays_mlx_free() -> None:
    meta = tomllib.loads(FAST_SHARED_PYPROJECT.read_text(encoding="utf-8"))
    deps = meta["project"]["dependencies"]
    mlx_deps = [d for d in deps if d.strip().lower().startswith("mlx")]
    assert len(mlx_deps) == 1, f"Expected 1 platform-gated mlx dependency, got {mlx_deps}"
    dep = mlx_deps[0]
    assert "sys_platform == 'darwin'" in dep or 'sys_platform == "darwin"' in dep
    assert "platform_machine == 'arm64'" in dep or 'platform_machine == "arm64"' in dep

    opt_deps = meta["project"]["optional-dependencies"]
    assert "mlx" in opt_deps
    assert any(d.strip().lower().startswith("mlx") for d in opt_deps["mlx"])

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fast_shared, fast_shared.cpu_kernels as ck; "
            "assert 'mlx' not in sys.modules; "
            "assert 'avx2_vnni' in ck.VALID_CPU_BACKEND_MODES; "
            "print('ZERO_MLX_EAGER_OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_MLX_EAGER_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Cgroup v1 / v2 quota detection
# ---------------------------------------------------------------------------


def test_detect_cgroup_cpu_limit_v1_v2_and_hybrid(tmp_path: Path) -> None:
    # Missing files -> None
    assert ck.detect_cgroup_cpu_limit(
        cgroup_v2_path=tmp_path / "missing_v2",
        cgroup_v1_quota_path=tmp_path / "missing_q",
        cgroup_v1_period_path=tmp_path / "missing_p",
        proc_self_cgroup_path=tmp_path / "missing_proc",
        cgroup_root=tmp_path / "cgroot",
    ) is None

    # cgroup v2 ceiling rounding & max
    v2 = tmp_path / "cpu.max"
    v2.write_text("max 100000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=v2, cgroup_v1_quota_path=tmp_path / "no", cgroup_v1_period_path=tmp_path / "no", proc_self_cgroup_path=tmp_path / "no") is None

    v2.write_text("150000 100000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=v2, cgroup_v1_quota_path=tmp_path / "no", cgroup_v1_period_path=tmp_path / "no", proc_self_cgroup_path=tmp_path / "no") == 2

    v2.write_text("50000 100000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=v2, cgroup_v1_quota_path=tmp_path / "no", cgroup_v1_period_path=tmp_path / "no", proc_self_cgroup_path=tmp_path / "no") == 1

    # cgroup v2 nested path via /proc/self/cgroup
    cg_root = tmp_path / "sys_fs_cgroup"
    pod_dir = cg_root / "kubepods.slice" / "pod42"
    pod_dir.mkdir(parents=True)
    (pod_dir / "cpu.max").write_text("300000 100000\n", encoding="utf-8")
    proc_cg = tmp_path / "proc_self_cgroup"
    proc_cg.write_text("0::/kubepods.slice/pod42\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(
        cgroup_v2_path=tmp_path / "no_root_v2",
        cgroup_v1_quota_path=tmp_path / "no_q",
        cgroup_v1_period_path=tmp_path / "no_p",
        proc_self_cgroup_path=proc_cg,
        cgroup_root=cg_root,
    ) == 3

    # cgroup v1 quota/period & unlimited (-1)
    v1_q = tmp_path / "cpu.cfs_quota_us"
    v1_p = tmp_path / "cpu.cfs_period_us"
    v1_q.write_text("-1\n", encoding="utf-8")
    v1_p.write_text("100000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=tmp_path / "no", cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p, proc_self_cgroup_path=tmp_path / "no") is None

    v1_q.write_text("350000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=tmp_path / "no", cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p, proc_self_cgroup_path=tmp_path / "no") == 4

    # Hybrid v1 (4) + v2 (2) -> picks stricter limit (2)
    v2.write_text("200000 100000\n", encoding="utf-8")
    assert ck.detect_cgroup_cpu_limit(cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p, proc_self_cgroup_path=tmp_path / "no") == 2


# ---------------------------------------------------------------------------
# 3. Granular x86_64 /proc/cpuinfo parsing, XCR0 safety, Skylake quirk, flags
# ---------------------------------------------------------------------------


def _make_cpuinfo(vendor: str, family: int, model: int, stepping: int, flags: str) -> str:
    return (
        "processor\t: 0\n"
        f"vendor_id\t: {vendor}\n"
        f"cpu family\t: {family}\n"
        f"model\t\t: {model}\n"
        f"stepping\t: {stepping}\n"
        f"flags\t\t: {flags}\n"
    )


@pytest.mark.parametrize(
    ("name", "cpuinfo", "osxsave", "xcr0", "avoid_skylake", "expected", "expected_downclock"),
    [
        (
            "sapphire_rapids",
            _make_cpuinfo("GenuineIntel", 6, 143, 8, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx_vnni avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_vpopcntdq"),
            True, 0xE7, False, "avx512", False,
        ),
        (
            "amd_zen4",
            _make_cpuinfo("AuthenticAMD", 25, 97, 2, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_vpopcntdq"),
            True, 0xE7, True, "avx512", False,
        ),
        (
            "cascade_lake_default",
            _make_cpuinfo("GenuineIntel", 6, 85, 7, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni"),
            True, 0xE7, False, "avx512_vnni", True,
        ),
        (
            "cascade_lake_avoid_skylake",
            _make_cpuinfo("GenuineIntel", 6, 85, 7, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni"),
            True, 0xE7, True, "avx2", True,
        ),
        (
            "skylake_sp_default",
            _make_cpuinfo("GenuineIntel", 6, 85, 4, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl"),
            True, 0xE7, False, "avx512_bw", True,
        ),
        (
            "skylake_sp_avoid_skylake",
            _make_cpuinfo("GenuineIntel", 6, 85, 4, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl"),
            True, 0xE7, True, "avx2", True,
        ),
        (
            "alder_lake",
            _make_cpuinfo("GenuineIntel", 6, 151, 2, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx_vnni"),
            True, 0x7, False, "avx2_vnni", False,
        ),
        (
            "haswell_zen2",
            _make_cpuinfo("AuthenticAMD", 23, 113, 0, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2"),
            True, 0x7, False, "avx2", False,
        ),
        (
            "nehalem_x86_64_v2",
            _make_cpuinfo("GenuineIntel", 6, 26, 5, "ssse3 sse4_2 popcnt"),
            False, 0x0, False, "sse42", False,
        ),
        (
            "baseline_sse2",
            _make_cpuinfo("GenuineIntel", 15, 6, 2, "sse sse2"),
            False, 0x0, False, "portable_cpp", False,
        ),
        (
            "xcr0_blocks_avx512_allows_avx2",
            _make_cpuinfo("GenuineIntel", 6, 143, 8, "ssse3 sse4_2 popcnt osxsave avx fma f16c avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_vpopcntdq"),
            True, 0x7, False, "avx2", False,
        ),
        (
            "osxsave_off_blocks_all_avx",
            _make_cpuinfo("GenuineIntel", 6, 143, 8, "ssse3 sse4_2 popcnt avx fma f16c avx2 avx_vnni avx512f avx512dq avx512bw avx512vl avx512_vnni avx512_vpopcntdq"),
            False, 0xE7, False, "sse42", False,
        ),
    ],
)
def test_x86_cpuinfo_and_backend_resolution_matrix(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    cpuinfo: str,
    osxsave: bool,
    xcr0: int,
    avoid_skylake: bool,
    expected: str,
    expected_downclock: bool,
) -> None:
    monkeypatch.delenv("FAST_SILICON_CPU_BACKEND", raising=False)
    monkeypatch.delenv("FAST_SILICON_DISABLE_NEON_INDEX", raising=False)
    if avoid_skylake:
        monkeypatch.setenv("FAST_SILICON_AVOID_SKYLAKE_AVX512", "1")
    else:
        monkeypatch.delenv("FAST_SILICON_AVOID_SKYLAKE_AVX512", raising=False)

    isa = ck.parse_linux_x86_cpuinfo(
        cpuinfo,
        osxsave=osxsave,
        xcr0=xcr0,
        avoid_skylake_avx512=avoid_skylake,
    )
    assert isa["x86_avx512_downclock_risk"] is expected_downclock, name
    assert isa["recommended_backend"] == expected, name
    assert ck.resolve_cpu_backend("auto", isa_info=isa) == expected, name

    # Forcing avx512 on an XCR0-blocked or non-AVX512 host must NEVER return avx512*
    forced_512 = ck.resolve_cpu_backend("avx512", isa_info=isa)
    if not isa["x86_avx512_bw"]:
        assert not forced_512.startswith("avx512"), f"{name}: unsafe avx512 selection {forced_512}"
    if not isa["x86_avx2"]:
        forced_avx2 = ck.resolve_cpu_backend("avx2", isa_info=isa)
        assert forced_avx2 in ("sse42", "portable_cpp"), f"{name}: unsafe avx2 selection {forced_avx2}"


def test_cpu_compile_flags_and_nfs_cache_key_isolation(tmp_path: Path) -> None:
    f_512 = ck.cpu_compile_flags("avx512", system="Linux", arch="x86_64")
    assert "-mavx512vnni" in f_512 and "-mavx512vpopcntdq" in f_512 and "-mf16c" in f_512
    f_512_vnni = ck.cpu_compile_flags("avx512_vnni", system="Linux", arch="x86_64")
    assert "-mavx512vnni" in f_512_vnni and "-mavx512vpopcntdq" not in f_512_vnni
    f_512_bw = ck.cpu_compile_flags("avx512_bw", system="Linux", arch="x86_64")
    assert "-mavx512bw" in f_512_bw and "-mavx512vnni" not in f_512_bw
    f_a2_vnni = ck.cpu_compile_flags("avx2_vnni", system="Linux", arch="x86_64")
    assert "-mavxvnni" in f_a2_vnni and "-mavx512f" not in f_a2_vnni
    f_a2_fma = ck.cpu_compile_flags("avx2", system="Linux", arch="x86_64", isa_info={"x86_fma": True, "x86_f16c": True})
    assert "-mfma" in f_a2_fma and "-mf16c" in f_a2_fma
    f_a2_plain = ck.cpu_compile_flags("avx2", system="Linux", arch="x86_64", isa_info={"x86_fma": False, "x86_f16c": False})
    assert "-mfma" not in f_a2_plain and "-mf16c" not in f_a2_plain
    f_sse42 = ck.cpu_compile_flags("sse42", system="Linux", arch="x86_64")
    assert "-msse4.2" in f_sse42 and "-mssse3" in f_sse42 and "-mno-avx" in f_sse42
    f_port = ck.cpu_compile_flags("portable_cpp", system="Linux", arch="x86_64")
    assert "-mno-avx" in f_port

    # Verify NFS-safe cache filenames include mode, system, arch, and compiler fingerprint
    cxx = ck._find_cxx_compiler()
    assert cxx is not None
    tag, _ = ck._compiler_fingerprint(cxx)
    ck._compile_shared_kernel("bm25", ck._BM25_CPP_SOURCE, "portable_cpp", cache_dir=tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert len(files) == 1
    assert f"_portable_cpp_{platform.system().lower()}_{platform.machine().lower()}_{tag}_" in files[0]


# ---------------------------------------------------------------------------
# 4. Cross-compile all ISA targets + multi-ISA .so + zero weak COMDAT + disasm
# ---------------------------------------------------------------------------


def test_cross_compile_all_isa_targets_and_multi_isa_so(tmp_path: Path) -> None:
    cxx = ck._find_cxx_compiler()
    assert cxx is not None
    sys_name = platform.system()
    host_mach = platform.machine().lower()

    if sys_name == "Darwin":
        targets = [
            ("arm64", "portable_cpp"),
            ("arm64", "neon"),
            ("arm64", "neon_i8mm"),
            ("x86_64", "portable_cpp"),
            ("x86_64", "sse42"),
            ("x86_64", "avx2"),
            ("x86_64", "avx2_vnni"),
            ("x86_64", "avx512_bw"),
            ("x86_64", "avx512_vnni"),
            ("x86_64", "avx512"),
        ]
    elif host_mach in ("x86_64", "amd64"):
        targets = [
            ("x86_64", "portable_cpp"),
            ("x86_64", "sse42"),
            ("x86_64", "avx2"),
            ("x86_64", "avx2_vnni"),
            ("x86_64", "avx512_bw"),
            ("x86_64", "avx512_vnni"),
            ("x86_64", "avx512"),
        ]
    else:
        targets = [(host_mach, "portable_cpp")]

    ret_src = tmp_path / "ret.cpp"
    bm_src = tmp_path / "bm25.cpp"
    ret_src.write_text(ck._RETRIEVAL_CPP_SOURCE, encoding="utf-8")
    bm_src.write_text(ck._BM25_CPP_SOURCE, encoding="utf-8")
    ext = ".dylib" if sys_name == "Darwin" else ".so"

    for arch, mode in targets:
        flags = ck.cpu_compile_flags(
            mode,
            shared=True,
            system=sys_name,
            arch=arch,
            isa_info={"x86_fma": True, "x86_f16c": True},
        )
        out = tmp_path / f"ret_{arch}_{mode}{ext}"
        proc = subprocess.run(
            [cxx, *flags, "-Wall", "-Wextra", "-Werror", str(ret_src), "-o", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Compile failed for {arch}/{mode}:\n{proc.stderr}"

    # Verify Linux cgroup parser & persistent std::thread pool compile cleanly with -Werror on any host
    pool_flags = ck.cpu_compile_flags("portable_cpp", shared=True, system=sys_name, arch=host_mach)
    for tag, src in (("ret_pool_cg", ret_src), ("bm25_pool_cg", bm_src)):
        out = tmp_path / f"{tag}{ext}"
        proc = subprocess.run(
            [
                cxx,
                *pool_flags,
                "-DFS_FORCE_STD_THREAD_POOL=1",
                "-DFS_ENABLE_CGROUP_PARSER=1",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(src),
                "-o",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Compile failed for {tag}:\n{proc.stderr}"

    # Build the 7-tier multi-ISA x86_64 shared lib on Darwin or Linux x86_64
    if sys_name == "Darwin" or host_mach in ("x86_64", "amd64"):
        load_now = host_mach in ("x86_64", "amd64")
        lib_path, lib = ck.build_multi_isa_x86_shared_lib(
            cache_dir=tmp_path / "multi_cache",
            cxx=cxx,
            system=sys_name,
            arch="x86_64",
            extra_flags=["-Wall", "-Wextra", "-Werror"],
            load=load_now,
        )
        assert lib_path.is_file()
        if load_now:
            assert lib is not None
            assert lib.fast_cpu_active_isa_name().decode("ascii") in ck.X86_MULTI_ISA_TIERS

        # Verify ZERO weak COMDAT symbols in avx512 tier object
        obj_512 = tmp_path / "tier_avx512.o"
        tflags = [
            *ck.cpu_compile_flags(
                "avx512",
                shared=False,
                system=sys_name,
                arch="x86_64",
                isa_info={"x86_fma": True, "x86_f16c": True},
            ),
            "-c",
            "-fPIC",
            "-fvisibility=hidden",
            "-DFS_SYM_PREFIX=fs_tier_avx512_",
            "-DFS_EXTERNAL_PARALLEL_RUNTIME=1",
            "-Wall",
            "-Wextra",
            "-Werror",
        ]
        subprocess.run([cxx, *tflags, str(ret_src), "-o", str(obj_512)], check=True)
        if shutil.which("nm"):
            if sys_name == "Darwin":
                nm = subprocess.run(["nm", "-g", "-m", str(obj_512)], check=True, capture_output=True, text=True).stdout
                weak_syms = [ln for ln in nm.splitlines() if "weak external" in ln and "undefined" not in ln]
            else:
                nm = subprocess.run(["nm", "--defined-only", str(obj_512)], check=True, capture_output=True, text=True).stdout
                weak_syms = [
                    ln for ln in nm.splitlines()
                    if (" W " in ln or " V " in ln) and " DW.ref." not in ln
                ]
            assert not weak_syms, f"Weak COMDAT symbols leaked into avx512 tier .o: {weak_syms[:10]}"

        # Verify SIMD instruction mnemonics in compiled x86_64 targets
        if shutil.which("objdump"):
            for mode, expected_mnemonics in (
                ("sse42", ("pshufb",)),
                ("avx2", ("vpshufb", "vcvtph2ps")),
                ("avx2_vnni", ("vpdpbusd", "vcvtph2ps")),
                ("avx512_bw", ("vpshufb", "zmm", "vcvtph2ps")),
                ("avx512_vnni", ("vpdpbusd", "zmm")),
                ("avx512", ("vpdpbusd", "vpopcntq", "zmm")),
            ):
                dis = subprocess.run(
                    ["objdump", "-d", str(tmp_path / f"ret_x86_64_{mode}{ext}")],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                for mnem in expected_mnemonics:
                    assert mnem in dis, f"Missing mnemonic {mnem!r} in x86_64/{mode}"
                if mode in ("avx512_bw", "avx512_vnni"):
                    assert "vpopcntq" not in dis, f"vpopcntq leaked into {mode}"
                if mode == "avx2_vnni":
                    assert "zmm" not in dis, "zmm leaked into avx2_vnni"


# ---------------------------------------------------------------------------
# 5. Live x86_64 multi-ISA runtime dispatch & bit/ULP parity (Rosetta 2 / Linux)
# ---------------------------------------------------------------------------


_X86_PARITY_RUNNER_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int fast_cpu_probe_x86_isa(uint32_t*, uint32_t*, int32_t*, int32_t*, int32_t*, int32_t*);
const char* fast_cpu_active_isa_name(void);
int fast_cpu_set_runtime_isa_override(const char*);
void fast_cpu_int8_scores(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, float*);
void fast_cpu_int8_topk_filtered(const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_fp16_topk_filtered(const float*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_fp32_topk_filtered(const float*, const float*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_binary_topr_rerank_int8_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const int8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_rht_transform(const float*, int, int, uint64_t, int, int, float*);
void fast_cpu_pq4d_c16_pack_blocks(const uint8_t*, int, int, int, uint8_t*);
void fast_cpu_pq4d_c16_scores(const float*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, float*);
void fast_cpu_pq4d_c16_topk_filtered(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
void fast_cpu_pq4d_c16_maxsim_topk_filtered(const float*, const float*, const float*, const uint8_t*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
void fast_cpu_gw1b_4bq_scores(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, float*);
void fast_cpu_gw1b_4bq_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_nf4_quantize(const float*, int, int, int, uint64_t, int, uint8_t*, uint16_t*, uint8_t*, int);
void fast_cpu_nf4_scores(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, float*);
void fast_cpu_nf4_topk_filtered(const int8_t*, const uint16_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_binary_topr_rerank_nf4_filtered(const uint8_t*, const int8_t*, const uint16_t*, const uint8_t*, const uint8_t*, const uint16_t*, int, int, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
}

struct Outputs {
    std::vector<float> i8_sc;
    std::vector<int32_t> i8_idx;
    std::vector<float> i8_tk;
    std::vector<int32_t> f16_idx;
    std::vector<float> f16_tk;
    std::vector<int32_t> f32_idx;
    std::vector<float> f32_tk;
    std::vector<int32_t> bi8_idx;
    std::vector<float> bi8_sc;
    std::vector<float> rht_out;
    std::vector<uint8_t> pq_packed;
    std::vector<float> pq_sc6, pq_sc7, pq_sc8;
    std::vector<int32_t> pq_idx;
    std::vector<float> pq_tk;
    std::vector<int32_t> ms_idx;
    std::vector<float> ms_sc;
    std::vector<float> gw_sc;
    std::vector<int32_t> gw_idx;
    std::vector<float> gw_tk;
    std::vector<uint8_t> nf4_codes;
    std::vector<uint16_t> nf4_scales;
    std::vector<float> nf4_sc;
    std::vector<int32_t> nf4_idx;
    std::vector<float> nf4_tk;
    std::vector<int32_t> bnf4_idx;
    std::vector<float> bnf4_sc;
};

static void run_suite(Outputs& o) {
    const int Q = 9, N = 137, D = 128, K = 7;
    std::vector<int8_t> qi(Q * D), di(N * D);
    std::vector<uint16_t> qsc(Q), dsc(N);
    std::vector<uint8_t> qb(Q * (D / 8)), db(N * (D / 8));
    std::vector<float> vecs(N * D);
    for (int i = 0; i < Q * D; ++i) qi[i] = static_cast<int8_t>(((i * 37 + 11) % 201) - 100);
    for (int i = 0; i < N * D; ++i) {
        di[i] = static_cast<int8_t>(((i * 53 + 19) % 201) - 100);
        vecs[i] = static_cast<float>(((i * 29 + 7) % 101) - 50) * 0.03f;
    }
    for (int i = 0; i < Q; ++i) qsc[i] = static_cast<uint16_t>(0x3800u + (i * 0x40u));
    for (int i = 0; i < N; ++i) dsc[i] = static_cast<uint16_t>(0x3700u + ((i % 13) * 0x50u));
    for (size_t i = 0; i < qb.size(); ++i) qb[i] = static_cast<uint8_t>((i * 41 + 3) & 0xFFu);
    for (size_t i = 0; i < db.size(); ++i) db[i] = static_cast<uint8_t>((i * 67 + 17) & 0xFFu);

    // Bitset allowing ~35% of docs
    std::vector<uint64_t> allow_bs((N + 63) / 64, 0ULL);
    for (int i = 0; i < N; ++i) {
        if ((i % 3) == 0 || (i % 7) == 0) allow_bs[i >> 6] |= (1ULL << (i & 63));
    }

    o.i8_sc.resize(Q * N);
    o.i8_idx.resize(Q * K); o.i8_tk.resize(Q * K);
    o.f16_idx.resize(Q * K); o.f16_tk.resize(Q * K);
    o.f32_idx.resize(Q * K); o.f32_tk.resize(Q * K);
    o.bi8_idx.resize(Q * K); o.bi8_sc.resize(Q * K);
    o.rht_out.resize(N * D);

    std::vector<float> qf(Q * D);
    for (int i = 0; i < Q * D; ++i) qf[i] = static_cast<float>(((i * 31 + 13) % 81) - 40) * 0.025f;
    std::vector<uint16_t> df16(N * D);
    for (int i = 0; i < N * D; ++i) {
        // Exact IEEE-754 fp16 values in {-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5}
        static const uint16_t vals[7] = {0xBE00u, 0xBC00u, 0xB800u, 0x0000u, 0x3800u, 0x3C00u, 0x3E00u};
        df16[i] = vals[(i * 17 + 5) % 7];
    }

    fast_cpu_int8_scores(qi.data(), qsc.data(), di.data(), dsc.data(), Q, N, D, 2, o.i8_sc.data());
    fast_cpu_int8_topk_filtered(qi.data(), qsc.data(), di.data(), dsc.data(), Q, N, D, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.i8_idx.data(), o.i8_tk.data());
    fast_cpu_fp16_topk_filtered(qf.data(), df16.data(), Q, N, D, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.f16_idx.data(), o.f16_tk.data());
    fast_cpu_fp32_topk_filtered(qf.data(), vecs.data(), Q, N, D, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.f32_idx.data(), o.f32_tk.data());
    fast_cpu_binary_topr_rerank_int8_filtered(qb.data(), qi.data(), qsc.data(), db.data(), di.data(), dsc.data(), Q, N, D / 8, D, 24, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.bi8_idx.data(), o.bi8_sc.data());
    fast_cpu_rht_transform(vecs.data(), N, D, 2026ULL, 0, 2, o.rht_out.data());

    // PQ4D + MaxSim
    const int n_blocks = (N + 31) / 32;
    o.pq_packed.resize(static_cast<size_t>(n_blocks) * (D / 8) * 32);
    fast_cpu_pq4d_c16_pack_blocks(db.data(), N, D / 8, 2, o.pq_packed.data());
    std::vector<float> qrot(Q * D), qconst(Q, 0.15f), cb(64);
    for (int i = 0; i < Q * D; ++i) qrot[i] = static_cast<float>(((i * 19 + 5) % 41) - 20) * 0.04f;
    for (int i = 0; i < 64; ++i) cb[i] = static_cast<float>(((i * 13 + 3) % 29) - 14) * 0.11f;
    std::vector<uint16_t> sb(N * 2);
    for (int i = 0; i < N; ++i) { sb[2*i] = 0x3C00u; sb[2*i+1] = 0x3400u; }

    o.pq_sc6.resize(Q * N); o.pq_sc7.resize(Q * N); o.pq_sc8.resize(Q * N);
    fast_cpu_pq4d_c16_scores(qrot.data(), qconst.data(), cb.data(), o.pq_packed.data(), sb.data(), Q, N, D, 6, 2, o.pq_sc6.data());
    fast_cpu_pq4d_c16_scores(qrot.data(), qconst.data(), cb.data(), o.pq_packed.data(), sb.data(), Q, N, D, 7, 2, o.pq_sc7.data());
    fast_cpu_pq4d_c16_scores(qrot.data(), qconst.data(), cb.data(), o.pq_packed.data(), sb.data(), Q, N, D, 8, 2, o.pq_sc8.data());

    std::vector<int32_t> blk_ids = {0, 2, 4};
    o.pq_idx.resize(Q * K); o.pq_tk.resize(Q * K);
    fast_cpu_pq4d_c16_topk_filtered(qrot.data(), qconst.data(), cb.data(), o.pq_packed.data(), db.data(), sb.data(), Q, N, D, K, 6, 24, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), blk_ids.data(), static_cast<int>(blk_ids.size()), o.pq_idx.data(), o.pq_tk.data());

    // MaxSim over 17 variable-length docs summing to N=137 tokens
    std::vector<int32_t> doc_offs = {0, 5, 13, 21, 30, 35, 44, 52, 63, 71, 80, 91, 99, 108, 117, 125, 131, 137};
    std::vector<int32_t> ms_doc_ids = {1, 4, 7, 10, 13, 16};
    o.ms_idx.resize(K); o.ms_sc.resize(K);
    fast_cpu_pq4d_c16_maxsim_topk_filtered(qrot.data(), qconst.data(), cb.data(), o.pq_packed.data(), db.data(), sb.data(), doc_offs.data(), Q, 17, D, K, 6, 8, 2, nullptr, 0, ms_doc_ids.data(), static_cast<int>(ms_doc_ids.size()), o.ms_idx.data(), o.ms_sc.data());

    // gw1b_4bq
    std::vector<uint8_t> qplanes(Q * 4 * (D / 8));
    for (size_t i = 0; i < qplanes.size(); ++i) qplanes[i] = static_cast<uint8_t>((i * 73 + 9) & 0xFFu);
    std::vector<float> qd(Q, 0.25f);
    o.gw_sc.resize(Q * N); o.gw_idx.resize(Q * K); o.gw_tk.resize(Q * K);
    fast_cpu_gw1b_4bq_scores(qplanes.data(), qd.data(), qconst.data(), db.data(), dsc.data(), Q, N, D, 2, o.gw_sc.data());
    fast_cpu_gw1b_4bq_topk_filtered(qplanes.data(), qd.data(), qconst.data(), db.data(), dsc.data(), Q, N, D, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.gw_idx.data(), o.gw_tk.data());

    // NF4 quantize + scores + topk + binary rerank
    o.nf4_codes.resize(N * (D / 2));
    o.nf4_scales.resize(N);
    fast_cpu_nf4_quantize(vecs.data(), N, D, 1, 2026ULL, 2, o.nf4_codes.data(), o.nf4_scales.data(), nullptr, 0);
    o.nf4_sc.resize(Q * N); o.nf4_idx.resize(Q * K); o.nf4_tk.resize(Q * K);
    o.bnf4_idx.resize(Q * K); o.bnf4_sc.resize(Q * K);
    fast_cpu_nf4_scores(qi.data(), qsc.data(), o.nf4_codes.data(), o.nf4_scales.data(), Q, N, D, 2, o.nf4_sc.data());
    fast_cpu_nf4_topk_filtered(qi.data(), qsc.data(), o.nf4_codes.data(), o.nf4_scales.data(), Q, N, D, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.nf4_idx.data(), o.nf4_tk.data());
    fast_cpu_binary_topr_rerank_nf4_filtered(qb.data(), qi.data(), qsc.data(), db.data(), o.nf4_codes.data(), o.nf4_scales.data(), Q, N, D / 8, D, 24, K, 2, allow_bs.data(), static_cast<int>(allow_bs.size()), o.bnf4_idx.data(), o.bnf4_sc.data());
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

int main(int argc, char** argv) {
    const char* expect_active = (argc > 1) ? argv[1] : "";
    uint32_t mask = 0, xcr0 = 0;
    int32_t fam = 0, mod = 0, step = 0, dc = 0;
    fast_cpu_probe_x86_isa(&mask, &xcr0, &fam, &mod, &step, &dc);
    const char* active = fast_cpu_active_isa_name();
    std::printf("ACTIVE=%s MASK=0x%x XCR0=0x%x\n", active, mask, xcr0);
    if (expect_active[0] != '\0' && std::strcmp(active, expect_active) != 0) {
        std::fprintf(stderr, "Active ISA mismatch: got %s expected %s\n", active, expect_active);
        return 10;
    }
    // Refusal check for unsupported AVX-512 when host mask lacks it
    if ((mask & (1u << 6)) == 0u) {
        int rc = fast_cpu_set_runtime_isa_override("avx512");
        if (rc != -2) {
            std::fprintf(stderr, "Expected -2 refusing unsupported avx512, got %d\n", rc);
            return 11;
        }
    }
    if (fast_cpu_set_runtime_isa_override("bogus_tier") != -1) return 12;

    Outputs active_out;
    run_suite(active_out);

    if (fast_cpu_set_runtime_isa_override("portable_cpp") != 0) return 13;
    Outputs ref_out;
    run_suite(ref_out);

    float d_i8 = max_abs_diff(active_out.i8_sc, ref_out.i8_sc);
    float d_f16 = max_abs_diff(active_out.f16_tk, ref_out.f16_tk);
    float d_f32 = max_abs_diff(active_out.f32_tk, ref_out.f32_tk);
    float d_rht = max_abs_diff(active_out.rht_out, ref_out.rht_out);
    float d_pq6 = max_abs_diff(active_out.pq_sc6, ref_out.pq_sc6);
    float d_pq7 = max_abs_diff(active_out.pq_sc7, ref_out.pq_sc7);
    float d_pq8 = max_abs_diff(active_out.pq_sc8, ref_out.pq_sc8);
    float d_gw = max_abs_diff(active_out.gw_sc, ref_out.gw_sc);
    float d_nf4 = max_abs_diff(active_out.nf4_sc, ref_out.nf4_sc);
    float d_ms = max_abs_diff(active_out.ms_sc, ref_out.ms_sc);
    std::printf("DIFFS i8=%.2e f16=%.2e f32=%.2e rht=%.2e pq6=%.2e pq7=%.2e pq8=%.2e gw=%.2e nf4=%.2e ms=%.2e\n",
                d_i8, d_f16, d_f32, d_rht, d_pq6, d_pq7, d_pq8, d_gw, d_nf4, d_ms);

    if (d_i8 > 1e-4f || d_f16 > 1e-4f || d_f32 > 1e-4f || d_rht > 1e-4f || d_pq6 > 1e-3f || d_pq7 > 1e-3f || d_pq8 > 1e-3f || d_gw > 1e-4f || d_nf4 > 1e-4f || d_ms > 1e-3f) return 20;
    if (active_out.pq_packed != ref_out.pq_packed) return 21;
    if (active_out.nf4_codes != ref_out.nf4_codes) return 22;
    if (active_out.nf4_scales != ref_out.nf4_scales) return 23;
    if (active_out.i8_idx != ref_out.i8_idx || active_out.f16_idx != ref_out.f16_idx || active_out.f32_idx != ref_out.f32_idx || active_out.bi8_idx != ref_out.bi8_idx) return 24;
    if (active_out.pq_idx != ref_out.pq_idx || active_out.ms_idx != ref_out.ms_idx) return 25;
    if (active_out.gw_idx != ref_out.gw_idx || active_out.nf4_idx != ref_out.nf4_idx || active_out.bnf4_idx != ref_out.bnf4_idx) return 26;
    return 0;
}
"""


def test_x86_64_live_multi_isa_dispatch_and_kernel_parity(tmp_path: Path) -> None:
    sys_name = platform.system()
    host_mach = platform.machine().lower()
    cxx = ck._find_cxx_compiler()
    assert cxx is not None

    if host_mach in ("x86_64", "amd64"):
        # Native x86_64 (Linux CI or x86 Mac): build & execute multi-ISA .so directly!
        lib_path, lib = ck.build_multi_isa_x86_shared_lib(
            cache_dir=tmp_path / "multi_cache",
            cxx=cxx,
            system=sys_name,
            arch="x86_64",
            load=True,
        )
        assert lib is not None
        runner_src = tmp_path / "runner.cpp"
        runner_bin = tmp_path / "runner"
        runner_src.write_text(_X86_PARITY_RUNNER_CPP, encoding="utf-8")
        link_extra = [f"-Wl,-rpath,{lib_path.parent}"]
        if sys_name == "Linux":
            link_extra.append("-pthread")
        subprocess.run(
            [cxx, "-O2", "-std=c++17", "-mno-avx", str(runner_src), str(lib_path), *link_extra, "-o", str(runner_bin)],
            check=True,
        )
        proc = subprocess.run([str(runner_bin)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Native x86_64 multi-ISA parity failed:\n{proc.stdout}\n{proc.stderr}"

        # Also test FAST_SILICON_CPU_BACKEND=portable_cpp override
        env = os.environ.copy()
        env["FAST_SILICON_CPU_BACKEND"] = "portable_cpp"
        proc_port = subprocess.run([str(runner_bin), "portable_cpp"], env=env, capture_output=True, text=True, check=False)
        assert proc_port.returncode == 0, f"portable_cpp override failed:\n{proc_port.stdout}\n{proc_port.stderr}"
        return

    if not _rosetta_available():
        pytest.skip("Neither native x86_64 nor macOS Rosetta 2 available")

    lib_path, _ = ck.build_multi_isa_x86_shared_lib(
        cache_dir=tmp_path / "multi_cache",
        cxx=cxx,
        system="Darwin",
        arch="x86_64",
        load=False,
    )
    runner_src = tmp_path / "runner.cpp"
    runner_bin = tmp_path / "runner"
    runner_src.write_text(_X86_PARITY_RUNNER_CPP, encoding="utf-8")
    subprocess.run(
        [
            cxx, "-O2", "-std=c++17", "-arch", "x86_64", "-mno-avx",
            str(runner_src), str(lib_path),
            f"-Wl,-rpath,{lib_path.parent}",
            "-o", str(runner_bin),
        ],
        check=True,
    )

    # 1) Default Rosetta 2: CPUID reports sse42 (OSXSAVE=0) -> runtime dispatch selects sse42!
    env_sse = os.environ.copy()
    env_sse.pop("ROSETTA_ADVERTISE_AVX", None)
    env_sse.pop("FAST_SILICON_CPU_BACKEND", None)
    proc_sse = subprocess.run(
        ["arch", "-x86_64", str(runner_bin), "sse42"],
        env=env_sse,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sse.returncode == 0, f"Rosetta sse42 parity failed:\n{proc_sse.stdout}\n{proc_sse.stderr}"
    print(f"[ROSETTA_SSE42] {proc_sse.stdout.strip()}")

    # 2) Rosetta 2 with ROSETTA_ADVERTISE_AVX=1: CPUID+xgetbv(0) reports AVX2+FMA+F16C (XCR0=0x7) -> avx2!
    env_avx2 = env_sse.copy()
    env_avx2["ROSETTA_ADVERTISE_AVX"] = "1"
    proc_avx2 = subprocess.run(
        ["arch", "-x86_64", str(runner_bin), "avx2"],
        env=env_avx2,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_avx2.returncode == 0, f"Rosetta avx2 parity failed:\n{proc_avx2.stdout}\n{proc_avx2.stderr}"
    print(f"[ROSETTA_AVX2] {proc_avx2.stdout.strip()}")

    # 3) Explicit env override FAST_SILICON_CPU_BACKEND=portable_cpp
    env_port = env_avx2.copy()
    env_port["FAST_SILICON_CPU_BACKEND"] = "portable_cpp"
    proc_port = subprocess.run(
        ["arch", "-x86_64", str(runner_bin), "portable_cpp"],
        env=env_port,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_port.returncode == 0, f"Rosetta portable_cpp override failed:\n{proc_port.stdout}\n{proc_port.stderr}"
    print(f"[ROSETTA_PORTABLE] {proc_port.stdout.strip()}")


# ---------------------------------------------------------------------------
# 6. Persistent C++17 worker pool concurrency & os.fork() safety
# ---------------------------------------------------------------------------


def test_persistent_std_thread_pool_concurrent_and_fork_safe(tmp_path: Path) -> None:
    # Build retrieval & BM25 libs with -DFS_FORCE_STD_THREAD_POOL=1 to test the exact Linux worker pool on any OS!
    ret_lib = ck._compile_shared_kernel(
        "retrieval_stdpool_test",
        ck._RETRIEVAL_CPP_SOURCE,
        "portable_cpp",
        extra_flags=["-DFS_FORCE_STD_THREAD_POOL=1"],
        cache_dir=tmp_path,
    )
    assert ret_lib is not None
    ck._bind_retrieval_argtypes(ret_lib)

    rng = np.random.default_rng(7)
    q_i8 = rng.integers(-64, 64, size=(16, 128), dtype=np.int8)
    d_i8 = rng.integers(-64, 64, size=(4096, 128), dtype=np.int8)
    q_sc = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float16).view(np.uint16)
    d_sc = rng.uniform(0.5, 1.5, size=(4096,)).astype(np.float16).view(np.uint16)

    ref = np.empty((16, 4096), dtype=np.float32)
    ret_lib.fast_cpu_int8_scores(
        q_i8.ctypes.data, q_sc.ctypes.data, d_i8.ctypes.data, d_sc.ctypes.data,
        16, 4096, 128, 1, ref.ctypes.data,
    )

    # Multi-threaded concurrent callers hammering the same persistent pool simultaneously
    def _worker_call(_: int) -> float:
        out = np.empty((16, 4096), dtype=np.float32)
        ret_lib.fast_cpu_int8_scores(
            q_i8.ctypes.data, q_sc.ctypes.data, d_i8.ctypes.data, d_sc.ctypes.data,
            16, 4096, 128, 4, out.ctypes.data,
        )
        return float(np.max(np.abs(out - ref)))

    with ThreadPoolExecutor(max_workers=4) as ex:
        diffs = list(ex.map(_worker_call, range(12)))
    assert max(diffs) < 1e-4

    # Fork-safety test in a clean subprocess (parent warms pool -> os.fork() -> both parent & child run parallel queries!)
    if hasattr(os, "fork"):
        fork_script = (
            "import os, pathlib, numpy as np\n"
            "from fast_shared import cpu_kernels as ck\n"
            f"cache_dir = pathlib.Path({str(tmp_path)!r})\n"
            "lib = ck._compile_shared_kernel('retrieval_stdpool_test', ck._RETRIEVAL_CPP_SOURCE, 'portable_cpp', extra_flags=['-DFS_FORCE_STD_THREAD_POOL=1'], cache_dir=cache_dir)\n"
            "ck._bind_retrieval_argtypes(lib)\n"
            "rng = np.random.default_rng(11)\n"
            "q = rng.integers(-50, 50, size=(12, 128), dtype=np.int8)\n"
            "d = rng.integers(-50, 50, size=(3072, 128), dtype=np.int8)\n"
            "qs = np.ones((12,), dtype=np.float16).view(np.uint16)\n"
            "ds = np.ones((3072,), dtype=np.float16).view(np.uint16)\n"
            "ref = np.empty((12, 3072), dtype=np.float32)\n"
            "lib.fast_cpu_int8_scores(q.ctypes.data, qs.ctypes.data, d.ctypes.data, ds.ctypes.data, 12, 3072, 128, 4, ref.ctypes.data)\n"
            "pid = os.fork()\n"
            "out = np.empty((12, 3072), dtype=np.float32)\n"
            "lib.fast_cpu_int8_scores(q.ctypes.data, qs.ctypes.data, d.ctypes.data, ds.ctypes.data, 12, 3072, 128, 4, out.ctypes.data)\n"
            "assert np.allclose(out, ref, atol=1e-4)\n"
            "if pid == 0:\n"
            "    os._exit(0)\n"
            "_, status = os.waitpid(pid, 0)\n"
            "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0\n"
            "print('FORK_POOL_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", fork_script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0 and "FORK_POOL_OK" in proc.stdout, (
            f"Fork-safety test failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )


# ---------------------------------------------------------------------------
# 7. C-level in-scan allow_bitset, block_ids, and doc_ids hooks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cpu_backend", ["auto", "portable_cpp"])
def test_c_level_pq4d_bitset_and_block_ids_hooks(cpu_backend: str) -> None:
    rng = np.random.default_rng(101)
    fx = _make_pq4d_fixture(rng, q_n=5, n_docs=137, dim=128)
    n_docs = 137

    # Sparse (1%), dense (50%), empty (0%), partial-last-block-only, and bool mask
    sparse_ids = np.array([3, 67, 136], dtype=np.int32)
    sparse_bs = ck.pack_allow_bitset(sparse_ids, n_docs)
    dense_mask = (np.arange(n_docs) % 2) == 0
    dense_bs = ck.pack_allow_bitset(dense_mask, n_docs)
    empty_bs = ck.pack_allow_bitset(np.zeros((0,), dtype=np.int32), n_docs)
    tail_bs = ck.pack_allow_bitset(np.array([129, 134, 136], dtype=np.int32), n_docs)
    block_ids = np.array([0, 2, 4], dtype=np.int32)

    for lut_bits in (6, 7, 8):
        for sb in (fx["scale_bias"], None):
            for bs, b_ids, k in (
                (None, None, 8),
                (empty_bs, None, 8),
                (sparse_bs, None, 8),  # k > n_allowed (8 > 3)
                (dense_mask, None, 10),  # auto-pack bool mask
                (dense_bs, block_ids, 10),  # combined bitset + block_ids
                (None, block_ids, 10),  # block_ids only
                (tail_bs, None, 5),  # partial last block (N % 32 != 0)
                (None, np.zeros((0,), dtype=np.int32), 5),  # empty block_ids
            ):
                got_i, got_s = ck.pq4d_c16_search_topk_fastscan(
                    fx["q_c_rot"],
                    fx["q_const"],
                    fx["codebook"],
                    fx["packed"],
                    sb,
                    num_vectors=n_docs,
                    k=k,
                    raw_codes=fx["codes_u8"],
                    lut_bits=lut_bits,
                    polish_extra=64,
                    allow_bitset=bs,
                    block_ids=b_ids,
                    cpu_backend=cpu_backend,
                )
                ref_i, ref_s = ck.pq4d_c16_search_topk_fastscan(
                    fx["q_c_rot"],
                    fx["q_const"],
                    fx["codebook"],
                    fx["packed"],
                    sb,
                    num_vectors=n_docs,
                    k=k,
                    raw_codes=fx["codes_u8"],
                    lut_bits=lut_bits,
                    polish_extra=64,
                    allow_bitset=bs,
                    block_ids=b_ids,
                    cpu_backend="numpy",
                )
                assert np.array_equal(got_i, ref_i), f"idx mismatch backend={cpu_backend} lut={lut_bits} k={k}"
                assert np.allclose(got_s, ref_s, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cpu_backend", ["auto", "portable_cpp"])
def test_c_level_maxsim_bitset_and_doc_ids_hooks(cpu_backend: str) -> None:
    rng = np.random.default_rng(202)
    doc_lens = np.array([5, 8, 11, 4, 0, 12, 9, 7, 13, 6, 10, 8, 9, 15, 7, 6, 7], dtype=np.int32)
    doc_offsets = np.concatenate([np.array([0], dtype=np.int32), np.cumsum(doc_lens, dtype=np.int32)])
    n_docs = int(doc_lens.size)
    n_toks = int(doc_offsets[-1])
    fx = _make_pq4d_fixture(rng, q_n=6, n_docs=n_toks, dim=128)

    allow_bs = ck.pack_allow_bitset(np.array([0, 2, 4, 7, 10, 13, 16], dtype=np.int32), n_docs)
    doc_ids = np.array([2, 7, 11, 13, 16], dtype=np.int32)
    empty_bs = ck.pack_allow_bitset(np.zeros((0,), dtype=np.int32), n_docs)

    for bs, d_ids in (
        (None, None),
        (allow_bs, None),
        (None, doc_ids),
        (allow_bs, doc_ids),
        (empty_bs, None),
    ):
        sc_got = ck.pq4d_c16_score_maxsim_fastscan(
            fx["q_c_rot"], fx["q_const"], fx["codebook"], fx["packed"], doc_offsets, fx["scale_bias"],
            raw_codes=fx["codes_u8"], lut_bits=6, polish_top_r=n_docs, allow_bitset=bs, doc_ids=d_ids,
            cpu_backend=cpu_backend,
        )
        sc_ref = ck.pq4d_c16_score_maxsim_fastscan(
            fx["q_c_rot"], fx["q_const"], fx["codebook"], fx["packed"], doc_offsets, fx["scale_bias"],
            raw_codes=fx["codes_u8"], lut_bits=6, polish_top_r=n_docs, allow_bitset=bs, doc_ids=d_ids,
            cpu_backend="numpy",
        )
        assert np.allclose(sc_got, sc_ref, atol=1e-3, rtol=1e-3)

        tk_i, tk_s = ck.pq4d_c16_maxsim_search_topk_fastscan(
            fx["q_c_rot"], fx["q_const"], fx["codebook"], fx["packed"], doc_offsets, fx["scale_bias"],
            k=6, raw_codes=fx["codes_u8"], lut_bits=6, polish_top_r=n_docs, allow_bitset=bs, doc_ids=d_ids,
            cpu_backend=cpu_backend,
        )
        ref_i, ref_s = ck.pq4d_c16_maxsim_search_topk_fastscan(
            fx["q_c_rot"], fx["q_const"], fx["codebook"], fx["packed"], doc_offsets, fx["scale_bias"],
            k=6, raw_codes=fx["codes_u8"], lut_bits=6, polish_top_r=n_docs, allow_bitset=bs, doc_ids=d_ids,
            cpu_backend="numpy",
        )
        assert np.array_equal(tk_i, ref_i)
        assert np.allclose(tk_s, ref_s, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("cpu_backend", ["auto", "portable_cpp"])
def test_c_level_int8_nf4_binary_gw1b_and_bm25_bitset_hooks(cpu_backend: str) -> None:
    rng = np.random.default_rng(303)
    q_n, n_docs, dim = 6, 137, 128
    q_i8 = rng.integers(-64, 64, size=(q_n, dim), dtype=np.int8)
    d_i8 = rng.integers(-64, 64, size=(n_docs, dim), dtype=np.int8)
    q_sc = rng.uniform(0.5, 1.5, size=(q_n,)).astype(np.float16)
    d_sc = rng.uniform(0.5, 1.5, size=(n_docs,)).astype(np.float16)
    q_bits = rng.integers(0, 256, size=(q_n, dim // 8), dtype=np.uint8)
    d_bits = rng.integers(0, 256, size=(n_docs, dim // 8), dtype=np.uint8)
    d_nf4 = rng.integers(0, 256, size=(n_docs, dim // 2), dtype=np.uint8)
    q_planes = rng.integers(0, 2**32 - 1, size=(q_n, 4, dim // 32), dtype=np.uint32)
    q_delta = rng.uniform(0.1, 0.5, size=(q_n,)).astype(np.float32)
    q_const = rng.uniform(-0.3, 0.3, size=(q_n,)).astype(np.float32)
    d_bits_u32 = rng.integers(0, 2**32 - 1, size=(n_docs, dim // 32), dtype=np.uint32)
    d_norms = rng.uniform(0.5, 1.5, size=(n_docs,)).astype(np.float16)

    sparse_bs = ck.pack_allow_bitset(np.array([1, 33, 64, 97, 136], dtype=np.int32), n_docs)
    dense_bs = ck.pack_allow_bitset((np.arange(n_docs) % 3) != 0, n_docs)
    empty_bs = ck.pack_allow_bitset(np.zeros((0,), dtype=np.int32), n_docs)

    for bs in (None, sparse_bs, dense_bs, empty_bs):
        # 1. search_int8_topk
        gi, gs = ck.search_int8_topk(q_i8, q_sc, d_i8, d_sc, k=8, allow_bitset=bs, cpu_backend=cpu_backend)
        ri, rs = ck.search_int8_topk(q_i8, q_sc, d_i8, d_sc, k=8, allow_bitset=bs, cpu_backend="numpy")
        assert np.array_equal(gi, ri)
        assert np.allclose(gs, rs, atol=1e-4)

        # 2. search_binary_int8_topk
        gi, gs = ck.search_binary_int8_topk(q_bits, q_i8, q_sc, d_bits, d_i8, d_sc, top_r=24, k=8, allow_bitset=bs, cpu_backend=cpu_backend)
        ri, rs = ck.search_binary_int8_topk(q_bits, q_i8, q_sc, d_bits, d_i8, d_sc, top_r=24, k=8, allow_bitset=bs, cpu_backend="numpy")
        assert np.array_equal(gi, ri)
        assert np.allclose(gs, rs, atol=1e-4)

        # 3. search_nf4_vqtbl_topk
        gi, gs = ck.search_nf4_vqtbl_topk(q_i8, q_sc, d_nf4, d_sc, dim, k=8, allow_bitset=bs, cpu_backend=cpu_backend)
        ri, rs = ck.search_nf4_vqtbl_topk(q_i8, q_sc, d_nf4, d_sc, dim, k=8, allow_bitset=bs, cpu_backend="numpy")
        assert np.array_equal(gi, ri)
        assert np.allclose(gs, rs, atol=1e-4)

        # 4. search_binary_nf4_topk
        gi, gs = ck.search_binary_nf4_topk(q_bits, q_i8, q_sc, d_bits, d_nf4, d_sc, dim, top_r=24, k=8, allow_bitset=bs, cpu_backend=cpu_backend)
        ri, rs = ck.search_binary_nf4_topk(q_bits, q_i8, q_sc, d_bits, d_nf4, d_sc, dim, top_r=24, k=8, allow_bitset=bs, cpu_backend="numpy")
        assert np.array_equal(gi, ri)
        assert np.allclose(gs, rs, atol=1e-4)

        # 5. gw1b_4bq_topk_dense_fast
        gi, gs = ck.gw1b_4bq_topk_dense_fast(q_planes, q_delta, q_const, d_bits_u32, d_norms, dim, k=8, allow_bitset=bs, cpu_backend=cpu_backend)
        ri, rs = ck.gw1b_4bq_topk_dense_fast(q_planes, q_delta, q_const, d_bits_u32, d_norms, dim, k=8, allow_bitset=bs, cpu_backend="numpy")
        assert np.array_equal(gi, ri)
        assert np.allclose(gs, rs, atol=1e-4)

    # 6. BM25 C-level allow_bitset hook
    _, bm25_lib = ck.get_cpu_bm25_lib(cpu_backend=cpu_backend)
    assert bm25_lib is not None
    # 2 terms across 10 docs
    term_offsets = np.array([0, 4, 8], dtype=np.int64)
    posting_docs = np.array([0, 2, 5, 9, 1, 2, 7, 9], dtype=np.int32)
    posting_scores = np.array([1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    q_offsets = np.array([0, 2], dtype=np.int64)
    q_tids = np.array([0, 1], dtype=np.int32)
    q_tfs = np.array([1.0, 1.0], dtype=np.float32)
    bm_allow = ck.pack_allow_bitset(np.array([0, 1, 5, 7], dtype=np.int32), 10)
    out_i = np.empty((1, 5), dtype=np.int32)
    out_s = np.empty((1, 5), dtype=np.float32)
    bm25_lib.fast_cpu_bm25_topk_filtered(
        term_offsets.ctypes.data,
        posting_docs.ctypes.data,
        posting_scores.ctypes.data,
        0, 0, 0, 0, 0, 0,
        10, 10, 64, 0, ctypes.c_float(0.5), 1, 1,
        q_offsets.ctypes.data, q_tids.ctypes.data, q_tfs.ctypes.data,
        5, 1, bm_allow.ctypes.data, int(bm_allow.size),
        out_i.ctypes.data, out_s.ctypes.data,
    )
    # Allowed matching docs: doc 7 (3.5), doc 5 (3.0), doc 1 (1.5), doc 0 (1.0); docs 2 & 9 excluded!
    assert out_i[0].tolist() == [7, 5, 1, 0, -1]
    assert np.allclose(out_s[0, :4], [3.5, 3.0, 1.5, 1.0], atol=1e-5)
