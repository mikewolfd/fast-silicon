#!/usr/bin/env python3
"""
Generate exact Co_0-orbit cache for Leech Lambda_24 on T_8 = (1/8)Lambda_24 / Lambda_24
into scratch/thm_5_leech_lean4/t8_orbits_cache.npz.

Replays stage1_t4_t8_orbits.py with identical generator/RNG logic, parallelizing the 31
read-only Level-3 T_4 -> T_8 fibers across 4 CPU workers (~60s wall, ~280 MiB total RSS).
STRICTLY pure CPU, ZERO GPU, ZERO mlx, ZERO writes outside scratch/thm_5_leech_lean4/.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import ctypes
import math
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np

assert "mlx" not in sys.modules

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACT_DIR = REPO_ROOT / "research" / "05-crystallization-beyond-e8" / "artifact"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT_DIR))

from exact_stab_leech_stdlib import build_golay_g24
from leech_golay_fast import build_g24_tables
from stage1_t4_t8_orbits import (
    build_exact_B24_and_co0_basis_gens,
    pack_symmetric_mod,
    invert_mod_power2,
    build_lut_and_deltas,
    thin_schreier_mod,
)

MOD_M = 8


def load_local_bfs():
    lib = ctypes.CDLL(str(OUT_DIR / "libleech_fiber_bfs.dylib"))
    lib.bfs_affine_f24.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bfs_affine_f24.restype = ctypes.c_int
    return lib


def load_local_cvp():
    cws, _, _, _, _, _, _ = build_g24_tables()
    lib = ctypes.CDLL(str(OUT_DIR / "libleech_cvp.dylib"))
    lib.leech_init.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.leech_cvp_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    cws_arr = np.array(cws, dtype=np.uint32)
    lib.leech_init(cws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    return lib, set(int(x) for x in cws)


def run_fiber_bfs(lib, y_u8, shift_scale, mod_fix, stab_mats_list, want_schreier=True, max_orbs=4096, max_schreier=24):
    pairs = [(M, invert_mod_power2(M, MOD_M)) for M in stab_mats_list]
    mats_u8, inv_idx = pack_symmetric_mod(pairs, MOD_M)
    lut, deltas = build_lut_and_deltas(mats_u8, y_u8, shift_scale, MOD_M)
    orb_reps = np.empty(max_orbs, dtype=np.uint32)
    orb_sizes = np.empty(max_orbs, dtype=np.uint32)
    sch_out = np.empty((max_orbs, max_schreier, 24, 24), dtype=np.uint8) if want_schreier else np.empty(1, dtype=np.uint8)
    sch_cnt = np.empty(max_orbs, dtype=np.int32)
    n_orbs = lib.bfs_affine_f24(
        len(mats_u8),
        lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        1 if want_schreier else 0,
        MOD_M,
        mod_fix,
        y_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        shift_scale,
        mats_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        inv_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_orbs,
        max_schreier if want_schreier else 0,
        orb_reps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        orb_sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        sch_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sch_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    assert n_orbs > 0, f"bfs_affine_f24 failed with code {n_orbs}!"
    assert int(np.sum(orb_sizes[:n_orbs], dtype=np.int64)) == (1 << 24)
    out = []
    for i in range(n_orbs):
        w = int(orb_reps[i])
        x_u8 = np.array([(int(y_u8[j]) + shift_scale * ((w >> j) & 1)) % MOD_M for j in range(24)], dtype=np.uint8)
        sch = [sch_out[i, k].copy() for k in range(int(sch_cnt[i]))] if want_schreier else []
        out.append((x_u8, int(orb_sizes[i]), sch))
    return out


_WLIB = None


def _init_w():
    global _WLIB
    _WLIB = load_local_bfs()


def _lift_t4_worker(task):
    idx, x4, sz4, gens_use = task
    children = run_fiber_bfs(
        _WLIB, x4, shift_scale=4, mod_fix=8, stab_mats_list=gens_use,
        want_schreier=False, max_orbs=16384, max_schreier=0,
    )
    vecs = [c[0] for c in children]
    sizes = [sz4 * c[1] for c in children]
    return idx, vecs, sizes


def in_leech_int(vi, cw_set):
    m = int(vi[0]) & 1
    cmask = 0
    s = 0
    for i in range(24):
        x = int(vi[i])
        if (x & 1) != m:
            return False
        if ((x - m) >> 1) & 1:
            cmask |= (1 << i)
        s += x
    if cmask not in cw_set:
        return False
    return (s - 4 * m) % 8 == 0


def main():
    t0 = time.time()
    lib = load_local_bfs()
    B24, _, A_dict, _ = build_exact_B24_and_co0_basis_gens()
    co0_gens = [A_dict[nm][0] % MOD_M for nm in ("P_alpha", "P_beta", "P_gamma", "E_oct0", "E_oct1", "xi_0", "G6", "negI")]

    # Level 1: T_2
    t2_orbs = run_fiber_bfs(lib, np.zeros(24, dtype=np.uint8), 1, 2, co0_gens, want_schreier=True, max_orbs=64, max_schreier=32)
    t2_sizes_sorted = sorted(o[1] for o in t2_orbs)
    assert t2_sizes_sorted == [1, 98280, 8292375, 8386560], f"Bad T_2: {t2_sizes_sorted}"
    print(f"[T2] 4 orbits verified ({time.time()-t0:.2f}s)", flush=True)

    # Level 2: T_4
    rng = np.random.default_rng(20261207)
    t4_orbs = []
    for idx, (y2, sz2, sch2) in enumerate(t2_orbs):
        gens_use = co0_gens if sz2 == 1 else thin_schreier_mod(sch2, MOD_M, max_gens=16, rng=rng)
        children = run_fiber_bfs(lib, y2, 2, 4, gens_use, want_schreier=True, max_orbs=512, max_schreier=24)
        for x4, c_sz, sch4 in children:
            t4_orbs.append((x4, sz2 * c_sz, sch4))
    sum_t4 = sum(o[1] for o in t4_orbs)
    assert len(t4_orbs) == 31 and sum_t4 == 4 ** 24
    print(f"[T4] 31 orbits verified, checksum == 4^24 ({time.time()-t0:.2f}s)", flush=True)

    # Prepare Level 3 tasks sequentially with identical RNG sequence as stage1_t4_t8_orbits.py!
    tasks = []
    for idx, (x4, sz4, sch4) in enumerate(t4_orbs):
        gens_use = co0_gens if sz4 == 1 else thin_schreier_mod(sch4, MOD_M, max_gens=12, rng=rng)
        assert len(gens_use) > 0
        tasks.append((idx, x4, sz4, gens_use))

    # Free parent BFS buffers before spawning workers? Not needed, spawn is clean!
    t3 = time.time()
    ctx = get_context("spawn")
    results = {}
    with ctx.Pool(processes=4, initializer=_init_w) as pool:
        for idx, vecs, sizes in pool.imap_unordered(_lift_t4_worker, tasks):
            results[idx] = (vecs, sizes)
            if len(results) % 8 == 0 or len(results) == len(tasks):
                print(f"  [T8] Lifted {len(results):2d}/{len(tasks)} T4 fibers ({time.time()-t3:.1f}s)", flush=True)

    t8_vecs = []
    t8_sizes = []
    for idx in range(len(tasks)):
        vecs, sizes = results[idx]
        t8_vecs.extend(vecs)
        t8_sizes.extend(sizes)

    sum_t8 = sum(t8_sizes)
    assert sum_t8 == 8 ** 24, f"Checksum mismatch: {sum_t8} != {8**24}"
    assert len(t8_vecs) == 4951, f"Expected 4951 orbits, got {len(t8_vecs)}"
    assert max(t8_sizes) < (1 << 63) - 1

    t8_vecs_arr = np.array(t8_vecs, dtype=np.uint8)
    t8_sizes_arr = np.array(t8_sizes, dtype=np.int64)

    # Exact CVP reduction + exact integer membership check for every orbit!
    lib_cvp, cw_set = load_local_cvp()
    X8_int = t8_vecs_arr.astype(np.int64) @ B24  # (4951, 24)
    X8_flt = np.ascontiguousarray(X8_int.astype(np.float64) / 8.0, dtype=np.float64)
    P8 = np.empty((len(t8_vecs_arr), 24), dtype=np.int32)
    D2_8 = np.empty(len(t8_vecs_arr), dtype=np.float64)
    lib_cvp.leech_cvp_batch(
        len(t8_vecs_arr),
        X8_flt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        -1,
        P8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        D2_8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    for i in range(len(t8_vecs_arr)):
        assert in_leech_int(P8[i], cw_set), f"CVP output not in Lambda_24^int at oid={i}"

    k0_nums = X8_int - 8 * P8.astype(np.int64)  # exact 8*sqrt(8)*k0 in Lambda_24^int
    kn2_nums = np.sum(k0_nums * k0_nums, axis=1, dtype=np.int64)
    norms_t8 = np.sqrt(kn2_nums.astype(np.float64) / 512.0)

    R0_BALL = 1.15
    R8_HI = 0.17677670
    r_prune = R0_BALL - R8_HI - 1e-8
    kn2_prune_max = math.floor(512.0 * r_prune * r_prune)
    is_ball = kn2_nums <= kn2_prune_max
    n_ball = int(np.sum(is_ball))
    n_ext = len(t8_vecs_arr) - n_ball
    assert n_ball == 301 and n_ext == 4650, f"Unexpected ball/ext split: {n_ball}/{n_ext}"

    out_path = OUT_DIR / "t8_orbits_cache.npz"
    np.savez_compressed(
        out_path,
        vecs=t8_vecs_arr,
        sizes=t8_sizes_arr,
        k0_nums=k0_nums,
        kn2_nums=kn2_nums,
        norms=norms_t8,
        is_ball=is_ball,
        B24=B24,
    )
    print(
        f"[PASS] Saved {out_path.name}: {len(t8_vecs_arr)} orbits "
        f"({n_ball} ball + {n_ext} exterior), exact checksum == 8^24 = {sum_t8}, "
        f"wall={time.time()-t0:.2f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
