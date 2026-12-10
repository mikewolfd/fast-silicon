"""Pure-CPU unit tests for `fs-7c1l` UMA headroom & flock swap guard in `fast_gemma4.packager`."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fast_shared.bench as bench_mod
from fast_shared.bench import InsufficientUmaHeadroomError
import fast_gemma4.packager as packager_mod
from fast_gemma4.packager import (
    array_to_raw_tensor,
    pack_checkpoint_dir,
    write_safetensors_dir,
)


def _write_synthetic_gemma4_src(src_dir: Path, *, seed: int = 123) -> Path:
    rng = np.random.default_rng(seed)
    src_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "model.embed_tokens.weight": array_to_raw_tensor(
            (rng.standard_normal((32, 64)) * 0.1).astype(np.float32), "BF16"
        ),
        "model.layers.0.self_attn.q_proj.weight": array_to_raw_tensor(
            (rng.standard_normal((64, 64)) * 0.1).astype(np.float32), "BF16"
        ),
        "model.layers.0.mlp.gate_proj.weight": array_to_raw_tensor(
            (rng.standard_normal((64, 64)) * 0.1).astype(np.float32), "BF16"
        ),
        "model.layers.0.input_layernorm.weight": array_to_raw_tensor(
            np.ones((64,), dtype=np.float32), "BF16"
        ),
        "vision_tower.patch_emb.weight": array_to_raw_tensor(
            (rng.standard_normal((16, 64)) * 0.1).astype(np.float32), "BF16"
        ),
    }
    write_safetensors_dir(src_dir, tensors, write_index=True)
    cfg = {
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 32,
            "hidden_size": 64,
            "num_hidden_layers": 1,
        },
        "vision_config": {"hidden_size": 64},
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return src_dir


def _assert_unlocked(lock_path: Path) -> None:
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def test_gemma4_packager_pre_load_uma_abort_releases_lock_and_writes_nothing_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Insufficient UMA headroom aborts BEFORE reading safetensors, releases flock, and writes 0 artifacts."""
    src_dir = _write_synthetic_gemma4_src(tmp_path / "src")
    dst_api = tmp_path / "out_api"
    dst_cli = tmp_path / "out_cli"
    lock_file = tmp_path / "pack.lock"

    load_calls = {"hdr": 0, "shard": 0}
    orig_hdr = packager_mod.inspect_safetensors_headers
    orig_load = packager_mod.load_safetensors_file

    def _spy_hdr(*a, **kw):
        load_calls["hdr"] += 1
        return orig_hdr(*a, **kw)

    def _spy_load(*a, **kw):
        load_calls["shard"] += 1
        return orig_load(*a, **kw)

    monkeypatch.setattr(packager_mod, "inspect_safetensors_headers", _spy_hdr)
    monkeypatch.setattr(packager_mod, "load_safetensors_file", _spy_load)

    # 1. Library entrypoint raises InsufficientUmaHeadroomError pre-load and releases flock
    with pytest.raises(InsufficientUmaHeadroomError) as exc_info:
        pack_checkpoint_dir(
            src_dir,
            dst_api,
            vocab_out=None,
            lock_path=lock_file,
            min_free_mem_gib=12.0,
            free_mem_reader=lambda: 3.25,
        )
    err = exc_info.value
    assert err.available_gib == pytest.approx(3.25)
    assert err.required_gib == pytest.approx(12.0)
    assert "3.25 GiB" in str(err) and "12.00 GiB" in str(err)
    assert load_calls == {"hdr": 0, "shard": 0}
    assert not dst_api.exists()
    assert not list(tmp_path.glob(".out_api.staging.*"))
    _assert_unlocked(lock_file)

    # 2. CLI entrypoint exits 2 with actionable stderr, 0 weight loads, 0 artifacts, flock released
    monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 3.25)
    rc = packager_mod.main(
        [
            str(src_dir),
            str(dst_cli),
            "--no-vocab-remap",
            "--lock-path",
            str(lock_file),
            "--min-free-mem-gib",
            "12.0",
        ]
    )
    cap = capsys.readouterr()
    assert rc == 2
    assert "UMA HEADROOM GUARD FAILED" in cap.err
    assert "3.25 GiB" in cap.err and "12.00 GiB" in cap.err
    assert "--min-free-mem-gib" in cap.err
    assert load_calls == {"hdr": 0, "shard": 0}
    assert not dst_cli.exists()
    assert not list(tmp_path.glob(".out_cli.staging.*"))
    _assert_unlocked(lock_file)

    # 3. Invalid --min-free-mem-gib fails cleanly with exit 2 before creating lock file
    bad_lock = tmp_path / "never_created.lock"
    for bad_arg in ("-1.0", "nan", "inf"):
        with pytest.raises(SystemExit) as sysexc:
            packager_mod.main(
                [
                    str(src_dir),
                    str(tmp_path / "out_bad"),
                    "--no-vocab-remap",
                    "--lock-path",
                    str(bad_lock),
                    "--min-free-mem-gib",
                    bad_arg,
                ]
            )
        assert sysexc.value.code == 2
    assert not bad_lock.exists()

    # 4. Python bool min_free_mem_gib (True/False) rejected with ValueError before creating lock file
    for bool_val in (True, False):
        with pytest.raises(ValueError, match="bool"):
            pack_checkpoint_dir(
                src_dir,
                tmp_path / "out_bool",
                vocab_out=None,
                lock_path=bad_lock,
                min_free_mem_gib=bool_val,  # type: ignore[arg-type]
            )
    assert not bad_lock.exists()


def test_gemma4_packager_zero_overhead_bypass_parity_and_finalized_swap_telemetry_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify 0-overhead bypass, 0-byte output parity, flock hold during load, and finalized swap telemetry."""
    src_dir = _write_synthetic_gemma4_src(tmp_path / "src")
    dst_default = tmp_path / "out_default"
    dst_zero = tmp_path / "out_zero"
    dst_guard_nolock = tmp_path / "out_guard_nolock"
    dst_locked = tmp_path / "out_locked"
    lock_file = tmp_path / "pack.lock"

    # 1. Zero-overhead bypass: default (omitted) and explicit --min-free-mem-gib 0 never probe host RAM
    monkeypatch.setattr(
        bench_mod,
        "read_host_free_mem_gib",
        lambda: (_ for _ in ()).throw(AssertionError("read_host_free_mem_gib must not run when disabled")),
    )
    rep_default = pack_checkpoint_dir(src_dir, dst_default, vocab_out=None)
    assert rep_default.lock_telemetry is None
    prov_default = json.loads((dst_default / "provenance.json").read_text(encoding="utf-8"))
    assert "lock_telemetry" not in prov_default

    rc_zero = packager_mod.main(
        [
            str(src_dir),
            str(dst_zero),
            "--no-vocab-remap",
            "--min-free-mem-gib",
            "0",
        ]
    )
    _ = capsys.readouterr()
    assert rc_zero == 0
    prov_zero = json.loads((dst_zero / "provenance.json").read_text(encoding="utf-8"))
    assert "lock_telemetry" not in prov_zero

    # 2. Guard passing without lock_path produces 0-byte identical outputs and no lock_telemetry
    rep_guard = pack_checkpoint_dir(
        src_dir,
        dst_guard_nolock,
        vocab_out=None,
        min_free_mem_gib=4.0,
        free_mem_reader=lambda: 16.5,
    )
    assert rep_guard.lock_telemetry is None
    prov_guard = json.loads((dst_guard_nolock / "provenance.json").read_text(encoding="utf-8"))
    assert "lock_telemetry" not in prov_guard

    # 3. Opt-in --lock-path + --min-free-mem-gib holds flock during load and writes finalized swap telemetry
    monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 18.5)
    swap_samples = [512.0, 524.5]
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: swap_samples.pop(0))

    seen_busy: list[bool] = []
    orig_load = packager_mod.load_safetensors_file

    def _spy_load(path):
        fd = os.open(str(lock_file), os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen_busy.append(False)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                seen_busy.append(True)
        finally:
            os.close(fd)
        return orig_load(path)

    monkeypatch.setattr(packager_mod, "load_safetensors_file", _spy_load)

    rc_locked = packager_mod.main(
        [
            str(src_dir),
            str(dst_locked),
            "--no-vocab-remap",
            "--lock-path",
            str(lock_file),
            "--min-free-mem-gib",
            "8.0",
        ]
    )
    _ = capsys.readouterr()
    assert rc_locked == 0
    assert seen_busy == [True]
    _assert_unlocked(lock_file)

    prov_locked = json.loads((dst_locked / "provenance.json").read_text(encoding="utf-8"))
    lt = prov_locked["lock_telemetry"]
    assert lt["finalized"] is True
    assert lt["label"] == "fast_gemma4_pack"
    assert lt["lock_path"] == str(lock_file)
    assert lt["swap_start_mib"] == 512.0
    assert lt["swap_end_mib"] == 524.5
    assert lt["swap_delta_mib"] == 12.5
    assert lt["min_free_mem_gib"] == 8.0
    assert lt["free_mem_gib_start"] == 18.5
    assert lt["hold_s"] >= 0.0

    # 4. Strict 0-byte parity on packed safetensors, config.json, and index.json across all 4 runs
    for fname in ("model.safetensors", "config.json", "model.safetensors.index.json"):
        ref_bytes = (dst_default / fname).read_bytes()
        for other_dir in (dst_zero, dst_guard_nolock, dst_locked):
            assert (other_dir / fname).read_bytes() == ref_bytes, f"Mismatch in {fname} for {other_dir.name}"


def test_gemma4_packager_multiprocess_flock_serialization_cpu(tmp_path: Path) -> None:
    """Two concurrent pack_checkpoint_dir processes serialize cleanly on --lock-path."""
    src_dir = _write_synthetic_gemma4_src(tmp_path / "src")
    lock_file = tmp_path / "mp.lock"
    events_file = tmp_path / "events.jsonl"

    pkg_root = Path(__file__).resolve().parents[1] / "src"
    shared_root = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    env = dict(os.environ)
    pp = f"{pkg_root}:{shared_root}"
    env["PYTHONPATH"] = f"{pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pp

    worker_code = (
        "import json, pathlib, sys, time\n"
        "import fast_gemma4.packager as p\n"
        "src, dst, lck, ev, wid = sys.argv[1:6]\n"
        "orig = p.load_safetensors_file\n"
        "def slow_load(path):\n"
        "    t0 = time.monotonic()\n"
        "    time.sleep(0.06)\n"
        "    res = orig(path)\n"
        "    t1 = time.monotonic()\n"
        "    with open(ev, 'a', encoding='utf-8') as fp:\n"
        "        fp.write(json.dumps({'id': wid, 'enter': t0, 'exit': t1}) + '\\n')\n"
        "    return res\n"
        "p.load_safetensors_file = slow_load\n"
        "rep = p.pack_checkpoint_dir(src, dst, vocab_out=None, lock_path=lck, min_free_mem_gib=0.0)\n"
        "assert rep.lock_telemetry is not None and rep.lock_telemetry['finalized'] is True\n"
    )

    parent_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
    procs: list[subprocess.Popen[str]] = []
    try:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        for wid in ("w1", "w2"):
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", worker_code, str(src_dir), str(tmp_path / f"out_{wid}"), str(lock_file), str(events_file), wid],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        # Allow both subprocesses to reach flock contention before releasing parent lock
        import time

        time.sleep(0.15)
    finally:
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
        os.close(parent_fd)

    for proc in procs:
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, f"stdout={out}\nstderr={err}"

    recs = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == 2
    recs.sort(key=lambda r: r["enter"])
    assert recs[0]["exit"] <= recs[1]["enter"] + 1e-3, f"Concurrent overlap detected: {recs}"
