"""Pure-CPU unit tests for `fs-7c1l` UMA headroom & flock swap guard in `fast_qwen4` packager & CLI."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import struct

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.bench as bench_mod
from fast_shared.bench import InsufficientUmaHeadroomError
import fast_qwen4.cli as cli_mod
from fast_qwen4.model import Qwen4Config
import fast_qwen4.packager as packager_mod
from fast_qwen4.packager import (
    MixedBitCalibration,
    calibrate_qwen4_mixed_bit,
    compute_expert_distortion_from_shards,
    pack_mixed_bit_checkpoint,
)


def _mini_qwen4_cfg(*, num_layers: int = 2, num_experts: int = 16) -> Qwen4Config:
    return Qwen4Config(
        vocab_size=64,
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=num_experts,
        num_experts_per_tok=4,
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"][:num_layers],
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )


def _mx_to_st_entry(arr: mx.array) -> tuple[str, list[int], bytes]:
    mx.eval(arr)
    shape = [int(d) for d in arr.shape]
    if arr.dtype == mx.bfloat16:
        raw = np.ascontiguousarray(np.asarray(arr.view(mx.uint16)), dtype=np.dtype("<u2")).tobytes(order="C")
        return "BF16", shape, raw
    if arr.dtype == mx.uint32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<u4")).tobytes(order="C")
        return "U32", shape, raw
    if arr.dtype == mx.float32:
        raw = np.ascontiguousarray(np.asarray(arr), dtype=np.dtype("<f4")).tobytes(order="C")
        return "F32", shape, raw
    raise ValueError(f"Unsupported synthetic dtype {arr.dtype}")


def _write_synthetic_qwen4_source(src_dir: Path, cfg: Qwen4Config, *, seed: int = 909) -> Path:
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors: dict[str, mx.array] = {}
    tensors["model.embed_tokens.weight"] = mx.array(
        (rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.1).astype(np.float32),
        dtype=mx.bfloat16,
    )
    tensors["model.norm.weight"] = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)

    for li in range(cfg.num_hidden_layers):
        px = f"model.layers.{li}"
        tensors[f"{px}.mlp.gate.weight"] = mx.array(
            (rng.standard_normal((cfg.num_experts, cfg.hidden_size)) * 0.2).astype(np.float32),
            dtype=mx.bfloat16,
        )
        gu_f32 = (rng.standard_normal((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size)) * 0.15).astype(np.float32)
        dn_f32 = (rng.standard_normal((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)) * 0.15).astype(np.float32)
        gu_w, gu_s, gu_b = mx.quantize(mx.array(gu_f32, dtype=mx.bfloat16), group_size=64, bits=4, mode="affine")
        dn_w, dn_s, dn_b = mx.quantize(mx.array(dn_f32, dtype=mx.bfloat16), group_size=64, bits=4, mode="affine")
        tensors[f"{px}.mlp.switch_mlp.gate_up_proj.weight"] = gu_w
        tensors[f"{px}.mlp.switch_mlp.gate_up_proj.scales"] = gu_s
        tensors[f"{px}.mlp.switch_mlp.gate_up_proj.biases"] = gu_b
        tensors[f"{px}.mlp.switch_mlp.down_proj.weight"] = dn_w
        tensors[f"{px}.mlp.switch_mlp.down_proj.scales"] = dn_s
        tensors[f"{px}.mlp.switch_mlp.down_proj.biases"] = dn_b

    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    off = 0
    for k in sorted(tensors):
        dt, shape, raw = _mx_to_st_entry(tensors[k])
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with (src_dir / "model.safetensors").open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for ch in chunks:
            fp.write(ch)

    cfg_dict = {
        "model_type": "qwen3_5_moe",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "shared_expert_intermediate_size": cfg.shared_expert_intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "num_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "full_attention_interval": cfg.full_attention_interval,
        "linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
        "linear_key_head_dim": cfg.linear_key_head_dim,
        "linear_value_head_dim": cfg.linear_value_head_dim,
        "linear_num_key_heads": cfg.linear_num_key_heads,
        "linear_num_value_heads": cfg.linear_num_value_heads,
        "layer_types": cfg.layer_types,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }
    (src_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    return src_dir


def _assert_unlocked(lock_path: Path) -> None:
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def test_qwen4_packager_and_cli_pre_load_uma_abort_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Insufficient UMA headroom aborts pre-load across pack-mixed, distortion, calibrate, and pack-lattice."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_cfg()
        src_dir = _write_synthetic_qwen4_source(tmp_path / "src", cfg)
        lock_file = tmp_path / "qwen4_pack.lock"

        scan_calls = {"n": 0}
        orig_scan = packager_mod._scan_checkpoint_tensors

        def _spy_scan(*a, **kw):
            scan_calls["n"] += 1
            return orig_scan(*a, **kw)

        monkeypatch.setattr(packager_mod, "_scan_checkpoint_tensors", _spy_scan)

        # 1. Library pack_mixed_bit_checkpoint aborts before scanning tensors, writes 0 files, releases flock
        out_api = tmp_path / "out_api"
        with pytest.raises(InsufficientUmaHeadroomError) as exc_info:
            pack_mixed_bit_checkpoint(
                src_dir,
                out_api,
                run_calibration=False,
                lock_path=lock_file,
                min_free_mem_gib=16.0,
                free_mem_reader=lambda: 5.5,
            )
        assert exc_info.value.available_gib == pytest.approx(5.5)
        assert exc_info.value.required_gib == pytest.approx(16.0)
        assert scan_calls["n"] == 0
        assert not out_api.exists()
        _assert_unlocked(lock_file)

        # 2. Standalone distortion & calibration helpers also enforce pre-load guard & unlock
        with pytest.raises(InsufficientUmaHeadroomError):
            compute_expert_distortion_from_shards(
                src_dir,
                lock_path=lock_file,
                min_free_mem_gib=16.0,
                free_mem_reader=lambda: 5.5,
            )
        assert scan_calls["n"] == 0
        _assert_unlocked(lock_file)

        with pytest.raises(InsufficientUmaHeadroomError):
            calibrate_qwen4_mixed_bit(
                src_dir,
                token_sequences=[[1, 2, 3]],
                lock_path=lock_file,
                min_free_mem_gib=16.0,
                free_mem_reader=lambda: 5.5,
            )
        _assert_unlocked(lock_file)

        # 3. CLI pack-mixed exits 2 with actionable stderr, 0 scans, 0 output dir, flock released
        monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 5.5)
        out_cli = tmp_path / "out_cli"
        rc_pm = cli_mod.main(
            [
                "pack-mixed",
                "--model",
                str(src_dir),
                "--output",
                str(out_cli),
                "--no-calibrate",
                "--lock-path",
                str(lock_file),
                "--min-free-mem-gib",
                "16.0",
            ]
        )
        cap = capsys.readouterr()
        assert rc_pm == 2
        assert "UMA HEADROOM GUARD FAILED" in cap.err
        assert "5.50 GiB" in cap.err and "16.00 GiB" in cap.err
        assert "--min-free-mem-gib" in cap.err
        assert scan_calls["n"] == 0
        assert not out_cli.exists()
        _assert_unlocked(lock_file)

        # 4. CLI pack-lattice exits 2 BEFORE calling _make_engine and releases flock
        eng_calls = {"n": 0}
        monkeypatch.setattr(
            cli_mod,
            "_make_engine",
            lambda *a, **kw: (eng_calls.__setitem__("n", eng_calls["n"] + 1), None)[1],
        )
        rc_pl = cli_mod.main(
            [
                "pack-lattice",
                "--model",
                str(src_dir),
                "--output",
                str(tmp_path / "out_lattice"),
                "--lock-path",
                str(lock_file),
                "--min-free-mem-gib",
                "16.0",
            ]
        )
        cap_pl = capsys.readouterr()
        assert rc_pl == 2
        assert "UMA HEADROOM GUARD FAILED" in cap_pl.err
        assert eng_calls["n"] == 0
        _assert_unlocked(lock_file)

        # 5. Negative / non-finite --min-free-mem-gib rejected cleanly by argparse (SystemExit 2)
        for subcmd in ("pack-mixed", "pack-lattice"):
            for bad_val in ("-0.5", "nan", "inf"):
                with pytest.raises(SystemExit) as sysexc:
                    cli_mod.main(
                        [
                            subcmd,
                            "--model",
                            str(src_dir),
                            "--output",
                            str(tmp_path / "bad_out"),
                            "--min-free-mem-gib",
                            bad_val,
                        ]
                    )
                assert sysexc.value.code == 2
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_packager_zero_overhead_bypass_parity_and_finalized_swap_telemetry_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify 0-overhead bypass, 0-byte safetensors/config/index parity, flock hold, and finalized swap telemetry."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _mini_qwen4_cfg()
        src_dir = _write_synthetic_qwen4_source(tmp_path / "src", cfg)
        cal_path = tmp_path / "cal.json"
        cal_path.write_text(
            json.dumps(
                MixedBitCalibration(
                    traffic_counts=np.ones((2, 16), dtype=np.float64),
                    expert_distortion=np.arange(1, 33, dtype=np.float64).reshape(2, 16),
                ).to_json_dict()
            ),
            encoding="utf-8",
        )

        out_default = tmp_path / "out_default"
        out_zero = tmp_path / "out_zero"
        out_guard_nolock = tmp_path / "out_guard_nolock"
        out_locked = tmp_path / "out_locked"
        lock_file = tmp_path / "qwen4_ok.lock"

        # 1. Default and explicit --min-free-mem-gib 0 never probe host RAM
        monkeypatch.setattr(
            bench_mod,
            "read_host_free_mem_gib",
            lambda: (_ for _ in ()).throw(AssertionError("read_host_free_mem_gib must not run when disabled")),
        )
        rep_def = pack_mixed_bit_checkpoint(
            src_dir,
            out_default,
            target_avg_bits=3.25,
            calibration_path=cal_path,
            force_full_layers=[],
            device="cpu",
        )
        assert rep_def.lock_telemetry is None
        assert "lock_telemetry" not in rep_def.to_dict()
        man_def = json.loads((out_default / "expert_permutation.json").read_text(encoding="utf-8"))
        assert "lock_telemetry" not in man_def

        rc_zero = cli_mod.main(
            [
                "pack-mixed",
                "--model",
                str(src_dir),
                "--output",
                str(out_zero),
                "--target-bits",
                "3.25",
                "--calibration",
                str(cal_path),
                "--force-full-layers",
                "none",
                "--device",
                "cpu",
                "--min-free-mem-gib",
                "0",
            ]
        )
        payload_zero = json.loads(capsys.readouterr().out)
        assert rc_zero == 0
        assert "lock_telemetry" not in payload_zero
        man_zero = json.loads((out_zero / "expert_permutation.json").read_text(encoding="utf-8"))
        assert "lock_telemetry" not in man_zero

        # 2. Headroom guard passing without lock_path leaves manifests clean
        rep_guard = pack_mixed_bit_checkpoint(
            src_dir,
            out_guard_nolock,
            target_avg_bits=3.25,
            calibration_path=cal_path,
            force_full_layers=[],
            device="cpu",
            min_free_mem_gib=4.0,
            free_mem_reader=lambda: 20.5,
        )
        assert rep_guard.lock_telemetry is None
        man_guard = json.loads((out_guard_nolock / "expert_permutation.json").read_text(encoding="utf-8"))
        assert "lock_telemetry" not in man_guard

        # 3. Opt-in --lock-path + --min-free-mem-gib holds flock during packing and emits finalized telemetry
        monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 20.5)
        swap_vals = [100.0, 108.25]
        monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: swap_vals.pop(0))

        seen_busy: list[bool] = []
        orig_scan = packager_mod._scan_checkpoint_tensors

        def _spy_scan(path):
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
            return orig_scan(path)

        monkeypatch.setattr(packager_mod, "_scan_checkpoint_tensors", _spy_scan)

        rc_locked = cli_mod.main(
            [
                "pack-mixed",
                "--model",
                str(src_dir),
                "--output",
                str(out_locked),
                "--target-bits",
                "3.25",
                "--calibration",
                str(cal_path),
                "--force-full-layers",
                "none",
                "--device",
                "cpu",
                "--lock-path",
                str(lock_file),
                "--min-free-mem-gib",
                "4.0",
            ]
        )
        payload_locked = json.loads(capsys.readouterr().out)
        assert rc_locked == 0
        assert seen_busy == [True]
        _assert_unlocked(lock_file)

        man_locked = json.loads((out_locked / "expert_permutation.json").read_text(encoding="utf-8"))
        for lt in (payload_locked["lock_telemetry"], man_locked["lock_telemetry"]):
            assert lt["finalized"] is True
            assert lt["label"] == "fast_qwen4_pack_mixed"
            assert lt["lock_path"] == str(lock_file)
            assert lt["swap_start_mib"] == 100.0
            assert lt["swap_end_mib"] == 108.25
            assert lt["swap_delta_mib"] == 8.25
            assert lt["min_free_mem_gib"] == 4.0
            assert lt["free_mem_gib_start"] == 20.5
            assert lt["hold_s"] >= 0.0

        # 4. Strict 0-byte parity on packed safetensors, config.json, and index.json across all 4 runs
        for fname in ("model.safetensors", "config.json", "model.safetensors.index.json"):
            ref_bytes = (out_default / fname).read_bytes()
            for other_dir in (out_zero, out_guard_nolock, out_locked):
                assert (other_dir / fname).read_bytes() == ref_bytes, f"Mismatch in {fname} for {other_dir.name}"
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_pack_lattice_locked_vs_unlocked_and_nested_calibrator_no_deadlock_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify pack-lattice locked telemetry vs omitted, and locked pack_mixed_bit_checkpoint internal distortion/calibration with 0 deadlock."""
    import types

    import fast_shared.l5_io as l5_io_mod

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. pack-lattice CLI: locked emits finalized lock_telemetry & holds flock; unlocked omits lock_telemetry
        lock_lat = tmp_path / "lattice.lock"
        out_lat_nolock = tmp_path / "lat_nolock"
        out_lat_locked = tmp_path / "lat_locked"

        class _FakeEngine:
            def __init__(self) -> None:
                self.model = object()
                self.closed = False

            def close(self) -> None:
                self.closed = True

        seen_lat_busy: list[bool] = []

        def _fake_save_l5(_model, out_dir: Path, **kw):
            if lock_lat.exists():
                fd = os.open(str(lock_lat), os.O_RDWR)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        seen_lat_busy.append(False)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except BlockingIOError:
                        seen_lat_busy.append(True)
                finally:
                    os.close(fd)
            return types.SimpleNamespace(
                root=out_dir,
                box_bits=int(kw["box_bits"]),
                dual_grid=True,
                input_transform=str(kw["input_transform"]),
                layer_files=["layer_0.safetensors"],
            )

        monkeypatch.setattr(cli_mod, "_make_engine", lambda *_a, **_kw: _FakeEngine())
        monkeypatch.setattr(l5_io_mod, "save_l5_model_dir", _fake_save_l5)

        # (a) Unlocked pack-lattice omits lock_telemetry and never probes host RAM when --min-free-mem-gib 0
        monkeypatch.setattr(
            bench_mod,
            "read_host_free_mem_gib",
            lambda: (_ for _ in ()).throw(AssertionError("must not probe when disabled")),
        )
        rc_nl = cli_mod.main(
            [
                "pack-lattice",
                "--output",
                str(out_lat_nolock),
                "--min-free-mem-gib",
                "0",
            ]
        )
        pay_nl = json.loads(capsys.readouterr().out)
        assert rc_nl == 0
        assert pay_nl["format"] == "l5"
        assert "lock_telemetry" not in pay_nl

        # (b) Locked pack-lattice holds flock during save and emits finalized lock_telemetry
        monkeypatch.setattr(bench_mod, "read_host_free_mem_gib", lambda: 22.0)
        swap_seq = [300.0, 305.5]
        monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: swap_seq.pop(0))
        rc_lk = cli_mod.main(
            [
                "pack-lattice",
                "--output",
                str(out_lat_locked),
                "--lock-path",
                str(lock_lat),
                "--min-free-mem-gib",
                "6.0",
            ]
        )
        pay_lk = json.loads(capsys.readouterr().out)
        assert rc_lk == 0
        assert seen_lat_busy == [True]
        _assert_unlocked(lock_lat)
        lt = pay_lk["lock_telemetry"]
        assert lt["finalized"] is True
        assert lt["label"] == "fast_qwen4_pack_lattice"
        assert lt["lock_path"] == str(lock_lat)
        assert lt["swap_start_mib"] == 300.0
        assert lt["swap_end_mib"] == 305.5
        assert lt["swap_delta_mib"] == 5.5
        assert lt["min_free_mem_gib"] == 6.0
        assert lt["free_mem_gib_start"] == 22.0

        # 2. Locked pack_mixed_bit_checkpoint calling internal compute_expert_distortion_from_shards
        #    (run_calibration=False, no calibration_path) -> zero nested flock deadlock!
        cfg = _mini_qwen4_cfg()
        src_dir = _write_synthetic_qwen4_source(tmp_path / "src_nested", cfg, seed=314)
        lock_nested = tmp_path / "nested.lock"
        monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: 128.0)

        out_dist = tmp_path / "out_nested_dist"
        rep_dist = pack_mixed_bit_checkpoint(
            src_dir,
            out_dist,
            target_avg_bits=3.25,
            run_calibration=False,
            force_full_layers=[],
            device="cpu",
            lock_path=lock_nested,
            min_free_mem_gib=4.0,
            free_mem_reader=lambda: 20.0,
        )
        assert rep_dist.calibration_source == "shard_distortion_only"
        assert rep_dist.lock_telemetry is not None and rep_dist.lock_telemetry["finalized"] is True
        _assert_unlocked(lock_nested)

        # 3. Locked pack_mixed_bit_checkpoint calling calibrate_qwen4_mixed_bit (which internally calls
        #    compute_expert_distortion_from_shards) while outer flock is held -> zero nested deadlock!
        cal_seen_busy: list[bool] = []

        def _fake_cal(model_dir, **_kw):
            fd = os.open(str(lock_nested), os.O_RDWR)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    cal_seen_busy.append(False)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except BlockingIOError:
                    cal_seen_busy.append(True)
            finally:
                os.close(fd)
            dist = compute_expert_distortion_from_shards(model_dir, device="cpu")
            return MixedBitCalibration(
                traffic_counts=np.ones_like(dist),
                expert_distortion=dist,
                source="nested_cal_verified",
            )

        monkeypatch.setattr(packager_mod, "calibrate_qwen4_mixed_bit", _fake_cal)
        out_cal = tmp_path / "out_nested_cal"
        rep_cal = pack_mixed_bit_checkpoint(
            src_dir,
            out_cal,
            target_avg_bits=3.25,
            run_calibration=True,
            force_full_layers=[],
            device="cpu",
            lock_path=lock_nested,
            min_free_mem_gib=4.0,
            free_mem_reader=lambda: 20.0,
        )
        assert cal_seen_busy == [True]
        assert rep_cal.calibration_source == "nested_cal_verified"
        assert rep_cal.lock_telemetry is not None and rep_cal.lock_telemetry["finalized"] is True
        _assert_unlocked(lock_nested)
    finally:
        mx.set_default_device(prev_dev)


def test_qwen4_packager_mlx_free_import_and_bool_min_free_mem_gib_rejection_cpu(tmp_path: Path) -> None:
    """Verify `fast_qwen4.packager` imports 100% MLX-free and all entrypoints reject bool `min_free_mem_gib`."""
    import subprocess
    import sys

    pkg_root = Path(__file__).resolve().parents[1] / "src"
    shared_root = Path(__file__).resolve().parents[2] / "fast-shared" / "src"
    env = dict(os.environ)
    pp = f"{pkg_root}:{shared_root}"
    env["PYTHONPATH"] = f"{pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pp

    # 1. Subprocess with mlx blocked: import fast_qwen4.packager AND pre-load UMA abort succeed with zero MLX!
    src_stub = tmp_path / "src_stub"
    src_stub.mkdir()
    (src_stub / "config.json").write_text('{"model_type": "qwen3_5_moe"}\n', encoding="utf-8")
    code = (
        "import pathlib, sys\n"
        "for m in ('mlx', 'mlx.core', 'mlx.nn'):\n"
        "    sys.modules[m] = None\n"
        "import fast_qwen4.packager as p\n"
        "from fast_shared.bench import InsufficientUmaHeadroomError\n"
        "src = pathlib.Path(sys.argv[1])\n"
        "dst = pathlib.Path(sys.argv[2])\n"
        "for fn in (\n"
        "    lambda: p.pack_mixed_bit_checkpoint(src, dst, min_free_mem_gib=16.0, free_mem_reader=lambda: 2.0),\n"
        "    lambda: p.compute_expert_distortion_from_shards(src, min_free_mem_gib=16.0, free_mem_reader=lambda: 2.0),\n"
        "    lambda: p.calibrate_qwen4_mixed_bit(src, min_free_mem_gib=16.0, free_mem_reader=lambda: 2.0),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except InsufficientUmaHeadroomError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('Expected InsufficientUmaHeadroomError')\n"
        "assert 'mlx' not in sys.modules or sys.modules['mlx'] is None\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code, str(src_stub), str(tmp_path / "out_never")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"

    # 2. Python bool min_free_mem_gib (True/False) rejected with ValueError before creating lock file
    bad_lock = tmp_path / "never_bool.lock"
    for bool_val in (True, False):
        with pytest.raises(ValueError, match="bool"):
            pack_mixed_bit_checkpoint(
                src_stub,
                tmp_path / "out_bool",
                lock_path=bad_lock,
                min_free_mem_gib=bool_val,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="bool"):
            compute_expert_distortion_from_shards(
                src_stub,
                lock_path=bad_lock,
                min_free_mem_gib=bool_val,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="bool"):
            calibrate_qwen4_mixed_bit(
                src_stub,
                lock_path=bad_lock,
                min_free_mem_gib=bool_val,  # type: ignore[arg-type]
            )
    assert not bad_lock.exists()
