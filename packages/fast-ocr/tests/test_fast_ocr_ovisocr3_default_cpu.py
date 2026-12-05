"""Pure-CPU unit tests for OCR-7: OvisOCR3-8bit default staging, SHA-256 verification, CLI presets, and setup_all."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import ModuleType

from PIL import Image
import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from fast_ocr import (
    DEFAULT_OVIS_REPO,
    OVIS3_CONVERSION_RECIPE,
    OVIS3_LOCAL_DIRNAME,
    OVIS3_MANIFEST_FILENAME,
    OVIS3_MODEL_DIR_ENV,
    OVIS3_SOURCE_REPO,
    inspect_ocr_model_dir,
    resolve_ocr_model_dir,
    resolve_ovis3_local_dir,
    resolve_paths,
    verify_model_sha256_manifest,
    write_model_sha256_manifest,
)
from fast_ocr.cli import main as cli_main
from fast_ocr.types import OCRResult

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SETUP_ALL_PATH = _REPO_ROOT / "scripts" / "setup_all.py"


def _build_minimal_tokenizer_json() -> str:
    vocab: dict[str, int] = {"<|endoftext|>": 0}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    bt = Tokenizer(BPE(vocab=vocab, merges=[]))
    bt.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bt.decoder = ByteLevelDecoder(add_prefix_space=False)
    return bt.to_str()


def _make_model_dir(root: Path, *, payload: bytes = b"weights-v1", with_manifest: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_5",
        "quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text(_build_minimal_tokenizer_json(), encoding="utf-8")
    (root / "model.safetensors").write_bytes(payload)
    if with_manifest:
        write_model_sha256_manifest(root)
    return root


def _load_setup_all() -> ModuleType:
    spec = importlib.util.spec_from_file_location("test_setup_all_ocr7_mod", _SETUP_ALL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["test_setup_all_ocr7_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_paths_and_ovis3_precedence_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    hub_root = fake_home / ".cache" / "huggingface" / "hub"
    ovis2_snap = _make_model_dir(
        hub_root / ("models--" + DEFAULT_OVIS_REPO.replace("/", "--")) / "snapshots" / "rev2",
        payload=b"ovis2-weights",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_root))
    for var in ("FAST_OCR_MODEL_DIR", "FAST_OCR_GFM_MODEL_DIR", "FAST_OCR_PREFER_GFM", OVIS3_MODEL_DIR_ENV):
        monkeypatch.delenv(var, raising=False)

    # Uncached OvisOCR3: active default falls back to OvisOCR2; explicit ovisocr3 fails with setup hint.
    p_fallback = resolve_paths()
    assert p_fallback.active_default_preset == "ovisocr2"
    assert p_fallback.ovis3_staged_dir is None
    assert p_fallback.resolve_model_dir(local_files_only=True) == ovis2_snap.resolve()
    with pytest.raises(FileNotFoundError, match="setup_all.py --packages ocr --ocr-model ovisocr3"):
        resolve_ocr_model_dir("ovisocr3", local_files_only=True)

    # Staged OvisOCR3 becomes active default; explicit ovisocr2 stays pinned to OvisOCR2.
    ovis3_dir = _make_model_dir(
        fake_home / ".cache" / "fast-silicon" / OVIS3_LOCAL_DIRNAME,
        payload=b"ovis3-weights",
        with_manifest=True,
    )
    p_staged = resolve_paths()
    assert p_staged.active_default_preset == "ovisocr3"
    assert p_staged.ovis3_staged_dir == ovis3_dir.resolve()
    assert p_staged.resolve_model_dir(local_files_only=True) == ovis3_dir.resolve()
    assert resolve_ocr_model_dir("ovis", local_files_only=True) == ovis3_dir.resolve()
    assert resolve_ocr_model_dir("ovisocr3", local_files_only=True, verify_sha256=True) == ovis3_dir.resolve()
    assert resolve_ocr_model_dir("ovis3", local_files_only=True) == ovis3_dir.resolve()
    assert resolve_ocr_model_dir("ovisocr2", local_files_only=True) == ovis2_snap.resolve()
    assert resolve_ocr_model_dir("ovis2", local_files_only=True) == ovis2_snap.resolve()

    # Env override takes priority over default cache dir; incomplete env path fails loudly.
    custom_ovis3 = _make_model_dir(tmp_path / "env_ovis3", payload=b"ovis3-custom", with_manifest=True)
    monkeypatch.setenv(OVIS3_MODEL_DIR_ENV, str(custom_ovis3))
    assert resolve_paths().ovis3_staged_dir == custom_ovis3.resolve()
    assert resolve_ocr_model_dir("ovisocr3", local_files_only=True, verify_sha256=True) == custom_ovis3.resolve()
    monkeypatch.setenv(OVIS3_MODEL_DIR_ENV, str(tmp_path / "nonexistent_ovis3"))
    with pytest.raises(FileNotFoundError):
        resolve_ovis3_local_dir()
    monkeypatch.delenv(OVIS3_MODEL_DIR_ENV, raising=False)

    # FAST_OCR_PREFER_GFM=1 with staged v7final still wins on default preset.
    gfm_dir = _make_model_dir(tmp_path / "ovisocr2_merged_gfm_v7final_8bit", payload=b"gfm-weights")
    monkeypatch.setenv("FAST_OCR_GFM_MODEL_DIR", str(gfm_dir))
    monkeypatch.setenv("FAST_OCR_PREFER_GFM", "1")
    assert resolve_paths().active_default_preset == "v7final"
    assert resolve_ocr_model_dir(local_files_only=True) == gfm_dir.resolve()


def test_sha256_manifest_write_verify_and_tamper_detection_cpu(tmp_path: Path) -> None:
    model_dir = _make_model_dir(tmp_path / OVIS3_LOCAL_DIRNAME, payload=b"good-safetensors")

    # Without manifest: non-strict succeeds unverified; strict fails.
    pre_loose = verify_model_sha256_manifest(model_dir, require_manifest=False)
    assert pre_loose["ok"] is True
    assert pre_loose["manifest_present"] is False
    assert pre_loose["verified"] is False
    pre_strict = verify_model_sha256_manifest(model_dir, require_manifest=True)
    assert pre_strict["ok"] is False
    assert OVIS3_MANIFEST_FILENAME in pre_strict["missing"]

    # Write manifest atomically and verify cleanly.
    manifest_path = write_model_sha256_manifest(model_dir)
    assert manifest_path == model_dir / OVIS3_MANIFEST_FILENAME
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 1
    assert doc["source_repo"] == OVIS3_SOURCE_REPO
    assert doc["recipe"] == OVIS3_CONVERSION_RECIPE
    assert set(doc["files"]) == {"config.json", "model.safetensors", "tokenizer.json"}

    post = verify_model_sha256_manifest(model_dir, require_manifest=True)
    assert post["ok"] is True
    assert post["verified"] is True
    assert post["checked_files"] == 3
    assert post["mismatches"] == []

    info = inspect_ocr_model_dir(model_dir, requested="ovisocr3", require_manifest=True)
    assert info["resolved_preset"] == "ovisocr3-8bit"
    assert info["model_type"] == "qwen3_5"
    assert info["quantization"] == {"bits": 8, "group_size": 64, "mode": "affine"}
    assert info["sha256"]["verified"] is True

    # Tamper with weights: verification must fail loudly.
    (model_dir / "model.safetensors").write_bytes(b"corrupted-safetensors")
    bad = verify_model_sha256_manifest(model_dir, require_manifest=False)
    assert bad["ok"] is False
    assert bad["verified"] is False
    assert len(bad["mismatches"]) == 1
    assert bad["mismatches"][0]["file"] == "model.safetensors"

    # Path traversal entries inside manifest are rejected.
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "files": {"../escape.bin": "0" * 64}}),
        encoding="utf-8",
    )
    trav = verify_model_sha256_manifest(model_dir, require_manifest=True)
    assert trav["ok"] is False
    assert trav["mismatches"][0]["actual"] == "<invalid-path>"


def test_cli_ocr_model_presets_and_verify_json_cpu(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from huggingface_hub import constants

    fake_home = tmp_path / "home"
    hub_root = fake_home / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_root))
    # The Hub SDK captures the environment at import time. Earlier tests
    # may already have imported it with the host's real cache.
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub_root))
    for var in ("FAST_OCR_MODEL_DIR", "FAST_OCR_GFM_MODEL_DIR", "FAST_OCR_PREFER_GFM", OVIS3_MODEL_DIR_ENV):
        monkeypatch.delenv(var, raising=False)

    # 1. Bare verify with zero staged models still exits 0 cleanly (skipped model check).
    rc_empty = cli_main(["verify", "--json"])
    assert rc_empty == 0
    payload_empty = json.loads(capsys.readouterr().out)
    assert payload_empty["ok"] is True
    ocr_chk_empty = next(c for c in payload_empty["checks"] if c["name"] == "ocr_model")
    assert ocr_chk_empty["ok"] is True and ocr_chk_empty["skipped"] is True

    # 2. Stage both OvisOCR2 (Hub) and OvisOCR3 (local cache with SHA-256 manifest).
    _make_model_dir(
        hub_root / ("models--" + DEFAULT_OVIS_REPO.replace("/", "--")) / "snapshots" / "rev2",
        payload=b"ovis2-weights",
    )
    ovis3_dir = _make_model_dir(
        fake_home / ".cache" / "fast-silicon" / OVIS3_LOCAL_DIRNAME,
        payload=b"ovis3-weights",
        with_manifest=True,
    )

    rc_default = cli_main(["verify", "--json"])
    assert rc_default == 0
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["ok"] is True
    ocr_chk = next(c for c in payload_default["checks"] if c["name"] == "ocr_model")
    assert ocr_chk["resolved_preset"] == "ovisocr3-8bit"
    assert ocr_chk["sha256_verified"] is True
    assert ocr_chk["quantization"] == {"bits": 8, "group_size": 64, "mode": "affine"}
    assert ocr_chk["vocab_size"] > 0

    rc_ovis3 = cli_main(["verify", "--ocr-model", "ovisocr3", "--require-sha256", "--json"])
    assert rc_ovis3 == 0
    payload_ovis3 = json.loads(capsys.readouterr().out)
    tok_chk3 = next(c for c in payload_ovis3["checks"] if c["name"] == "model_tokenizer")
    assert tok_chk3["ok"] is True
    assert tok_chk3["resolved_preset"] == "ovisocr3-8bit"
    assert tok_chk3["sha256_verified"] is True

    rc_ovis2 = cli_main(["verify", "--ocr-model", "ovisocr2", "--json"])
    assert rc_ovis2 == 0
    payload_ovis2 = json.loads(capsys.readouterr().out)
    tok_chk2 = next(c for c in payload_ovis2["checks"] if c["name"] == "model_tokenizer")
    assert tok_chk2["ok"] is True
    assert tok_chk2["resolved_preset"] == "ovisocr2-8bit"

    # --require-sha256 fails on unmanifested OvisOCR2 snapshot
    rc_ovis2_strict = cli_main(["verify", "--ocr-model", "ovisocr2", "--require-sha256", "--json"])
    assert rc_ovis2_strict == 1
    capsys.readouterr()

    # Tampering staged OvisOCR3 causes verify --json to fail loudly.
    (ovis3_dir / "model.safetensors").write_bytes(b"tampered")
    rc_tampered = cli_main(["verify", "--ocr-model", "ovisocr3", "--json"])
    assert rc_tampered == 1
    payload_tampered = json.loads(capsys.readouterr().out)
    assert payload_tampered["ok"] is False
    tok_bad = next(c for c in payload_tampered["checks"] if c["name"] == "model_tokenizer")
    assert tok_bad["ok"] is False and len(tok_bad["sha256_mismatches"]) == 1

    # 3. `fast-ocr run --ocr-model ...` forwards model_path and rejects conflicting --model/--ocr-model.
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_path)
    seen_models: list[object] = []

    class SpyFastOCR:
        def __init__(self, **kwargs: object) -> None:
            seen_models.append(kwargs.get("model_path"))

        def __enter__(self) -> SpyFastOCR:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def ocr_images(self, sources: list[Path], **_kw: object) -> list[OCRResult]:
            return [OCRResult(text="ok", raw_text="ok", backend_used="ovis:stub", page_index=0) for _ in sources]

    monkeypatch.setattr("fast_ocr.cli.FastOCR", SpyFastOCR)
    assert cli_main(["run", str(img_path), "--ocr-model", "ovisocr3", "--json"]) == 0
    capsys.readouterr()
    assert cli_main(["run", str(img_path), "--ocr-model", "ovisocr2", "--json"]) == 0
    capsys.readouterr()
    assert seen_models == ["ovisocr3", "ovisocr2"]

    with pytest.raises(SystemExit) as exc:
        cli_main(["run", str(img_path), "--model", "ovisocr2", "--ocr-model", "ovisocr3"])
    assert exc.value.code == 2


def test_cli_verify_zero_mlx_subprocess_isolation_cpu(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    _make_model_dir(
        fake_home / ".cache" / "fast-silicon" / OVIS3_LOCAL_DIRNAME,
        payload=b"ovis3-subprocess-weights",
        with_manifest=True,
    )
    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["HF_HUB_CACHE"] = str(fake_home / ".cache" / "huggingface" / "hub")
    for var in ("FAST_OCR_MODEL_DIR", "FAST_OCR_GFM_MODEL_DIR", "FAST_OCR_PREFER_GFM", OVIS3_MODEL_DIR_ENV):
        env.pop(var, None)
    ocr_src = str(_REPO_ROOT / "packages" / "fast-ocr" / "src")
    shared_src = str(_REPO_ROOT / "packages" / "fast-shared" / "src")
    env["PYTHONPATH"] = os.pathsep.join([ocr_src, shared_src, env.get("PYTHONPATH", "")]).strip(os.pathsep)

    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from fast_ocr.cli import main\n"
        "for argv in (['verify', '--json'], ['verify', '--ocr-model', 'ovisocr3', '--require-sha256', '--json']):\n"
        "    buf = io.StringIO()\n"
        "    with redirect_stdout(buf):\n"
        "        rc = main(argv)\n"
        "    assert rc == 0, (argv, rc, buf.getvalue())\n"
        "    doc = json.loads(buf.getvalue())\n"
        "    assert doc['ok'] is True, doc\n"
        "forbidden = [m for m in ('mlx', 'mlx.core', 'fast_ocr.ovis_engine', 'fast_qwen3') if m in sys.modules]\n"
        "assert not forbidden, f'unexpected MLX/VLM imports: {forbidden}'\n"
        "print('ZERO_MLX_VERIFY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_MLX_VERIFY_OK" in proc.stdout


def test_setup_all_ocr_model_planning_and_local_staging_cpu(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_setup_all()
    ocr_home = tmp_path / "fast-ocr"

    # 1. Auto mode with staged + SHA-256-verified OvisOCR3 is READY with zero OvisOCR2 download.
    staged_dir = _make_model_dir(tmp_path / "staged_ovis3", payload=b"ovis3-staged", with_manifest=True)
    plan_ready = mod._plan_ocr(
        ocr_home,
        force=False,
        hf_checker=lambda _r: False,
        ocr_model="auto",
        ovis3_checker=lambda: (staged_dir, True, True),
    )
    assert plan_ready.has_pending is False
    assert plan_ready.hf_repos == (OVIS3_SOURCE_REPO,)

    # 2. Staged without manifest plans a zero-download verify_only manifest stamp step.
    plan_stamp = mod._plan_ocr(
        ocr_home,
        force=False,
        hf_checker=lambda _r: False,
        ocr_model="auto",
        ovis3_checker=lambda: (staged_dir, False, False),
    )
    assert plan_stamp.has_pending is True
    assert len(plan_stamp.actions) == 1
    assert plan_stamp.actions[0].kind == "ovis3_stage"
    assert plan_stamp.actions[0].verify_only is True

    # 3. Explicit --ocr-model ovisocr3 when uncached plans upstream HF snapshot + local 8-bit conversion.
    plan_ovis3 = mod._plan_ocr(
        ocr_home,
        force=False,
        hf_checker=lambda _r: False,
        ocr_model="ovisocr3",
        ovis3_checker=lambda: (None, False, False),
    )
    assert plan_ovis3.has_pending is True
    assert [a.kind for a in plan_ovis3.actions] == ["hf_snapshot", "ovis3_stage"]
    assert plan_ovis3.actions[0].repo_id == OVIS3_SOURCE_REPO
    assert plan_ovis3.actions[1].verify_only is False

    # 4. Explicit --ocr-model ovisocr2 pins OvisOCR2-8bit even when OvisOCR3 is staged.
    plan_ovis2 = mod._plan_ocr(
        ocr_home,
        force=False,
        hf_checker=lambda r: r == DEFAULT_OVIS_REPO,
        ocr_model="ovisocr2",
        ovis3_checker=lambda: (staged_dir, True, True),
    )
    assert plan_ovis2.has_pending is False
    assert plan_ovis2.hf_repos == (DEFAULT_OVIS_REPO,)

    # 5. CLI dry-run JSON exposes ocr_model cleanly.
    fake_home = tmp_path / "cli_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv(OVIS3_MODEL_DIR_ENV, raising=False)
    rc = mod.main(
        [
            "--dry-run",
            "--json",
            "--skip-native",
            "--packages",
            "ocr",
            "--ocr-model",
            "ovisocr3",
        ]
    )
    assert rc == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["ocr_model"] == "ovisocr3"
    assert dry_payload["plans"][0]["hf_repos"] == [OVIS3_SOURCE_REPO]

    # 6. stage_ovisocr3_8bit copies read-only Hub snapshot to writable dir, converts, writes & verifies SHA-256.
    src_snap = _make_model_dir(tmp_path / "hf_src_ovis3", payload=b"bf16-source")
    ro_tok = src_snap / "tokenizer.json"
    ro_tok.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    seen_writable: dict[str, bool] = {}

    def _fake_converter(writable_src: Path, out_dir: Path) -> None:
        tok_copy = writable_src / "tokenizer.json"
        seen_writable["tokenizer_writable"] = bool(tok_copy.stat().st_mode & stat.S_IWUSR)
        _make_model_dir(out_dir, payload=b"converted-8bit-weights", with_manifest=False)

    dst = tmp_path / "cache" / OVIS3_LOCAL_DIRNAME
    try:
        res1 = mod.stage_ovisocr3_8bit(
            dst,
            snapshot_downloader=lambda **_kw: src_snap,
            converter=_fake_converter,
        )
    finally:
        ro_tok.chmod(stat.S_IRUSR | stat.S_IWUSR)

    assert seen_writable.get("tokenizer_writable") is True
    assert res1["status"] == "converted_and_verified"
    assert res1["sha256"]["verified"] is True
    assert (dst / OVIS3_MANIFEST_FILENAME).is_file()

    # Re-running is idempotent and verified.
    res2 = mod.stage_ovisocr3_8bit(dst, verify_only=True)
    assert res2["status"] == "verified"

    # Removing manifest and running verify_only stamps & verifies cleanly.
    (dst / OVIS3_MANIFEST_FILENAME).unlink()
    res3 = mod.stage_ovisocr3_8bit(dst, verify_only=True)
    assert res3["status"] == "manifest_stamped_and_verified"
    assert res3["sha256"]["verified"] is True

    # Tampering weights causes stage_ovisocr3_8bit to raise RuntimeError.
    (dst / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 verification failed"):
        mod.stage_ovisocr3_8bit(dst, verify_only=True)


def test_resolve_x4v_precedence_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_ocr import (
        OVIS3_X4V_LOCAL_DIRNAME,
        OVIS3_X4V_MODEL_DIR_ENV,
        SCRIPT_HEAD_LEAD_FILENAME,
        resolve_ovis3_x4v_local_dir,
    )

    fake_home = tmp_path / "home"
    hub_root = fake_home / ".cache" / "huggingface" / "hub"
    _make_model_dir(
        hub_root / ("models--" + DEFAULT_OVIS_REPO.replace("/", "--")) / "snapshots" / "rev2",
        payload=b"ovis2-weights",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_root))
    for var in ("FAST_OCR_MODEL_DIR", "FAST_OCR_GFM_MODEL_DIR", "FAST_OCR_PREFER_GFM", OVIS3_MODEL_DIR_ENV, OVIS3_X4V_MODEL_DIR_ENV):
        monkeypatch.delenv(var, raising=False)

    ovis3_dir = _make_model_dir(
        fake_home / ".cache" / "fast-silicon" / OVIS3_LOCAL_DIRNAME,
        payload=b"ovis3-weights",
        with_manifest=True,
    )

    # No x4v staging: the explicit preset fails with the convert hint; defaults keep the 8-bit dir.
    with pytest.raises(FileNotFoundError, match="convert_x4v"):
        resolve_ocr_model_dir("ovisocr3-x4v", local_files_only=True)
    assert resolve_ovis3_x4v_local_dir() is None
    assert resolve_ocr_model_dir("", local_files_only=True) == ovis3_dir.resolve()
    assert resolve_paths().active_default_preset == "ovisocr3"

    # Staged x4v outranks the 8-bit dir for the default and ovisocr3 presets (fs-yqqk promotion).
    x4v_dir = _make_model_dir(
        fake_home / ".cache" / "fast-silicon" / OVIS3_X4V_LOCAL_DIRNAME,
        payload=b"x4v-weights",
    )
    (x4v_dir / SCRIPT_HEAD_LEAD_FILENAME).write_bytes(b"lead-sidecar")
    write_model_sha256_manifest(x4v_dir)
    assert resolve_ovis3_x4v_local_dir() == x4v_dir.resolve()
    for preset in ("", "ovis", "ovisocr3", "ovis3", "ovisocr3-x4v", "x4v"):
        assert resolve_ocr_model_dir(preset, local_files_only=True) == x4v_dir.resolve(), preset
    p = resolve_paths()
    assert p.active_default_preset == "ovisocr3-x4v"
    assert p.ovis3_x4v_staged_dir == x4v_dir.resolve()
    assert p.ovis3_staged_dir == ovis3_dir.resolve()
    assert inspect_ocr_model_dir(x4v_dir)["resolved_preset"] == "ovisocr3-x4v"
    assert inspect_ocr_model_dir(ovis3_dir, requested="ovisocr3")["resolved_preset"] == "ovisocr3-8bit"

    # A staged x4v dir without its lead sidecar is broken staging and fails loudly.
    (x4v_dir / SCRIPT_HEAD_LEAD_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match=SCRIPT_HEAD_LEAD_FILENAME):
        resolve_ovis3_x4v_local_dir()
