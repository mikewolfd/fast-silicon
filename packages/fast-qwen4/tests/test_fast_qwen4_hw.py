"""M4 Pro checkpoint gate, with one MLX process at a time."""

import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.gpu_ane


@pytest.fixture(scope="module")
def receipt():
    from fast_qwen4.paths import resolve_paths

    try:
        directory = resolve_paths().resolve_model_dir()
    except FileNotFoundError:
        pytest.skip("Qwen4 checkpoint is not cached")

    script = Path(__file__).resolve().parents[3] / "scripts" / "bench_qwen4_hw_gate.py"
    spec = importlib.util.spec_from_file_location("bench_qwen4_hw_gate", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_gate(directory, pairs=1, tokens=128)


def test_qwen4_omlx_parity(receipt):
    if receipt["parity"] is None:
        pytest.skip("No oMLX or mlx_vlm reference runtime")
    assert receipt["acceptance"]["parity"], receipt["parity"]


def test_qwen4_memory(receipt):
    assert receipt["acceptance"]["memory"], receipt["trials"]


def test_qwen4_speed(receipt):
    assert receipt["acceptance"]["speed"], (receipt["trials"], receipt["pairs"])


def test_qwen4_chat_reasoning_and_fast_path(receipt):
    assert receipt["acceptance"]["self_checks"], (receipt["chat"], receipt["trials"])
