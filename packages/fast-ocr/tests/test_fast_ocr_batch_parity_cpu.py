"""Pure-CPU tests for B=8 vs B=1 OCR batch parity bisection helpers and vertical table-split detection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import fast_ocr


def _load_bisect_module():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "bisect_b8_vs_b1_ocr_m5.py"
    spec = importlib.util.spec_from_file_location("bisect_b8_vs_b1_ocr_m5", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bisect_b8_vs_b1_ocr_m5"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_summarize_html_tables_detects_vertical_split_vs_unified_ledger_cpu() -> None:
    assert Path(fast_ocr.__file__).is_file()
    mod = _load_bisect_module()

    unified_html = (
        "<table>"
        "<thead><tr><th>Date</th><th>Code</th><th>Voucher</th><th>Payee</th><th>Description</th><th>Amount</th></tr></thead>"
        "<tbody>"
        "<tr><td>01/15/08</td><td>AP</td><td>000101</td><td>ACME CORP</td><td>SUPPLIES</td><td>125.00</td></tr>"
        "<tr><td>01/16/08</td><td>AP</td><td>000102</td><td>BETA LLC</td><td>SERVICES</td><td>275.50</td></tr>"
        "<tr><td>01/17/08</td><td>AP</td><td>000103</td><td>GAMMA INC</td><td>TRAVEL</td><td>99.50</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td>SUBTOTAL</td><td>500.00</td></tr>"
        "</tbody></table>"
    )
    uni = mod.summarize_html_tables(unified_html)
    assert uni["table_count"] == 1
    assert uni["html_table_count"] == 1
    assert uni["has_vertical_split"] is False
    assert uni["qa_ok"] is True
    assert uni["subtotals_verified"] == 1

    split_html = (
        "<table>"
        "<thead><tr><th>Date</th><th>Code</th><th>Voucher</th><th>Payee</th></tr></thead>"
        "<tbody>"
        "<tr><td>01/15/08</td><td>AP</td><td>000101</td><td>ACME CORP</td></tr>"
        "<tr><td>01/16/08</td><td>AP</td><td>000102</td><td>BETA LLC</td></tr>"
        "<tr><td>01/17/08</td><td>AP</td><td>000103</td><td>GAMMA INC</td></tr>"
        "</tbody></table>\n\n"
        "<table>"
        "<tbody>"
        "<tr><td>SUPPLIES</td><td>125.00</td></tr>"
        "<tr><td>SERVICES</td><td>275.50</td></tr>"
        "<tr><td>TRAVEL</td><td>99.50</td></tr>"
        "</tbody></table>"
    )
    spl = mod.summarize_html_tables(split_html)
    assert spl["table_count"] == 2
    assert spl["html_table_count"] == 2
    assert spl["narrow_money_fragments"] == 1
    assert spl["has_vertical_split"] is True


def test_compare_token_traces_exact_and_first_divergence_cpu() -> None:
    mod = _load_bisect_module()
    vocab = {10: "<table>", 11: "<tr>", 12: "<td>", 13: "</table>", 14: "</td>"}
    decode_fn = lambda ids: "".join(vocab.get(int(t), f"<{t}>") for t in ids)

    same = mod.compare_token_traces([10, 11, 12], [10, 11, 12], decode_fn=decode_fn)
    assert same["exact_match"] is True
    assert same["first_divergent_index"] is None
    assert same["common_prefix_len"] == 3

    diff = mod.compare_token_traces([10, 11, 12, 14], [10, 11, 13, 10], decode_fn=decode_fn, context_window=2)
    assert diff["exact_match"] is False
    assert diff["first_divergent_index"] == 2
    assert diff["common_prefix_len"] == 2
    assert diff["ref_token"] == 12
    assert diff["cand_token"] == 13
    assert diff["prefix_tail"] == "<table><tr>"
    assert diff["ref_snippet"] == "<td></td>"
    assert diff["cand_snippet"] == "</table><table>"

    trunc = mod.compare_token_traces([10, 11], [10, 11, 12], decode_fn=decode_fn)
    assert trunc["exact_match"] is False
    assert trunc["first_divergent_index"] == 2
    assert trunc["ref_token"] is None
    assert trunc["cand_token"] == 12


def test_select_batch_images_and_dry_run_cli_cpu(tmp_path: Path) -> None:
    mod = _load_bisect_module()
    for name in ("a_target.png", "b_sib.png", "c_sib.png", "d_sib.png"):
        (tmp_path / name).write_bytes(b"png-stub")
    (tmp_path / "ignore.txt").write_text("not an image", encoding="utf-8")

    selected = mod.select_batch_images(tmp_path / "a_target.png", tmp_path, batch_size=6, target_slot=2)
    assert len(selected) == 6
    assert selected[2].name == "a_target.png"
    assert all(p.suffix == ".png" for p in selected)
    assert selected[0].name == "b_sib.png"
    assert selected[1].name == "c_sib.png"

    out_json = tmp_path / "dry.json"
    rc = mod.main(
        [
            "--target-image",
            str(tmp_path / "a_target.png"),
            "--batch-dir",
            str(tmp_path),
            "--batch-size",
            "8",
            "--out-json",
            str(out_json),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["dry_run"] is True
    assert doc["target_image"] == "a_target.png"
    assert len(doc["batch_files"]) == 8
    assert doc["ocr_kwargs"]["table_mode"] == "html"
    assert doc["ocr_kwargs"]["deskew"] == "auto"
    assert doc["ocr_kwargs"]["latin_only"] is True


def test_single_frame_vision_proxy_splits_batched_grids_cpu() -> None:
    import numpy as np

    mod = _load_bisect_module()

    class _FakeVision:
        spatial_merge_size = 2

        def __init__(self) -> None:
            self.seen_grids: list[list[tuple[int, int, int]]] = []

        def __call__(self, pixel_values: np.ndarray, grid_thw: list[tuple[int, int, int]]) -> np.ndarray:
            self.seen_grids.append(list(grid_thw))
            return pixel_values[:, :2] + float(len(self.seen_grids))

    fake = _FakeVision()
    proxy = mod._SingleFrameVisionProxy(fake)
    assert proxy.spatial_merge_size == 2

    grids = [(1, 2, 2), (1, 2, 2), (1, 2, 4)]
    total_patches = sum(t * h * w for t, h, w in grids)
    px = np.arange(total_patches * 3, dtype=np.float32).reshape(total_patches, 3)

    out = proxy(px, grids)
    assert fake.seen_grids == [[(1, 2, 2)], [(1, 2, 2)], [(1, 2, 4)]]
    assert proxy.single_frame_calls == 3
    assert out.shape == (total_patches, 2)
    assert np.allclose(out[:4], px[:4, :2] + 1.0)
    assert np.allclose(out[4:8], px[4:8, :2] + 2.0)
    assert np.allclose(out[8:], px[8:, :2] + 3.0)
