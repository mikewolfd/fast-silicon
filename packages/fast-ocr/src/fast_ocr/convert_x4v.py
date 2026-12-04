"""Stage the x4v mixed-precision OvisOCR3 conversion (fs-yqqk, promoted 2026-12-04).

Rewrites a staged uniform 8-bit OvisOCR3 checkpoint into `$HOME/.cache/fast-silicon/ovisocr3_x4v`:
interior MLPs (layers 1..N-2) W4-g64 and the tied embed/head W6-g64, both quantized from the BF16
`ATH-MaaS/OvisOCR3` source so the staged tensors are bit-identical to the promoted probe arms, plus a
sidecar W4-g64 copy of the leading Latin head-slice rows pinned to the engine's permutation by SHA-256.
GDN/attention projections, layers 0 and N-1, and the BF16 vision tower keep the 8-bit recipe's tensors.

Run on a machine holding both inputs: `python -m fast_ocr.convert_x4v`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import mlx.core as mx
import numpy as np

from fast_qwen3.model import Qwen3Config
from fast_qwen3.tokenizer import FastQwen3Tokenizer

from .ovis_engine import compute_latin_leading_permutation, script_head_perm_sha256
from .paths import (
    OVIS3_MANIFEST_FILENAME,
    OVIS3_SOURCE_REPO,
    OVIS3_X4V_CONVERSION_RECIPE,
    OVIS3_X4V_LOCAL_DIRNAME,
    SCRIPT_HEAD_LEAD_FILENAME,
    resolve_ovis3_local_dir,
    write_model_sha256_manifest,
)

_GROUP_SIZE = 64
_MLP_BITS = 4
_EMBED_BITS = 6
_LEAD_BITS = 4
_MLP_PROJS = ("gate_proj", "up_proj", "down_proj")


def _load_bf16_source_tensors(bf16_dir: Path, *, num_layers: int) -> dict[str, mx.array]:
    """Load only the BF16 MLP (layers 1..N-2) and embed tensors, keyed without VLM prefixes."""
    wanted_stems = {f"layers.{i}.mlp.{p}.weight" for i in range(1, num_layers - 1) for p in _MLP_PROJS}
    wanted_stems.add("embed_tokens.weight")
    out: dict[str, mx.array] = {}
    for sp in sorted(bf16_dir.glob("*.safetensors")):
        loaded: dict[str, mx.array] = mx.load(str(sp))  # type: ignore[assignment]
        for rk, t in loaded.items():
            nk = rk.split("language_model.")[-1]
            nk = nk.removeprefix("model.")
            if nk in wanted_stems:
                out[nk] = t
        del loaded
        mx.clear_cache()
    missing = wanted_stems - out.keys()
    if missing:
        raise FileNotFoundError(f"BF16 source at {bf16_dir} is missing {len(missing)} tensors, e.g. {sorted(missing)[:3]}")
    return out


def _find_key(tensors: dict[str, mx.array], suffix: str) -> str:
    hits = [k for k in tensors if k.endswith(suffix)]
    if len(hits) != 1:
        raise KeyError(f"Expected exactly one checkpoint key ending with {suffix!r}, found {hits[:4]}")
    return hits[0]


def _replace_quantized_triple(
    tensors: dict[str, mx.array],
    suffix_stem: str,
    bf16_w: mx.array,
    *,
    bits: int,
) -> None:
    wq, sc, bi = mx.quantize(bf16_w.astype(mx.bfloat16), group_size=_GROUP_SIZE, bits=bits)
    tensors[_find_key(tensors, suffix_stem + ".weight")] = wq
    tensors[_find_key(tensors, suffix_stem + ".scales")] = sc
    tensors[_find_key(tensors, suffix_stem + ".biases")] = bi


def _engine_special_ids(raw_cfg: dict[str, Any]) -> tuple[int, ...]:
    return (
        int(raw_cfg.get("image_token_id", 248056)),
        int(raw_cfg.get("vision_start_token_id", 248053)),
        int(raw_cfg.get("vision_end_token_id", 248054)),
        int(raw_cfg.get("video_token_id", 248057)),
    )


def convert_ovis3_to_x4v(
    src_dir: Path | str | None = None,
    out_dir: Path | str | None = None,
    bf16_dir: Path | str | None = None,
    *,
    force: bool = False,
) -> Path:
    """Build the x4v staged dir from the staged 8-bit dir and the BF16 source snapshot; returns the final path."""
    src = Path(src_dir).expanduser().resolve() if src_dir else resolve_ovis3_local_dir()
    if src is None or not src.is_dir():
        raise FileNotFoundError(
            "OvisOCR3 8-bit is not staged; run `python scripts/setup_all.py --packages ocr --ocr-model ovisocr3` first."
        )
    if bf16_dir:
        bf16 = Path(bf16_dir).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        try:
            bf16 = Path(snapshot_download(OVIS3_SOURCE_REPO, local_files_only=True))
        except Exception as exc:
            raise FileNotFoundError(
                f"BF16 source snapshot {OVIS3_SOURCE_REPO} not in the local Hub cache; download it first "
                f"or pass --bf16-dir."
            ) from exc
    out = Path(out_dir).expanduser().resolve() if out_dir else Path.home() / ".cache" / "fast-silicon" / OVIS3_X4V_LOCAL_DIRNAME
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} already exists; pass --force to rebuild it.")
        shutil.rmtree(out)

    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3Config.from_dict(raw_cfg)
    n_layers = int(cfg.num_hidden_layers)
    vocab_size = int(cfg.vocab_size)

    tokenizer = FastQwen3Tokenizer(src, full_vocab_size=vocab_size)
    lead = compute_latin_leading_permutation(tokenizer, vocab_size, _engine_special_ids(raw_cfg))
    if lead is None:
        raise RuntimeError("Latin leading permutation is not applicable to this checkpoint; nothing to stage.")
    perm_to_old, k_latin = lead

    bf16_tensors = _load_bf16_source_tensors(bf16, num_layers=n_layers)

    shards = sorted(src.glob("*.safetensors"))
    if len(shards) != 1:
        raise RuntimeError(f"Expected one staged safetensors shard in {src}, found {len(shards)}")
    tensors: dict[str, mx.array] = mx.load(str(shards[0]))  # type: ignore[assignment]

    for idx in range(1, n_layers - 1):
        for proj in _MLP_PROJS:
            stem = f"layers.{idx}.mlp.{proj}"
            _replace_quantized_triple(tensors, stem, bf16_tensors[stem + ".weight"], bits=_MLP_BITS)
    embed_bf16 = bf16_tensors["embed_tokens.weight"].astype(mx.bfloat16)
    _replace_quantized_triple(tensors, "embed_tokens", embed_bf16, bits=_EMBED_BITS)

    lead_rows = mx.take(embed_bf16, mx.array(perm_to_old[:k_latin], dtype=mx.int32), axis=0)
    lw, ls, lb = mx.quantize(lead_rows, group_size=_GROUP_SIZE, bits=_LEAD_BITS)
    mx.eval(lw, ls, lb)

    tmp = Path(tempfile.mkdtemp(prefix=f".{OVIS3_X4V_LOCAL_DIRNAME}.", dir=str(out.parent)))
    try:
        for item in src.iterdir():
            if item.name.endswith(".safetensors") or item.name in (OVIS3_MANIFEST_FILENAME, "model.safetensors.index.json"):
                continue
            if item.is_file():
                shutil.copy2(item, tmp / item.name)
        mx.save_safetensors(
            str(tmp / "model.safetensors"),
            tensors,
            metadata={"format": "mlx", "recipe": "ovisocr3-x4v", "ticket": "fs-yqqk"},
        )
        index = {
            "metadata": {"total_size": int(sum(int(v.nbytes) for v in tensors.values()))},
            "weight_map": {k: "model.safetensors" for k in sorted(tensors)},
        }
        (tmp / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        mx.save_safetensors(
            str(tmp / SCRIPT_HEAD_LEAD_FILENAME),
            {"script_head_lead.weight": lw, "script_head_lead.scales": ls, "script_head_lead.biases": lb},
            metadata={
                "k": str(int(k_latin)),
                "bits": str(_LEAD_BITS),
                "group_size": str(_GROUP_SIZE),
                "mode": "affine",
                "perm_sha256": script_head_perm_sha256(perm_to_old),
                "source_repo": OVIS3_SOURCE_REPO,
                "ticket": "fs-yqqk",
            },
        )
        write_model_sha256_manifest(tmp, recipe=OVIS3_X4V_CONVERSION_RECIPE)
        tmp.rename(out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=None, help="Staged 8-bit model dir (default: resolve ovisocr3_8bit)")
    ap.add_argument("--out", default=None, help=f"Output dir (default: ~/.cache/fast-silicon/{OVIS3_X4V_LOCAL_DIRNAME})")
    ap.add_argument("--bf16-dir", default=None, help=f"BF16 {OVIS3_SOURCE_REPO} snapshot dir (default: local Hub cache)")
    ap.add_argument("--force", action="store_true", help="Replace an existing output dir")
    args = ap.parse_args(argv)
    out = convert_ovis3_to_x4v(args.src, args.out, args.bf16_dir, force=args.force)
    print(f"Staged x4v model at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
