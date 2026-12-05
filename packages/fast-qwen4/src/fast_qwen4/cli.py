"""Inspect the checkpoint paths used by fast-qwen4."""

import argparse
import json
from collections.abc import Sequence

from .paths import resolve_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", help="Local checkpoint directory, preset, or Hugging Face repo"
    )
    parser.add_argument(
        "--ple-path", help="Optional row-packed PLE file, shard, or shard directory"
    )
    parser.add_argument(
        "--download", action="store_true", help="Allow a Hugging Face download"
    )
    args = parser.parse_args(argv)
    paths = resolve_paths()
    try:
        ple = paths.resolve_ple_path(args.ple_path)
        model = paths.resolve_model_dir(args.model, local_files_only=not args.download)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {"model_dir": str(model), "ple_path": str(ple) if ple is not None else None}
        )
    )
    return 0
