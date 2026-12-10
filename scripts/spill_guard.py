#!/usr/bin/env python3
"""CLI entrypoint for ``fast-spill-guard`` (pure-CPU AGX Mach-O spill & const-device guard).

Examples:
    # Strict 0 B / zero const-device violation check across the entire monorepo
    .venv/bin/python scripts/spill_guard.py --strict

    # Shrink-only baseline ratchet enforcement (fails on ANY new/increased spill or const_device bug)
    .venv/bin/python scripts/spill_guard.py --baseline configs/metal_spill_baseline.json

    # Refresh baseline for the host GPU generation (preserves other GPU architectures)
    .venv/bin/python scripts/spill_guard.py --baseline configs/metal_spill_baseline.json --update-baseline

    # Scoped package check with JSON output
    .venv/bin/python scripts/spill_guard.py --packages fast-shared --jobs 8 --json-out /tmp/spill.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def _bootstrap_fast_shared() -> None:
    fs_src = REPO_ROOT / "packages" / "fast-shared" / "src"
    if fs_src.is_dir() and str(fs_src) not in sys.path:
        sys.path.insert(0, str(fs_src))


def _parse_csv_or_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spill_guard.py",
        description="Pure-CPU Apple Silicon AGX Mach-O Field-14 stack-spill and const-device guard.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on ANY kernel with spill_bytes > 0, const_device_violation, compile error, or unregistered module.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to shrink-only ratchet baseline JSON (e.g. configs/metal_spill_baseline.json).",
    )
    parser.add_argument(
        "--update-baseline",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Write/update the baseline JSON for the host GPU generation (shrink-only by default; preserves other architectures).",
    )
    parser.add_argument(
        "--allow-loosen",
        action="store_true",
        help="Permit --update-baseline to loosen an existing architecture baseline (requires non-empty --loosen-reason).",
    )
    parser.add_argument(
        "--loosen-reason",
        type=str,
        default=None,
        metavar="REASON",
        help="Non-empty justification required with --allow-loosen; recorded in baseline metadata and stderr.",
    )
    parser.add_argument(
        "--packages",
        nargs="+",
        default=None,
        help="Filter audit to specific package names (e.g. fast-shared fast-gemma4).",
    )
    parser.add_argument(
        "--modules",
        nargs="+",
        default=None,
        help="Filter audit to specific registered module names (e.g. fast_shared.l5_metal).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="Parallel CPU Metal compilation worker threads (default: 8).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write full structured audit report JSON to this path.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory containing packages/ (default: auto-detected).",
    )
    parser.add_argument(
        "--skip-ast-check",
        action="store_true",
        help="Skip AST verification that all packages/*/src metal_kernel modules are registered.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every audited kernel variant in addition to the summary and burn-down table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _bootstrap_fast_shared()
    from fast_shared import spill_guard as sg  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    update_baseline = args.update_baseline is not None
    if update_baseline and args.update_baseline:
        if args.baseline is not None and Path(args.update_baseline) != args.baseline:
            print("Error: conflicting paths passed to --baseline and --update-baseline.", file=sys.stderr)
            return 2
        args.baseline = Path(args.update_baseline)

    packages = _parse_csv_or_list(args.packages)
    modules = _parse_csv_or_list(args.modules)

    if args.allow_loosen and not update_baseline:
        print("Error: --allow-loosen can only be used with --update-baseline.", file=sys.stderr)
        return 2
    if args.loosen_reason is not None and not args.allow_loosen:
        print("Error: --loosen-reason requires --allow-loosen.", file=sys.stderr)
        return 2
    if args.allow_loosen and (args.loosen_reason is None or not args.loosen_reason.strip()):
        print("Error: --allow-loosen requires a non-empty --loosen-reason justification.", file=sys.stderr)
        return 2

    if update_baseline:
        forbidden: list[str] = []
        if args.strict:
            forbidden.append("--strict")
        if args.packages is not None:
            forbidden.append("--packages")
        if args.modules is not None:
            forbidden.append("--modules")
        if args.skip_ast_check:
            forbidden.append("--skip-ast-check")
        if forbidden:
            print(
                f"Error: --update-baseline cannot be combined with {', '.join(forbidden)} "
                "(must audit the full repo with AST coverage enabled).",
                file=sys.stderr,
            )
            return 2
        if args.baseline is None:
            args.baseline = args.repo_root / "configs" / "metal_spill_baseline.json"
    elif args.strict and args.baseline is not None:
        print("Error: --strict and --baseline are mutually exclusive.", file=sys.stderr)
        return 2

    if args.packages is not None and not packages:
        print("Error: --packages requires at least one non-empty package name.", file=sys.stderr)
        return 2
    if args.modules is not None and not modules:
        print("Error: --modules requires at least one non-empty module name.", file=sys.stderr)
        return 2

    known_packages = sorted({pkg for pkg, _ in sg.MODULE_COLLECTORS.values()})
    if packages is not None:
        unknown_pkgs = sorted(set(packages) - set(known_packages))
        if unknown_pkgs:
            print(
                f"Error: unknown --packages: {', '.join(unknown_pkgs)}. "
                f"Known packages: {', '.join(known_packages)}",
                file=sys.stderr,
            )
            return 2
    if modules is not None:
        unknown_mods = sorted(set(modules) - set(sg.MODULE_COLLECTORS.keys()))
        if unknown_mods:
            print(
                f"Error: unknown --modules: {', '.join(unknown_mods)}.",
                file=sys.stderr,
            )
            return 2

    repo_root = args.repo_root.resolve()

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        print(
            "[fast-spill-guard] Metal.framework CPU compiler is unavailable on this platform.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()

    unregistered: list[str] = []
    if not args.skip_ast_check and modules is None:
        unregistered = sg.check_registry_coverage(repo_root, packages=packages)

    specs = sg.collect_repo_kernels(repo_root, packages=packages, modules=modules)
    if not specs:
        print(
            "Error: no Metal kernels matched the specified filter (--packages / --modules).",
            file=sys.stderr,
        )
        return 2

    results = sg.audit_kernel_specs(specs, max_workers=max(1, int(args.jobs)), host_info=host_info)
    elapsed = time.perf_counter() - t0

    if update_baseline:
        assert args.baseline is not None
        compile_errs = [r for r in results if r.status not in ("ok", "skipped")]
        if compile_errs or unregistered:
            verdict = sg.evaluate_ratchet(
                results,
                mode="strict",
                gpu_generation=host_info.gpu_generation,
                unregistered_modules=unregistered,
            )
            print(sg.format_audit_report(results, verdict, host_info=host_info, elapsed_sec=elapsed, verbose=args.verbose))
            print(
                "\nRefusing to update baseline while compile/capture/parse errors or unregistered modules exist.",
                file=sys.stderr,
            )
            return 1

        existing: dict[str, Any] | None = None
        if args.baseline.exists():
            existing = sg.load_baseline(args.baseline)
        loosen_violations = sg.check_baseline_update_monotonicity(
            results,
            gpu_generation=host_info.gpu_generation,
            existing_baseline=existing,
        )
        try:
            doc = sg.build_baseline_document(
                results,
                host_info=host_info,
                existing_baseline=existing,
                allow_loosen=args.allow_loosen,
                loosen_reason=args.loosen_reason,
            )
        except sg.BaselineLoosenError as exc:
            verdict = sg.evaluate_ratchet(
                results,
                mode="baseline" if existing is not None else "strict",
                baseline=existing,
                gpu_generation=host_info.gpu_generation,
                unregistered_modules=unregistered,
            )
            print(sg.format_audit_report(results, verdict, host_info=host_info, elapsed_sec=elapsed, verbose=args.verbose))
            print(f"\n{exc}", file=sys.stderr)
            return 1

        if loosen_violations and args.allow_loosen:
            keys_str = ", ".join(sorted({str(v["key"]) for v in loosen_violations}))
            print(
                f"WARNING: Loosening '{host_info.gpu_generation}' baseline for {len(loosen_violations)} entry/entries "
                f"({keys_str}) with --allow-loosen reason: {args.loosen_reason.strip()}",
                file=sys.stderr,
            )

        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

        verdict = sg.evaluate_ratchet(
            results,
            mode="baseline",
            baseline=doc,
            gpu_generation=host_info.gpu_generation,
            unregistered_modules=unregistered,
        )
        print(sg.format_audit_report(results, verdict, host_info=host_info, elapsed_sec=elapsed, verbose=args.verbose))
        print(f"\nUpdated baseline ({host_info.gpu_generation}) -> {args.baseline}")
        if args.json_out is not None:
            _write_json_out(args.json_out, host_info, verdict, results, elapsed)
        return 0

    mode = "baseline" if (args.baseline is not None and not args.strict) else "strict"
    baseline_doc: dict[str, Any] | None = None
    if mode == "baseline":
        assert args.baseline is not None
        if not args.baseline.exists():
            print(f"Error: baseline file not found: {args.baseline}", file=sys.stderr)
            return 2
        baseline_doc = sg.load_baseline(args.baseline)

    verdict = sg.evaluate_ratchet(
        results,
        mode=mode,
        baseline=baseline_doc,
        gpu_generation=host_info.gpu_generation,
        unregistered_modules=unregistered,
    )
    print(sg.format_audit_report(results, verdict, host_info=host_info, elapsed_sec=elapsed, verbose=args.verbose))

    if args.json_out is not None:
        _write_json_out(args.json_out, host_info, verdict, results, elapsed)

    return 0 if verdict.passed else 1


def _write_json_out(
    out_path: Path,
    host_info: Any,
    verdict: Any,
    results: list[Any],
    elapsed: float,
) -> None:
    payload = {
        "host": host_info.to_dict(),
        "elapsed_sec": round(elapsed, 3),
        "verdict": verdict.to_dict(),
        "results": [r.to_dict() for r in results],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
