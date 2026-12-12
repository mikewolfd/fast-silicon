"""Phase instrumentation for an isolated diagnostic child. No serving hooks."""

from contextlib import ExitStack, contextmanager
import ctypes
from functools import wraps
import mmap
import os
import struct
from threading import Event, Thread
import time
from unittest.mock import patch

from . import pressure


@contextmanager
def monitor_wired(capacity_bytes):
    """Follow the scenario runner's 250 ms parent sampling, retaining exact bytes."""
    from fast_shared.runtime_lessons import sample_host_memory

    evidence = dict(samples=0, unavailable=0, peak_bytes=None, limit_bytes=capacity_bytes * 78 // 100)
    done = Event()

    def sample():
        try:
            snap = sample_host_memory()
            amount = snap.wired_bytes
            if snap.host_mem_bytes == capacity_bytes and isinstance(amount, int) and not isinstance(amount, bool) and 0 < amount <= capacity_bytes:
                evidence["samples"] += 1
                evidence["peak_bytes"] = max(amount, evidence["peak_bytes"] or 0)
                return
        except OSError:
            pass
        evidence["unavailable"] += 1

    def poll():
        while not done.wait(0.25):
            sample()

    sample()
    if wired_issue(evidence):
        yield evidence
        return
    thread = Thread(target=poll, name="qwen4-wired", daemon=True)
    thread.start()
    try:
        yield evidence
    finally:
        done.set()
        thread.join()
        sample()


def wired_issue(evidence):
    if evidence["unavailable"] or not evidence["samples"] or evidence["peak_bytes"] is None:
        return "host_wired_missing"
    if evidence["peak_bytes"] > evidence["limit_bytes"]:
        return "host_wired_over_limit"
    return None


class StopProbe(Exception):
    """Stop at the first failed boundary, retaining all earlier measurements."""


def process_io():
    """Darwin sys/resource.h rusage_info_v4, byte counters on this process only."""
    from fast_shared.bench import _load_libproc, _RUSAGE_INFO_V4

    buf = ctypes.create_string_buffer(512)
    if _load_libproc().proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf)):
        raise OSError("process I/O counters unavailable")
    reads, writes = struct.unpack_from("=QQ", buf, 144)
    return {"read_bytes": reads, "written_bytes": writes}


class Timeline:
    def __init__(self, meter, guard, mx, read_vm, limit):
        self.meter = meter
        self.guard = guard
        self.mx = mx
        self.read_vm = read_vm
        self.limit = limit
        self.events = []

    def mark(self, phase, *, closing=False):
        start = time.monotonic_ns()
        vm = self.read_vm()
        stats = self.meter.snapshot(evict_mapped=False)
        point = pressure.sample()
        row = dict(
            phase=phase, io=process_io(), start_ns=start, end_ns=time.monotonic_ns(), counters=point,
            vm={k: vm.get(k) for k in (
                "Pages free", "Pages speculative", "File-backed pages", "Pages wired down", "Compressions",
                "Pages occupied by compressor", "Pageins", "Pageouts", "Swapouts",
            )},
            active=self.mx.get_active_memory(), cache=self.mx.get_cache_memory(),
            peak=self.mx.get_peak_memory(), mapped=stats["mapped_files"]["model_bytes"],
            physical=stats["phys_footprint"]["phys_footprint_bytes"],
            physical_peak=stats["phys_footprint"]["lifetime_max_phys_footprint_bytes"],
            combined_peak=stats["peak_combined_with_model_mapped_bytes"],
        )
        self.events.append(row)
        issue = pressure.assess(dict(start=self.events[0]["counters"], end=point))[1]
        if not issue and len(self.events) > 1:
            issue = pressure.assess(dict(start=self.events[-2]["counters"], end=point))[1]
        if any(v is None for v in row["vm"].values()) or not stats["mapped_files"]["available"]:
            issue = "missing_memory_data"
        if not 0 < row["combined_peak"] <= self.limit:
            issue = "memory_limit"
        wired_pages = row["vm"]["Pages wired down"]
        if wired_pages and wired_pages * os.sysconf("SC_PAGE_SIZE") > self.limit:
            issue = "host_wired_over_limit"
        if not closing and (not self.guard.armed or self.guard.check()[1]):
            issue = "device_guard"
        if issue:
            row["issue"] = issue
            if not closing:
                raise StopProbe(issue)


def shard_fds(path):
    """Identify live descriptors for this shard in the isolated process only."""
    target = os.stat(path)
    matches = set()
    for name in os.listdir("/dev/fd"):
        if name.isdecimal():
            try:
                if os.path.samestat(target, os.fstat(int(name))):
                    matches.add(int(name))
            except OSError:
                continue
    return matches


def bypass_cache(path, previous):
    """Only touch the unique newly opened lazy reader, leaving read-ahead unchanged."""
    from fast_shared.runtime_lessons import set_fd_nocache

    opened = shard_fds(path) - previous
    if len(opened) != 1:
        raise StopProbe(f"reader_count_{len(opened)}")
    fd = os.dup(next(iter(opened)))
    try:
        if not os.path.samestat(os.stat(path), os.fstat(fd)):
            raise StopProbe("reader_changed")
        if not set_fd_nocache(fd, True, disable_readahead=False):
            raise StopProbe("nocache_unavailable")
    finally:
        os.close(fd)


@contextmanager
def loader_events(mark, *, uncached=None):
    """Observe lazy shard opening and the boundaries that actually realize weights."""
    from fast_qwen4 import _checkpoint as loader, engine

    with ExitStack() as stack:
        def wrap(module, attr, name, before=False):
            fn = getattr(module, attr)

            @wraps(fn)
            def call(*args, **kwargs):
                label = name if attr != "_complete" else f"{name}.{args[1]}"
                if before:
                    mark("before." + label)
                change = uncached is not None and attr == "load"
                if change:
                    previous = shard_fds(args[0])
                result = fn(*args, **kwargs)
                if change:
                    bypass_cache(args[0], previous)
                    uncached.append(os.path.basename(args[0]))
                mark(label)
                return result

            stack.enter_context(patch.object(module, attr, call))

        wrap(engine.Qwen4Tokenizer, "__init__", "tokenizer", before=True)
        wrap(loader, "_ple_tables", "ple", before=True)
        wrap(loader, "_complete", "materialize")
        wrap(loader, "_finish_head", "head")
        wrap(loader.mx, "load", "open_shard", before=True)
        yield


def _resident_pages(fd, offset, length, page_bytes):
    """Ask the OS about a read-only window without faulting in tensor data."""
    lib = ctypes.CDLL(None, use_errno=True)
    addr = ctypes.c_void_p
    size = ctypes.c_size_t
    lib.mmap.restype = addr
    lib.mmap.argtypes = [addr, size, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    lib.mincore.argtypes = [addr, size, addr]
    lib.munmap.argtypes = [addr, size]
    window = lib.mmap(None, length, mmap.PROT_READ, mmap.MAP_PRIVATE, fd, offset)
    if window == addr(-1).value:
        raise OSError(ctypes.get_errno(), "mmap")
    try:
        flags = ctypes.create_string_buffer((length + page_bytes - 1) // page_bytes)
        if lib.mincore(window, length, flags):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(flag & 1 for flag in flags.raw)
    finally:
        if lib.munmap(window, length):
            raise OSError(ctypes.get_errno(), "munmap")


def sample_residency(root, mark):
    """Measure cached shard pages separately from active model allocations."""
    page = os.sysconf("SC_PAGE_SIZE")
    chunk = 64 << 20
    shards = []
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb", buffering=0) as stream:
            fd = stream.fileno()
            length = os.fstat(fd).st_size
            if not length:
                raise StopProbe("empty_shard")
            resident = sum(
                _resident_pages(fd, start, min(chunk, length - start), page)
                for start in range(0, length, chunk)
            )
        shards.append(dict(file=path.name, size=length, resident_pages=resident))
        mark(f"residency.{len(shards)}")
    if not shards:
        raise StopProbe("no_shards")
    return dict(shards=shards, resident_bytes=page * sum(s["resident_pages"] for s in shards))


def read_control(root, mark, *, bound=9 << 30):
    """Read native tensor ranges without converting them to MLX weights."""
    from fast_qwen4._checkpoint import _canonical, _index
    from fast_shared.cold_head import SafeTensorMMap

    selected = {}
    for name, path in _index(root).items():
        key = _canonical(name)
        if key.startswith(("visual.", "vision_tower.", "vision_model.", "mtp.")) or ".ple.ple_embedding." in key:
            continue
        selected.setdefault(path, []).append(name)
    total = 0
    for path, names in sorted(selected.items()):
        with SafeTensorMMap(path, use_mmap=False) as source:
            for name in names:
                start, end = source.tensors[name]["data_offsets"]
                if not 0 <= start <= end <= source.size - source.data_offset:
                    raise ValueError("invalid tensor bounds")
                while start < end:
                    size = min(end - start, 4 << 20, bound - total)
                    source.read(source.data_offset + start, size)
                    start += size
                    total += size
                    if total == bound or total % (256 << 20) < size:
                        mark(f"read.{total}")
                    if total == bound:
                        return total
    return total


def action_screen(engine, args, mark, synchronize):
    """One development arm per process. Never invoke any named tool."""
    from . import qwen4_actions as actions

    frozen = actions.freeze(engine.tokenizer, args.batch)
    if frozen["sha256"] != args.actions_digest:
        raise StopProbe("action_manifest_changed")
    mark("before.actions")
    with engine.capture_execution() as trace:
        batch = engine.generate_batch(**actions.inputs(args.action_arm, args.batch))
        synchronize()
    mark("actions")
    if trace["errors"] or trace["fallbacks"] or not trace["dispatch"]:
        raise StopProbe("action_execution_error")
    if trace.get("request_digest") != frozen["arms"][args.action_arm]["request_digest"]:
        raise StopProbe("action_inputs_changed")
    slots = [[e.get(k) for k in ("requested_slots", "configured_slots", "post_governor_slots", "active_slots")]
             for e in trace["admissions"]]
    if slots != [[args.batch] * 4]:
        raise StopProbe("action_width_changed")
    outputs = [item.text for item in batch.items]
    finish = [item.finish_reason for item in batch.items]
    return dict(arm=args.action_arm, manifest=frozen, trace=trace, outputs=outputs, finish=finish,
                score=actions.score(outputs, finish))


def run(args, read_vm):
    import mlx.core as mx
    from fast_qwen4 import FastQwen4Engine, engine as runtime
    from fast_shared.bench import DeviceMemoryGuard, FourBucketMemoryProbe
    from . import strict

    root = args.model.resolve()
    meter = FourBucketMemoryProbe(model_directories=[root, *(p.resolve() for p in root.glob("*.safetensors"))])
    guard = DeviceMemoryGuard()
    guard.arm()
    cap = strict.host_metadata()["capacity_bytes"]
    timeline = Timeline(meter, guard, mx, read_vm, cap * 78 // 100)
    mark = timeline.mark
    data = dict(events=timeline.events, page_bytes=os.sysconf("SC_PAGE_SIZE"), **strict.model_identity(root))
    try:
        mark("start")
        if args.sample_residency:
            try:
                data["residency"] = sample_residency(root, mark)
            except (OSError, AttributeError) as exc:
                raise StopProbe("residency_unavailable") from exc
            if strict.model_identity(root)["snapshot_fingerprint"] != data["snapshot_fingerprint"]:
                raise StopProbe("snapshot_changed")
        if args.probe == "read":
            data["read_bytes"] = read_control(root, mark)
        elif args.probe == "control":
            for _ in range(60):
                time.sleep(0.12)
                mark("idle")
        else:
            with ExitStack() as stack:
                uncached = data.setdefault("uncached", []) if args.nocache else None
                with loader_events(mark, uncached=uncached):
                    engine = stack.enter_context(FastQwen4Engine(
                        root, local_files_only=True, load_mtp=False, cold_expert_offload_ratio=0.0,
                        kv_mode="bf16", indexer_mode="bf16", gdn_state_mode="fp32", fp32_router=True,
                        ple_mmap="on", prefix_cache_mb=0, suffix_cascade=False,
                    ))
                if args.nocache and not uncached:
                    raise StopProbe("no_reader_observed")
                mark("loaded")
                data["wired_limit_bytes"] = runtime._WIRED_LIMIT
                if not 0 < (data["wired_limit_bytes"] or 0) <= cap * 80 // 100:
                    raise StopProbe("invalid_wired_limit")
                mx.synchronize()
                mark("synchronized")
                data["offload_ratio"] = engine.model._cold_expert_offload_ratio
                if data["offload_ratio"]:
                    raise StopProbe("unexpected_offload")
                if args.probe == "actions":
                    data["actions"] = action_screen(engine, args, mark, mx.synchronize)
                    if data["actions"]["score"]["failed_ids"]:
                        raise StopProbe("action_case_failed")
    except StopProbe as exc:
        data["stopped"] = str(exc)
    finally:
        mark("closed", closing=True)
    data["peak_bytes"] = max(e["combined_peak"] for e in timeline.events)
    data["mapped_available"] = all(e.get("issue") != "missing_memory_data" for e in timeline.events)
    return data
