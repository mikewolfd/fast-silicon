"""Exercise startup stop boundaries without initializing MLX or opening a model."""

import os
from types import SimpleNamespace

import pytest

from scripts.bench_lib import qwen4_startup as startup


def make_timeline(monkeypatch):
    point = dict(used_bytes=20, pageouts=2, swapouts=1)
    monkeypatch.setattr(startup.pressure, "sample", lambda: point.copy())
    monkeypatch.setattr(startup, "process_io", lambda: dict(read_bytes=0, written_bytes=0))
    stats = dict(mapped_files=dict(available=True, model_bytes=1),
                 phys_footprint=dict(phys_footprint_bytes=10, lifetime_max_phys_footprint_bytes=11),
                 peak_combined_with_model_mapped_bytes=12)
    meter = SimpleNamespace(snapshot=lambda **kw: stats)
    guard = SimpleNamespace(armed=True, check=lambda: (None, None))
    mx = SimpleNamespace(get_active_memory=lambda: 5, get_cache_memory=lambda: 1, get_peak_memory=lambda: 6)
    timeline = startup.Timeline(meter, guard, mx, lambda: SimpleNamespace(get=lambda key: 0), 12)
    timeline.mark("start")
    return point, stats, timeline


@pytest.mark.parametrize("key,issue", [
    ("pageouts", "paging_activity"), ("swapouts", "paging_activity"), ("used_bytes", "swap_growth"),
])
def test_stop_before_next_layer_and_preserve_close(monkeypatch, key, issue):
    point, _, trace = make_timeline(monkeypatch)
    point[key] += 1
    with pytest.raises(startup.StopProbe, match=issue):
        trace.mark("materialize.layers.0")
    trace.mark("closed", closing=True)
    assert [e.get("issue") for e in trace.events] == [None, issue, issue]
    assert trace.events[0]["counters"][key] + 1 == trace.events[-1]["counters"][key]


def test_intra_run_swap_rebound_and_missing_counters(monkeypatch):
    point, _, trace = make_timeline(monkeypatch)
    point["used_bytes"] -= 1
    trace.mark("tokenizer")
    point["used_bytes"] += 1
    with pytest.raises(startup.StopProbe, match="swap_growth"):
        trace.mark("ple")
    point.pop("pageouts")
    with pytest.raises(startup.StopProbe, match="pressure_invalid"):
        trace.mark("loaded")


@pytest.mark.parametrize("issue", ["missing_memory_data", "memory_limit", "device_guard"])
def test_guard_data_and_limits_fail_closed(monkeypatch, issue):
    _, stats, trace = make_timeline(monkeypatch)
    if issue == "memory_limit":
        stats["peak_combined_with_model_mapped_bytes"] += 1
    elif issue == "device_guard":
        trace.guard.armed = False
    else:
        stats["mapped_files"]["available"] = False
    with pytest.raises(startup.StopProbe, match=issue):
        trace.mark("loaded")


def test_cache_change_only_on_new_verified_reader(tmp_path, monkeypatch):
    from fast_shared import runtime_lessons

    path = tmp_path / "a.safetensors"
    path.write_bytes(b"test")
    seen = []
    monkeypatch.setattr(runtime_lessons, "set_fd_nocache",
                        lambda fd, *a, **kw: seen.append(os.fstat(fd).st_ino) or True)
    with path.open("rb") as file:
        fd = file.fileno()
        monkeypatch.setattr(startup, "shard_fds", lambda p: {fd})
        with pytest.raises(startup.StopProbe, match="reader_count_0"):
            startup.bypass_cache(path, {fd})
        startup.bypass_cache(path, set())
        assert seen == [path.stat().st_ino] and file.read() == b"test"
        wrong = tmp_path / "b.safetensors"
        wrong.touch()
        with pytest.raises(startup.StopProbe, match="reader_changed"):
            startup.bypass_cache(wrong, set())
        monkeypatch.setattr(startup, "shard_fds", lambda p: {fd, fd + 1})
        with pytest.raises(startup.StopProbe, match="reader_count_2"):
            startup.bypass_cache(path, set())


@pytest.mark.parametrize("end,issue", [(78, None), (79, "host_wired_over_limit"), (None, "host_wired_missing")])
def test_parent_captures_close_and_refuses_unknown_wired(monkeypatch, end, issue):
    from fast_shared import runtime_lessons

    state = SimpleNamespace(wired_bytes=20, host_mem_bytes=100)
    monkeypatch.setattr(runtime_lessons, "sample_host_memory", lambda: state)
    with startup.monitor_wired(100) as evidence:
        state.wired_bytes = end
    assert evidence["samples"] + evidence["unavailable"] >= 2
    assert startup.wired_issue(evidence) == issue
    state.wired_bytes = None
    with startup.monitor_wired(100) as refused:
        assert startup.wired_issue(refused) == "host_wired_missing"


def test_sample_residency_uses_bounded_windows_and_rounds_partial_pages(tmp_path, monkeypatch):
    chunk = 64 << 20
    page = os.sysconf("SC_PAGE_SIZE")
    with (tmp_path / "a.safetensors").open("wb") as f:
        f.truncate(chunk + 1)
    (tmp_path / "b.safetensors").write_bytes(b"abc")
    calls, phases = [], []

    def sample(fd, start, length, page_bytes):
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
        calls.append((start, length))
        return (length + page_bytes - 1) // page_bytes

    monkeypatch.setattr(startup, "_resident_pages", sample)
    result = startup.sample_residency(tmp_path, phases.append)
    assert calls == [(0, chunk), (chunk, 1), (0, 3)]
    assert result["resident_bytes"] == chunk + 2 * page
    assert phases == ["residency.1", "residency.2"]


def test_sample_residency_refuses_missing_data_and_stops_on_pressure(tmp_path, monkeypatch):
    with pytest.raises(startup.StopProbe, match="no_shards"):
        startup.sample_residency(tmp_path, pytest.fail)
    (tmp_path / "a.safetensors").write_bytes(b"abc")
    (tmp_path / "b.safetensors").touch()
    monkeypatch.setattr(startup, "_resident_pages", lambda *_: 0)

    def stop(phase):
        assert phase == "residency.1"
        raise startup.StopProbe("paging_activity")

    with pytest.raises(startup.StopProbe, match="paging_activity"):
        startup.sample_residency(tmp_path, stop)
    with pytest.raises(startup.StopProbe, match="empty_shard"):
        startup.sample_residency(tmp_path, lambda _: None)


def test_read_only_residency_query_on_small_file(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "tiny.safetensors"
    path.write_bytes(b"a" * (page + 1))
    result = startup.sample_residency(tmp_path, lambda _: None)
    assert result["resident_bytes"] in (0, page, 2 * page)
    assert path.read_bytes() == b"a" * (page + 1)
