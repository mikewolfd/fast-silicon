"""The outer job must still own the lock while nested workers are reaped."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.bench_lib.supervised import run_extra_process


def _run(code, cwd, timeout):
    return run_extra_process(
        [sys.executable, "-c", code], cwd=str(cwd), env=os.environ.copy(),
        capture_output=True, text=True, timeout=timeout,
    )


def test_extra_process_result(tmp_path):
    p = _run("print('done'); raise SystemExit(3)", tmp_path, 5)
    assert p.stdout == "done\n" and not p.stderr and p.returncode == 3


@pytest.mark.parametrize("detached", [True, False])
def test_extra_timeout_reaps_nested_worker(tmp_path: Path, detached: bool):
    code = f"""
from pathlib import Path
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                         start_new_session={detached})
Path("nested.pid").write_text(str(child.pid))
child.wait()
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run(code, tmp_path, 1.5)
        # This is deliberately synchronous. A delayed cleanup after return is a failure.
        pid = int((tmp_path / "nested.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


@pytest.mark.parametrize("runner", ["extra", "json", "public"])
@pytest.mark.parametrize("inherit", [False, True])
def test_already_exited_coordinator_reaps_detached_session(tmp_path, runner, inherit):
    """No wait between Popen and _exit. Pipes cannot be the ownership signal."""
    from fast_shared.bench import run_isolated_json_worker
    from scripts.public_baselines import run_subprocess_with_killpg

    code = f"""
import os, subprocess, sys
from pathlib import Path
streams = {{}} if {inherit} else dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                      start_new_session=True, **streams)
Path("nested.pid").write_text(str(p.pid))
os._exit(0)
"""
    cmd = [sys.executable, "-c", code]
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
    try:
        if runner == "json":
            result = run_isolated_json_worker(cmd, cwd=tmp_path, timeout_sec=1.5)
            assert result["timed_out"] is inherit
        else:
            def run():
                if runner == "extra":
                    return _run(code, tmp_path, 1.5)
                return run_subprocess_with_killpg(cmd, cwd=tmp_path, timeout_sec=1.5)
            if inherit:
                with pytest.raises(subprocess.TimeoutExpired):
                    run()
            else:
                assert run().returncode == 0
        pid = int((tmp_path / "nested.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


@pytest.mark.parametrize("runner", ["extra", "json", "public"])
def test_cancellation_reaps_before_supervisor_returns(tmp_path, runner):
    import signal
    import time

    root = Path(__file__).resolve().parents[1]
    coordinator = """
import os, subprocess, sys
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
Path("nested.pid").write_text(f"{os.getpid()} {p.pid}")
p.wait()
"""
    command = f"""
from fast_shared.bench import run_isolated_json_worker
from scripts.bench_lib.supervised import run_extra_process
from scripts.public_baselines import run_subprocess_with_killpg
import sys, os
cmd = [sys.executable, "-c", {coordinator!r}]
if {runner!r} == "extra":
    run_extra_process(cmd, cwd=os.getcwd(), env=os.environ, capture_output=True, text=True, timeout=8)
elif {runner!r} == "json":
    run_isolated_json_worker(cmd, timeout_sec=8)
else:
    run_subprocess_with_killpg(cmd, timeout_sec=8)
"""
    path = tmp_path / "nested.pid"
    # A worker bundle can share an interpreter with a different editable checkout.
    sources = [root, root / "packages/fast-shared/src", root / "packages/fast-worker/src"]
    proc = subprocess.Popen(
        [sys.executable, "-c", command], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, sources))}, start_new_session=True,
    )
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        deadline = time.monotonic() + 5
        while not (path.exists() and path.stat().st_size) and time.monotonic() < deadline:
            time.sleep(0.02)
        pids = [int(pid) for pid in path.read_text().split()]
        assert len(pids) == 2
        proc.terminate()
        assert proc.wait(timeout=5) == 128 + signal.SIGTERM
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_supervision_preserves_stdin_stdout_and_restores_handlers(tmp_path):
    import signal
    from scripts.public_baselines import run_subprocess_with_killpg

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    p = run_subprocess_with_killpg(
        [sys.executable, "-c", "import time, sys; time.sleep(.3); print(sys.stdin.read())"],
        cwd=tmp_path, timeout_sec=4, input_text="case",
    )
    assert p.stdout == "case\n" and not p.stderr
    assert {sig: signal.getsignal(sig) for sig in handlers} == handlers


def test_redirected_worker_survives_both_leaders_until_cleanup(tmp_path):
    """The surviving worker's PID differs from its detached process group ID."""
    session = """
import os, subprocess, sys
from pathlib import Path
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
Path("member.pid").write_text(f"{worker.pid} {os.getpgid(worker.pid)} {os.getpid()}")
os._exit(0)
"""
    coordinator = f"""
import os, subprocess, sys
p = subprocess.Popen([sys.executable, "-c", {session!r}], start_new_session=True)
assert p.wait() == 0
os._exit(0)
"""
    control = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"], start_new_session=True)
    try:
        assert _run(coordinator, tmp_path, 5).returncode == 0
        member, group, leader = map(int, (tmp_path / "member.pid").read_text().split())
        assert member != group == leader
        with pytest.raises(ProcessLookupError):
            os.kill(member, 0)
        assert control.poll() is None
    finally:
        control.kill()
        control.wait()


def test_new_orphan_still_owns_a_second_detached_session(tmp_path):
    """Only the intermediate child is visible among the newly adopted orphans."""
    nested = """
import os, subprocess, sys, time
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"],
                     start_new_session=True)
Path("nested.pid").write_text(f"{os.getpid()} {p.pid}")
time.sleep(15)
"""
    coordinator = f"""
import os, subprocess, sys, time
from pathlib import Path
p = subprocess.Popen([sys.executable, "-c", {nested!r}], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while not Path("nested.pid").exists():
    time.sleep(0.002)
os._exit(0)
"""
    assert _run(coordinator, tmp_path, 5).returncode == 0
    pids = list(map(int, (tmp_path / "nested.pid").read_text().split()))
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_timeout_keeps_buffered_diagnostic_after_reap(tmp_path, monkeypatch):
    """A deadline can expire while the final stderr bytes are still in the pipe."""
    import select
    from fast_shared.bench import run_isolated_json_worker

    communicate = subprocess.Popen.communicate

    def at_deadline(proc, *args, **kwargs):
        if proc.returncode is None and proc.args[1:2] == ["-c"]:
            assert select.select([proc.stderr], [], [], 4)[0]
            raise subprocess.TimeoutExpired(proc.args, kwargs["timeout"])
        return communicate(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", at_deadline)
    result = run_isolated_json_worker(
        [sys.executable, "-c", "import os,time; os.write(2,b'last diagnostic'); time.sleep(8)"],
        cwd=tmp_path, timeout_sec=0,
    )
    assert result["timed_out"]
    assert result["stderr_tail"] == ["last diagnostic"]
