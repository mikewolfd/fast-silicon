"""Strict swap measurements. Missing OS data must never appear as measured zero."""

from __future__ import annotations

from contextlib import contextmanager
import re
import subprocess
import sys

from fast_worker.telemetry import parse_xsw_usage


def sample() -> dict | None:
    if sys.platform != "darwin":
        return None
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/sysctl", "-b", "vm.swapusage"], stderr=subprocess.DEVNULL, timeout=3
        )
        text = subprocess.check_output(
            ["/usr/bin/vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=3
        )
        values = dict(re.findall(r"^(Pageouts|Swapouts):\s*(\d+)\.?\s*$", text, re.MULTILINE))
        return {"used_bytes": parse_xsw_usage(raw)["used_bytes"],
                "pageouts": int(values["Pageouts"]), "swapouts": int(values["Swapouts"])}
    except (KeyError, OSError, ValueError, subprocess.SubprocessError):
        return None


@contextmanager
def window(enabled):
    """Scope a measurement inside the outer lock or around one isolated arm."""
    if not enabled:
        yield None
        return
    data = {"start": sample()}
    try:
        yield data
    finally:
        data["end"] = sample()


def assess(data) -> tuple[float | None, str | None]:
    """Compute from original counters on both live and offline paths."""
    if not isinstance(data, dict):
        return None, "pressure_missing"
    start, end = data.get("start"), data.get("end")
    for point in (start, end):
        if not isinstance(point, dict) or any(
            not isinstance(point.get(k), int) or isinstance(point[k], bool) or point[k] < 0
            for k in ("used_bytes", "pageouts", "swapouts")
        ):
            return None, "pressure_invalid"
    delta = (end["used_bytes"] - start["used_bytes"]) / 2**20
    if delta > 0:
        return delta, "swap_growth"
    if any(end[key] < start[key] for key in ("pageouts", "swapouts")):
        return delta, "pressure_counter_reset"
    if any(end[key] > start[key] for key in ("pageouts", "swapouts")):
        return delta, "paging_activity"
    return delta, None
