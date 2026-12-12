"""Extract only the benchmark and portable worker metadata from one finished job."""

import json
from pathlib import Path
import subprocess
import sys
import tarfile


def collect(job, label):
    local = Path(__file__).parent
    raw = json.loads(
        subprocess.check_output([".venv/bin/fast-worker", "--json", "receipt", job])
    )
    assert raw["exit_code"] == 0
    receipt = {
        key: raw[key]
        for key in (
            "job_id",
            "peak_phys_footprint_mib",
            "swap_delta_mib",
            "duration_sec",
            "quiesce_mode",
            "exit_code",
            "thermal_state_start",
            "thermal_state_end",
        )
    }
    receipt.update(
        {
            key: raw["extra"].get(key)
            for key in ("requested_cpu_cores", "quiesce_degraded")
        }
    )
    arc = Path.home() / ".local/state/fast-worker/artifacts" / job / "artifacts.tar.gz"
    with tarfile.open(arc) as f:
        data = json.load(f.extractfile("result.json"))
    data["receipt"] = receipt
    (local / f"{label}.json").write_text(json.dumps(data) + "\n")
    print(receipt)
    if "checks" in data:
        return
    print("artifact", data["artifact_bytes"])
    for key, c in data["cells"].items():
        if c["mismatched"]:
            print(key, "miss", c["mismatched"])
            continue
        e = c["end"]
        print(
            key,
            "%.2f" % (c.get("selector", {}).get("gain", 0)),
            "%.2f" % e["gain"],
            e["wins"],
            [round(x, 1) for x in e["us_per_query"]],
            round(e["call_p50_p99_us"][1][1] / e["call_p50_p99_us"][0][1], 2),
        )
    print(
        "tied score equivalence",
        all(item["same_values"] for batch in data["ties"].values() for item in batch),
    )
    print(
        "tied repeated retrieval",
        [v["changed"] for v in data["duplicate_passages"].values()],
    )


if __name__ == "__main__":
    collect(*sys.argv[1:])
