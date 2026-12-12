import json
from pathlib import Path
import subprocess
import sys
import tarfile


def collect(job, label):
    folder = Path(__file__).parent
    raw = json.loads(
        subprocess.check_output([".venv/bin/fast-worker", "--json", "receipt", job])
    )
    assert raw["exit_code"] == 0
    receipt = {
        k: raw[k]
        for k in (
            "job_id",
            "duration_sec",
            "peak_phys_footprint_mib",
            "thermal_state_start",
            "thermal_state_end",
            "swap_delta_mib",
            "quiesce_mode",
            "exit_code",
        )
    }
    receipt["requested_cpu_cores"] = raw["extra"].get("requested_cpu_cores")
    with tarfile.open(
        Path.home() / ".local/state/fast-worker/artifacts" / job / "artifacts.tar.gz"
    ) as f:
        data = json.load(f.extractfile("result.json"))
    (folder / f"{label}.json").write_text(
        json.dumps(dict(receipt=receipt, results=data)) + "\n"
    )
    print(label, receipt)
    if "cells" in data:
        for k, v in data["cells"].items():
            assert not v["mismatched"]
            b = int(k.split("-")[1])
            if 8 <= b <= 16:
                end = v["end"]
                tail = end["call_p50_p99_us"]
                print(
                    k,
                    *(
                        round(x, 2)
                        for x in [
                            v.get("selector", {}).get("gain", 0),
                            end["gain"],
                            end["wins"],
                            tail[1][1] / tail[0][1],
                        ]
                    ),
                )
    else:
        print(str(data)[:280])


if __name__ == "__main__":
    collect(*sys.argv[1:])
