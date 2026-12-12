import numpy as np
import mlx.core as mx
import json
from pathlib import Path
from fast_shared import topk_metal as hist
from scratch.vpack_small_metal.control import main as control


def fixtures(n):
    rng = np.random.default_rng(500)
    x = rng.integers(-8, 9, (16, n)).astype("f")
    for i, rep in enumerate((2, 31, 32, 33, 150, 1023, 1024, 1025, 2000)):
        ix = rng.permutation(n)
        x[i, ix[:127]] = 12
        x[i, ix[127 : 127 + rep]] = 11
    x[9] = 1
    x[10, ::2] = -0.0
    x[10, 1::2] = 0.0
    x[11, ::4] = np.nan
    x[12, :127] = np.inf
    x[12, 127:] = -np.inf
    x[13] = 1 + x[13] * 0.0001
    x[14] = rng.normal(size=n)
    x[15] = rng.permutation(np.arange(n) % 3).astype("f") + 65536
    return x


if __name__ == "__main__":
    checked = []
    for n in (2048, 8192, 8193, 100000, 100003, 250000):
        x = fixtures(n)
        order = np.argsort(x, kind="stable", axis=-1)
        for k in (1, 10, 128, 512, 1025):
            expected = np.sort(order[:, -k:])
            got = hist.hist11_fp16bin_topk_f32_metal(
                mx.array(x), k=k, force_metal=True, stable_ties=True
            )
            np.testing.assert_array_equal(np.sort(np.array(got)), expected)
            checked.append((n, k))
    control()
    path = Path("result.json")
    data = json.loads(path.read_text())
    assert all(
        c["same_scores"] and not c["different_vs_scalar"]
        for c in data["checks"].values()
    )
    data["matrix_checks"] = checked
    path.write_text(json.dumps(data))
