"""Pure-CPU unit tests for `LogprobConfidence.p05_margin` & hardened sliding-window stats (`fs-li78` Part A)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
import random
import statistics
import sys

import pytest

from fast_ocr.numeric_recovery import should_trigger_confidence_zoom
from fast_ocr.types import (
    DEFAULT_CONFIDENCE_WINDOW,
    DEFAULT_LOW_LOGPROB_THRESHOLD,
    DEFAULT_LOW_MARGIN_THRESHOLD,
    LogprobConfidence,
    _min_sliding_window_mean,
    summarize_logprob_confidence,
)


def _reference_p05(values: list[float]) -> float:
    n = len(values)
    assert n > 0
    s = sorted(values)
    return s[min(n - 1, max(0, int(0.05 * (n - 1))))]


def _pearson_r(xs: list[float], ys: list[float]) -> float:
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


@pytest.mark.parametrize("length", [0, 1, 2, 19, 20, 21, 100, 128, 129, 2048])
def test_p05_margin_matches_p05_logprob_quantile_convention_edge_lengths(length: int) -> None:
    """`p05_margin` matches `sorted(vals)[min(n-1, max(0, int(0.05*(n-1))))]` across edge lengths."""
    rng = random.Random(1000 + length)
    lps = [-abs(rng.gauss(0.08, 0.25)) for _ in range(length)]
    margins = [max(0.0, rng.gauss(7.5, 3.0)) for _ in range(length)]

    res = summarize_logprob_confidence(lps, margins=margins)
    assert res.n_tokens == length
    if length == 0:
        assert res.p05_logprob == 0.0
        assert res.p05_margin == 0.0
    else:
        assert res.p05_logprob == _reference_p05(lps)
        assert res.p05_margin == _reference_p05(margins)
        # Passing the same sequence to both logprobs and margins yields identical p05 values.
        sym = summarize_logprob_confidence(lps, margins=lps)
        assert sym.p05_margin == sym.p05_logprob == _reference_p05(lps)


def test_p05_margin_quantile_index_boundaries() -> None:
    """Verify exact order-statistic index steps at `n in {1, 2, 19, 20, 21, 100, 2048}`."""
    expected_indices = {1: 0, 2: 0, 19: 0, 20: 0, 21: 1, 100: 4, 2048: 102}
    rng = random.Random(7)
    for n, expected_idx in expected_indices.items():
        vals = [float(i) for i in range(n)]
        rng.shuffle(vals)
        res = summarize_logprob_confidence(vals, margins=vals)
        assert res.p05_margin == float(expected_idx)
        assert res.p05_logprob == float(expected_idx)


@pytest.mark.parametrize("length", [128, 129, 512, 2048])
def test_p05_and_low_frac_adversarial_tie_and_stride_distributions(length: int) -> None:
    """Strided-sample pivot filter matches full `sorted()` bit-for-bit on adversarial/tied streams."""
    step = max(1, length >> 7)
    rng = random.Random(2026 + length)
    cases: dict[str, list[float]] = {
        "const_high": [10.0] * length,
        "const_low": [0.5] * length,
        "const_at_thresh": [1.0] * length,
        "sorted_asc": [float(i) * 0.01 for i in range(length)],
        "sorted_desc": [float(length - i) * 0.01 for i in range(length)],
        "alternating": [0.2 if (i % 2 == 0) else 12.0 for i in range(length)],
        "stride_aligned_high": [10.0 if (i % step == 0) else 0.1 for i in range(length)],
        "stride_aligned_low": [0.1 if (i % step == 0) else 10.0 for i in range(length)],
        "stride_undershoot": [
            0.0 if (i % step == 0 and i < int(length * 0.35)) else (0.5 if i < int(length * 0.12) else 9.0)
            for i in range(length)
        ],
        "degraded_below_thresh": [max(0.0, rng.gauss(0.6, 0.4)) for _ in range(length)],
        "single_outlier_first": [0.01] + [10.0] * (length - 1),
        "single_outlier_last": [10.0] * (length - 1) + [0.01],
    }
    lps = [-0.01] * length
    for name, margins in cases.items():
        res = summarize_logprob_confidence(lps, margins=margins, low_margin_threshold=1.0)
        assert res.p05_margin == _reference_p05(margins), f"p05 mismatch on {name}"
        assert res.low_margin_frac == sum(1 for m in margins if m < 1.0) / float(length), (
            f"low_margin_frac mismatch on {name}"
        )


def test_none_mismatch_nan_inf_and_threshold_guards() -> None:
    """`None`, length mismatch, `NaN`, `+-Inf`, and non-finite thresholds behave deterministically."""
    empty_no_m = summarize_logprob_confidence([])
    assert empty_no_m.p05_margin is None
    assert "p05_margin" not in empty_no_m.to_dict()

    no_m = summarize_logprob_confidence([-0.05] * 32)
    assert no_m.p05_margin is None
    assert "p05_margin" not in no_m.to_dict()

    mismatch = summarize_logprob_confidence([-0.05] * 10, margins=[5.0] * 9)
    assert mismatch.mean_margin is None
    assert mismatch.min_window_margin is None
    assert mismatch.p05_margin is None
    assert mismatch.low_margin_frac is None

    # Deterministic order-invariant NaN propagation
    for n in (10, 2048):
        base_m = [5.0 + (i % 7) * 0.5 for i in range(n)]
        lps = [-0.02] * n
        for pos in (0, n // 2, n - 1):
            m_nan = list(base_m)
            m_nan[pos] = float("nan")
            res = summarize_logprob_confidence(lps, margins=m_nan)
            assert res.p05_margin is not None and math.isnan(res.p05_margin)
            assert res.min_window_margin is not None and math.isnan(res.min_window_margin)
            assert res.mean_margin is not None and math.isnan(res.mean_margin)
            assert res.low_margin_frac == 0.0
            assert math.isnan(res.to_dict()["p05_margin"])

    # +-Inf without NaN (including mixed +inf and -inf where sum() is NaN)
    for n in (5, 2048):
        lps = [-0.01] * n
        m_pos_inf = [float("inf")] + [2.0 + (i % 5) for i in range(n - 1)]
        r_pos = summarize_logprob_confidence(lps, margins=m_pos_inf)
        assert r_pos.p05_margin == _reference_p05(m_pos_inf)
        assert r_pos.low_margin_frac == 0.0
        if n == 5:
            assert r_pos.min_window_margin == float("inf")
        else:
            # 3 full [2,3,4,5,6] cycles (sum 60) + min extra element 2 => 62 / 16 = 3.875
            assert r_pos.min_window_margin == pytest.approx(3.875, abs=1e-12)

        m_neg_inf = [float("-inf")] * max(1, int(0.10 * n)) + [6.0] * (n - max(1, int(0.10 * n)))
        r_neg = summarize_logprob_confidence(lps, margins=m_neg_inf)
        assert r_neg.p05_margin == float("-inf")
        assert r_neg.min_window_margin == float("-inf")

        m_both = [float("-inf"), float("inf")] + [4.0] * (n - 2)
        r_both = summarize_logprob_confidence(lps, margins=m_both)
        assert r_both.p05_margin == _reference_p05(m_both)
        assert r_both.min_window_margin is not None and math.isnan(r_both.min_window_margin)
        assert r_both.low_margin_frac == pytest.approx(1.0 / float(n))

    for bad_thresh in (float("nan"), float("inf"), float("-inf")):
        arr = [0.5, 2.0, 5.0] * 60
        res_t = summarize_logprob_confidence([-0.01] * len(arr), margins=arr, low_margin_threshold=bad_thresh)
        assert res_t.p05_margin == _reference_p05(arr)
        assert res_t.low_margin_frac == sum(1 for x in arr if x < bad_thresh) / float(len(arr))


def test_min_window_adversarial_inf_nan_cancellation_overflow_and_van_herk() -> None:
    """Sliding-window mean resists `+Inf - +Inf`, `NaN` swallowing, `1e20`/`1e28` cancellation, and `1e308` overflow."""
    exact_cases: list[tuple[str, list[float], float]] = [
        ("inf_then_zeros", [float("inf")] + [0.0] * 31, 0.0),
        ("5s_inf_zeros", [5.0] * 20 + [float("inf")] + [0.0] * 20, 0.0),
        ("inf_5s_neginf_5s", [float("inf")] + [5.0] * 20 + [float("-inf")] + [5.0] * 20, float("-inf")),
        ("cancel_1e20", [1e20] + [10.0] * 31, 10.0),
        ("cancel_1e28", [1e28] + [5.0] * 31, 5.0),
        ("overflow_1e308", [1e308, 1e308] + [1.0] * 30, 1.0),
        ("overflow_dbl_max", [sys.float_info.max] * 32, sys.float_info.max),
        ("overflow_canceling_2e307", [2e307] * 16 + [-2e307] * 16 + [1.0] * 16, -2e307),
    ]
    for name, seq, expected in exact_cases:
        res_m = summarize_logprob_confidence([-0.01] * len(seq), margins=seq, window_size=16)
        res_lp = summarize_logprob_confidence(seq, margins=[1.0] * len(seq), window_size=16)
        if math.isinf(expected):
            assert res_m.min_window_margin == expected, name
            assert res_lp.min_window_logprob == expected, name
        else:
            assert res_m.min_window_margin == pytest.approx(expected, rel=1e-12, abs=1e-12), name
            assert res_lp.min_window_logprob == pytest.approx(expected, rel=1e-12, abs=1e-12), name

    nan_cases = [
        [float("nan")] + [10.0] * 31,
        [10.0] * 20 + [float("nan")] + [10.0] * 20,
        [10.0] * 31 + [float("nan")],
        [float("inf"), float("-inf")] + [5.0] * 30,
    ]
    for seq in nan_cases:
        res_m = summarize_logprob_confidence([-0.01] * len(seq), margins=seq, window_size=16)
        res_lp = summarize_logprob_confidence(seq, margins=[1.0] * len(seq), window_size=16)
        assert res_m.min_window_margin is not None and math.isnan(res_m.min_window_margin)
        assert math.isnan(res_lp.min_window_logprob)

    # Directly exercise the large-window O(n) Van Herk branch: (n - w + 1) * w = 2051 * 1025 > 2_000_000
    w_vh, n_vh = 1025, 3075
    assert (n_vh - w_vh + 1) * w_vh > 2_000_000
    assert _min_sliding_window_mean([float("inf")] + [0.0] * (n_vh - 1), w_vh) == pytest.approx(0.0, abs=1e-12)
    assert _min_sliding_window_mean([1e28] + [5.0] * (n_vh - 1), w_vh) == pytest.approx(5.0, rel=1e-12)
    assert _min_sliding_window_mean([1e308, 1e308] + [1.0] * (n_vh - 2), w_vh) == pytest.approx(1.0, rel=1e-12)
    assert _min_sliding_window_mean([sys.float_info.max] * n_vh, w_vh) == pytest.approx(sys.float_info.max, rel=1e-12)
    vh_fin = [4.0] * 1025 + [2.0] * 1025 + [6.0] * 1025
    assert _min_sliding_window_mean(vh_fin, w_vh) == pytest.approx(2.0, rel=1e-12)


def test_min_window_randomized_adversarial_oracle_fuzz() -> None:
    """150-trial randomized fuzz verifying `_min_sliding_window_mean` against exact Shewchuk/Inf/NaN oracle."""
    def _oracle(vals: list[float], window: int) -> float:
        n = len(vals)
        if n == 0:
            return 0.0
        w = min(max(1, int(window)), n)
        if any(math.isnan(x) for x in vals):
            return float("nan")
        best = float("inf")
        half_inv_w = 0.5 / float(w)
        for s in range(n - w + 1):
            win = vals[s : s + w]
            hp = any(x == float("inf") for x in win)
            hn = any(x == float("-inf") for x in win)
            if hp and hn:
                return float("nan")
            if hn:
                m = float("-inf")
            elif hp:
                m = float("inf")
            else:
                try:
                    m = math.fsum(win) / float(w)
                except OverflowError:
                    m = math.fsum(x * half_inv_w for x in win) * 2.0
            if m < best:
                best = m
        return best

    rng = random.Random(20261209)
    pool = [
        0.0, 1.0, -1.0, 5.0, 10.0, 1e-15, 1e4, -1e4,
        1e20, -1e20, 1e28, 1e308, -1e308, sys.float_info.max,
        float("inf"), float("-inf"), float("nan"),
    ]
    for trial in range(150):
        n = rng.choice([0, 1, 2, 5, 16, 17, 32, 48, 80])
        w = rng.choice([1, 2, 4, 16, 32, 65, max(1, n)])
        mode = trial % 3
        if mode == 0:
            arr = [rng.choice(pool[:-1]) for _ in range(n)]
        elif mode == 1:
            arr = [rng.choice(pool) for _ in range(n)]
        else:
            arr = [rng.uniform(-9999.0, 9999.0) for _ in range(n)]
        got = _min_sliding_window_mean(arr, w)
        ref = _oracle(arr, w)
        if math.isnan(ref):
            assert math.isnan(got)
        elif math.isinf(ref):
            assert got == ref
        else:
            scale = max(1.0, abs(ref), max((abs(x) for x in arr if math.isfinite(x)), default=1.0))
            tol = (1e-9 * scale) if mode == 2 else (1e-11 * max(1.0, abs(ref)))
            assert abs(got - ref) <= tol


def test_backward_compatible_json_dict_dataclass_roundtrip() -> None:
    """Legacy serialized dicts without `p05_margin` deserialize cleanly with `None`; new payloads round-trip."""
    legacy_payload = {
        "n_tokens": 32,
        "mean_logprob": -0.02,
        "mean_prob": 0.980199,
        "min_window_logprob": -0.02,
        "p05_logprob": -0.02,
        "low_conf_frac": 0.0,
        "window_size": 16,
        "low_logprob_threshold": -0.7,
        "mean_margin": 7.25,
        "min_window_margin": 5.5,
        "low_margin_frac": 0.0,
        "low_margin_threshold": 1.0,
        "mean_entropy": 0.12,
    }
    restored = LogprobConfidence(**json.loads(json.dumps(legacy_payload)))
    assert restored.p05_margin is None
    assert restored.min_window_margin == pytest.approx(5.5)
    assert "p05_margin" not in restored.to_dict()

    # Positional backward compatibility (6 required args and 13 legacy args)
    pos6 = LogprobConfidence(10, -0.05, 0.95, -0.10, -0.20, 0.0)
    assert pos6.p05_margin is None
    assert pos6.window_size == DEFAULT_CONFIDENCE_WINDOW
    assert pos6.low_logprob_threshold == DEFAULT_LOW_LOGPROB_THRESHOLD
    assert pos6.low_margin_threshold == DEFAULT_LOW_MARGIN_THRESHOLD

    pos13 = LogprobConfidence(10, -0.05, 0.95, -0.10, -0.20, 0.0, 16, -0.7, 8.0, 3.0, 0.0, 1.0, 0.1)
    assert pos13.p05_margin is None and pos13.mean_entropy == 0.1

    fresh = summarize_logprob_confidence(
        [-0.01] * 40 + [-0.30] * 10,
        probs=[0.99] * 40 + [0.74] * 10,
        margins=[10.5] * 40 + [1.25] * 10,
        entropies=[0.05] * 40 + [0.55] * 10,
    )
    fresh_dict = fresh.to_dict()
    assert fresh_dict["p05_margin"] == round(float(fresh.p05_margin), 6)
    rt = LogprobConfidence(**json.loads(json.dumps(fresh_dict)))
    assert rt.p05_margin == pytest.approx(fresh.p05_margin, abs=1e-6)
    assert rt.to_dict() == fresh_dict

    with pytest.raises(FrozenInstanceError):
        fresh.p05_margin = 0.0  # type: ignore[misc]

    # Downstream zoom gate compatibility
    ok_clean, _ = should_trigger_confidence_zoom(summarize_logprob_confidence([-0.001] * 32, margins=[10.0] * 32))
    assert ok_clean is False
    ok_low, info_low = should_trigger_confidence_zoom(
        summarize_logprob_confidence([-0.01] * 48 + [-0.05] * 16, margins=[10.0] * 48 + [1.2] * 16)
    )
    assert ok_low is True and "min_window_margin" in info_low["reasons"]


def test_p05_margin_length_invariance_and_saturation_freedom() -> None:
    """`p05_margin` stays stationary across `L = 64 -> 2048` while `min_window_margin` drifts downward."""
    rng = random.Random(20261209)
    mu, sigma = 8.0, 2.5
    theo_p05 = mu - 1.6448536269514722 * sigma
    lengths = (64, 256, 1024, 2048)
    n_trials = 100

    means_p05: dict[int, float] = {}
    means_mwm: dict[int, float] = {}
    all_log_l: list[float] = []
    all_p05: list[float] = []
    all_mwm: list[float] = []
    for L in lengths:
        p05s: list[float] = []
        mwms: list[float] = []
        for _ in range(n_trials):
            margins = [max(0.0, rng.gauss(mu, sigma)) for _ in range(L)]
            lps = [-math.log1p(math.exp(-m)) for m in margins]
            res = summarize_logprob_confidence(lps, margins=margins, window_size=16)
            assert res.p05_margin is not None and res.min_window_margin is not None
            p05s.append(res.p05_margin)
            mwms.append(res.min_window_margin)
            all_log_l.append(math.log(float(L)))
            all_p05.append(res.p05_margin)
            all_mwm.append(res.min_window_margin)
        means_p05[L] = statistics.mean(p05s)
        means_mwm[L] = statistics.mean(mwms)

    assert abs(means_p05[2048] - means_p05[64]) < 0.25
    assert abs(means_p05[2048] - means_p05[256]) < 0.12
    assert abs(means_p05[2048] - theo_p05) < 0.12
    assert abs(_pearson_r(all_log_l, all_p05)) < 0.20

    assert means_mwm[64] > means_mwm[256] > means_mwm[1024] > means_mwm[2048]
    assert (means_mwm[2048] - means_mwm[64]) < -1.0
    assert _pearson_r(all_log_l, all_mwm) < -0.70

    # Saturation freedom vs p05_logprob on confident margin distributions
    m_clean = [max(0.0, rng.gauss(10.0, 1.2)) for _ in range(512)]
    m_border = [max(0.0, rng.gauss(6.5, 1.0)) for _ in range(512)]
    r_clean = summarize_logprob_confidence([-math.log1p(math.exp(-m)) for m in m_clean], margins=m_clean)
    r_border = summarize_logprob_confidence([-math.log1p(math.exp(-m)) for m in m_border], margins=m_border)
    assert r_clean.p05_logprob > -0.01 and r_border.p05_logprob > -0.01
    assert abs(r_clean.p05_logprob - r_border.p05_logprob) < 0.01
    assert r_clean.p05_margin is not None and r_border.p05_margin is not None
    assert (r_clean.p05_margin - r_border.p05_margin) > 2.5
