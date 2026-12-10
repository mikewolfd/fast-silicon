"""Thin 3D OCR Split-CRC calibrator over `(min_window_margin, D_clust, table_row_alignment_drift)`.

Reuses `fast_shared.conformal_ltt` directly (ZERO duplicated LTT, Pareto frontier, MTP,
crossover-law, or Clopper-Pearson code; ZERO `mlx` or `fast_decision_models` imports).

3D OCR auto-accept policy `lambda = (tau_margin, tau_d_clust, use_table_drift)`:
  - Auto-accept (do NOT escalate) page `i` iff:
      `min_window_margin_i >= tau_margin`
      AND `d_clust_i < tau_d_clust`
      AND `(not use_table_drift or not table_drift_i)`
  - Selective unescalated error risk:
      `R(lambda) = P(page_bad_i = 1 | auto_accepted_i = 1) <= r_target`
    certified with exact finite-sample `FWER <= alpha` via:
      - Full-`alpha` `pareto_ltt_fst` whenever an external disjoint dev proxy is provided OR
        `N_cal < crossover_floor` (e.g., `N = 80..160` at `r_target = 0.05` on `M = 256` tuples,
        where full-sample Bonferroni requires `>= 167` zero-error pages while FST requires `59`),
      - Full-sample `Grid-Bonf` (`mtp_bonferroni`) automatically when `N_cal >= crossover_floor`
        (or `M <= M_crit_kl_fst`) with no external dev proxy.
  - Fails closed (`should_auto_accept_ocr_page -> False`, `should_escalate_ocr_page -> True`)
    whenever uncertified or any runtime page signal is missing or non-finite.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from typing import TYPE_CHECKING, Any, Literal

from fast_shared.conformal_ltt import (
    CascadeRouteDecision,
    CrossoverLawDiagnostics,
    ExactBinomialPValueTable,
    ParetoLttFstResult,
    _coerce_1d_bool,
    _coerce_finite_1d_float64,
    _is_bool_like,
    _validate_unique_ids,
    _validate_unit_open,
    clopper_pearson_upper,
    compute_cascade_crossover_law,
    mtp_bonferroni,
    mtp_weighted_holm,
    pareto_ltt_fst,
    select_cascade_calibration_route,
    validate_disjoint_splits,
    verify_binomial_table_parity,
)

if TYPE_CHECKING:
    import numpy as np


def _np() -> Any:
    import numpy as np

    return np


OCR_3D_CALIBRATION_SCHEMA_VERSION: int = 1
DEFAULT_OCR_MARGIN_GRID: tuple[float, ...] = tuple(1.0 + (4.5 * i) / 15.0 for i in range(16))
DEFAULT_OCR_D_CLUST_GRID: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 1.01)
DEFAULT_OCR_TABLE_DRIFT_GRID: tuple[bool, ...] = (True, False)

OcrRouteMethod = Literal["auto", "pareto_ltt_fst", "grid_bonf", "grid_holm"]


def _encode_json_float(val: float) -> float | dict[str, str]:
    fv = float(val)
    if math.isnan(fv):
        raise ValueError("Cannot serialize NaN threshold to RFC 8259 JSON.")
    if math.isinf(fv):
        return {"kind": "pos_inf" if fv > 0.0 else "neg_inf"}
    return fv


def _decode_json_float(raw: Any, *, name: str) -> float:
    if isinstance(raw, Mapping):
        kind = raw.get("kind")
        if kind == "pos_inf":
            return math.inf
        if kind == "neg_inf":
            return -math.inf
        raise ValueError(f"Unsupported serialized float marker for {name}: {raw!r}.")
    if _is_bool_like(raw):
        raise ValueError(f"{name} cannot be bool, got {raw!r}.")
    fv = float(raw)
    if math.isnan(fv):
        raise ValueError(f"{name} cannot be NaN.")
    return fv


@dataclass(frozen=True)
class Ocr3DGridSpec:
    """Candidate threshold grid over `(tau_margin, tau_d_clust, use_table_drift)` (default `16 x 8 x 2 = 256`)."""

    margin_grid: tuple[float, ...] = DEFAULT_OCR_MARGIN_GRID
    d_clust_grid: tuple[float, ...] = DEFAULT_OCR_D_CLUST_GRID
    use_table_drift_grid: tuple[bool, ...] = DEFAULT_OCR_TABLE_DRIFT_GRID

    def __post_init__(self) -> None:
        if len(self.margin_grid) < 1 or len(self.d_clust_grid) < 1 or len(self.use_table_drift_grid) < 1:
            raise ValueError("All 3 OCR grid axes must be non-empty.")
        m_clean: list[float] = []
        for idx, v in enumerate(self.margin_grid):
            if _is_bool_like(v):
                raise ValueError(f"margin_grid[{idx}] cannot be bool.")
            fv = float(v)
            if math.isnan(fv):
                raise ValueError(f"margin_grid[{idx}] cannot be NaN.")
            m_clean.append(fv)
        d_clean: list[float] = []
        for idx, v in enumerate(self.d_clust_grid):
            if _is_bool_like(v):
                raise ValueError(f"d_clust_grid[{idx}] cannot be bool.")
            fv = float(v)
            if math.isnan(fv):
                raise ValueError(f"d_clust_grid[{idx}] cannot be NaN.")
            d_clean.append(fv)
        u_clean: list[bool] = []
        for idx, v in enumerate(self.use_table_drift_grid):
            if not _is_bool_like(v):
                raise ValueError(f"use_table_drift_grid[{idx}] must be bool, got {v!r}.")
            u_clean.append(bool(v))
        object.__setattr__(self, "margin_grid", tuple(m_clean))
        object.__setattr__(self, "d_clust_grid", tuple(d_clean))
        object.__setattr__(self, "use_table_drift_grid", tuple(u_clean))

    @property
    def grid_size(self) -> int:
        return len(self.margin_grid) * len(self.d_clust_grid) * len(self.use_table_drift_grid)

    def tuples(self) -> list[tuple[float, float, bool]]:
        return [
            (tm, td, ud)
            for tm in self.margin_grid
            for td in self.d_clust_grid
            for ud in self.use_table_drift_grid
        ]


@dataclass(frozen=True)
class Ocr3DThresholds:
    """Lossless IEEE-754 float64 3D OCR auto-accept threshold tuple `(tau_margin, tau_d_clust, use_table_drift)`."""

    tau_margin: float
    tau_d_clust: float
    use_table_drift: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_margin": _encode_json_float(self.tau_margin),
            "tau_d_clust": _encode_json_float(self.tau_d_clust),
            "use_table_drift": bool(self.use_table_drift),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Ocr3DThresholds:
        ud = data.get("use_table_drift")
        if not isinstance(ud, bool):
            raise ValueError(f"use_table_drift must be bool, got {ud!r}.")
        return cls(
            tau_margin=_decode_json_float(data["tau_margin"], name="tau_margin"),
            tau_d_clust=_decode_json_float(data["tau_d_clust"], name="tau_d_clust"),
            use_table_drift=ud,
        )


@dataclass(frozen=True)
class Ocr3DRouteDecision:
    """Pre-data (zero-leakage) route decision for 3D OCR Split-CRC."""

    route: str  # "pareto_ltt_fst" | "grid_bonf"
    reason: str
    crossover_floor: int
    feasible: bool
    min_n_required: int
    diagnostics: CrossoverLawDiagnostics


@dataclass(frozen=True)
class Ocr3DCalibrationResult:
    """Joint FWER-certified 3D OCR Split-CRC calibration result (lossless float64, fail-closed)."""

    certified: bool
    thresholds: Ocr3DThresholds | None
    route: str
    route_reason: str
    executed_branch: str
    crossover_floor: int
    n_certified_set: int
    frontier_size: int
    n_design_used: int
    n_cal_used: int
    r_target: float
    alpha: float
    feasible: bool
    min_n_required: int
    cal_auto_accept_coverage: float
    cal_n_accepted: int
    cal_n_errors: int
    cal_empirical_error: float | None
    cal_error_ucb: float | None
    diagnostics: CrossoverLawDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": OCR_3D_CALIBRATION_SCHEMA_VERSION,
            "certified": bool(self.certified),
            "thresholds": self.thresholds.to_dict() if self.thresholds is not None else None,
            "route": str(self.route),
            "route_reason": str(self.route_reason),
            "executed_branch": str(self.executed_branch),
            "crossover_floor": int(self.crossover_floor),
            "n_certified_set": int(self.n_certified_set),
            "frontier_size": int(self.frontier_size),
            "n_design_used": int(self.n_design_used),
            "n_cal_used": int(self.n_cal_used),
            "r_target": float(self.r_target),
            "alpha": float(self.alpha),
            "feasible": bool(self.feasible),
            "min_n_required": int(self.min_n_required),
            "cal_auto_accept_coverage": float(self.cal_auto_accept_coverage),
            "cal_n_accepted": int(self.cal_n_accepted),
            "cal_n_errors": int(self.cal_n_errors),
            "cal_empirical_error": (
                float(self.cal_empirical_error) if self.cal_empirical_error is not None else None
            ),
            "cal_error_ucb": float(self.cal_error_ucb) if self.cal_error_ucb is not None else None,
            "diagnostics": {
                "n_total": int(self.diagnostics.n_total),
                "grid_size_total": int(self.diagnostics.grid_size_total),
                "alpha": float(self.diagnostics.alpha),
                "design_frac": float(self.diagnostics.design_frac),
                "r_min": float(self.diagnostics.r_min),
                "max_frontier": int(self.diagnostics.max_frontier),
                "m_grid_min0": int(self.diagnostics.m_grid_min0),
                "m_fst_min0": int(self.diagnostics.m_fst_min0),
                "n_fst_min0": int(self.diagnostics.n_fst_min0),
                "m_crit_kl_fst": _encode_json_float(self.diagnostics.m_crit_kl_fst),
                "m_crit_kl_cyclic": _encode_json_float(self.diagnostics.m_crit_kl_cyclic),
                "n_grid_viable": int(self.diagnostics.n_grid_viable),
                "n_crit_design": int(self.diagnostics.n_crit_design),
                "kl_sample_ratio_grid_over_fst": float(self.diagnostics.kl_sample_ratio_grid_over_fst),
                "feasible_grid": bool(self.diagnostics.feasible_grid),
                "feasible_fst": bool(self.diagnostics.feasible_fst),
                "min_n_required": int(self.diagnostics.min_n_required),
                "feasible": bool(self.diagnostics.feasible),
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Ocr3DCalibrationResult:
        raw_sv = data.get("schema_version")
        if _is_bool_like(raw_sv) or not isinstance(raw_sv, numbers.Integral) or int(raw_sv) != OCR_3D_CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported OCR 3D calibration schema_version={raw_sv!r}.")
        raw_t = data.get("thresholds")
        thresholds = Ocr3DThresholds.from_dict(raw_t) if raw_t is not None else None
        raw_d = data["diagnostics"]
        r_target = _validate_unit_open(data["r_target"], name="r_target")
        alpha = _validate_unit_open(data["alpha"], name="alpha")
        diag = CrossoverLawDiagnostics(
            n_total=int(raw_d["n_total"]),
            grid_size_total=int(raw_d["grid_size_total"]),
            alpha=_validate_unit_open(raw_d["alpha"], name="diagnostics.alpha"),
            design_frac=_validate_unit_open(raw_d["design_frac"], name="diagnostics.design_frac"),
            r_min=_validate_unit_open(raw_d["r_min"], name="diagnostics.r_min"),
            max_frontier=int(raw_d["max_frontier"]),
            m_grid_min0=int(raw_d["m_grid_min0"]),
            m_fst_min0=int(raw_d["m_fst_min0"]),
            n_fst_min0=int(raw_d["n_fst_min0"]),
            m_crit_kl_fst=_decode_json_float(raw_d["m_crit_kl_fst"], name="diagnostics.m_crit_kl_fst"),
            m_crit_kl_cyclic=_decode_json_float(raw_d["m_crit_kl_cyclic"], name="diagnostics.m_crit_kl_cyclic"),
            n_grid_viable=int(raw_d["n_grid_viable"]),
            n_crit_design=int(raw_d["n_crit_design"]),
            kl_sample_ratio_grid_over_fst=_decode_json_float(
                raw_d["kl_sample_ratio_grid_over_fst"], name="diagnostics.kl_sample_ratio_grid_over_fst"
            ),
            feasible_grid=bool(raw_d["feasible_grid"]),
            feasible_fst=bool(raw_d["feasible_fst"]),
            min_n_required=int(raw_d["min_n_required"]),
            feasible=bool(raw_d["feasible"]),
        )
        certified = bool(data["certified"])
        if certified and thresholds is None:
            raise ValueError("Certified Ocr3DCalibrationResult must include thresholds.")
        cal_cov = _decode_json_float(data["cal_auto_accept_coverage"], name="cal_auto_accept_coverage")
        cal_emp = (
            _decode_json_float(data["cal_empirical_error"], name="cal_empirical_error")
            if data.get("cal_empirical_error") is not None
            else None
        )
        cal_ucb = (
            _decode_json_float(data["cal_error_ucb"], name="cal_error_ucb")
            if data.get("cal_error_ucb") is not None
            else None
        )
        return cls(
            certified=certified,
            thresholds=thresholds,
            route=str(data["route"]),
            route_reason=str(data["route_reason"]),
            executed_branch=str(data["executed_branch"]),
            crossover_floor=int(data["crossover_floor"]),
            n_certified_set=int(data["n_certified_set"]),
            frontier_size=int(data["frontier_size"]),
            n_design_used=int(data["n_design_used"]),
            n_cal_used=int(data["n_cal_used"]),
            r_target=r_target,
            alpha=alpha,
            feasible=bool(data["feasible"]),
            min_n_required=int(data["min_n_required"]),
            cal_auto_accept_coverage=cal_cov,
            cal_n_accepted=int(data["cal_n_accepted"]),
            cal_n_errors=int(data["cal_n_errors"]),
            cal_empirical_error=cal_emp,
            cal_error_ucb=cal_ucb,
            diagnostics=diag,
        )


def select_ocr_3d_calibration_route(
    *,
    n_cal: int,
    grid_size: int = 256,
    r_target: float = 0.05,
    alpha: float = 0.05,
    design_frac: float = 0.25,
    has_dev_proxy: bool = False,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
) -> Ocr3DRouteDecision:
    """Pre-data (zero-leakage) router for 3D OCR Split-CRC delegating to `select_cascade_calibration_route`.

    Routes strictly from pre-data metadata:
      1. External disjoint dev proxy (`has_dev_proxy=True`) -> `pareto_ltt_fst` (zero split tax).
      2. Tiny grid (`M <= M_crit_kl_fst`) -> `grid_bonf` (no sample-split waste).
      3. Single pool with `n_cal >= crossover_floor` (`n_grid_viable`) -> `grid_bonf` (full-sample).
      4. Small single pool (`n_cal < crossover_floor`) -> `pareto_ltt_fst` (breaks Bonferroni floor).
    """
    base_dec: CascadeRouteDecision = select_cascade_calibration_route(
        n_total=n_cal,
        grid_size_total=grid_size,
        r_e2e=r_target,
        alpha=alpha,
        design_frac=design_frac,
        r_s1=None,
        has_dev_proxy=has_dev_proxy,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
    )
    diag = base_dec.diagnostics
    crossover_floor = diag.n_grid_viable

    if has_dev_proxy:
        return Ocr3DRouteDecision(
            route="pareto_ltt_fst",
            reason=base_dec.reason,
            crossover_floor=crossover_floor,
            feasible=(diag.n_total >= diag.m_fst_min0),
            min_n_required=diag.m_fst_min0,
            diagnostics=diag,
        )
    if float(diag.grid_size_total) <= diag.m_crit_kl_fst:
        return Ocr3DRouteDecision(
            route="grid_bonf",
            reason=base_dec.reason,
            crossover_floor=crossover_floor,
            feasible=(diag.n_total >= diag.m_grid_min0),
            min_n_required=diag.m_grid_min0,
            diagnostics=diag,
        )
    if diag.n_total >= crossover_floor:
        return Ocr3DRouteDecision(
            route="grid_bonf",
            reason="above_crossover_floor_full_sample_grid_bonf",
            crossover_floor=crossover_floor,
            feasible=(diag.n_total >= diag.m_grid_min0),
            min_n_required=diag.m_grid_min0,
            diagnostics=diag,
        )
    return Ocr3DRouteDecision(
        route="pareto_ltt_fst",
        reason="below_crossover_floor_split_pareto_ltt_fst",
        crossover_floor=crossover_floor,
        feasible=(diag.n_total >= diag.n_fst_min0),
        min_n_required=diag.n_fst_min0,
        diagnostics=diag,
    )


def evaluate_ocr_3d_grid(
    min_window_margins: np.ndarray,
    d_clust_scores: np.ndarray,
    table_drift_flags: np.ndarray,
    page_ok: np.ndarray,
    grid_spec: Ocr3DGridSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked vectorized exact evaluation over all `G_m * G_d * G_u` 3D OCR threshold tuples.

    Returns `(n_accepted, n_errors, coverage)` each shape `[M]` in `(margin, d_clust, use_drift)` order.
    """
    np = _np()
    n = int(min_window_margins.shape[0])
    g_m = np.asarray(grid_spec.margin_grid, dtype=np.float64)
    g_d = np.asarray(grid_spec.d_clust_grid, dtype=np.float64)
    g_u = grid_spec.use_table_drift_grid
    gm, gd, gu = int(g_m.shape[0]), int(g_d.shape[0]), len(g_u)

    cnt = np.zeros((gm, gd, gu), dtype=np.int64)
    err = np.zeros((gm, gd, gu), dtype=np.int64)
    chunk_sz = 4096

    for start in range(0, n, chunk_sz):
        end = min(n, start + chunk_sz)
        m_c = min_window_margins[start:end]
        d_c = d_clust_scores[start:end]
        dr_c = table_drift_flags[start:end]
        bad_c = (~page_ok[start:end]).astype(np.float64)

        ok_m_f = (m_c[None, :] >= g_m[:, None]).astype(np.float64)  # [gm, C]
        ok_m_bad = ok_m_f * bad_c[None, :]
        ok_d = d_c[None, :] < g_d[:, None]  # [gd, C]

        for u_idx, use_drift in enumerate(g_u):
            if use_drift:
                ok_du_f = (ok_d & (~dr_c)[None, :]).astype(np.float64)
            else:
                ok_du_f = ok_d.astype(np.float64)
            cnt[:, :, u_idx] += np.rint(ok_m_f @ ok_du_f.T).astype(np.int64)
            err[:, :, u_idx] += np.rint(ok_m_bad @ ok_du_f.T).astype(np.int64)

    n_acc = cnt.reshape(-1)
    n_err = err.reshape(-1)
    cov = n_acc.astype(np.float64) / float(n)
    return n_acc, n_err, cov


def calibrate_ocr_3d_split_crc(
    min_window_margins: Sequence[float] | Any,
    d_clust_scores: Sequence[float] | Any,
    table_drift_flags: Sequence[bool] | Any,
    page_ok: Sequence[bool] | Any,
    *,
    r_target: float = 0.05,
    alpha: float = 0.05,
    grid_spec: Ocr3DGridSpec | None = None,
    dev_min_window_margins: Sequence[float] | Any | None = None,
    dev_d_clust_scores: Sequence[float] | Any | None = None,
    dev_table_drift_flags: Sequence[bool] | Any | None = None,
    dev_page_ok: Sequence[bool] | Any | None = None,
    dev_page_ids: Sequence[Any] | None = None,
    cal_page_ids: Sequence[Any] | None = None,
    design_frac: float = 0.25,
    max_frontier: int = 16,
    grid_viability_mult: float = 2.0,
    route_method: OcrRouteMethod = "auto",
    split_seed: int = 42,
) -> Ocr3DCalibrationResult:
    """Calibrate 3D OCR auto-accept thresholds `(tau_margin, tau_d_clust, use_table_drift)` with `FWER <= alpha`.

    Delegates all binomial p-values, Pareto frontier extraction, FST, Bonferroni/Holm testing,
    crossover-floor routing, and disjoint-split validation directly to `fast_shared.conformal_ltt`.
    """
    np = _np()
    if route_method not in ("auto", "pareto_ltt_fst", "grid_bonf", "grid_holm"):
        raise ValueError(
            f"Unsupported route_method={route_method!r}; expected 'auto', 'pareto_ltt_fst', 'grid_bonf', or 'grid_holm'."
        )
    if _is_bool_like(split_seed) or not isinstance(split_seed, numbers.Integral):
        raise ValueError(f"split_seed must be an integer, got {split_seed!r}.")

    spec = grid_spec if grid_spec is not None else Ocr3DGridSpec()
    grid_tuples = spec.tuples()
    m_grid = spec.grid_size

    cal_m = _coerce_finite_1d_float64(min_window_margins, name="min_window_margins")
    cal_d = _coerce_finite_1d_float64(d_clust_scores, name="d_clust_scores")
    cal_dr = _coerce_1d_bool(table_drift_flags, name="table_drift_flags")
    cal_ok = _coerce_1d_bool(page_ok, name="page_ok")

    n_cal = int(cal_m.shape[0])
    if n_cal < 2:
        raise ValueError(f"Calibration pool must have at least 2 pages, got {n_cal}.")
    if int(cal_d.shape[0]) != n_cal or int(cal_dr.shape[0]) != n_cal or int(cal_ok.shape[0]) != n_cal:
        raise ValueError("min_window_margins, d_clust_scores, table_drift_flags, and page_ok must match in length.")

    dev_inputs = (dev_min_window_margins, dev_d_clust_scores, dev_table_drift_flags, dev_page_ok)
    n_dev_present = sum(x is not None for x in dev_inputs)
    if n_dev_present not in (0, 4):
        raise ValueError(
            "dev_min_window_margins, dev_d_clust_scores, dev_table_drift_flags, and dev_page_ok "
            "must either all be provided or all be None."
        )
    has_dev = n_dev_present == 4

    dev_m: np.ndarray | None = None
    dev_d: np.ndarray | None = None
    dev_dr: np.ndarray | None = None
    dev_ok: np.ndarray | None = None
    n_dev = 0
    if has_dev:
        dev_m = _coerce_finite_1d_float64(dev_min_window_margins, name="dev_min_window_margins")
        dev_d = _coerce_finite_1d_float64(dev_d_clust_scores, name="dev_d_clust_scores")
        dev_dr = _coerce_1d_bool(dev_table_drift_flags, name="dev_table_drift_flags")
        dev_ok = _coerce_1d_bool(dev_page_ok, name="dev_page_ok")
        n_dev = int(dev_m.shape[0])
        if n_dev < 1:
            raise ValueError(f"External dev proxy must have at least 1 page, got {n_dev}.")
        if int(dev_d.shape[0]) != n_dev or int(dev_dr.shape[0]) != n_dev or int(dev_ok.shape[0]) != n_dev:
            raise ValueError("All dev_* arrays must have identical length N_dev.")
        validate_disjoint_splits(
            (dev_min_window_margins, dev_d_clust_scores, dev_table_drift_flags, dev_page_ok),
            (min_window_margins, d_clust_scores, table_drift_flags, page_ok),
            dev_coerced_arrays=(dev_m, dev_d, dev_dr, dev_ok),
            cal_coerced_arrays=(cal_m, cal_d, cal_dr, cal_ok),
            n_design=n_dev,
            n_cal=n_cal,
            dev_ids=dev_page_ids,
            cal_ids=cal_page_ids,
            context="calibrate_ocr_3d_split_crc",
        )
    else:
        if dev_page_ids is not None:
            raise ValueError("dev_page_ids cannot be provided without dev_* arrays.")
        if cal_page_ids is not None:
            _validate_unique_ids(
                cal_page_ids,
                expected_len=n_cal,
                name="cal_page_ids",
                context="calibrate_ocr_3d_split_crc",
            )

    route_dec = select_ocr_3d_calibration_route(
        n_cal=n_cal,
        grid_size=m_grid,
        r_target=r_target,
        alpha=alpha,
        design_frac=design_frac,
        has_dev_proxy=has_dev,
        max_frontier=max_frontier,
        grid_viability_mult=grid_viability_mult,
    )
    diag = route_dec.diagnostics
    chosen_route = route_dec.route if route_method == "auto" else route_method
    chosen_reason = route_dec.reason if route_method == "auto" else f"explicit_override_{route_method}"

    if chosen_route in ("grid_bonf", "grid_holm"):
        n_acc, n_err, cov = evaluate_ocr_3d_grid(cal_m, cal_d, cal_dr, cal_ok, spec)
        pvals = ExactBinomialPValueTable(n_cal, diag.r_min).pvalue_vec(n_err, n_acc)
        rej = mtp_bonferroni(pvals, diag.alpha) if chosen_route == "grid_bonf" else mtp_weighted_holm(pvals, diag.alpha)
        cert_ids = np.flatnonzero(rej)
        min_req = diag.m_grid_min0
        feasible = n_cal >= min_req
        if cert_ids.size == 0:
            return Ocr3DCalibrationResult(
                certified=False,
                thresholds=None,
                route=chosen_route,
                route_reason=chosen_reason,
                executed_branch=chosen_route,
                crossover_floor=route_dec.crossover_floor,
                n_certified_set=0,
                frontier_size=m_grid,
                n_design_used=0,
                n_cal_used=n_cal,
                r_target=diag.r_min,
                alpha=diag.alpha,
                feasible=feasible,
                min_n_required=min_req,
                cal_auto_accept_coverage=0.0,
                cal_n_accepted=0,
                cal_n_errors=0,
                cal_empirical_error=None,
                cal_error_ucb=None,
                diagnostics=diag,
            )
        best_pos = int(np.argmax(cov[cert_ids]))
        best_idx = int(cert_ids[best_pos])
        tm, td, ud = grid_tuples[best_idx]
        acc_sel = int(n_acc[best_idx])
        err_sel = int(n_err[best_idx])
        if chosen_route == "grid_bonf":
            eff_level = diag.alpha / float(m_grid)
        else:
            order = np.argsort(pvals, kind="mergesort")
            pos = int(np.flatnonzero(order == best_idx)[0])
            eff_level = diag.alpha / float(m_grid - pos)
        err_ucb = clopper_pearson_upper(err_sel, acc_sel, eff_level) if acc_sel > 0 else 1.0
        return Ocr3DCalibrationResult(
            certified=True,
            thresholds=Ocr3DThresholds(tau_margin=tm, tau_d_clust=td, use_table_drift=ud),
            route=chosen_route,
            route_reason=chosen_reason,
            executed_branch=chosen_route,
            crossover_floor=route_dec.crossover_floor,
            n_certified_set=int(cert_ids.size),
            frontier_size=m_grid,
            n_design_used=0,
            n_cal_used=n_cal,
            r_target=diag.r_min,
            alpha=diag.alpha,
            feasible=feasible,
            min_n_required=min_req,
            cal_auto_accept_coverage=float(cov[best_idx]),
            cal_n_accepted=acc_sel,
            cal_n_errors=err_sel,
            cal_empirical_error=(float(err_sel) / float(acc_sel)) if acc_sel > 0 else None,
            cal_error_ucb=err_ucb,
            diagnostics=diag,
        )

    # Disjoint two-split Pareto-LTT-FST (zero duplicate LTT logic — calls `fast_shared.conformal_ltt.pareto_ltt_fst`).
    if has_dev:
        assert dev_m is not None and dev_d is not None and dev_dr is not None and dev_ok is not None
        d_m, d_d, d_dr, d_ok = dev_m, dev_d, dev_dr, dev_ok
        c_m, c_d, c_dr, c_ok = cal_m, cal_d, cal_dr, cal_ok
        branch_name = "pareto_ltt_fst_devproxy"
        min_req = diag.m_fst_min0
        feasible = n_cal >= min_req
    else:
        # Exact `n_cal_split = floor(n_cal * (1 - rho))` matches `n_fst_min0 = ceil(m_fst_min0 / (1 - rho))`.
        n_cal_split = max(1, min(n_cal - 1, int(math.floor(float(n_cal) * (1.0 - diag.design_frac)))))
        n_des = n_cal - n_cal_split
        perm = np.random.default_rng(int(split_seed)).permutation(n_cal)
        d_idx = perm[:n_des]
        c_idx = perm[n_des:]
        d_m, d_d, d_dr, d_ok = cal_m[d_idx], cal_d[d_idx], cal_dr[d_idx], cal_ok[d_idx]
        c_m, c_d, c_dr, c_ok = cal_m[c_idx], cal_d[c_idx], cal_dr[c_idx], cal_ok[c_idx]
        branch_name = "pareto_ltt_fst_split"
        min_req = diag.n_fst_min0
        feasible = n_cal >= min_req

    nd = int(d_m.shape[0])
    nc = int(c_m.shape[0])
    d_acc, d_err, d_cov = evaluate_ocr_3d_grid(d_m, d_d, d_dr, d_ok, spec)
    d_pvals = ExactBinomialPValueTable(nd, diag.r_min).pvalue_vec(d_err, d_acc)

    c_acc, c_err, c_cov = evaluate_ocr_3d_grid(c_m, c_d, c_dr, c_ok, spec)
    c_pvals = ExactBinomialPValueTable(nc, diag.r_min).pvalue_vec(c_err, c_acc)

    fst_res = pareto_ltt_fst(
        d_pvals,
        d_cov,
        c_pvals,
        c_cov,
        alpha=diag.alpha,
        max_frontier=diag.max_frontier,
        r_target=diag.r_min,
        n_design=nd,
        n_cal=nc,
        cal_n_ans=c_acc,
        cal_n_err=c_err,
        _prevalidated_disjoint=True,
    )
    if not fst_res.certified or fst_res.chosen_index is None:
        return Ocr3DCalibrationResult(
            certified=False,
            thresholds=None,
            route=chosen_route,
            route_reason=chosen_reason,
            executed_branch=branch_name,
            crossover_floor=route_dec.crossover_floor,
            n_certified_set=0,
            frontier_size=fst_res.frontier_size,
            n_design_used=nd,
            n_cal_used=nc,
            r_target=diag.r_min,
            alpha=diag.alpha,
            feasible=feasible,
            min_n_required=min_req,
            cal_auto_accept_coverage=0.0,
            cal_n_accepted=0,
            cal_n_errors=0,
            cal_empirical_error=None,
            cal_error_ucb=None,
            diagnostics=diag,
        )

    best_idx = fst_res.chosen_index
    tm, td, ud = grid_tuples[best_idx]
    acc_sel = int(c_acc[best_idx])
    err_sel = int(c_err[best_idx])
    return Ocr3DCalibrationResult(
        certified=True,
        thresholds=Ocr3DThresholds(tau_margin=tm, tau_d_clust=td, use_table_drift=ud),
        route=chosen_route,
        route_reason=chosen_reason,
        executed_branch=branch_name,
        crossover_floor=route_dec.crossover_floor,
        n_certified_set=fst_res.n_certified_set,
        frontier_size=fst_res.frontier_size,
        n_design_used=nd,
        n_cal_used=nc,
        r_target=diag.r_min,
        alpha=diag.alpha,
        feasible=feasible,
        min_n_required=min_req,
        cal_auto_accept_coverage=float(c_cov[best_idx]),
        cal_n_accepted=acc_sel,
        cal_n_errors=err_sel,
        cal_empirical_error=(float(err_sel) / float(acc_sel)) if acc_sel > 0 else None,
        cal_error_ucb=fst_res.chosen_error_ucb,
        diagnostics=diag,
    )


def should_auto_accept_ocr_page(
    calibration: Ocr3DCalibrationResult,
    *,
    min_window_margin: float | None,
    d_clust: float | None,
    table_drift: bool | None = False,
) -> bool:
    """Return True iff the page is certified for auto-accept (strictly fail-closed on uncertified/missing/NaN)."""
    if not calibration.certified or calibration.thresholds is None:
        return False
    if min_window_margin is None or d_clust is None:
        return False
    if _is_bool_like(min_window_margin) or _is_bool_like(d_clust):
        raise ValueError("min_window_margin and d_clust cannot be bool.")
    mf = float(min_window_margin)
    df = float(d_clust)
    if not (math.isfinite(mf) and math.isfinite(df)):
        return False
    th = calibration.thresholds
    if th.use_table_drift:
        if table_drift is None or bool(table_drift):
            return False
    return (mf >= th.tau_margin) and (df < th.tau_d_clust)


def should_escalate_ocr_page(
    calibration: Ocr3DCalibrationResult,
    *,
    min_window_margin: float | None,
    d_clust: float | None,
    table_drift: bool | None = False,
) -> bool:
    """Return True iff the page MUST escalate (complement of `should_auto_accept_ocr_page`, fail-closed)."""
    return not should_auto_accept_ocr_page(
        calibration,
        min_window_margin=min_window_margin,
        d_clust=d_clust,
        table_drift=table_drift,
    )


__all__ = [
    "DEFAULT_OCR_D_CLUST_GRID",
    "DEFAULT_OCR_MARGIN_GRID",
    "DEFAULT_OCR_TABLE_DRIFT_GRID",
    "OCR_3D_CALIBRATION_SCHEMA_VERSION",
    "CrossoverLawDiagnostics",
    "Ocr3DCalibrationResult",
    "Ocr3DGridSpec",
    "Ocr3DRouteDecision",
    "Ocr3DThresholds",
    "OcrRouteMethod",
    "ParetoLttFstResult",
    "calibrate_ocr_3d_split_crc",
    "compute_cascade_crossover_law",
    "evaluate_ocr_3d_grid",
    "pareto_ltt_fst",
    "select_cascade_calibration_route",
    "select_ocr_3d_calibration_route",
    "should_auto_accept_ocr_page",
    "should_escalate_ocr_page",
    "verify_binomial_table_parity",
]
