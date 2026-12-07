"""Shared chip-aware acceptance-rate circuit breaker for speculative decoding (`fs-0a03` / `fs-ag7o`)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from .hw_check import probe_host_hardware, supports_apple10_nax

_CACHED_HOST_HW: dict[str, Any] | None = None


def clear_mtp_breaker_hw_cache() -> None:
    """Clear the cached host hardware probe (used by unit tests)."""
    global _CACHED_HOST_HW
    _CACHED_HOST_HW = None


def _get_host_hw() -> dict[str, Any]:
    global _CACHED_HOST_HW
    if _CACHED_HOST_HW is None:
        _CACHED_HOST_HW = probe_host_hardware()
    return _CACHED_HOST_HW


def is_apple9_hw(hw: dict[str, Any]) -> bool:
    """Positively identify Apple9 (M4-family) Silicon; a false NAX probe never implies M4."""
    sys_name = hw.get("system")
    machine = hw.get("machine")
    if sys_name is not None and sys_name != "Darwin":
        return False
    if machine is not None and machine != "arm64":
        return False
    gpu_fam = str(hw.get("gpu_family") or "")
    brand = str(hw.get("brand") or "")
    arch = str(hw.get("mlx_architecture") or "")
    return gpu_fam == "Apple9" or "M4" in brand or arch.startswith("applegpu_g16")


@dataclass(frozen=True)
class MtpCircuitBreakerConfig:
    """Deterministic acceptance-rate circuit breaker settings for `speculative='auto'`."""

    min_rounds: int = 4
    window_size: int = 6
    min_tokens_per_round: float = 1.90
    max_zero_accept_streak: int = 4

    def __post_init__(self) -> None:
        if self.min_rounds < 1:
            raise ValueError(f"min_rounds must be >= 1; got {self.min_rounds}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1; got {self.window_size}")
        if self.min_tokens_per_round < 1.0:
            raise ValueError(
                f"min_tokens_per_round must be >= 1.0; got {self.min_tokens_per_round}"
            )
        if self.max_zero_accept_streak < 1:
            raise ValueError(
                f"max_zero_accept_streak must be >= 1; got {self.max_zero_accept_streak}"
            )


def recommended_mtp_breaker_config(
    *,
    has_grammar: bool = False,
    single_submission: bool = False,
    apple10_nax: bool | None = None,
    hw: dict[str, Any] | None = None,
) -> MtpCircuitBreakerConfig:
    """Return chip- and mode-aware break-even circuit breaker thresholds for `auto` speculative decoding."""
    info = hw if hw is not None else _get_host_hw()
    is_a10 = apple10_nax if apple10_nax is not None else bool(supports_apple10_nax(info))
    if has_grammar:
        if is_a10:
            return MtpCircuitBreakerConfig(
                min_rounds=6,
                window_size=8,
                min_tokens_per_round=1.75,
                max_zero_accept_streak=6,
            )
        if is_apple9_hw(info):
            return MtpCircuitBreakerConfig(
                min_rounds=6,
                window_size=8,
                min_tokens_per_round=1.55,
                max_zero_accept_streak=6,
            )
        return MtpCircuitBreakerConfig(
            min_rounds=6,
            window_size=8,
            min_tokens_per_round=1.60,
            max_zero_accept_streak=6,
        )
    if is_a10:
        return MtpCircuitBreakerConfig(
            min_rounds=4,
            window_size=6,
            min_tokens_per_round=1.90 if single_submission else 2.15,
            max_zero_accept_streak=4,
        )
    if is_apple9_hw(info):
        return MtpCircuitBreakerConfig(
            min_rounds=4,
            window_size=6,
            min_tokens_per_round=1.65 if single_submission else 1.80,
            max_zero_accept_streak=4,
        )
    return MtpCircuitBreakerConfig(
        min_rounds=4,
        window_size=6,
        min_tokens_per_round=1.90,
        max_zero_accept_streak=4,
    )


class MtpCircuitBreaker:
    """Deterministic sliding-window acceptance-rate breaker for `B == 1` speculative `auto` mode."""

    def __init__(self, config: MtpCircuitBreakerConfig) -> None:
        self.config = config
        self._window: deque[int] = deque(maxlen=config.window_size)
        self.rounds: int = 0
        self.zero_accept_streak: int = 0
        self.tripped: bool = False
        self.trip_round: int | None = None
        self.trip_reason: str | None = None
        self.last_trailing_tpr: float | None = None

    def observe(self, drafted: int, accepted: int, *, allow_trip: bool = True) -> bool:
        """Record one speculative round (`committed = 1 + accepted`) and return True if tripped."""
        if self.tripped:
            return True
        if int(drafted) <= 0:
            return False
        acc = int(accepted)
        self.rounds += 1
        self._window.append(1 + acc)
        if acc == 0:
            self.zero_accept_streak += 1
        else:
            self.zero_accept_streak = 0
        trailing = sum(self._window) / len(self._window)
        self.last_trailing_tpr = trailing
        if not allow_trip or self.rounds < self.config.min_rounds:
            return False
        if trailing < self.config.min_tokens_per_round:
            self.tripped = True
            self.trip_round = self.rounds
            self.trip_reason = "below_breakeven"
            return True
        if self.zero_accept_streak >= self.config.max_zero_accept_streak:
            self.tripped = True
            self.trip_round = self.rounds
            self.trip_reason = "zero_accept_streak"
            return True
        return False


__all__ = [
    "MtpCircuitBreaker",
    "MtpCircuitBreakerConfig",
    "clear_mtp_breaker_hw_cache",
    "is_apple9_hw",
    "recommended_mtp_breaker_config",
]
