"""Static upper bound for Qwen4 rolling batches. No MLX or model loading."""


def maximum_slots(host_gib: float, *, compact: bool) -> int:
    """Actual admission can only decrease after the live memory check."""
    if host_gib >= 36:
        return 8
    return 6 if compact else 4
