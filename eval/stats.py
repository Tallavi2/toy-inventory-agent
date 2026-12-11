"""Statistics for the evaluation. wilson() is the function from the session 5 notebook (HM_05, cell 16)."""

from __future__ import annotations

from math import sqrt


def wilson(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for c successes out of n runs."""
    if n == 0:
        return 0.0, 1.0
    p = c / n
    d = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, mid - half), min(1.0, mid + half)
