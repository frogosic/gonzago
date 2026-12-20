"""Wilson intervals and exact tests for binomial comparisons."""

from math import comb, sqrt

Z_95 = 1.96


def wilson_interval(successes: int, n: int, *, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson 95% interval for ``successes`` out of ``n``."""
    if type(successes) is not int or type(n) is not int:
        raise ValueError("successes and n must be integers")
    if n < 1:
        raise ValueError("a Wilson interval needs at least one observation")
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    phat = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (phat + z2 / (2 * n)) / denom
    margin = z * sqrt(phat * (1 - phat) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _count(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def mcnemar_exact(control_only: int, traps_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant pair counts."""
    control_only = _count(control_only, "control_only")
    traps_only = _count(traps_only, "traps_only")
    n = control_only + traps_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(control_only, traps_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def fisher_exact(success_a: int, n_a: int, success_b: int, n_b: int) -> float:
    """Two-sided Fisher exact p-value for two independent binomial samples."""
    success_a = _count(success_a, "success_a")
    n_a = _count(n_a, "n_a")
    success_b = _count(success_b, "success_b")
    n_b = _count(n_b, "n_b")
    if success_a > n_a or success_b > n_b:
        raise ValueError("successes cannot exceed the sample size")
    if n_a == 0 or n_b == 0:
        raise ValueError("Fisher's exact test needs two nonempty samples")

    total = n_a + n_b
    successes = success_a + success_b
    observed = _hypergeometric_weight(success_a, n_a, successes, total)
    denom = comb(total, n_a)
    low = max(0, n_a - (total - successes))
    high = min(n_a, successes)
    p_value = 0.0
    for count in range(low, high + 1):
        weight = _hypergeometric_weight(count, n_a, successes, total)
        if weight <= observed:
            p_value += weight / denom
    return min(1.0, p_value)


def _hypergeometric_weight(success_a: int, n_a: int, successes: int, total: int) -> int:
    return comb(successes, success_a) * comb(total - successes, n_a - success_a)
