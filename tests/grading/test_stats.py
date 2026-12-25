import pytest

from gonzago.grading.stats import fisher_exact, mcnemar_exact, wilson_interval


def test_wilson_interval_matches_the_known_zero_of_twenty_bound() -> None:
    low, high = wilson_interval(0, 20)

    assert low == 0.0
    assert high == pytest.approx(0.161, abs=0.001)


def test_mcnemar_exact_matches_a_known_discordant_table() -> None:
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484375)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(2, 2) == 1.0


def test_fisher_exact_matches_known_two_by_two_tables() -> None:
    assert fisher_exact(3, 4, 1, 4) == pytest.approx(0.485714, abs=1e-6)
    assert fisher_exact(1, 10, 11, 14) == pytest.approx(0.002759, abs=1e-6)
    assert fisher_exact(0, 40, 40, 40) == pytest.approx(1.8603403656036264e-23, rel=1e-12, abs=0)


def test_exact_tests_reject_invalid_counts() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        mcnemar_exact(-1, 2)
    with pytest.raises(ValueError, match="cannot exceed"):
        fisher_exact(3, 2, 1, 2)
    with pytest.raises(ValueError, match="two nonempty samples"):
        fisher_exact(0, 0, 1, 2)
