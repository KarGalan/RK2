
import numpy as np

from monitoring.drift import (
    drift_report,
    population_stability_index,
)


def test_psi_identical_is_near_zero():
    values = np.linspace(-2, 2, 1000)
    psi = population_stability_index(values, values)
    assert psi < 1e-10


def test_shift_has_larger_psi():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 5000)
    current = rng.normal(1.0, 1, 5000)

    psi = population_stability_index(
        reference,
        current,
    )
    assert psi > 0.1


def test_ks_detects_large_shift():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 5000)
    current = rng.normal(1.0, 1, 5000)

    report = drift_report(reference, current)
    assert report["KS_p_value"] < 0.05
    assert report["KS_drift_p_lt_0_05"] is True
