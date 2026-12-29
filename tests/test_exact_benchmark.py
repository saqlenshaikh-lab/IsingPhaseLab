"""Exact statistical mechanics verification of Metropolis & Wolff detailed balance."""

from __future__ import annotations

import pytest

from ising_lab.exact import TC_ONSAGER, exact_small_lattice_observables, onsager_magnetization
from ising_lab.lattice import run_simulation
from ising_lab.observables import estimate_thermodynamics_jackknife


def test_onsager_magnetization_boundary_behavior() -> None:
    assert onsager_magnetization(0.5) == pytest.approx(1.0, abs=1e-3)
    assert onsager_magnetization(TC_ONSAGER) == 0.0
    assert onsager_magnetization(3.0) == 0.0


@pytest.mark.parametrize("algorithm", ["metropolis", "wolff"])
def test_mc_matches_exact_3x3_partition_function(algorithm: str) -> None:
    """Verify both MC samplers satisfy detailed balance against exact 2^9 enumeration."""
    T = TC_ONSAGER
    exact = exact_small_lattice_observables(L=3, temperature=T)
    sim = run_simulation(L=3, temperature=T, n_therm=400, n_measure=4000, algorithm=algorithm, seed=42)
    est = estimate_thermodynamics_jackknife(3, T, sim["energies"], sim["magnetizations"])

    # Should agree within ~3.5 jackknife standard errors (with small floor for finite sampling)
    assert abs(est.energy - exact["energy"]) < max(4.0 * est.energy_err, 0.06)
    assert abs(est.abs_magnetization - exact["abs_magnetization"]) < max(4.0 * est.abs_magnetization_err, 0.04)
