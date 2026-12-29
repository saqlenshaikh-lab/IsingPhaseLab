"""Unit tests for jackknife uncertainty, Binder cumulant bounds, and autocorrelation."""

from __future__ import annotations

import numpy as np

from ising_lab.exact import TC_ONSAGER
from ising_lab.lattice import run_simulation
from ising_lab.observables import compute_autocorrelation_time, estimate_thermodynamics_jackknife


def test_binder_cumulant_asymptotic_limits() -> None:
    # Deep ordered state -> U_4 -> 2/3
    sim_low = run_simulation(L=8, temperature=1.2, n_therm=150, n_measure=400, algorithm="wolff", seed=1)
    est_low = estimate_thermodynamics_jackknife(8, 1.2, sim_low["energies"], sim_low["magnetizations"])
    assert 0.63 <= est_low.binder_cumulant <= 0.67

    # High-temperature paramagnetic state -> U_4 near 0
    sim_high = run_simulation(L=8, temperature=5.0, n_therm=150, n_measure=600, algorithm="wolff", seed=2)
    est_high = estimate_thermodynamics_jackknife(8, 5.0, sim_high["energies"], sim_high["magnetizations"])
    assert est_high.binder_cumulant < 0.25


def test_wolff_suppresses_critical_slowing_down_vs_metropolis() -> None:
    L = 16
    sim_m = run_simulation(L=L, temperature=TC_ONSAGER, n_therm=400, n_measure=1500, algorithm="metropolis", seed=10)
    sim_w = run_simulation(L=L, temperature=TC_ONSAGER, n_therm=200, n_measure=1500, algorithm="wolff", seed=11)
    tau_m, _ = compute_autocorrelation_time(np.abs(sim_m["magnetizations"]), max_lag=60)
    tau_w, _ = compute_autocorrelation_time(np.abs(sim_w["magnetizations"]), max_lag=60)
    assert tau_w < tau_m
