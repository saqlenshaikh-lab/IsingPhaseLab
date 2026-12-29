"""Integration tests for Binder T_c, FSS exponents, and ML phase discovery."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from ising_lab.exact import TC_ONSAGER
from ising_lab.lattice import run_simulation
from ising_lab.ml_phases import run_ml_phase_discovery
from ising_lab.observables import estimate_thermodynamics_jackknife
from ising_lab.scaling import estimate_binder_crossing_tc, extract_fss_exponents


def test_binder_crossing_and_fss_recover_criticality() -> None:
    temps = np.linspace(2.05, 2.50, 9)
    rows = []
    for L in (8, 12, 16):
        for idx, T in enumerate(temps):
            sim = run_simulation(L=L, temperature=float(T), n_therm=180, n_measure=600, algorithm="wolff", seed=200 * L + idx)
            rows.append(asdict(estimate_thermodynamics_jackknife(L, float(T), sim["energies"], sim["magnetizations"])))
    df = pd.DataFrame(rows)

    binder = estimate_binder_crossing_tc(df)
    assert abs(binder["tc_binder_mean"] - TC_ONSAGER) < 0.08

    fss = extract_fss_exponents(df)
    assert 1.35 <= fss["gamma_over_nu_est"] <= 2.15
    assert 0.04 <= fss["beta_over_nu_est"] <= 0.25


def test_unsupervised_pca_recovers_order_parameter_and_tc() -> None:
    res = run_ml_phase_discovery(L=12, temperatures=np.linspace(1.6, 3.0, 10), snapshots_per_temp=40, seed=99)
    assert res["pc1_magnetization_abs_correlation"] > 0.95
    assert abs(res["tc_ml_estimate"] - TC_ONSAGER) < 0.25
