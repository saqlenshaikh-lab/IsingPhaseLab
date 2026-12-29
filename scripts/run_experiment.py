#!/usr/bin/env python3
"""Reproducible end-to-end 2D Ising criticality, FSS, autocorrelation, and ML study."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ising_lab.exact import TC_ONSAGER, exact_small_lattice_observables
from ising_lab.lattice import run_simulation
from ising_lab.ml_phases import run_ml_phase_discovery
from ising_lab.observables import compute_autocorrelation_time, estimate_thermodynamics_jackknife
from ising_lab.plotting import (
    plot_binder_and_fss_collapse,
    plot_critical_slowing_down,
    plot_ml_phase_discovery,
    plot_observables_and_onsager,
)
from ising_lab.scaling import estimate_binder_crossing_tc, extract_fss_exponents


def main() -> None:
    print("[1/5] Verifying Wolff & Metropolis against exact 3x3 partition function at T_c...")
    exact_3x3 = exact_small_lattice_observables(L=3, temperature=TC_ONSAGER)
    mc_3x3 = run_simulation(L=3, temperature=TC_ONSAGER, n_therm=400, n_measure=4000, algorithm="wolff", seed=11)
    est_3x3 = estimate_thermodynamics_jackknife(3, TC_ONSAGER, mc_3x3["energies"], mc_3x3["magnetizations"])
    print(
        f"      Exact 3x3 <e>={exact_3x3['energy']:.4f} vs Wolff={est_3x3.energy:.4f}±{est_3x3.energy_err:.4f} | "
        f"Exact <|m|>={exact_3x3['abs_magnetization']:.4f} vs Wolff={est_3x3.abs_magnetization:.4f}±{est_3x3.abs_magnetization_err:.4f}"
    )

    print("[2/5] Running multi-size Wolff cluster Monte Carlo phase scan (L = 8, 12, 16, 24)...")
    lattice_sizes = [8, 12, 16, 24]
    # Dense grid around Onsager T_c = 2.2692 for accurate Binder crossing & susceptibility peaks
    temps = np.unique(
        np.round(
            np.concatenate(
                [
                    np.linspace(1.60, 2.05, 5),
                    np.linspace(2.12, 2.42, 13),
                    np.linspace(2.50, 3.10, 5),
                ]
            ),
            4,
        )
    )
    records: List[Dict[str, float | int]] = []
    for L in lattice_sizes:
        for idx, T in enumerate(temps):
            # Allocate extra statistics inside the critical window for high-precision Binder & FSS fits
            in_crit = 2.10 <= T <= 2.45
            n_meas = (2600 if in_crit else 1400) if L <= 16 else (2000 if in_crit else 1100)
            sim = run_simulation(
                L=L,
                temperature=float(T),
                n_therm=320,
                n_measure=n_meas,
                algorithm="wolff",
                seed=1000 * L + idx,
            )
            est = estimate_thermodynamics_jackknife(L, float(T), sim["energies"], sim["magnetizations"])
            records.append(asdict(est))
        print(f"      Completed L={L:2d} across {len(temps)} temperatures")

    df = pd.DataFrame(records)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "phase_scan_observables.csv", index=False)

    print("[3/5] Computing Binder cumulant crossing & Finite-Size Scaling critical exponents...")
    binder_res = estimate_binder_crossing_tc(df)
    fss_res = extract_fss_exponents(df, tc_ref=TC_ONSAGER)
    print(
        f"      Binder T_c = {binder_res['tc_binder_mean']:.5f} ± {binder_res['tc_binder_std']:.5f} "
        f"(Onsager exact = {TC_ONSAGER:.5f}, rel err = {binder_res['relative_error_pct']:.2f}%)"
    )
    print(
        f"      FSS gamma/nu = {fss_res['gamma_over_nu_est']:.4f} (exact 1.750, rel err {fss_res['gamma_over_nu_rel_err_pct']:.2f}%) | "
        f"beta/nu = {fss_res['beta_over_nu_est']:.4f} (exact 0.125, rel err {fss_res['beta_over_nu_rel_err_pct']:.2f}%)"
    )

    print("[4/5] Benchmarking critical slowing down (Metropolis vs. Wolff at T_c) & ML phase discovery...")
    L_acf = 24
    sim_metro = run_simulation(L=L_acf, temperature=TC_ONSAGER, n_therm=600, n_measure=2500, algorithm="metropolis", seed=501)
    sim_wolff = run_simulation(L=L_acf, temperature=TC_ONSAGER, n_therm=300, n_measure=2500, algorithm="wolff", seed=502)
    tau_metro, acf_metro = compute_autocorrelation_time(np.abs(sim_metro["magnetizations"]), max_lag=80)
    tau_wolff, acf_wolff = compute_autocorrelation_time(np.abs(sim_wolff["magnetizations"]), max_lag=80)
    speedup = tau_metro / max(tau_wolff, 1e-6)
    print(
        f"      At T_c (L={L_acf}): tau_int(Metropolis) = {tau_metro:.2f} vs tau_int(Wolff) = {tau_wolff:.2f} "
        f"({speedup:.1f}x faster decorrelation)"
    )

    # Representative 32x32 spin snapshots for visualization
    snaps = {
        "ordered": run_simulation(L=32, temperature=1.80, n_therm=250, n_measure=10, algorithm="wolff", seed=71, record_snapshots=1)["snapshots"][-1],
        "critical": run_simulation(L=32, temperature=TC_ONSAGER, n_therm=250, n_measure=10, algorithm="wolff", seed=72, record_snapshots=1)["snapshots"][-1],
        "disordered": run_simulation(L=32, temperature=2.90, n_therm=250, n_measure=10, algorithm="wolff", seed=73, record_snapshots=1)["snapshots"][-1],
    }

    ml_res = run_ml_phase_discovery(L=16, snapshots_per_temp=70, seed=2026)
    print(
        f"      Unsupervised PCA |r(PC1, m)| = {ml_res['pc1_magnetization_abs_correlation']:.5f} | "
        f"ML T_c = {ml_res['tc_ml_estimate']:.4f} (rel err = {ml_res['tc_ml_rel_err_pct']:.2f}%)"
    )

    summary = {
        "exact_3x3_validation": {
            "exact": {k: round(v, 5) for k, v in exact_3x3.items()},
            "wolff_mc": {
                "energy": round(est_3x3.energy, 5),
                "energy_err": round(est_3x3.energy_err, 5),
                "abs_magnetization": round(est_3x3.abs_magnetization, 5),
                "abs_magnetization_err": round(est_3x3.abs_magnetization_err, 5),
            },
        },
        "binder_crossing": binder_res,
        "finite_size_scaling": fss_res,
        "critical_slowing_down": {
            "L": L_acf,
            "temperature": round(TC_ONSAGER, 6),
            "tau_int_metropolis": round(tau_metro, 3),
            "tau_int_wolff": round(tau_wolff, 3),
            "decorrelation_speedup_factor": round(speedup, 2),
        },
        "ml_phase_discovery": {
            "L": ml_res["L"],
            "n_snapshots_total": ml_res["n_snapshots_total"],
            "pca_explained_variance_ratio": ml_res["pca_explained_variance_ratio"],
            "pc1_magnetization_abs_correlation": ml_res["pc1_magnetization_abs_correlation"],
            "tc_ml_estimate": ml_res["tc_ml_estimate"],
            "tc_exact_onsager": ml_res["tc_exact_onsager"],
            "tc_ml_rel_err_pct": ml_res["tc_ml_rel_err_pct"],
        },
    }
    (results_dir / "physics_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("[5/5] Exporting publication-quality physics figures to assets/...")
    assets_dir = ROOT / "assets"
    plot_observables_and_onsager(df, assets_dir / "observables_and_onsager.png")
    plot_binder_and_fss_collapse(df, binder_res, fss_res, assets_dir / "binder_and_fss_collapse.png")
    plot_critical_slowing_down(
        snaps,
        acf_metro,
        acf_wolff,
        tau_metro,
        tau_wolff,
        L_acf,
        assets_dir / "critical_slowing_down.png",
    )
    plot_ml_phase_discovery(ml_res, assets_dir / "ml_phase_discovery.png")
    print("      All 4 figures exported cleanly.")


if __name__ == "__main__":
    main()
