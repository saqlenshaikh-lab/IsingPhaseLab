"""Binder cumulant crossing and Finite-Size Scaling (FSS) critical exponent extraction."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from ising_lab.exact import BETA_OVER_NU_EXACT, GAMMA_OVER_NU_EXACT, TC_ONSAGER


def estimate_binder_crossing_tc(df: pd.DataFrame) -> Dict[str, object]:
    """Locate pairwise crossings of the 4th-order Binder cumulant U_4(T, L).

    Near criticality, U_4(T, L) is scale-invariant up to finite-size corrections,
    so curves for distinct lattice sizes intersect at T_c.
    """
    sizes = sorted(df["L"].unique().tolist())
    crossings: List[Dict[str, float | str]] = []

    for i in range(len(sizes) - 1):
        l1, l2 = sizes[i], sizes[i + 1]
        g1 = df[df["L"] == l1].sort_values("temperature")
        g2 = df[df["L"] == l2].sort_values("temperature")
        merged = pd.merge(g1, g2, on="temperature", suffixes=("_1", "_2"))
        temps = merged["temperature"].to_numpy(dtype=np.float64)
        diff = (merged["binder_cumulant_1"] - merged["binder_cumulant_2"]).to_numpy(dtype=np.float64)

        # Look for crossing inside the critical window [2.05, 2.50]
        crit_mask = (temps >= 2.05) & (temps <= 2.50)
        t_c_win = temps[crit_mask]
        d_c_win = diff[crit_mask]

        found = False
        for k in range(len(d_c_win) - 1):
            if d_c_win[k] == 0.0:
                tc_est = float(t_c_win[k])
                found = True
                break
            if d_c_win[k] * d_c_win[k + 1] < 0.0:
                # Linear interpolation between bracketing temperatures
                frac = abs(d_c_win[k]) / (abs(d_c_win[k]) + abs(d_c_win[k + 1]))
                tc_est = float(t_c_win[k] + frac * (t_c_win[k + 1] - t_c_win[k]))
                found = True
                break

        if found:
            crossings.append({"pair": f"L={l1} x L={l2}", "tc_estimate": round(tc_est, 5)})

    if crossings:
        tc_vals = [float(c["tc_estimate"]) for c in crossings]
        tc_mean = float(np.mean(tc_vals))
        tc_std = float(np.std(tc_vals, ddof=1)) if len(tc_vals) > 1 else 0.0
    else:
        tc_mean = float("nan")
        tc_std = float("nan")

    rel_err = abs(tc_mean - TC_ONSAGER) / TC_ONSAGER * 100.0 if np.isfinite(tc_mean) else float("nan")
    return {
        "tc_binder_mean": round(tc_mean, 5),
        "tc_binder_std": round(tc_std, 5),
        "tc_exact_onsager": round(TC_ONSAGER, 6),
        "relative_error_pct": round(rel_err, 3),
        "pairwise_crossings": crossings,
    }


def extract_fss_exponents(df: pd.DataFrame, tc_ref: float = TC_ONSAGER) -> Dict[str, object]:
    """Extract critical exponent ratios gamma/nu and beta/nu via log-log FSS fits.

    At criticality:
      chi_max(L)       ~ L^(gamma / nu)    (exact: 7/4 = 1.75)
      <|m|>(T_c, L)    ~ L^(-beta / nu)    (exact: 1/8 = 0.125)
    """
    sizes = sorted(df["L"].unique().tolist())
    log_L: List[float] = []
    log_chi_max: List[float] = []
    log_m_tc: List[float] = []
    chi_peaks: Dict[int, float] = {}
    m_at_tc: Dict[int, float] = {}

    for L in sizes:
        sub = df[df["L"] == L].sort_values("temperature")
        temps = sub["temperature"].to_numpy(dtype=np.float64)
        chi_vals = sub["susceptibility"].to_numpy(dtype=np.float64)
        m_vals = sub["abs_magnetization"].to_numpy(dtype=np.float64)

        chi_peak = float(np.max(chi_vals))
        m_interp = float(np.interp(tc_ref, temps, m_vals))

        chi_peaks[int(L)] = round(chi_peak, 4)
        m_at_tc[int(L)] = round(m_interp, 5)

        log_L.append(float(np.log(L)))
        log_chi_max.append(float(np.log(max(chi_peak, 1e-9))))
        log_m_tc.append(float(np.log(max(m_interp, 1e-9))))

    x = np.asarray(log_L)
    gamma_over_nu, gamma_intercept = np.polyfit(x, np.asarray(log_chi_max), 1)
    neg_beta_over_nu, beta_intercept = np.polyfit(x, np.asarray(log_m_tc), 1)
    beta_over_nu = float(-neg_beta_over_nu)

    return {
        "gamma_over_nu_est": round(float(gamma_over_nu), 4),
        "gamma_over_nu_exact": GAMMA_OVER_NU_EXACT,
        "gamma_over_nu_rel_err_pct": round(
            abs(float(gamma_over_nu) - GAMMA_OVER_NU_EXACT) / GAMMA_OVER_NU_EXACT * 100.0, 2
        ),
        "beta_over_nu_est": round(beta_over_nu, 4),
        "beta_over_nu_exact": BETA_OVER_NU_EXACT,
        "beta_over_nu_rel_err_pct": round(
            abs(beta_over_nu - BETA_OVER_NU_EXACT) / BETA_OVER_NU_EXACT * 100.0, 2
        ),
        "gamma_fit_intercept": round(float(gamma_intercept), 4),
        "beta_fit_intercept": round(float(beta_intercept), 4),
        "chi_peaks_by_L": chi_peaks,
        "m_at_tc_by_L": m_at_tc,
    }
