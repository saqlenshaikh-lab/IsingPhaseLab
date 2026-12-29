"""Statistical mechanics observables, blocked jackknife error bars, and autocorrelation time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


@dataclass
class ThermodynamicEstimate:
    """Mean and blocked-jackknife standard errors at one (L, T) state point."""

    L: int
    temperature: float
    energy: float
    energy_err: float
    abs_magnetization: float
    abs_magnetization_err: float
    specific_heat: float
    specific_heat_err: float
    susceptibility: float
    susceptibility_err: float
    binder_cumulant: float
    binder_cumulant_err: float
    tau_int_mag: float


def _blocked_jackknife(
    samples: np.ndarray,
    estimator: Callable[[np.ndarray], float],
    n_blocks: int = 20,
) -> Tuple[float, float]:
    """Compute delete-one blocked jackknife point estimate and standard error."""
    n = len(samples)
    b = min(n_blocks, max(2, n // 5))
    usable = (n // b) * b
    trimmed = samples[:usable]
    full_est = float(estimator(trimmed))

    blocks = trimmed.reshape(b, -1)
    jk_vals = np.empty(b, dtype=np.float64)
    for k in range(b):
        leave_out = np.delete(blocks, k, axis=0).ravel()
        jk_vals[k] = float(estimator(leave_out))

    mean_jk = float(np.mean(jk_vals))
    se = float(np.sqrt(((b - 1.0) / b) * np.sum((jk_vals - mean_jk) ** 2)))
    return full_est, se


def compute_autocorrelation_time(
    series: np.ndarray,
    max_lag: int = 120,
) -> Tuple[float, np.ndarray]:
    """Estimate normalized autocorrelation function C(t) and integrated time tau_int.

    Uses Madras-Sokal automatic windowing (stopping at first C(t) <= 0):
      tau_int = 0.5 + sum_{t=1}^{W} C(t).
    """
    x = np.asarray(series, dtype=np.float64)
    x = x - np.mean(x)
    var = float(np.mean(x ** 2))
    n = len(x)
    max_lag = min(max_lag, n // 3)
    acf = np.zeros(max_lag + 1, dtype=np.float64)
    acf[0] = 1.0

    if var <= 1e-14 or max_lag < 1:
        return 0.5, acf

    # FFT-based unbiased autocorrelation
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, n=n_fft)
    raw = np.fft.irfft(f * np.conj(f), n=n_fft)[: max_lag + 1]
    denom = np.arange(n, n - max_lag - 1, -1, dtype=np.float64) * var
    acf = raw / denom
    acf[0] = 1.0

    # Integrate up to first zero-crossing
    tau_int = 0.5
    for t in range(1, max_lag + 1):
        if acf[t] <= 0.0:
            break
        tau_int += float(acf[t])
    return float(tau_int), acf


def estimate_thermodynamics_jackknife(
    L: int,
    temperature: float,
    energies: np.ndarray,
    magnetizations: np.ndarray,
    n_blocks: int = 20,
) -> ThermodynamicEstimate:
    """Compute thermodynamic observables and blocked-jackknife error bars."""
    N = float(L * L)
    beta = 1.0 / temperature
    m_abs = np.abs(magnetizations)

    e_mean, e_err = _blocked_jackknife(energies, lambda a: float(np.mean(a)), n_blocks)
    m_mean, m_err = _blocked_jackknife(m_abs, lambda a: float(np.mean(a)), n_blocks)

    cv_mean, cv_err = _blocked_jackknife(
        energies,
        lambda a: float(N * (beta ** 2) * np.var(a)),
        n_blocks,
    )
    chi_mean, chi_err = _blocked_jackknife(
        m_abs,
        lambda a: float(N * beta * np.var(a)),
        n_blocks,
    )
    u4_mean, u4_err = _blocked_jackknife(
        m_abs,
        lambda a: float(1.0 - np.mean(a ** 4) / (3.0 * (np.mean(a ** 2) ** 2) + 1e-15)),
        n_blocks,
    )
    tau_int, _ = compute_autocorrelation_time(m_abs, max_lag=100)

    return ThermodynamicEstimate(
        L=L,
        temperature=float(temperature),
        energy=e_mean,
        energy_err=e_err,
        abs_magnetization=m_mean,
        abs_magnetization_err=m_err,
        specific_heat=cv_mean,
        specific_heat_err=cv_err,
        susceptibility=chi_mean,
        susceptibility_err=chi_err,
        binder_cumulant=u4_mean,
        binder_cumulant_err=u4_err,
        tau_int_mag=tau_int,
    )
