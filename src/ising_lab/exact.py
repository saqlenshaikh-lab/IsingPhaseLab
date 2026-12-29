"""Exact analytical benchmarks for the 2D square-lattice ferromagnetic Ising model.

References:
  - L. Onsager, Phys. Rev. 65, 117 (1944).
  - C. N. Yang, Phys. Rev. 85, 808 (1952).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


# Exact 2D Ising universality class critical constants (J = k_B = 1)
TC_ONSAGER: float = float(2.0 / np.log(1.0 + np.sqrt(2.0)))  # 2.269185314213022
BETA_EXACT: float = 0.125        # 1/8
GAMMA_EXACT: float = 1.75        # 7/4
NU_EXACT: float = 1.0            # 1
BETA_OVER_NU_EXACT: float = BETA_EXACT / NU_EXACT
GAMMA_OVER_NU_EXACT: float = GAMMA_EXACT / NU_EXACT


def onsager_magnetization(temperatures: np.ndarray | float, J: float = 1.0) -> np.ndarray | float:
    """Exact spontaneous magnetization M(T) = [1 - sinh^(-4)(2J / T)]^(1/8) for T < T_c."""
    is_scalar = np.ndim(temperatures) == 0
    T = np.atleast_1d(np.asarray(temperatures, dtype=np.float64))
    tc = TC_ONSAGER * J
    m = np.zeros_like(T)
    ordered = T < tc
    if np.any(ordered):
        k = 2.0 * J / T[ordered]
        val = np.maximum(1.0 - np.sinh(k) ** (-4), 0.0)
        m[ordered] = val ** 0.125
    return float(m[0]) if is_scalar else m


def exact_small_lattice_observables(L: int, temperature: float, J: float = 1.0) -> Dict[str, float]:
    """Exact partition-function enumeration over all 2^(L^2) microstates (for L <= 4).

    Uses the identical periodic nearest-neighbor bond convention as lattice_energy():
      E(s) = -J * sum_{i,j} s_{i,j} * (s_{i+1,j} + s_{i,j+1}).
    Useful for machine-precision verification of Metropolis and Wolff detailed balance.
    """
    if L > 4:
        raise ValueError("Exact enumeration is intended for L <= 4 (2^16 = 65,536 states).")

    n_spins = L * L
    n_states = 1 << n_spins
    beta = 1.0 / temperature

    # Vectorized enumeration of all microstates
    ints = np.arange(n_states, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n_spins, dtype=np.uint32)) & 1).astype(np.int8)
    spins = (2 * bits - 1).reshape(n_states, L, L)

    # Periodic nearest-neighbor energy
    e_total = -J * np.sum(
        spins * (np.roll(spins, -1, axis=1) + np.roll(spins, -1, axis=2)),
        axis=(1, 2),
        dtype=np.float64,
    )
    m_abs = np.abs(np.sum(spins, axis=(1, 2), dtype=np.float64)) / n_spins
    e_per_spin = e_total / n_spins

    # Shift energies by ground-state energy for overflow-free Boltzmann weights
    e_min = float(np.min(e_total))
    weights = np.exp(-beta * (e_total - e_min))
    Z = float(np.sum(weights))
    probs = weights / Z

    e_mean = float(np.sum(probs * e_per_spin))
    e2_mean = float(np.sum(probs * (e_per_spin ** 2)))
    m_mean = float(np.sum(probs * m_abs))
    m2_mean = float(np.sum(probs * (m_abs ** 2)))
    m4_mean = float(np.sum(probs * (m_abs ** 4)))

    cv = n_spins * (beta ** 2) * (e2_mean - e_mean ** 2)
    chi = n_spins * beta * (m2_mean - m_mean ** 2)
    u4 = 1.0 - m4_mean / (3.0 * (m2_mean ** 2) + 1e-15)

    return {
        "energy": e_mean,
        "abs_magnetization": m_mean,
        "specific_heat": float(cv),
        "susceptibility": float(chi),
        "binder_cumulant": float(u4),
    }
