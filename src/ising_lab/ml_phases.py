"""Unsupervised PCA order-parameter discovery and supervised ML phase boundary detection.

Inspired by:
  - L. Wang, "Discovering phase transitions with unsupervised learning", Phys. Rev. B 94, 195105 (2016).
  - J. Carrasquilla & R. G. Melko, "Machine learning phases of matter", Nature Physics 13, 431 (2017).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ising_lab.exact import TC_ONSAGER
from ising_lab.lattice import run_simulation


def run_ml_phase_discovery(
    L: int = 16,
    temperatures: np.ndarray | None = None,
    snapshots_per_temp: int = 80,
    seed: int = 2026,
) -> Dict[str, object]:
    """Discover ferromagnetic-paramagnetic phase transition from raw spin microstates.

    1. Unsupervised PCA on raw L x L spin configurations recovers the physical
       magnetization order parameter m as its leading principal component (PC1).
    2. A classifier trained ONLY on deep ordered (T <= 1.85) and deep disordered
       (T >= 2.85) snapshots predicts P(ferromagnetic | s) across intermediate T,
       locating T_c^ML where P(FM) = 0.5 without explicit knowledge of H or T_c.
    """
    if temperatures is None:
        temperatures = np.linspace(1.5, 3.2, 18)

    X_list: List[np.ndarray] = []
    T_list: List[float] = []
    m_list: List[float] = []

    for idx, temp in enumerate(temperatures):
        sim = run_simulation(
            L=L,
            temperature=float(temp),
            n_therm=260,
            n_measure=snapshots_per_temp * 4,
            algorithm="wolff",
            seed=seed + idx * 31,
            record_snapshots=snapshots_per_temp,
        )
        snaps = sim["snapshots"]  # shape: (K, L, L)
        flat = snaps.reshape(len(snaps), -1).astype(np.float64)
        mags = np.mean(flat, axis=1)
        X_list.append(flat)
        T_list.extend([float(temp)] * len(snaps))
        m_list.extend(mags.tolist())

    X_raw = np.vstack(X_list)
    T_arr = np.asarray(T_list, dtype=np.float64)
    m_arr = np.asarray(m_list, dtype=np.float64)

    # 1. Unsupervised PCA on raw spin configurations
    pca = PCA(n_components=2, random_state=seed)
    Z_pca = pca.fit_transform(X_raw)
    pc1 = Z_pca[:, 0]
    pc1_mag_corr = float(abs(np.corrcoef(pc1, m_arr)[0, 1]))
    explained_ratio = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    # 2. Supervised phase boundary probe trained only on deep-phase anchors
    # Use Z2-invariant features derived from unsupervised spectral/spin summary (|PC1|, PC2^2, local bond correlation)
    snaps_3d = X_raw.reshape(-1, L, L)
    nn_corr = np.mean(
        snaps_3d * (np.roll(snaps_3d, -1, axis=1) + np.roll(snaps_3d, -1, axis=2)) * 0.5,
        axis=(1, 2),
    )
    X_probe = np.column_stack([np.abs(pc1), np.abs(Z_pca[:, 1]), nn_corr])

    anchor_mask = (T_arr <= 1.85) | (T_arr >= 2.85)
    y_anchor = (T_arr[anchor_mask] <= 1.85).astype(int)  # 1 = Ferromagnetic, 0 = Paramagnetic

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    clf.fit(X_probe[anchor_mask], y_anchor)
    probs_fm = clf.predict_proba(X_probe)[:, 1]

    # Average predicted ferromagnetic probability at each temperature
    unique_t = np.unique(T_arr)
    mean_p_fm = np.array([float(np.mean(probs_fm[T_arr == t])) for t in unique_t])
    std_p_fm = np.array([float(np.std(probs_fm[T_arr == t])) for t in unique_t])

    # Interpolate T_c^ML where P(FM) crosses 0.5
    tc_ml = float("nan")
    for k in range(len(unique_t) - 1):
        if (mean_p_fm[k] - 0.5) * (mean_p_fm[k + 1] - 0.5) <= 0.0:
            frac = abs(mean_p_fm[k] - 0.5) / max(abs(mean_p_fm[k] - mean_p_fm[k + 1]), 1e-9)
            tc_ml = float(unique_t[k] + frac * (unique_t[k + 1] - unique_t[k]))
            break

    return {
        "L": L,
        "n_snapshots_total": int(len(X_raw)),
        "pca_explained_variance_ratio": explained_ratio,
        "pc1_magnetization_abs_correlation": round(pc1_mag_corr, 5),
        "tc_ml_estimate": round(tc_ml, 4),
        "tc_exact_onsager": round(TC_ONSAGER, 6),
        "tc_ml_rel_err_pct": round(abs(tc_ml - TC_ONSAGER) / TC_ONSAGER * 100.0, 2)
        if np.isfinite(tc_ml)
        else float("nan"),
        "temperatures": unique_t,
        "mean_p_fm": mean_p_fm,
        "std_p_fm": std_p_fm,
        "Z_pca": Z_pca,
        "T_arr": T_arr,
    }
