"""Publication-quality computational physics figures for IsingPhaseLab."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ising_lab.exact import (
    GAMMA_OVER_NU_EXACT,
    NU_EXACT,
    TC_ONSAGER,
    onsager_magnetization,
)


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

L_COLORS = {8: "#64748b", 12: "#0891b2", 16: "#2563eb", 24: "#dc2626", 32: "#7c3aed"}


def plot_observables_and_onsager(df: pd.DataFrame, output_path: str | Path) -> Path:
    """2x2 panel of thermodynamic observables with jackknife error bars & Onsager exact curve."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    sizes = sorted(df["L"].unique().tolist())

    panels = [
        (axes[0, 0], "energy", "energy_err", r"Energy per Spin $\langle e \rangle / J$", "Internal Energy"),
        (axes[0, 1], "abs_magnetization", "abs_magnetization_err", r"Order Parameter $\langle |m| \rangle$", "Spontaneous Magnetization"),
        (axes[1, 0], "specific_heat", "specific_heat_err", r"Specific Heat $C_v / k_B$", "Specific Heat Divergence"),
        (axes[1, 1], "susceptibility", "susceptibility_err", r"Susceptibility $\chi$", "Magnetic Susceptibility Peak"),
    ]

    for ax, col, err_col, ylabel, title in panels:
        for L in sizes:
            sub = df[df["L"] == L].sort_values("temperature")
            ax.errorbar(
                sub["temperature"],
                sub[col],
                yerr=sub[err_col],
                marker="o",
                ms=4.2,
                lw=1.6,
                capsize=2.2,
                color=L_COLORS.get(int(L), "#2563eb"),
                label=f"$L = {int(L)}$",
            )
        ax.axvline(TC_ONSAGER, color="#0f172a", ls="--", lw=1.2, alpha=0.8, label=r"Onsager $T_c$" if col == "energy" else None)
        ax.set_xlabel(r"Temperature $k_B T / J$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.22)

    # Overlay exact Onsager spontaneous magnetization on (0, 1)
    t_dense = np.linspace(float(df["temperature"].min()), float(df["temperature"].max()), 300)
    axes[0, 1].plot(
        t_dense,
        onsager_magnetization(t_dense),
        color="#0f172a",
        lw=2.0,
        ls="-",
        label="Exact Onsager $M(T)$",
    )

    axes[0, 0].legend(fontsize=8.5, loc="upper left")
    axes[0, 1].legend(fontsize=8.5, loc="lower left")
    axes[1, 0].legend(fontsize=8.5, loc="upper right")
    axes[1, 1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "2D Square-Lattice Ising Model: Wolff Cluster Monte Carlo vs. Exact Onsager Solution",
        fontsize=13,
        fontweight="bold",
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_binder_and_fss_collapse(
    df: pd.DataFrame,
    binder_res: Dict[str, object],
    fss_res: Dict[str, object],
    output_path: str | Path,
) -> Path:
    """Plot Binder cumulant crossing (left) and Finite-Size Scaling collapse + log-log fit (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), constrained_layout=True)
    sizes = sorted(df["L"].unique().tolist())

    # Left: Binder cumulant U_4(T, L)
    for L in sizes:
        sub = df[df["L"] == L].sort_values("temperature")
        ax1.errorbar(
            sub["temperature"],
            sub["binder_cumulant"],
            yerr=sub["binder_cumulant_err"],
            marker="o",
            ms=4.5,
            lw=1.7,
            capsize=2.0,
            color=L_COLORS.get(int(L), "#2563eb"),
            label=f"$L = {int(L)}$",
        )
    ax1.axvline(TC_ONSAGER, color="#0f172a", ls="--", lw=1.3, label=rf"Exact $T_c = {TC_ONSAGER:.4f}$")
    ax1.axvline(
        float(binder_res["tc_binder_mean"]),
        color="#16a34a",
        ls=":",
        lw=1.8,
        label=rf"Binder $T_c = {binder_res['tc_binder_mean']:.4f}$",
    )
    ax1.set_xlim(1.95, 2.65)
    ax1.set_ylim(-0.05, 0.72)
    ax1.set_xlabel(r"Temperature $k_B T / J$")
    ax1.set_ylabel(r"Binder Cumulant $U_4 = 1 - \langle m^4 \rangle / (3\langle m^2 \rangle^2)$")
    ax1.set_title("Scale-Invariant Binder Cumulant Crossing", fontweight="bold")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=8.5, loc="lower left")

    # Right: Finite-Size Scaling collapse of susceptibility
    for L in sizes:
        sub = df[df["L"] == L].sort_values("temperature")
        t_reduced = (sub["temperature"].to_numpy() - TC_ONSAGER) / TC_ONSAGER
        x_scaled = t_reduced * (L ** (1.0 / NU_EXACT))
        y_scaled = sub["susceptibility"].to_numpy() * (L ** (-GAMMA_OVER_NU_EXACT))
        ax2.plot(
            x_scaled,
            y_scaled,
            marker="o",
            ms=4.2,
            lw=1.4,
            color=L_COLORS.get(int(L), "#2563eb"),
            label=f"$L = {int(L)}$",
        )
    ax2.set_xlim(-3.2, 3.8)
    ax2.set_xlabel(r"Scaling Variable $t \cdot L^{1/\nu}$  ($t = (T - T_c)/T_c$)")
    ax2.set_ylabel(r"Rescaled Susceptibility $\chi \cdot L^{-\gamma/\nu}$")
    ax2.set_title(
        rf"Finite-Size Scaling Collapse ($\gamma/\nu = {fss_res['gamma_over_nu_est']:.3f}$ vs. Exact $1.750$)",
        fontweight="bold",
    )
    ax2.grid(alpha=0.22)
    ax2.legend(fontsize=8.5, loc="upper right")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_critical_slowing_down(
    snapshots: Dict[str, np.ndarray],
    acf_metropolis: np.ndarray,
    acf_wolff: np.ndarray,
    tau_metropolis: float,
    tau_wolff: float,
    L_acf: int,
    output_path: str | Path,
) -> Path:
    """Plot spin microstates across phases alongside Metropolis vs. Wolff autocorrelation decay at T_c."""
    fig = plt.figure(figsize=(13.2, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.55])

    snap_titles = [
        ("ordered", r"Ferromagnetic ($T = 1.80 < T_c$)"),
        ("critical", r"Critical Domains ($T \approx T_c$)"),
        ("disordered", r"Paramagnetic ($T = 2.90 > T_c$)"),
    ]
    for idx, (key, title) in enumerate(snap_titles):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(snapshots[key], cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_acf = fig.add_subplot(gs[0, 3])
    lags = np.arange(len(acf_metropolis))
    ax_acf.plot(
        lags,
        acf_metropolis,
        color="#dc2626",
        lw=2.0,
        label=rf"Metropolis ($\tau_{{\mathrm{{int}}}} = {tau_metropolis:.1f}$)",
    )
    ax_acf.plot(
        np.arange(len(acf_wolff)),
        acf_wolff,
        color="#2563eb",
        lw=2.0,
        label=rf"Wolff Cluster ($\tau_{{\mathrm{{int}}}} = {tau_wolff:.2f}$)",
    )
    ax_acf.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax_acf.set_xlim(0, 60)
    ax_acf.set_ylim(-0.15, 1.05)
    ax_acf.set_xlabel("Monte Carlo Step Lag $t$")
    ax_acf.set_ylabel(r"Autocorrelation $C_{|m|}(t)$")
    ax_acf.set_title(rf"Critical Slowing Down at $T_c$ ($L={L_acf}$)", fontweight="bold")
    ax_acf.grid(alpha=0.22)
    ax_acf.legend(fontsize=8.5, loc="upper right")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ml_phase_discovery(ml_res: Dict[str, object], output_path: str | Path) -> Path:
    """Plot unsupervised PCA projection of raw spin microstates and ML phase boundary P_FM(T)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), constrained_layout=True)

    Z = np.asarray(ml_res["Z_pca"])
    T_arr = np.asarray(ml_res["T_arr"])
    sc = ax1.scatter(Z[:, 0], Z[:, 1], c=T_arr, cmap="coolwarm", s=12, alpha=0.65)
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(r"Temperature $k_B T / J$")
    ax1.set_xlabel(rf"Principal Component 1 ({ml_res['pca_explained_variance_ratio'][0]*100:.1f}% var)")
    ax1.set_ylabel(rf"Principal Component 2 ({ml_res['pca_explained_variance_ratio'][1]*100:.1f}% var)")
    ax1.set_title(
        rf"Unsupervised PCA of Raw Spin States ($|r(\mathrm{{PC1}}, m)| = {ml_res['pc1_magnetization_abs_correlation']:.4f}$)",
        fontweight="bold",
    )
    ax1.grid(alpha=0.22)

    temps = np.asarray(ml_res["temperatures"])
    p_fm = np.asarray(ml_res["mean_p_fm"])
    p_std = np.asarray(ml_res["std_p_fm"])
    ax2.fill_between(temps, np.clip(p_fm - p_std, 0, 1), np.clip(p_fm + p_std, 0, 1), color="#2563eb", alpha=0.16)
    ax2.plot(temps, p_fm, marker="o", ms=4.5, lw=2.0, color="#2563eb", label=r"$P(\mathrm{Ferromagnetic} \mid s)$")
    ax2.axhline(0.5, color="#64748b", ls=":", lw=1.1)
    ax2.axvline(TC_ONSAGER, color="#0f172a", ls="--", lw=1.3, label=rf"Exact Onsager $T_c = {TC_ONSAGER:.4f}$")
    ax2.axvline(
        float(ml_res["tc_ml_estimate"]),
        color="#dc2626",
        ls="-.",
        lw=1.7,
        label=rf"ML Crossing $T_c^{{\mathrm{{ML}}}} = {ml_res['tc_ml_estimate']:.4f}$",
    )
    ax2.set_ylim(-0.04, 1.06)
    ax2.set_xlabel(r"Temperature $k_B T / J$")
    ax2.set_ylabel("Predicted Ferromagnetic Probability")
    ax2.set_title("Phase Boundary Discovery via Supervised Probe", fontweight="bold")
    ax2.grid(alpha=0.22)
    ax2.legend(fontsize=8.5, loc="lower left")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
