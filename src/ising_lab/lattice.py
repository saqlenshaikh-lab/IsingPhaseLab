"""2D Ising spin lattice with vectorized checkerboard Metropolis and Wolff cluster updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def lattice_energy(spins: np.ndarray, J: float = 1.0) -> float:
    """Compute total Ising Hamiltonian H = -J * sum_<i,j> s_i s_j with periodic BCs."""
    right = np.roll(spins, -1, axis=1)
    down = np.roll(spins, -1, axis=0)
    return float(-J * np.sum(spins * (right + down), dtype=np.int64))


def _build_neighbor_table(L: int) -> np.ndarray:
    """Precompute 4 periodic nearest-neighbor flat indices for an L x L square lattice."""
    n = L * L
    neighbors = np.empty((n, 4), dtype=np.int32)
    for r in range(L):
        up = ((r - 1) % L) * L
        down = ((r + 1) % L) * L
        row = r * L
        for c in range(L):
            idx = row + c
            neighbors[idx, 0] = up + c
            neighbors[idx, 1] = down + c
            neighbors[idx, 2] = row + ((c - 1) % L)
            neighbors[idx, 3] = row + ((c + 1) % L)
    return neighbors


@dataclass
class IsingLattice:
    """2D periodic square-lattice Ising spin system."""

    L: int
    J: float = 1.0
    spins: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.spins is None:
            self.spins = np.ones((self.L, self.L), dtype=np.int8)
        else:
            self.spins = np.asarray(self.spins, dtype=np.int8).copy()
        self.n_spins = self.L * self.L
        # Checkerboard sublattice masks for exact parallel Metropolis updates
        grid_r, grid_c = np.indices((self.L, self.L))
        self._even_mask = ((grid_r + grid_c) & 1) == 0
        self._odd_mask = ~self._even_mask
        self._neighbors = _build_neighbor_table(self.L)

    def randomize(self, rng: np.random.Generator) -> None:
        """Initialize a hot (infinite-temperature) disordered spin configuration."""
        self.spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(self.L, self.L))

    def align(self) -> None:
        """Initialize a cold (ground-state) ferromagnetic spin configuration."""
        self.spins.fill(1)

    def energy_per_spin(self) -> float:
        return lattice_energy(self.spins, self.J) / self.n_spins

    def magnetization_per_spin(self) -> float:
        return float(np.sum(self.spins, dtype=np.int64)) / self.n_spins


def metropolis_sweep(
    lattice: IsingLattice,
    temperature: float,
    rng: np.random.Generator,
) -> None:
    """Perform one full Metropolis-Hastings sweep (N spin flip attempts).

    Uses exact checkerboard-vectorized updates on bipartite even-L periodic
    lattices, and exact random-site single-spin updates on odd-L periodic
    lattices (which are non-bipartite across the periodic boundary).
    """
    beta = 1.0 / temperature
    spins = lattice.spins
    J = lattice.J

    if lattice.L % 2 == 0:
        for mask in (lattice._even_mask, lattice._odd_mask):
            nb_sum = (
                np.roll(spins, 1, axis=0)
                + np.roll(spins, -1, axis=0)
                + np.roll(spins, 1, axis=1)
                + np.roll(spins, -1, axis=1)
            )
            dE = 2.0 * J * spins[mask] * nb_sum[mask]
            accept = (dE <= 0.0) | (rng.random(dE.shape) < np.exp(-beta * np.maximum(dE, 0.0)))
            sub = spins[mask]
            sub[accept] = -sub[accept]
            spins[mask] = sub
    else:
        flat = spins.ravel()
        neighbors = lattice._neighbors
        n = lattice.n_spins
        sites = rng.integers(0, n, size=n)
        u = rng.random(size=n)
        for k in range(n):
            s_idx = int(sites[k])
            nb = neighbors[s_idx]
            nb_sum = int(flat[nb[0]]) + int(flat[nb[1]]) + int(flat[nb[2]]) + int(flat[nb[3]])
            dE = 2.0 * J * int(flat[s_idx]) * nb_sum
            if dE <= 0.0 or u[k] < np.exp(-beta * dE):
                flat[s_idx] = -flat[s_idx]


def wolff_step(
    lattice: IsingLattice,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Perform one Wolff single-cluster update (Wolff 1989) eliminating critical slowing down.

    Returns the size of the flipped cluster.
    """
    p_add = 1.0 - float(np.exp(-2.0 * lattice.J / temperature))
    flat = lattice.spins.ravel()
    neighbors = lattice._neighbors
    n = lattice.n_spins

    seed = int(rng.integers(0, n))
    spin_val = int(flat[seed])
    # Flip immediately upon adding to cluster (avoids separate visited array!)
    flat[seed] = -spin_val
    stack: List[int] = [seed]
    cluster_size = 1

    while stack:
        site = stack.pop()
        nb0, nb1, nb2, nb3 = neighbors[site]
        for nb in (nb0, nb1, nb2, nb3):
            if flat[nb] == spin_val and rng.random() < p_add:
                flat[nb] = -spin_val
                stack.append(int(nb))
                cluster_size += 1

    return cluster_size


def run_simulation(
    L: int,
    temperature: float,
    n_therm: int = 350,
    n_measure: int = 1200,
    algorithm: str = "wolff",
    seed: int = 42,
    J: float = 1.0,
    record_snapshots: int = 0,
) -> Dict[str, np.ndarray]:
    """Run thermalization and production measurements at a single (L, T) point."""
    rng = np.random.default_rng(seed)
    lattice = IsingLattice(L=L, J=J)
    if temperature > 2.27 * J:
        lattice.randomize(rng)
    else:
        lattice.align()

    def _step() -> None:
        if algorithm == "wolff":
            # Perform 2 Wolff cluster flips per measurement sweep for rapid decorrelation
            wolff_step(lattice, temperature, rng)
            wolff_step(lattice, temperature, rng)
        elif algorithm == "metropolis":
            metropolis_sweep(lattice, temperature, rng)
        else:
            raise ValueError(f"Unknown algorithm '{algorithm}'. Choose 'wolff' or 'metropolis'.")

    for _ in range(n_therm):
        _step()

    energies = np.empty(n_measure, dtype=np.float64)
    magnetizations = np.empty(n_measure, dtype=np.float64)

    snap_indices = (
        set(np.linspace(0, n_measure - 1, record_snapshots, dtype=int).tolist())
        if record_snapshots > 0
        else set()
    )
    snapshots: List[np.ndarray] = []

    for i in range(n_measure):
        _step()
        energies[i] = lattice.energy_per_spin()
        magnetizations[i] = lattice.magnetization_per_spin()
        if i in snap_indices:
            snapshots.append(lattice.spins.copy())

    out: Dict[str, np.ndarray] = {
        "energies": energies,
        "magnetizations": magnetizations,
    }
    if record_snapshots > 0:
        out["snapshots"] = np.asarray(snapshots, dtype=np.int8)
    return out
