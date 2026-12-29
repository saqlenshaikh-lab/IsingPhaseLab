"""IsingPhaseLab: 2D Ising Criticality, Finite-Size Scaling & ML Phase Discovery."""

from ising_lab.exact import (
    BETA_EXACT,
    GAMMA_EXACT,
    NU_EXACT,
    TC_ONSAGER,
    exact_small_lattice_observables,
    onsager_magnetization,
)
from ising_lab.lattice import (
    IsingLattice,
    lattice_energy,
    metropolis_sweep,
    run_simulation,
    wolff_step,
)
from ising_lab.ml_phases import run_ml_phase_discovery
from ising_lab.observables import (
    ThermodynamicEstimate,
    compute_autocorrelation_time,
    estimate_thermodynamics_jackknife,
)
from ising_lab.scaling import estimate_binder_crossing_tc, extract_fss_exponents

__all__ = [
    "BETA_EXACT",
    "GAMMA_EXACT",
    "NU_EXACT",
    "TC_ONSAGER",
    "IsingLattice",
    "ThermodynamicEstimate",
    "compute_autocorrelation_time",
    "estimate_binder_crossing_tc",
    "estimate_thermodynamics_jackknife",
    "exact_small_lattice_observables",
    "extract_fss_exponents",
    "lattice_energy",
    "metropolis_sweep",
    "onsager_magnetization",
    "run_ml_phase_discovery",
    "run_simulation",
    "wolff_step",
]

__version__ = "1.0.0"
