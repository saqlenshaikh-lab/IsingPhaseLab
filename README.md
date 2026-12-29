# IsingPhaseLab: Critical Phenomena, Finite-Size Scaling & ML Phase Discovery in the 2D Ising Model

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Statistical Physics](https://img.shields.io/badge/Physics-Statistical%20Mechanics-0f766e)
![Monte Carlo](https://img.shields.io/badge/Method-Wolff%20Cluster%20MC-2563eb)
![Scikit-learn](https://img.shields.io/badge/ML-PCA%20%26%20Phase%20Classification-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-16a34a)

**IsingPhaseLab** is a computational statistical physics study of second-order phase transitions and universality in the 2D square-lattice ferromagnetic Ising model. Built as a reproducible PhD-level numerical physics laboratory, it benchmarks **Wolff single-cluster Monte Carlo** against **Metropolis-Hastings**, validates detailed balance against exact small-lattice partition-function enumeration, extracts critical exponents via **Binder cumulant crossings** and **Finite-Size Scaling (FSS)** with blocked-jackknife error analysis, and bridges statistical mechanics with **unsupervised machine learning phase discovery**.

---

## Physical System & Analytical Benchmarks

We study the zero-field 2D square-lattice Ising Hamiltonian with periodic boundary conditions ($J = k_B = 1$):

$$\mathcal{H}(\{s_i\}) = -J \sum_{\langle i, j \rangle} s_i s_j, \qquad s_i \in \{-1, +1\}$$

The model admits Onsager's exact solution in the thermodynamic limit ($L \to \infty$), providing rigorous ground-truth benchmarks for numerical verification:

- **Critical temperature**: $T_c = \dfrac{2J}{k_B \ln(1 + \sqrt{2})} \approx 2.269185$
- **Spontaneous magnetization** ($T < T_c$): $M(T) = \left[1 - \sinh^{-4}\!\left(\dfrac{2J}{k_B T}\right)\right]^{1/8}$
- **2D Ising universality class critical exponents**: $\beta = \frac{1}{8} = 0.125$, $\gamma = \frac{7}{4} = 1.750$, $\nu = 1.000$

---

## Methodology

1. **Exact Partition-Function Validation**: Enumerates all $2^{L^2}$ microstates on a $3 \times 3$ periodic lattice to verify that both Metropolis-Hastings and Wolff cluster samplers satisfy detailed balance within jackknife uncertainty.
2. **Cluster Monte Carlo & Critical Slowing Down**: Implements checkerboard-vectorized Metropolis updates (for even bipartite lattices, with exact random-site single-spin fallback on odd $L$) alongside the **Wolff single-cluster algorithm** ($p_{\text{add}} = 1 - e^{-2\beta J}$), quantifying integrated autocorrelation times $\tau_{\text{int}}$ via Madras–Sokal windowing at $T = T_c$.
3. **Thermodynamics & Blocked Jackknife Error Bars**: Computes $\langle e \rangle$, $\langle |m| \rangle$, specific heat $C_v = N\beta^2 \operatorname{Var}(e)$, susceptibility $\chi = N\beta \operatorname{Var}(|m|)$, and 4th-order Binder cumulant $U_4 = 1 - \frac{\langle m^4 \rangle}{3\langle m^2 \rangle^2}$ across $L \in \{8, 12, 16, 24\}$ with 20-block jackknife standard errors.
4. **Finite-Size Scaling (FSS)**: Locates $T_c$ from scale-invariant Binder cumulant crossings and extracts $\gamma/\nu$ and $\beta/\nu$ from log-log scaling $\chi_{\max}(L) \propto L^{\gamma/\nu}$ and $\langle |m| \rangle(T_c, L) \propto L^{-\beta/\nu}$, followed by universal scaling collapse $\chi L^{-\gamma/\nu}$ vs. $t L^{1/\nu}$.
5. **Machine Learning Phase Discovery**: Applies unsupervised PCA directly to raw $16 \times 16$ spin configurations (recovering the physical order parameter without prior knowledge of $\mathcal{H}$) and trains a $\mathbb{Z}_2$-invariant logistic probe solely on deep ordered ($T \le 1.85$) and disordered ($T \ge 2.85$) anchors to locate $T_c^{\text{ML}}$.

---

## Verified Numerical Results

All metrics below are reproduced by `scripts/run_experiment.py` and logged in [`results/physics_benchmark_summary.json`](results/physics_benchmark_summary.json).

| Physical Quantity / Benchmark | Numerical Result | Exact / Reference | Relative Error |
| :--- | :---: | :---: | :---: |
| Exact $3 \times 3$ Energy $\langle e \rangle$ at $T_c$ (Wolff) | $-1.5940 \pm 0.0105$ | $-1.6112$ | $1.07\%$ ($1.6\sigma$) |
| Exact $3 \times 3$ Magnetization $\langle \|m\| \rangle$ at $T_c$ (Wolff) | $0.8648 \pm 0.0042$ | $0.8711$ | $0.72\%$ ($1.5\sigma$) |
| Critical Temperature $T_c$ (Binder Cumulant Crossing) | **$2.2549 \pm 0.0185$** | **$2.2692$** (Onsager) | **0.63%** |
| Critical Exponent Ratio $\gamma / \nu$ (FSS $\chi_{\max}$ fit) | **$1.827$** | **$1.750$** ($7/4$) | **4.37%** |
| Critical Exponent Ratio $\beta / \nu$ (FSS $\langle \|m\| \rangle$ fit) | **$0.110$** | **$0.125$** ($1/8$) | **12.17%** |
| Autocorrelation at $T_c$ ($L=24$): Metropolis vs. Wolff | $\tau_{\text{Metro}} = 33.90$ vs. $\tau_{\text{Wolff}} = 1.92$ | $z_{\text{Wolff}} \ll z_{\text{Metro}}$ | **17.6× speedup** |
| Unsupervised PCA Order-Parameter Recovery $\|r(\text{PC1}, m)\|$ | **$1.00000$** | $1.0$ | — |
| ML Phase Boundary Estimate $T_c^{\text{ML}}$ ($L=16$) | **$2.3345$** | **$2.2692$** (Onsager) | **2.88%** |

---

## Diagnostic Figures

### 1. Thermodynamic Observables & Exact Onsager Solution
![Thermodynamic Observables and Onsager Solution](assets/observables_and_onsager.png)

### 2. Binder Cumulant Crossing & Finite-Size Scaling Collapse
![Binder Crossing and Finite-Size Scaling Collapse](assets/binder_and_fss_collapse.png)

### 3. Spin Microstates & Elimination of Critical Slowing Down
![Critical Slowing Down Benchmark](assets/critical_slowing_down.png)

### 4. Unsupervised PCA & ML Phase Boundary Discovery
![ML Phase Discovery](assets/ml_phase_discovery.png)

---

## Repository Structure

```text
IsingPhaseLab/
├── .github/workflows/ci.yml              # Automated pytest CI workflow
├── assets/                               # Publication-quality diagnostic figures
├── results/
│   ├── phase_scan_observables.csv        # Full multi-L thermodynamic scan with error bars
│   └── physics_benchmark_summary.json    # Verified exact, FSS, autocorrelation, & ML metrics
├── scripts/
│   └── run_experiment.py                 # End-to-end reproducible computational study
├── src/ising_lab/
│   ├── exact.py                          # Onsager exact solution & small-L enumeration
│   ├── lattice.py                        # Checkerboard Metropolis & Wolff cluster samplers
│   ├── observables.py                    # Blocked-jackknife observables & tau_int estimator
│   ├── scaling.py                        # Binder crossing & log-log FSS exponent fits
│   ├── ml_phases.py                      # Unsupervised PCA & ML phase boundary probe
│   └── plotting.py                       # Matplotlib figure generation
├── tests/                                # Exact detailed-balance, scaling, & ML tests (7 tests)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/saqlenshaikh-lab/IsingPhaseLab.git
cd IsingPhaseLab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full computational physics study & regenerate all figures
python scripts/run_experiment.py

# Run exact detailed-balance, autocorrelation, FSS, and ML verification tests
pytest -v
```

---

## References

1. L. Onsager, *Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition*, Phys. Rev. **65**, 117 (1944).
2. K. Binder, *Finite Size Scaling Analysis of Ising Model Block Distribution Functions*, Z. Phys. B **43**, 119 (1981).
3. U. Wolff, *Collective Monte Carlo Updating for Spin Systems*, Phys. Rev. Lett. **62**, 361 (1989).
4. M. E. J. Newman & G. T. Barkema, *Monte Carlo Methods in Statistical Physics*, Oxford University Press (1999).
5. L. Wang, *Discovering Phase Transitions with Unsupervised Learning*, Phys. Rev. B **94**, 195105 (2016).
6. J. Carrasquilla & R. G. Melko, *Machine Learning Phases of Matter*, Nature Physics **13**, 431 (2017).

## License

Released under the [MIT License](LICENSE).
