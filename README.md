# Adaptive Operator Inference

Code for the paper *Adaptive operator inference via transport of learned dynamics across evolving
subspaces* by Amirpasha Hedayat, Laura Balzano and Karthik Duraisamy.

Operator inference (OpInf) learns a small polynomial model of a dynamical system from snapshot
data. Like any static surrogate, it is only good while the dynamics stay close to what it saw
during training. Adaptive OpInf keeps learning while it runs. Every few reduced steps it receives one
correction state (from a cheap full-order solve or from sparse sensors), updates its basis, carries
the learned operator into the new basis and refreshes it with recursive least squares. The result is
a model trained on a handful of snapshots that stays accurate far beyond its training window.

![Forced 2D turbulence](assets/turbulence.png)
*Forced 2D turbulence. Top: full-order model. Middle: static OpInf. Bottom: adaptive OpInf with
one coarse FOM step every five reduced steps. Both models have $r = 4$ and were trained on the
first 10 of 800 snapshots.*

## How it works

Offline, a POD basis $\Phi$ and an operator $O$ are fit to the first $M$ snapshots, giving the
discrete model $a_{k+1} = O\,d(a_k, u_k)$ with $d = [1;\ a;\ a\otimes a;\ u]$.
Online, every `zs` reduced steps:

1. a **correction** supplies one full-order state,
2. a **subspace tracker** updates the basis, $\Phi \to \Phi'$, with $T = \Phi'^\top \Phi$,
3. the operator and its regression memory are **transported** into the new basis,
4. **recursive least squares** absorbs the new pair, and the ROM continues.

Step 3 is the part that matters most. The package has both transport rules from the paper,
*orthogonal transport* ($O' = T O H^{-1}$) and *oblique transport* ($O' = T O H^\top$), and both
the direct and the square-root realization of RLS.

## Installation

```bash
git clone https://github.com/APHedayat/adaptive-opinf.git
cd adaptive-opinf
pip install -e ".[demos]"
```

The package itself only needs NumPy, SciPy and Matplotlib.

## Quick start

```python
import adaptive_opinf as ao
from adaptive_opinf.problems import Burgers

fom = Burgers(dt=1e-3)
Q = fom.simulate(fom.initial_condition(), 500)          # (N, 501) snapshots

rom = ao.AdaptiveOpInf(
    r=4,
    correction=ao.CoarseFOM(Burgers(dt=5e-3)),            # one FOM step of size zs*dt
    model=ao.OpInfModel(reg=1e-6),
    tracker=ao.ISVD(forgetting=0.01),
    operator_update=ao.RLS(transport="oblique", sqrt=True, forgetting=0.8, delta=1e-2),
    zs=5, dt=1e-3,
).fit(Q[:, :10])                                          # train on 10 snapshots only

Q_rom = rom.predict(Q[:, 0], 500)
print(ao.relative_error(Q_rom, Q))                       # about 0.01, static OpInf gives 0.48
```

To use your own problem, all you need is a solver with a `step(q, t)` method (or a plain
function). [`demos/00_custom_problem.ipynb`](demos/00_custom_problem.ipynb) walks through it.

## What is in the package

| | options |
|---|---|
| **Model** `OpInfModel` | linear or quadratic (`quadratic=True`), inputs (`n_inputs`), Tikhonov `reg` as one number or one weight per block |
| **Corrections** | `CoarseFOM` (coarse-step FOM), `ROMInitialized` (one FOM step from the ROM state), `SensorCorrection` (sparse noisy sensors, fixed or resampled `SensorArray`) |
| **Trackers** | `ISVD`, `Oja`, `OneStep`, `GROUSE`, `PAST` (and PETRELS with `least_squares=True`), `WindowedSVD`, `Direct` |
| **Operator updates** | `RLS(transport="oblique" or "orthogonal", sqrt=True/False, forgetting, delta, ridge, rescale)`; passing `ridge` turns on the prediction ridge |
| **Baselines** | `StaticOpInf`, `TransportOnly`, `Refit`, `TransportRefit` |
| **Test problems** | `Burgers`, `FisherKPP`, `ShearLayer`, `Thermals`, `ForcedTurbulence`, `FitzHughNagumo` (+ `LiftedFHN`) |

Nothing is hard-coded. Every piece is an object you build with its own settings and hand to
`AdaptiveOpInf`, and each of them can be replaced by your own class with the same two methods
(see the base classes `Correction`, `Tracker` and `OperatorUpdate`).

## Demos

Each notebook regenerates one set of results from the paper, with all settings in one cell at
the top. Errors are relative errors over the whole trajectory.

| notebook | problem | static | adaptive, coarse-step | adaptive, ROM-initialized |
|---|---|---|---|---|
| [00_custom_problem](demos/00_custom_problem.ipynb) | tutorial: your own solver, every component | | | |
| [01_burgers](demos/01_burgers.ipynb) | viscous Burgers | 0.466 | 0.0088 | 0.0026 |
| [02_fisher_kpp](demos/02_fisher_kpp.ipynb) | rotating Fisher–KPP front | 0.782 | 0.0234 | 0.0183 |
| [03_shear_layer](demos/03_shear_layer.ipynb) | double shear layer | 0.335 | 0.0052 | 0.0129 |
| [04_rising_thermals](demos/04_rising_thermals.ipynb) | rising thermals (Boussinesq) | 0.983 | 0.0683 | 0.521 |
| [05_forced_turbulence](demos/05_forced_turbulence.ipynb) | forced 2D turbulence | 0.753 | 0.0340 | 0.556 |
| [06_fitzhugh_nagumo](demos/06_fitzhugh_nagumo.ipynb) | FitzHugh–Nagumo, lifted quadratic model with input | 0.324 | 0.101 ($r=10$, linear) | 0.037 ($r=5$, quadratic) |
| [07_digital_twin](demos/07_digital_twin.ipynb) | forced turbulence from sensors | 0.753 | 0.086 (fixed array, 25% of grid) | 0.128 (41 resampled sensors) |

In the last row the two columns are the two sensor settings, not FOM corrections.
The larger cases take a few minutes each, mostly for the full-order runs.

A note on reproducibility. The numbers above were produced with NumPy and SciPy on Apple
Accelerate. The ROM-initialized configurations sit in narrow regions of their hyperparameters,
so a different BLAS can move their errors in the second digit; the coarse-step and sensor results
are much less sensitive. The hyperparameters in the notebooks are kept at full precision for the
same reason.

## Repository layout

```
adaptive-opinf/
├── src/adaptive_opinf/
│   ├── adaptive.py       AdaptiveOpInf, the online loop (Algorithm 1)
│   ├── static.py         static OpInf
│   ├── model.py          discrete OpInf model and regularized fit
│   ├── features.py       feature vector d(a, u) and its transport maps
│   ├── pod.py            POD basis
│   ├── corrections.py    coarse-step, ROM-initialized and sensor corrections
│   ├── sensors.py        sensor arrays, reconstruction, offline calibration
│   ├── trackers.py       subspace trackers
│   ├── updates.py        RLS and the baselines
│   ├── metrics.py        errors
│   ├── plotting.py       small plotting helpers for the demos
│   └── problems/         full-order solvers of the paper
├── demos/                notebooks
└── tests/
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Citation

```bibtex
@article{hedayat2026adaptive,
  title   = {Adaptive operator inference via transport of learned dynamics across evolving subspaces},
  author  = {Hedayat, Amirpasha and Balzano, Laura and Duraisamy, Karthik},
  year    = {2026}
}
```

## License

MIT
