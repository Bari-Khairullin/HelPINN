# HelPINN

HelPINN compares two physics-informed neural networks for one-dimensional
Helmholtz scattering in absorbing plasmas. The direct PINN learns the complex
field with transparent boundary conditions. The Lie/Riccati PINN learns the
ratio of backward and forward waves and reconstructs the field by quadrature.
Its constant carrier basis keeps the residual defined at density jumps and
near a vanishing wavenumber. The benchmark uses TE at normal incidence
with vacuum exteriors.

## Installation

Use Python 3.11+ with a PyTorch installation appropriate for your hardware.

```bash
python -m pip install -e .
git -C /path/to/PlasmaTorch checkout 0cfc6c186b173bd8826c5a1c3802221d08ea18e7
python -m pip install /path/to/PlasmaTorch
```

PlasmaTorch is an external dependency, imported as `plast`. Obtain it from its
maintainer and follow its licensing terms. The benchmark campaign consumes saved reference fields.

## Examples

```bash
python -m examples.fit_reference
python -m examples.direct_pinn --device cpu
python -m examples.lie_pinn --device cpu
```

Each example accepts `--case`, `--device`, `--seed`, `--config` and `--output`.
The first fits a network to the PlasmaTorch field at the TM interface. It is
a supervised demonstration. Direct and Lie/Riccati training use the equations
and boundary conditions, with PlasmaTorch used for evaluation.

## benchmark

The benchmark campaign compares five Lie/Riccati PINN configurations
on the same 200 one-dimensional TE cases with seed 17. It uses 176 cases
from the four archived profile families and 24 additional cases near
critical density. PlasmaTorch reference fields determine the errors and
are excluded from the training loss.

| Configuration | Activation | Width | Adam steps | L-BFGS steps | Boundary |
|---|---|---:|---:|---:|---|
| Baseline | Tanh | 32 | 300 | 20 | Loss term |
| Longer | Tanh | 32 | 1200 | 100 | Loss term |
| SiLU | SiLU | 32 | 1200 | 100 | Loss term |
| Hard boundary | Tanh | 32 | 1200 | 100 | Enforced by construction |
| Spectral | SiLU | 48 | 1600 | 140 | Enforced by construction |

The spectral configuration also uses a fixed, wider set of Fourier frequencies.
All five configurations use one network over the full interval and retain
192 interior collocation points and the two boundary planes. The primary
metric is the relative L2 error of the complex field, with numerical failures
included as infinite errors in the median.

Place the manifest and the reference archives in a run directory. Each
archive goes in `reference/<case>.npz`. The first two cases in the manifest
form the pilot, and its ten checkpoints count toward the total of 1000.

```bash
python -m scripts.compare_lie runs/benchmark --workers 8
python -m scripts.verify_lie runs/benchmark --reference-root runs/benchmark/reference
```

The runner writes one JSON checkpoint and one compressed prediction for
each successful run. Restart with the same manifest and reference files to
resume. The verifier checks the full case/configuration matrix, reference
hashes, and recorded metrics against the saved predictions.
