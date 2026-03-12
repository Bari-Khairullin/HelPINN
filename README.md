# HelPINN

HelPINN compares two physics-informed neural networks for one-dimensional
Helmholtz scattering in absorbing plasmas. The direct PINN learns the complex
field with transparent boundary conditions. The Lie/Riccati PINN learns the
ratio of backward and forward waves and reconstructs the field by quadrature.
Its constant carrier basis keeps the residual defined at density jumps and
near a vanishing local wavenumber. The benchmark uses TE at normal incidence
with vacuum exteriors.

## Installation

Use Python 3.11+ with a PyTorch installation appropriate for your hardware.

```bash
python -m pip install -e .
git -C /path/to/PlasmaTorch checkout 0cfc6c186b173bd8826c5a1c3802221d08ea18e7
python -m pip install /path/to/PlasmaTorch
python -m scripts.run_pinn_pipelines verify
```

PlasmaTorch is an external dependency, imported as `plast`. Obtain it from its
maintainer and follow its licensing terms. The reference checks cover vacuum
phase, a lossy slab with a closed-form solution, and a TM interface just above
the critical angle.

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

```bash
python -m scripts.run_pinn_pipelines manifest --output runs/benchmark
bash tools/run_campaign.sh runs/benchmark 8
python tools/summarize.py runs/benchmark
```

The configuration defines three seeds, four density profiles and 256 physical
cases. The campaign checks reference convergence, runs a 12-case pilot, and
then completes 1,536 baseline and 576 paired ablation trainings. Existing
terminal records are retained on restart with the same code and configuration.
The benchmark compares complex fields at their original phase, with the
incoming amplitude set to one at the left boundary. It reports energy
reflection, transmission and absorption and keeps reference and training
timings separate. Smooth profiles are also evaluated using piecewise-constant
midpoint cells in PlasmaTorch. Use these grid-converged references for
comparisons when available. The midpoint model avoids the grid-dependent
switch between PlasmaTorch propagators near cutoff on smoothly varying input.
Check the output status and accuracy columns before treating
a finite prediction as a successful physical solution.

The output directory holds reference fields, run manifests, logs, metrics and
figures. The `report/` subdirectory holds CSV tables, near-critical field plots
and paired ablations. These are generated artefacts and belong outside Git.
