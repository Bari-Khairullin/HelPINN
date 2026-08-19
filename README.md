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

## Local Riccati PINN

The local solver splits the domain at each material interface and uses at least
four cells per exterior vacuum wavelength within each material segment. Each
cell has a fixed tanh hidden layer and complex output weights trained by
Levenberg–Marquardt on the Riccati equation residual. The outgoing condition
and continuity across cells are imposed exactly. Gauss–Legendre quadrature
recovers the field from the trained ratio. Training uses the analytic material
profile, with no samples of a reference field.

Evaluate the solver against the existing benchmark archive (its
`manifest.json`, `reference/`, and, where available, `reference-midpoint/`):

```bash
python -m scripts.evaluate_local_riccati runs/benchmark \
  --output runs/benchmark/report/local-riccati.csv
```

Add `--pilot` to evaluate the 12 designated pilot cases. The script writes
per-case complex field errors and absolute R/T/A errors and exits nonzero
if any field error exceeds 1%. The local model is deterministic. The report
contains one result per physical case.

### Benchmark rerun

From the repository root, use the Python environment with PlasmaTorch at
`0cfc6c186b173bd8826c5a1c3802221d08ea18e7`. Pass the original output directory
and a separate destination. The runner resumes from completed job JSON files.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.rerun_benchmark ORIGINAL_OUTPUT RERUN_OUTPUT --workers 8
python -m scripts.report_rerun RERUN_OUTPUT
```

The timing ablations run sequentially after the parallel stages. The reporting
command requires all jobs unless `--partial` is supplied.

## Architecture and spatial weighting comparisons

From the repository root, use `ssh homepc` when available. Run with one BLAS
and PyTorch thread per worker:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.run_experiments ARCHIVE CRITICAL_REFERENCE_DIR runs/follow-up --workers 8
python -m scripts.summarize_experiments ARCHIVE runs/follow-up --prior PREVIOUS_RERUN/jobs
```

`ARCHIVE` is the original benchmark directory. `CRITICAL_REFERENCE_DIR` is
the `reference/` directory from the benchmark rerun, with the archived fields at
densities 0.99 and 1.01, three collision rates, and thickness 6 wavelengths.
Use the same inputs and output directory to resume. The runner estimates
remaining time after a pilot and records progress in `progress.json`.
Each job stores an atomic JSON checkpoint and, for finite results, the
predicted field and scattering amplitudes. Baseline architecture jobs are
shared across all three architecture comparisons.

To run one comparison, replace `scripts.run_experiments` with
`scripts.compare_depth`, `scripts.compare_activations`,
`scripts.compare_initialization`, `scripts.causal_direct`,
`scripts.causal_global_riccati` or `scripts.causal_local_riccati`.
For causal comparisons, both arms use the same spatial groups and
optimization schedule. The local comparison uses four LM blocks per cell
in both arms. The existing local benchmark still uses its single LM fit.
