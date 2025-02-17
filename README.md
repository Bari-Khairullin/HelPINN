# HelPINN

Physics-Informed Neural Networks for Solving the Helmholtz Equation with Complex Wavenumber.

## Repository Structure

**helpinn/** \
│ \
├── **physics/** \
│   ├── **problems/** \
│   │   └── plasma1D.py                 # Data generation for the 1D Helmholtz problem \
│   └── **solvers/** \
│       └── semi_analytical_1d.py       # Solver for plasma1D \
│ \
├── **torch/** \
│   ├── **activations/** \
│   │   └── activation_modules.py        # Activation functions for neural networks \
│   ├── **dataset/** \
│   │   └── dataset_class.py             # Dataset to handle training and validation \
│   ├── **equations/** \
│   │   ├── differentiation.py            # Differential operators \
│   │   ├── equation_class.py             # Main class to handle different kinds of equations \
│   │   ├── norms.py                      # Lp norm implementation \
│   │   ├── data_eqn.py                   # Equation to fit data \
│   │   ├── helmholtz.py                  # Equation to fit Helmholtz PDE \
│   │   └── bc_1D_transparent.py         # Equations of Transparent Boundary Conditions for 1D scattering problem \
│   └── **models/** \
│       └── FNN_module.py                 # Fully-Connected Neural Network with Fourier Features and complex parameters \
│ \
├── **training/** \
│   └── trainer.py                        # Class to train and track \
│ \
└── **utils/** \
    ├── autodict.py                       # Class for convenient loss tracking \
    └── dtypes.py                         # Control all parameters and tensors dtypes from here \

**notebooks/** \
├── 1.1-data-expressiveness.ipynb        # Notebook with data fitting example \
└── 1.2-PINN-baseline.ipynb              # Notebook with PINN fitting example \

.gitignore \
setup.py \
requirements.txt                          # Works poorly for now \
README.md \

## Installation
1. git clone *repository*
2. cd *repository_folder*
3. pip install -e .