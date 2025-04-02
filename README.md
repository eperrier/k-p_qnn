# K-P QNN Optimization: SU(3) Sub-Riemannian Example

This repository contains Python code demonstrating gradient-based optimization using K-P Quantum Neural Networks (QNN) applied to a control problem in SU(3). Specifically, we replicate the analytical results obtained from the sub-Riemannian geodesic approach described in Albertini et al. (2020).

## Overview

The code provided demonstrates how to numerically recover the minimal-time solution for generating a target unitary operation in the Lie group SU(3). The specific target chosen is:

\[ U_f = e^{-i \frac{\pi}{4}\lambda_6} \]

where \(\lambda_6\) is the sixth Gell-Mann matrix.

The approach leverages the sub-Riemannian geometry associated with a Cartan decomposition, optimizing over parameters that belong to orthogonal subsets of the Lie algebra (\(\mathfrak{k}\) and \(\mathfrak{p}\) subspaces).

## Components

- **Python implementation** using `JAX` for efficient gradient-based optimization.
- **Gell-Mann matrices** defined explicitly for the SU(3) Lie algebra.
- **Gradient descent optimizer** to minimize a carefully defined cost function.
- **Cost function** incorporates fidelity and path-length penalties to guide the optimization.

## Files

- `kp_qnn_su3_example.py`: Python script that performs optimization.
- `README.md`: This file.

## Installation

Install required dependencies:

```bash
pip install jax jaxlib matplotlib numpy
```

## Usage

Run the optimization:

```bash
python kp_qnn_su3_example.py
```

The script outputs:
- Final cost value
- Fidelity of the optimized unitary with respect to the target
- A plot showing cost convergence over training iterations

## Analytical Verification

This code numerically verifies the analytical solution from Albertini et al. (2020) and Perrier et al. (2024). Key theoretical results compared include:

- Calculation of \(\Omega T\) minimal-time solution.
- Verification of commutant conditions and optimal control Hamiltonian construction.

## References

- Albertini, F., D’Alessandro, D. (2020). Sub-Riemannian geodesics on SU(n)/S(U(n-1)×U(1)) and optimal control of three-level quantum systems. *Journal of Mathematical Physics*, 61(1), 012106. [DOI](https://doi.org/10.1063/1.5124935)
- Perrier, E., Jackson, C. (2024). Solving the *K-P* problem with the Global Cartan Decomposition. arXiv:2404.02358

## License

This project is provided under the MIT License. See [LICENSE](LICENSE) file for more details.

