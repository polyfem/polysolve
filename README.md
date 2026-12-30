# PolySolve

![Build](https://github.com/polyfem/polysolve/workflows/Build/badge.svg)
[![codecov](https://codecov.io/github/polyfem/polysolve/graph/badge.svg?token=9CTTZX9A2D)](https://codecov.io/github/polyfem/polysolve)


[![PyPI](https://img.shields.io/pypi/v/polyfem-polysolve.svg)](https://pypi.org/project/polyfem-polysolve/)
[![Python versions](https://img.shields.io/pypi/pyversions/polyfem-polysolve.svg)](https://pypi.org/project/polyfem-polysolve/)
[![CI](https://github.com/polyfem/polysolve-python/actions/workflows/continuous.yml/badge.svg)](https://github.com/polyfem/polysolve-python/actions/workflows/continuous.yml)
[![Build & publish](https://github.com/polyfem/polysolve-python/actions/workflows/release.yml/badge.svg)](https://github.com/polyfem/polysolve-python/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)


This library contains:
   - a cross-platform wrapper for many different external linear solvers including (but not limited to):

        - CHOLMOD
        - Hypre
        - AMGCL
        - Pardiso

   - robust non-linear solver
   - a mixed-integer quadratic solver (see [Mixed-integer solver](#mixed-integer-solver))
   - Python Bindings


## Example C++ Usage

```c++
const std::string solver_name = "Hypre"
auto solver = Solver::create(solver_name, "");

// Configuration parameters like iteration or accuracy for iterative solvers
// solver->set_parameters(params);

// System sparse matrix
Eigen::SparseMatrix<double> A;

// Right-hand side
Eigen::VectorXd b;

// Solution
Eigen::VectorXd x(b.size());

solver->analyze_pattern(A, A.rows());
solver->factorize(A);
solver->solve(b, x);
```

You can use `Solver::available_solvers()` to obtain the list of available solvers.


## Example Python Usage

Install
```bash
pip install polyfem-polysolve
```

### Non-linear solver

```python
import numpy as np
import scipy.sparse
import polysolve


class Quadratic(polysolve.Problem):
    def value(self, x):
        y = x - np.array([-2.0, 3.0, 1.0])
        return float(y @ y)

    def gradient(self, x):
        return 2.0 * (x - np.array([-2.0, 3.0, 1.0]))

    def hessian(self, x):
        return 2.0 * scipy.sparse.eye(x.size, format="csc")


x, log = polysolve.minimize(
    Quadratic(),
    np.zeros(3),
    {
        "solver": "Newton",
        "line_search": {"method": "Backtracking"},
        "max_iterations": 100,
    },
    {"solver": "Eigen::SimplicialLDLT"},
)

print(x)
print(log)
```

Python subclasses must implement `value(x)`, `gradient(x)`, and `hessian(x)`. Optional PolySolve callbacks such as `solution_changed`,  `stop`, `is_step_valid`, and `max_step_size` can also be implemented on the subclass.

### Linear solves

For a one-off linear system:

```python
A = scipy.sparse.csc_matrix([[4.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])

x = polysolve.solve(A, b, {"solver": "Eigen::SimplicialLDLT"})
```

For repeated solves with the same matrix pattern:

```python
solver = polysolve.LinearSolver({"solver": "Eigen::SimplicialLDLT"})
solver.analyze_pattern(A)
solver.factorise(A)  # factorize(A) is also available

x = solver.solve(b)
print(solver.info())
```


## Mixed-integer solver

`polysolve::mixed_integer::Solver` approximately minimizes a quadratic energy in which some variables must be integers:

```
minimize 1/2 x^T A x - b^T x   subject to   x_i integer for i in I,
```

with `A` symmetric positive definite. It implements the greedy rounding of D. Bommes, H. Zimmer and L. Kobbelt, [*Practical Mixed-Integer Optimization for Geometry Processing*](https://graphics.rwth-aachen.de/media/papers/bommes_2011_cas1_1.pdf), Curves and Surfaces 2010, LNCS 6920 (2012), used in geometry processing for cross fields and quad meshing. It is an independent implementation from the paper.

The solver
1. computes the relaxed solution (every variable real) with a direct solver;
2. repeatedly fixes the integer variables closest to an integer and updates the other variables, until every integer variable is fixed. With `multiple` rounding (the default), a step fixes the variable of smallest rounding error and then, in order of increasing error, more of them while the sum of their errors stays below a threshold (0.5): if fixing a variable moves the others by at most its own rounding error (the a priori estimate of the paper), such a set can be rounded at once without changing any of its rounding decisions;
3. updates after each step with the cheapest of three levels that converges: Gauss-Seidel restricted to the variables whose residual exceeds a tolerance, starting from the neighbors of the variables just fixed; conjugate gradient; a full solve;
4. solves once more with every integer variable fixed.

A fixed variable keeps its index, with an identity row and column, and the zeroed entries stay in the matrix: the sparsity pattern never changes, and all the full solves share one symbolic factorization. The integer variables come out exactly integral.

The linear solver of the full solves is any polysolve linear solver, chosen with the usual linear solver parameters (`Eigen::SimplicialLDLT` when none is given), for instance `Eigen::AccelerateLDLT` on macOS, CHOLMOD or Pardiso in builds that have them.

The target is `polysolve::mixed_integer`; it depends only on `polysolve::linear`. It is built unless `POLYSOLVE_WITH_MIXED_INTEGER` is off.

```c++
#include <polysolve/mixed_integer/Solver.hpp>

auto solver = polysolve::mixed_integer::Solver::create(
    {{"rounding", "multiple"}},                 // mixed-integer parameters (all optional)
    {{"solver", "Eigen::SimplicialLDLT"}},      // linear solver of the full solves
    logger);

std::vector<int> integer_vars = {3, 4, 7};
Eigen::VectorXd x;
solver->solve(A, b, integer_vars, x);          // x[3], x[4], x[7] are integers
std::cout << solver->info().dump(2) << std::endl;
```

`A` must be given with both triangles. A failed factorization (e.g. a singular system) throws `std::runtime_error`.

### Parameters

The parameters (`mixed-integer-solver-spec.json`) and their defaults:

```json
{
    "rounding": "multiple",
    "multiple_rounding_threshold": 0.5,
    "initial_full_solve": true,
    "final_full_solve": true,
    "full_solve_fallback": true,
    "full_solve_residual_tolerance": 1e-6,
    "local_gauss_seidel": {
        "max_iterations": 100000,
        "tolerance": 1e-3
    },
    "conjugate_gradient": {
        "max_iterations": 50,
        "tolerance": 1e-3
    }
}
```

- `rounding`: `multiple` (several variables per step), `iterative` (one per step), `direct` (all at once, from the relaxed solution), or `none` (the relaxed solution, no rounding).
- `multiple_rounding_threshold`: bound on the sum of the rounding errors of the variables rounded in one step (the first one is always rounded).
- `initial_full_solve`: compute the relaxed solution with a full solve; otherwise start from the given `x` and update it.
- `final_full_solve`: solve again once every integer variable is fixed.
- `full_solve_fallback`: use a full solve when the iterative levels do not converge; otherwise leave the solution as they leave it.
- `full_solve_residual_tolerance`: a full solve whose relative residual `max|Ax - b| / max|b|` is larger fails (singular or badly conditioned system).
- `local_gauss_seidel`, `conjugate_gradient`: the iterative levels, converged when every residual `|b_k - (Ax)_k|` is at most `tolerance` times `max|b|`; `max_iterations` 0 disables a level. The conjugate gradient is Jacobi preconditioned.

The defaults are the paper's orientation field settings (tolerance 1e-3, 100000 Gauss-Seidel and 50 conjugate gradient iterations). For problems where every rounding has a global effect the paper suggests no local Gauss-Seidel (`max_iterations` 0).

`info()` reports the rounding steps, how many updates each level did, the iterations, the full solves, the energies of the relaxed and the final solution, and timings.

### Rounding policy

The rounding can be customized with a `RoundingPolicy`: `propose(var, value)` returns the integer the variable would be fixed to, and `commit(var, value)` the one it is fixed to. The solver ranks the free integer variables by `|propose(var, x_var) - x_var|`, applies the threshold rule to these errors, and fixes the chosen variables to the committed values, one after the other. The default, `NearestRounding`, rounds to the nearest integer. A policy can keep state, e.g. to avoid an integer combination that it forbids:

```c++
class MyPolicy : public polysolve::mixed_integer::RoundingPolicy
{
public:
    std::int64_t propose(int var, double value) override { return std::llround(value); }
    std::int64_t commit(int var, double value) override { /* record */ return propose(var, value); }
};

MyPolicy policy;
solver->solve(A, b, integer_vars, x, &policy);
```

Linear equality constraints (Section 2 of the paper) are not supported yet.


# Parameters

Polysolve uses a json file to provide parameters to the individual solvers. The following template can be used as a starting points, and a more detailed explanation of the parameters is below.

```json
{
    "Eigen::LeastSquaresConjugateGradient": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Eigen::DGMRES": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Eigen::ConjugateGradient": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Eigen::BiCGSTAB": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Eigen::GMRES": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Eigen::MINRES": {
        "max_iter": 1000,
        "tolerance": 1e-6
    },
    "Pardiso": {
        "mtype": -1
    },
    "Hypre": {
        "max_iter": 1000,
        "pre_max_iter": 1000,
        "tolerance": 1e-6
    },
    "AMGCL": {
        "precond": {
            "relax": {
                "degree": 16,
                "type": "chebyshev",
                "power_iters": 100,
                "higher": 2,
                "lower": 0.008333333333,
                "scale": true
            },
            "class": "amg",
            "max_levels": 6,
            "direct_coarse": false,
            "ncycle": 2,
            "coarsening": {
                "type": "smoothed_aggregation",
                "estimate_spectral_radius": true,
                "relax": 1,
                "aggr": {
                    "eps_strong": 0
                }
            }
        },
        "solver": {
            "tol": 1e-10,
            "maxiter": 1000,
            "type": "cg"
        }
    }
}
```

###  Iterative solvers (AMGCL, Eigen Internal Solvers, HYPRE)

 - `max_iter` controls the solver's iterations, default `1000`
 - `conv_tol`, `tolerance` controls the convergence tolerance, default `1e-10`

#### Hypre Only

- `pre_max_iter`, number of pre iterations, default `1`
- `use_gpu`, solve on the GPU (the current CUDA device, as a single rank), default `false`. Needs `POLYSOLVE_WITH_CUDA=ON`.

When built with `POLYSOLVE_WITH_MPI=ON`, Hypre splits the rows across [nano-mpi](https://github.com/danielepanozzo/nano-mpi) ranks, which are threads of the calling process, so no `mpirun` is needed. `NANOMPI_NUM_RANKS` sets the number of ranks; the default is the number of cores.

#### AMGCL Only

The default parameters of the AMGCL solver are:
```json
{
    "precond": {
        "relax": {
            "degree": 16,
            "type": "chebyshev",
            "power_iters": 100,
            "higher": 2,
            "lower": 0.008333333333,
            "scale": true
        },
        "class": "amg",
        "max_levels": 6,
        "direct_coarse": false,
        "ncycle": 2,
        "coarsening": {
            "type": "smoothed_aggregation",
            "estimate_spectral_radius": true,
            "relax": 1,
            "aggr": {
                "eps_strong": 0
            }
        }
    },
    "solver": {
        "tol": 1e-10,
        "maxiter": 1000,
        "type": "cg"
    }
}
```

For a more details and options refer to the [AMGCL documentation](https://amgcl.readthedocs.io/en/latest/components.html).

### Saddle point solver

`SaddlePointSolver` is for symmetric systems `[A B; B^T C]` with `A` positive definite. The size of `A` is the second argument of `analyze_pattern`.

- `max_iter`, maximum number of iterations, default `50`
- `tolerance`, the solver stops when the norm of the residual is below it, default `1e-8`

### Pardiso

`mtype`, sets the matrix type, default 11

| mtype | Description                          |
| ----- | ------------------------------------ |
| 1     | real and structurally symmetric      |
| 2     | real and symmetric positive definite |
| -2    | real and symmetric indefinite        |
| 11    | real and nonsymmetric                |

## Troubleshooting

### Compilation error: `use of undeclared identifier 'SuiteSparse_config'`

This error is cause by having a more recent version of SuiteSparse (`≥ v7.0.0`) installed on your system than the version we download and build. We use [@sergiud's fork of SuiteSparse](https://github.com/sergiud/SuiteSparse) which includes CMake support. However, the fork is not up to date with the latest version of SuiteSparse (currently `v5.12.0` while the [official release](https://github.com/DrTimothyAldenDavis/SuiteSparse) is at version `v7.0.1`). Version `v7.0.0` changed the `SuiteSparse_config.h` header and no longer includes the necessary struct definitions.

#### Solution

For now, if you can, please downgrade (`< v7.0.0`) or uninstall your system version of SuiteSparse. In the meantime, we will work with the SuiteSparse developers to resolve this issue.
