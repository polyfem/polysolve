# PolySolve

![Build](https://github.com/polyfem/polysolve/workflows/Build/badge.svg)
[![codecov](https://codecov.io/github/polyfem/polysolve/graph/badge.svg)](https://codecov.io/github/polyfem/polysolve)
[![PyPI](https://img.shields.io/pypi/v/polyfem-polysolve.svg)](https://pypi.org/project/polyfem-polysolve/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

PolySolve is a C++17 library for sparse and dense linear systems, nonlinear optimization, and mixed-integer quadratic optimization. It wraps Eigen solvers and optional backends such as CHOLMOD, Hypre, AMGCL, Pardiso, and CUDA solvers. [Python bindings](https://github.com/polyfem/polysolve-python) are available separately.

[User guide](https://polyfem.github.io/polysolve-overview/) · [C++ API reference](https://polyfem.github.io/polysolve/) · [Parameter reference](https://polyfem.github.io/polysolve-reference/linear/)

## Build and integrate

CMake 3.24 or newer and a C++17 compiler are required. CMake downloads dependencies during configuration. To build with the Eigen backends and run the documentation examples:

```sh
git clone https://github.com/polyfem/polysolve.git
cd polysolve
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPOLYSOLVE_WITH_TESTS=OFF -DPOLYSOLVE_WITH_DOC_EXAMPLES=ON \
  -DPOLYSOLVE_WITH_CHOLMOD=OFF -DPOLYSOLVE_WITH_UMFPACK=OFF \
  -DPOLYSOLVE_WITH_SUPERLU=OFF -DPOLYSOLVE_WITH_SPQR=OFF \
  -DPOLYSOLVE_WITH_MKL=OFF -DPOLYSOLVE_WITH_HYPRE=OFF \
  -DPOLYSOLVE_WITH_AMGCL=OFF -DPOLYSOLVE_WITH_SPECTRA=OFF
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release -L documentation --output-on-failure
```

The example build also requires Python 3 to extract the C++ blocks from this README. Each example checks its numerical result and returns a nonzero exit code on failure, including in Release builds.

To use PolySolve in another CMake project, place its checkout at `external/polysolve`, call `add_subdirectory(external/polysolve)`, and link the appropriate target:

| Target | Interface |
| --- | --- |
| `polysolve::linear` | Linear solvers |
| `polysolve::polysolve` | Nonlinear optimization and linear solvers |
| `polysolve::mixed_integer` | Mixed-integer optimization and linear solvers |

The mixed-integer target is controlled by `POLYSOLVE_WITH_MIXED_INTEGER`. Optional backends are selected with the `POLYSOLVE_WITH_*` options in [CMakeLists.txt](CMakeLists.txt); see [PolySolveOptions.cmake.sample](PolySolveOptions.cmake.sample) for a local configuration example. Backend availability depends on platform, index size, and build options. Use `polysolve::StiffnessMatrix` for sparse matrices so their index type matches the library build.

## Linear systems in C++

This complete program solves a symmetric positive definite system with Eigen's sparse LDLT factorization:

<!-- example: linear -->
```cpp
#include <polysolve/linear/Solver.hpp>
#include <spdlog/spdlog.h>
#include <iostream>

int main()
{
    polysolve::StiffnessMatrix A(2, 2);
    A.insert(0, 0) = 4.0;
    A.insert(0, 1) = 1.0;
    A.insert(1, 0) = 1.0;
    A.insert(1, 1) = 3.0;
    A.makeCompressed();

    Eigen::VectorXd b(2);
    b << 1.0, 2.0;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());

    auto logger = spdlog::default_logger();
    auto solver = polysolve::linear::Solver::create(
        polysolve::json{{"solver", "Eigen::SimplicialLDLT"}}, *logger);
    solver->analyze_pattern(A, A.rows());
    solver->factorize(A);
    solver->solve(b, x);

    std::cout << "x = " << x.transpose() << '\n';
    return x.allFinite() && (A * x - b).norm() < 1e-10 ? 0 : 1;
}
```

For repeated solves, reuse the symbolic analysis while the sparsity pattern stays the same; factorize again when matrix values change. Allocate and initialize `x` before `solve`: iterative solvers use it as their initial guess. Store both triangles for the examples here. Choose a backend appropriate to the matrix: Cholesky and conjugate gradient require positive definiteness, while LU can handle general square systems.

`Solver::available_solvers()` and `Solver::available_preconds()` report the backends and preconditioners compiled into the library. The JSON factory validates parameters, injects defaults, and configures the selected backend. Pass the logger by reference and keep it alive while using the solver. Linear solve statistics can be retrieved with `get_info(json&)`; their contents depend on the backend.

`SaddlePointSolver` handles symmetric block systems `[A B; B^T C]` with positive definite `A`. Pass the size of `A` as the second argument to `analyze_pattern`; its settings are included in the generated linear parameter reference.

When built with `POLYSOLVE_WITH_MPI=ON`, Hypre distributes CPU rows across [nano-mpi](https://github.com/danielepanozzo/nano-mpi) ranks, which are threads of the calling process. `NANOMPI_NUM_RANKS` controls their count; no `mpirun` is needed. GPU support requires a CUDA-enabled build and an available GPU backend.

## Nonlinear optimization in C++

Implement `Problem::value`, `gradient`, and the sparse `hessian` overload. Dense Newton strategies additionally require the dense Hessian overload. The solver updates the initial guess in place. Here the objective is `f(x) = ||x - target||²`, with gradient `2(x - target)` and Hessian `2I`:

<!-- example: nonlinear -->
```cpp
#include <polysolve/nonlinear/Problem.hpp>
#include <polysolve/nonlinear/Solver.hpp>
#include <spdlog/spdlog.h>
#include <iostream>

class Quadratic : public polysolve::nonlinear::Problem
{
public:
    TVector target = (TVector(3) << -2.0, 3.0, 1.0).finished();

    double value(const TVector &x) override
    {
        return (x - target).squaredNorm();
    }

    void gradient(const TVector &x, TVector &g) override
    {
        g = 2.0 * (x - target);
    }

    void hessian(const TVector &x, THessian &H) override
    {
        H.resize(x.size(), x.size());
        H.setIdentity();
        H *= 2.0;
    }
};

int main()
{
    Quadratic problem;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
    auto logger = spdlog::default_logger();
    auto solver = polysolve::nonlinear::Solver::create(
        polysolve::json{{"solver", "Newton"},
                        {"line_search", {{"method", "Backtracking"}}}},
        polysolve::json{{"solver", "Eigen::SimplicialLDLT"}},
        1.0, *logger);
    solver->minimize(problem, x);

    std::cout << "x = " << x.transpose() << '\n'
              << solver->info().dump(2) << '\n';
    return x.allFinite() && (x - problem.target).norm() < 1e-8 ? 0 : 1;
}
```

The two JSON objects configure nonlinear optimization and its inner linear solves separately. The characteristic length argument is used by strategies that scale their updates. Stopping norms and their rescaling can be customized through `Problem` callbacks. The base problem uses the vector two-norm for `Euclidean` and `L2`, and the maximum absolute component for `Linf`.

For simulation objectives, `solution_changed`, `is_step_valid`, `max_step_size`, and the line-search callbacks let the problem maintain state and restrict admissible steps. `post_step` runs before the next objective evaluation, so it can update an adaptive objective. Its `PostStepData::grad` is the gradient at the start of the accepted step (zero for the initial callback), rather than at the new point. `stop(x)` requests termination when it returns true; `callback(state, x)` requests termination when it returns false.

Use `polysolve::nonlinear::BoxConstraintSolver::create` from [BoxConstraintSolver.hpp](src/polysolve/nonlinear/BoxConstraintSolver.hpp) for L-BFGS-B or MMA. Bounds are either `[lower, upper]` shared by all variables or `[lower_bounds, upper_bounds]` containing one value per variable. General inequality constraints added with `add_constraint` are supported by MMA; L-BFGS-B supports box constraints only. Check `status()` and `info()` when interpreting termination, especially if you allow iteration exhaustion or enable stopping criteria other than the gradient norm.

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


## Mixed-integer quadratic optimization

`polysolve::mixed_integer::Solver` approximately minimizes

```text
1/2 xᵀ A x - bᵀ x, subject to x_i being integer for i in I,
```

where `A` is symmetric positive definite. It implements the greedy rounding method of D. Bommes, H. Zimmer, and L. Kobbelt, *Practical Mixed-Integer Optimization for Geometry Processing*, Curves and Surfaces 2010, LNCS 6920 (2012). It is an independent implementation; greedy rounding does not guarantee a globally optimal integer solution. Linear equality constraints from Section 2 of the paper are not implemented.

The algorithm first solves the relaxed problem with real variables. It then repeatedly fixes the integer variables closest to integers and updates the remaining variables. Multiple rounding groups variables by their cumulative rounding error. Each update tries local Gauss-Seidel, Jacobi-preconditioned conjugate gradient, and a full solve, in that order, stopping at the first level that converges. A final full solve restores equilibrium with all integer variables fixed.

Fixed variables retain their indices as identity rows and columns. Zeroed coefficients remain stored, preserving the sparsity pattern so full solves share one symbolic analysis. Supply both triangles of `A`. A failed full solve, for example on a singular system, throws `std::runtime_error`.

<!-- example: mixed_integer -->
```cpp
#include <polysolve/mixed_integer/Solver.hpp>
#include <spdlog/spdlog.h>
#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    polysolve::StiffnessMatrix A(2, 2);
    A.insert(0, 0) = 4.0;
    A.insert(0, 1) = 1.0;
    A.insert(1, 0) = 1.0;
    A.insert(1, 1) = 3.0;
    A.makeCompressed();
    Eigen::VectorXd b(2);
    b << 1.0, 2.0;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(2);
    const std::vector<int> integer_vars{1};

    auto logger = spdlog::default_logger();
    auto solver = polysolve::mixed_integer::Solver::create(
        polysolve::json::object(),
        polysolve::json{{"solver", "Eigen::SimplicialLDLT"}}, *logger);
    solver->solve(A, b, integer_vars, x);

    std::cout << "x = " << x.transpose() << '\n'
              << solver->info().dump(2) << '\n';
    // The relaxed solution is (1/11, 7/11). Fixing x[1] to 1 gives x[0] = 0.
    return x.allFinite() && x[1] == std::round(x[1])
                   && std::abs(x[1] - 1.0) < 1e-10
                   && std::abs((A * x - b)[0]) < 1e-10 ? 0 : 1;
}
```

`info()` reports rounding steps, update counts, iteration counts, full solves, relaxed and final energies, and timings. It also records updates for which no enabled level converged. The original residual need only vanish on free variables: fixing an integer variable replaces its equation.

Custom rounding policies derive from [RoundingPolicy](src/polysolve/mixed_integer/RoundingPolicy.hpp). `propose(var, value)` supplies the candidate used to rank rounding errors; `commit(var, value)` selects the integer actually fixed and may update policy state. Pass a policy pointer as the last argument to `solve` and keep it alive during the call.

## Parameter reference

The JSON specifications are the source of truth for parameter descriptions, types, choices, ranges, and defaults. The website reference is generated with JSON Specification Engine's `spec2html.py`:

| Solver | Generated reference | Source specification |
| --- | --- | --- |
| Linear | [Linear parameters](https://polyfem.github.io/polysolve-reference/linear/) | [linear-solver-spec.json](linear-solver-spec.json) |
| Nonlinear | [Nonlinear parameters](https://polyfem.github.io/polysolve-reference/nonlinear/) | [nonlinear-solver-spec.json](nonlinear-solver-spec.json) |
| Mixed-integer | [Mixed-integer parameters](https://polyfem.github.io/polysolve-reference/mixed-integer/) | [mixed-integer-solver-spec.json](mixed-integer-solver-spec.json) |

Settings for each linear backend live under its solver name, beside `solver` and `precond`. Nonlinear strategy settings, line search, box constraints, and advanced settings are grouped in the nonlinear object. Mixed-integer settings are passed separately from the linear solver settings used for full solves.

The linear solver and preconditioner defaults and available choices are resolved at runtime from the compiled backends. The empty strings in the source specification are placeholders: inspect `default_solver()`, `default_precond()`, `available_solvers()`, and `available_preconds()` for your build. Unknown options are rejected by the JSON factories when strict validation is enabled.

## Maintaining the documentation

Edit the explanations and examples here, and parameter documentation in the three specifications. CI extracts, compiles, and executes every C++ example in this README, generates the parameter references, and builds the C++ API with Doxygen. The website publishes this README automatically. See [documentation maintenance](https://github.com/polyfem/polysolve/blob/main/docs/README.md) for local generation and deployment setup.

## Troubleshooting

If compilation reports an undeclared `SuiteSparse_config`, check which SuiteSparse headers and libraries CMake selected. Mixing system headers with a different fetched SuiteSparse version can cause this error. Use matching headers and libraries, or disable the affected optional backends and start with the Eigen-only configuration above.
