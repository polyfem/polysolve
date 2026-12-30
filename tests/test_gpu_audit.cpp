#include <catch2/catch.hpp>
#include <polysolve/linear/Solver.hpp>

// These regressions require the corresponding GPU backend and a CUDA device.
// They are intentionally separate from the CPU audit regressions.

#ifdef POLYSOLVE_WITH_CUDSS
TEST_CASE("gpu-audit-cudss-refactorization", "[gpu-audit][gpu][linear][cudss]")
{
    using namespace polysolve;
    auto solver = linear::Solver::create("cuDSS", "");
    StiffnessMatrix A(2, 2);
    A.insert(0, 0) = 2;
    A.insert(1, 1) = 3;
    A.makeCompressed();
    Eigen::VectorXd b(2), x = Eigen::VectorXd::Zero(2);
    b << 4, 6;
    solver->analyze_pattern(A, 2);
    solver->factorize(A);
    solver->solve(b, x);
    CHECK((x - Eigen::VectorXd::Constant(2, 2)).norm() < 1e-10);

    // Keep the sparsity pattern, but change every numerical coefficient.
    A.coeffRef(0, 0) = 4;
    A.coeffRef(1, 1) = 6;
    solver->factorize(A);
    solver->solve(b, x);
    CHECK((x - Eigen::VectorXd::Ones(2)).norm() < 1e-10);
    CHECK((A * x - b).norm() < 1e-10);
    b << -4, 3;
    solver->solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);

    // The same nonzero count does not imply the same pattern.
    StiffnessMatrix different(2, 2);
    different.insert(0, 1) = 1;
    different.insert(1, 0) = 1;
    different.makeCompressed();
    CHECK_THROWS_AS(solver->factorize(different), std::invalid_argument);
    CHECK_THROWS(solver->solve(b, x));

    // Reanalysis permits both pattern and dimension changes.
    A.resize(4, 4);
    A.setIdentity();
    A *= 5;
    b = Eigen::VectorXd::LinSpaced(4, 1, 4);
    x = Eigen::VectorXd::Zero(4);
    solver->analyze_pattern(A, 4);
    solver->factorize(A);
    solver->solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);
}
#endif
