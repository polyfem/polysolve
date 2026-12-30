#include <catch2/catch.hpp>
#include <polysolve/linear/Solver.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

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

#ifdef POLYSOLVE_WITH_MAS
namespace
{
    polysolve::StiffnessMatrix gpu_mas_matrix(int n, int block_size)
    {
        std::vector<Eigen::Triplet<double>> entries;
        for (int i = 0; i < n; ++i)
        {
            entries.emplace_back(i, i, 4);
            if (i + block_size < n)
            {
                entries.emplace_back(i, i + block_size, -1);
                entries.emplace_back(i + block_size, i, -1);
            }
        }
        polysolve::StiffnessMatrix A(n, n);
        A.setFromTriplets(entries.begin(), entries.end());
        return A;
    }
}

TEST_CASE("gpu-audit-mas-small-rhs", "[gpu-audit][gpu][linear][mas]")
{
    using namespace polysolve;
    const int block_size = GENERATE(1, 2, 3);
    const double rhs_scale = GENERATE(1.0, 1e-12);
    const int n = 40 * block_size;
    const StiffnessMatrix A = gpu_mas_matrix(n, block_size);
    const Eigen::VectorXd expected = rhs_scale * Eigen::VectorXd::LinSpaced(n, -1, 1);
    const Eigen::VectorXd b = A * expected;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    auto solver = linear::Solver::create("MAS", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"MAS", {{"max_iter", 100}, {"absolute_tolerance", 0},
                                      {"relative_tolerance", 1e-8}, {"use_preconditioned_residual_norm", false}}}});
    solver->analyze_pattern(A, n);
    solver->factorize(A);
    REQUIRE_NOTHROW(solver->solve(b, x));
    REQUIRE(x.allFinite());
    CHECK((A * x - b).norm() / b.norm() < 1e-7);
    CHECK((x - expected).norm() / expected.norm() < 1e-7);
}

TEST_CASE("gpu-audit-mas-warm-start", "[gpu-audit][gpu][linear][mas]")
{
    using namespace polysolve;
    const int block_size = GENERATE(1, 2, 3);
    const int n = 40 * block_size - 1; // Exercise a padded trailing block as well.
    const StiffnessMatrix A = gpu_mas_matrix(n, block_size);
    const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1, 1);
    const Eigen::VectorXd b = A * expected;
    auto solver = linear::Solver::create("MAS", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"MAS", {{"max_iter", 0}, {"absolute_tolerance", 0}, {"relative_tolerance", 0}}}});
    solver->analyze_pattern(A, n);
    solver->factorize(A);
    for (const double initial_scale : {0.5, 1.0})
    {
        const Eigen::VectorXd initial = initial_scale * expected;
        Eigen::VectorXd x = initial;
        // With no iteration budget, the supplied initial guess is preserved.
        // This checks the permutation/copy itself, separately from termination.
        REQUIRE_NOTHROW(solver->solve(b, x));
        CHECK((x - initial).norm() == 0);
    }
}

TEST_CASE("gpu-audit-mas-final-residual", "[gpu-audit][gpu][linear][mas]")
{
    using namespace polysolve;
    const int block_size = GENERATE(1, 2, 3);
    const int budget = GENERATE(0, 1, 10, 11);
    const int n = 40 * block_size;
    const StiffnessMatrix A = gpu_mas_matrix(n, block_size);
    const Eigen::VectorXd b = A * Eigen::VectorXd::Ones(n);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    const double tolerance = 1e-9;
    auto solver = linear::Solver::create("MAS", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"MAS", {{"max_iter", budget}, {"absolute_tolerance", tolerance},
                                      {"relative_tolerance", 0}, {"use_preconditioned_residual_norm", false}}}});
    solver->analyze_pattern(A, n);
    solver->factorize(A);
    REQUIRE_NOTHROW(solver->solve(b, x));
    const double residual = (A * x - b).norm();
    json info;
    solver->get_info(info);
    REQUIRE(std::isfinite(info["solver_error"].get<double>()));
    CHECK(std::abs(info["solver_error"].get<double>() - residual) < 1e-11 * b.norm());
    CHECK(info["solver_iter"].get<int>() <= budget);
    // Derive success from the returned iterate, without assuming how many
    // iterations the preconditioner needs. Success at the budget stays success.
    if (residual <= tolerance)
        CHECK(info["solver_status"] == "Reach absolute tolerance");
    else
    {
        CHECK(info["solver_status"] == "Reach max iterations");
        CHECK(info["solver_iter"] == budget);
    }
}

TEST_CASE("gpu-audit-mas-initial-convergence-and-reuse", "[gpu-audit][gpu][linear][mas]")
{
    using namespace polysolve;
    const int block_size = GENERATE(1, 2, 3);
    const bool preconditioned_norm = GENERATE(false, true);
    const int n = 40 * block_size;
    const StiffnessMatrix A = gpu_mas_matrix(n, block_size);
    const Eigen::VectorXd expected = Eigen::VectorXd::Ones(n);
    const Eigen::VectorXd b = A * expected;
    auto solver = linear::Solver::create("MAS", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"MAS", {{"max_iter", 1}, {"absolute_tolerance", 0},
                                      {"relative_tolerance", 0}, {"use_preconditioned_residual_norm", preconditioned_norm}}}});
    solver->analyze_pattern(A, n);
    solver->factorize(A);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    REQUIRE_NOTHROW(solver->solve(b, x)); // Populate diagnostics from a prior solve.
    for (const bool zero_rhs : {false, true})
    {
        const Eigen::VectorXd rhs = zero_rhs ? Eigen::VectorXd::Zero(n).eval() : b;
        x = zero_rhs ? Eigen::VectorXd::Zero(n).eval() : expected;
        REQUIRE_NOTHROW(solver->solve(rhs, x));
        CHECK((A * x - rhs).norm() == 0);
        json info;
        solver->get_info(info);
        CHECK(info["solver_iter"] == 0);
        CHECK(info["solver_error"] == 0);
        CHECK(info["solver_status"] == "Reach absolute tolerance");
    }
    // A zero budget must also replace the previous zero residual diagnostics.
    solver->set_parameters({{"MAS", {{"max_iter", 0}}}});
    x.setZero();
    REQUIRE_NOTHROW(solver->solve(b, x));
    json info;
    solver->get_info(info);
    CHECK(info["solver_iter"] == 0);
    CHECK(info["solver_error"].get<double>() > 0);
    CHECK(info["solver_status"] == "Reach max iterations");
}
#endif

#ifdef POLYSOLVE_WITH_CUSOLVER
TEST_CASE("gpu-audit-cusolver-resize", "[gpu-audit][gpu][linear][cusolver]")
{
    using namespace polysolve;
    const std::string backend = GENERATE("cuSolverDN", "cuSolverDN_float");
    const bool sparse_input = GENERATE(false, true);
    const double tolerance = backend == "cuSolverDN_float" ? 2e-6 : 1e-12;
    auto solver = linear::Solver::create(backend, "");
    for (const int n : {2, 5, 3, 8, 2})
    {
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
        for (int i = 0; i < n; ++i)
        {
            A(i, i) = 4 + i;
            if (i + 1 < n)
            {
                A(i, i + 1) = -1;
                A(i + 1, i) = -0.5;
            }
        }
        const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, -1.25, 2.5);
        const Eigen::VectorXd b = A * expected;
        Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
        if (sparse_input)
        {
            const StiffnessMatrix sparse = A.sparseView();
            REQUIRE_NOTHROW(solver->factorize(sparse));
        }
        else
            REQUIRE_NOTHROW(solver->factorize_dense(A));
        REQUIRE_NOTHROW(solver->solve(b, x));
        CHECK((A * x - b).norm() / b.norm() < tolerance);
        CHECK((x - expected).norm() / expected.norm() < tolerance);
    }
}

TEST_CASE("gpu-audit-cusolver-numerical-status", "[gpu-audit][gpu][linear][cusolver]")
{
    using namespace polysolve;
    const std::string backend = GENERATE("cuSolverDN", "cuSolverDN_float");
    auto solver = linear::Solver::create(backend, "");
    json info;
    solver->get_info(info);
    CHECK(info["solver_info"] == "NotFactorized");
    Eigen::VectorXd b = Eigen::VectorXd::Ones(2), x = Eigen::VectorXd::Zero(2);
    CHECK_THROWS_AS(solver->solve(b, x), std::logic_error);

    Eigen::MatrixXd singular(2, 2);
    singular << 1, 2, 2, 4;
    CHECK_THROWS_AS(solver->factorize_dense(singular), std::runtime_error);
    solver->get_info(info);
    CHECK(info["solver_info"] == "NumericalIssue");
    CHECK(info["numerical_info"].get<int>() > 0);
    CHECK_THROWS_AS(solver->solve(b, x), std::logic_error);

    const Eigen::MatrixXd valid = 2 * Eigen::MatrixXd::Identity(2, 2);
    REQUIRE_NOTHROW(solver->factorize_dense(valid));
    REQUIRE_NOTHROW(solver->solve(b, x));
    CHECK((x - Eigen::VectorXd::Constant(2, 0.5)).norm() < 1e-7);
    solver->get_info(info);
    CHECK(info["solver_info"] == "Success");
    CHECK(info["numerical_info"] == 0);

    Eigen::VectorXd wrong_size = Eigen::VectorXd::Zero(1);
    CHECK_THROWS_AS(solver->solve(b, wrong_size), std::invalid_argument);
    REQUIRE_NOTHROW(solver->solve(b, x));
    CHECK_THROWS_AS(solver->factorize_dense(Eigen::MatrixXd::Zero(2, 3)), std::invalid_argument);
    CHECK_THROWS_AS(solver->solve(b, x), std::logic_error);
}

TEST_CASE("gpu-audit-cusolver-instance-isolation", "[gpu-audit][gpu][linear][cusolver]")
{
    using namespace polysolve;
    const std::string destroyed_backend = GENERATE("cuSolverDN", "cuSolverDN_float");
    const std::string retained_backend = GENERATE("cuSolverDN", "cuSolverDN_float");
    auto retained = linear::Solver::create(retained_backend, "");
    Eigen::MatrixXd A(3, 3);
    A << 4, 1, 0, 1, 3, 1, 0, 1, 2;
    const Eigen::VectorXd expected = (Eigen::VectorXd(3) << 1, -2, 3).finished();
    const Eigen::VectorXd b = A * expected;
    retained->factorize_dense(A);
    {
        auto destroyed = linear::Solver::create(destroyed_backend, "");
        destroyed->factorize_dense(2 * A);
        Eigen::VectorXd temporary = Eigen::VectorXd::Zero(3);
        REQUIRE_NOTHROW(destroyed->solve(b, temporary));
    }
    // Destroying an independent solver must not reset the shared CUDA device.
    Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
    REQUIRE_NOTHROW(retained->solve(b, x));
    const double tolerance = retained_backend == "cuSolverDN_float" ? 2e-6 : 1e-12;
    CHECK((A * x - b).norm() / b.norm() < tolerance);
    CHECK((x - expected).norm() / expected.norm() < tolerance);
}
#endif
