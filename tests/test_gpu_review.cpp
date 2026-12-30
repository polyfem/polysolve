// Regressions of the GPU solvers. Each case also has to pass in a process of its own.

#include <catch2/catch.hpp>
#include <polysolve/linear/Solver.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace polysolve;
using polysolve::linear::Solver;

namespace
{
    std::unique_ptr<Solver> make(const std::string &name)
    {
        return Solver::create(name, "");
    }

    // Path graph of n blocks with dense random coupling blocks, diagonally dominant (so SPD).
    // Dofs [0, n_dofs) only: a trailing block may be incomplete.
    StiffnessMatrix block_path(const int n_dofs, const int bs, const int seed = 0, const double scale = 1)
    {
        std::mt19937 gen(seed);
        const auto rnd = [&]() { return double(gen()) / double(std::mt19937::max()) - 0.5; };
        std::vector<Eigen::Triplet<double>> t;
        Eigen::VectorXd diag = Eigen::VectorXd::Ones(n_dofs);
        const auto add = [&](int i, int j, double v) {
            if (i >= n_dofs || j >= n_dofs)
                return;
            t.emplace_back(i, j, scale * v);
            t.emplace_back(j, i, scale * v);
            diag[i] += std::abs(v);
            diag[j] += std::abs(v);
        };
        const int n = (n_dofs + bs - 1) / bs;
        for (int b = 0; b < n; ++b)
        {
            for (int i = 0; i < bs; ++i)
                for (int j = 0; j < i; ++j)
                    add(b * bs + i, b * bs + j, rnd());
            if (b + 1 < n)
                for (int i = 0; i < bs; ++i)
                    for (int j = 0; j < bs; ++j)
                        add(b * bs + i, (b + 1) * bs + j, rnd());
        }
        for (int i = 0; i < n_dofs; ++i)
            t.emplace_back(i, i, scale * diag[i]);
        StiffnessMatrix A(n_dofs, n_dofs);
        A.setFromTriplets(t.begin(), t.end());
        return A;
    }

    // block_path with a few stiff clusters, which GPUHybrid's row-norm test picks as bad dofs.
    StiffnessMatrix stiff_path(const int n_dofs, const int clusters, const double stiffness = 1e4)
    {
        StiffnessMatrix A = block_path(n_dofs, 3);
        std::vector<Eigen::Triplet<double>> t;
        for (int c = 0; c < clusters; ++c)
        {
            const int begin = (c * n_dofs) / clusters;
            for (int i = begin; i < begin + 6 && i + 1 < n_dofs; ++i)
            {
                t.emplace_back(i, i, stiffness);
                t.emplace_back(i + 1, i + 1, stiffness);
                t.emplace_back(i, i + 1, -stiffness);
                t.emplace_back(i + 1, i, -stiffness);
            }
        }
        StiffnessMatrix K(n_dofs, n_dofs);
        K.setFromTriplets(t.begin(), t.end());
        return StiffnessMatrix(A + K);
    }

    Eigen::VectorXd run(Solver &s, const StiffnessMatrix &A, const Eigen::VectorXd &b)
    {
        Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
        s.analyze_pattern(A, A.rows());
        s.factorize(A);
        s.solve(b, x);
        return x;
    }

    double rel_residual(const StiffnessMatrix &A, const Eigen::VectorXd &x, const Eigen::VectorXd &b)
    {
        return (A * x - b).norm() / b.norm();
    }
} // namespace

// ---------------------------------------------------------------------------- cuDSS
#if defined(POLYSOLVE_WITH_CUDSS)

TEST_CASE("gpu-review-cudss-local-symmetry-transitions", "[gpu-review][cudss]")
{
    StiffnessMatrix A(3, 3);
    A.insert(0, 0) = 1e15;
    A.insert(1, 1) = 2;
    A.insert(2, 2) = 3;
    A.insert(1, 2) = 1;
    A.insert(2, 1) = 1; // retain the pattern during all transitions
    auto solver = make("cuDSS");
    solver->analyze_pattern(A, 3);
    const Eigen::Vector3d expected(0, 1, 2);
    for (const double transpose_entry : {1.0, 0.0, 1.0})
    {
        A.coeffRef(2, 1) = transpose_entry;
        solver->factorize(A);
        const Eigen::VectorXd b = A * expected;
        Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
        solver->solve(b, x);
        CHECK((x - expected).norm() < 1e-9);
        CHECK((A * x - b).norm() < 1e-9); // b's stiff component is zero
    }
    A.coeffRef(0, 0) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS(solver->factorize(A), std::invalid_argument);
    CHECK_THROWS_AS(solver->analyze_pattern(A, 3), std::invalid_argument);
}

// Numerical failures are only reported in CUDSS_DATA_INFO and CUDSS_DATA_NPIVOTS.
TEST_CASE("gpu-review-cudss-singular", "[gpu-review][cudss]")
{
    const int n = GENERATE(2, 40);
    std::vector<Eigen::Triplet<double>> t; // Neumann Laplacian: rows sum to zero
    for (int i = 0; i + 1 < n; ++i)
    {
        t.emplace_back(i, i, 1);
        t.emplace_back(i + 1, i + 1, 1);
        t.emplace_back(i, i + 1, -1);
        t.emplace_back(i + 1, i, -1);
    }
    StiffnessMatrix A(n, n);
    A.setFromTriplets(t.begin(), t.end());
    Eigen::VectorXd b = Eigen::VectorXd::Zero(n); // not in the range of A
    b[0] = 1;

    auto s = make("cuDSS");
    bool threw = false;
    Eigen::VectorXd x;
    try
    {
        x = run(*s, A, b);
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    if (!threw)
        std::cout << "n=" << n << " |x|=" << x.norm() << " relative residual=" << rel_residual(A, x, b) << std::endl;
    CHECK(threw);

    // The instance stays usable.
    const StiffnessMatrix good = block_path(n, 1);
    CHECK(rel_residual(good, run(*s, good, b), b) < 1e-10);
}

// The default pivot epsilon of cuDSS is absolute (1e-13).
TEST_CASE("gpu-review-cudss-small-scale", "[gpu-review][cudss]")
{
    const double scale = GENERATE(1.0, 1e-10, 1e-14, 1e-18);
    const int n = 60;
    const StiffnessMatrix A = block_path(n, 1, 0, scale);
    const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(n, 1, 2);
    const Eigen::VectorXd b = A * expected;
    auto s = make("cuDSS");
    const Eigen::VectorXd x = run(*s, A, b);
    INFO("scale " << scale << " relative error " << (x - expected).norm() / expected.norm());
    CHECK((x - expected).norm() / expected.norm() < 1e-10);
}

// These need CUDSS_MTYPE_GENERAL.
TEST_CASE("gpu-review-cudss-nonsymmetric", "[gpu-review][cudss]")
{
    const int n = GENERATE(2, 50);
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < n; ++i)
    {
        t.emplace_back(i, i, 4);
        if (i + 1 < n)
        {
            t.emplace_back(i, i + 1, -2);
            t.emplace_back(i + 1, i, -0.5);
        }
    }
    StiffnessMatrix A(n, n);
    A.setFromTriplets(t.begin(), t.end());
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("cuDSS");
    const Eigen::VectorXd x = run(*s, A, b);
    CHECK(rel_residual(A, x, b) < 1e-10);
}

// Symmetric values first, then nonsymmetric ones with the same pattern and no new analysis.
TEST_CASE("gpu-review-cudss-symmetric-then-nonsymmetric", "[gpu-review][cudss]")
{
    const int n = 50;
    StiffnessMatrix A = block_path(n, 1);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("cuDSS");
    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-10);
    for (int k = 0; k < A.outerSize(); ++k)
        for (StiffnessMatrix::InnerIterator it(A, k); it; ++it)
            if (it.row() > it.col())
                it.valueRef() *= 0.25;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    s->factorize(A);
    s->solve(b, x);
    CHECK(rel_residual(A, x, b) < 1e-10);
}

TEST_CASE("gpu-review-cudss-nan", "[gpu-review][cudss]")
{
    StiffnessMatrix A = block_path(30, 1);
    A.coeffRef(3, 3) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(30);
    auto s = make("cuDSS");
    CHECK_THROWS(run(*s, A, b));
}

// Symmetric indefinite matrices must keep working with the stricter checks.
TEST_CASE("gpu-review-cudss-indefinite", "[gpu-review][cudss]")
{
    const int n = 60;
    StiffnessMatrix A = block_path(n, 1);
    for (int i = 0; i < n; i += 3)
        A.coeffRef(i, i) *= -1;
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("cuDSS");
    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-9);
}

// Mixed formulations have a zero diagonal block. cuDSS solves them, sometimes with perturbed pivots.
TEST_CASE("gpu-review-cudss-saddle", "[gpu-review][cudss]")
{
    const int side = GENERATE(6, 25), nu = side * side, np = nu / 4;
    std::vector<Eigen::Triplet<double>> t;
    const auto add = [&](int i, int j, double v) { t.emplace_back(i, j, v); if (i != j) t.emplace_back(j, i, v); };
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
        {
            const int k = y * side + x;
            t.emplace_back(k, k, 4);
            if (x) add(k, k - 1, -1);
            if (y) add(k, k - side, -1);
        }
    for (int q = 0; q < np; ++q)
    {
        add(nu + q, 4 * q, 1);
        add(nu + q, 4 * q + 1, -0.5);
        add(nu + q, (4 * q + side) % nu, 0.3);
        t.emplace_back(nu + q, nu + q, 0); // explicit zero
    }
    StiffnessMatrix A(nu + np, nu + np);
    A.setFromTriplets(t.begin(), t.end());
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(nu + np, 1, 2);
    auto s = make("cuDSS");
    const double res = rel_residual(A, run(*s, A, b), b);
    std::cout << "saddle n=" << nu + np << " relative residual=" << res << std::endl;
    CHECK(res < 1e-9);
}

// Dense SPD matrix with a badly ordered diagonal: the pivot search interchanges rows, but no
// pivot is perturbed. Fails with the proposed fix only if NPIVOTS also counts interchanges.
TEST_CASE("gpu-review-cudss-interchanges", "[gpu-review][cudss]")
{
    const int n = 30;
    std::mt19937 gen(0);
    std::vector<Eigen::Triplet<double>> t;
    Eigen::MatrixXd B(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            B(i, j) = (double(gen()) / double(std::mt19937::max()) - 0.5) * std::pow(10.0, -double((7 * i) % 5) / 2);
    const Eigen::MatrixXd dense = B * B.transpose() + 1e-4 * Eigen::MatrixXd::Identity(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            t.emplace_back(i, j, 0.5 * (dense(i, j) + dense(j, i)));
    StiffnessMatrix A(n, n);
    A.setFromTriplets(t.begin(), t.end());
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("cuDSS");
    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-8);
}
#endif

// ---------------------------------------------------------------------------- GPUHybrid
#if defined(POLYSOLVE_WITH_GPU_HYBRID)

// The raw arrays of an uncompressed matrix have gaps.
TEST_CASE("gpu-review-gpuhybrid-uncompressed", "[gpu-review][gpuhybrid]")
{
    const int n = 90;
    const StiffnessMatrix compressed = block_path(n, 3);
    StiffnessMatrix A(n, n);
    A.reserve(Eigen::VectorXi::Constant(n, 16));
    for (int k = 0; k < n; ++k)
        for (StiffnessMatrix::InnerIterator it(compressed, k); it; ++it)
            A.insert(it.row(), it.col()) = it.value();
    REQUIRE_FALSE(A.isCompressed());
    const Eigen::VectorXd b = compressed * Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("GPUHybrid");
    s->set_block_size(3);
    s->set_parameters({{"GPUHybrid", {{"max_iter", 500}}}});
    CHECK(rel_residual(compressed, run(*s, A, b), b) < 1e-8);
}

// hypre's memory location is per thread, and the CPU solvers set it too.
#ifdef POLYSOLVE_WITH_CPU_HYBRID
TEST_CASE("gpu-review-gpuhybrid-then-cpuhybrid", "[gpu-review][gpuhybrid]")
{
    const int n = 300;
    const StiffnessMatrix A = block_path(n, 3);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    const bool gpu_first = GENERATE(true, false);
    std::unique_ptr<Solver> first = make(gpu_first ? "GPUHybrid" : "CPUHybrid");
    std::unique_ptr<Solver> second = make(gpu_first ? "CPUHybrid" : "GPUHybrid");
    first->set_block_size(3);
    second->set_block_size(3);
    // The one constructed first finds hypre in the state of the other one.
    CHECK(rel_residual(A, run(*first, A, b), b) < 1e-8);
    CHECK(rel_residual(A, run(*second, A, b), b) < 1e-8);
    CHECK(rel_residual(A, run(*first, A, b), b) < 1e-8);
}
#endif

// Created on one thread and used on another one. hypre initializes the second thread on demand,
// with the GPU as the default location (it logs an error message, but works).
TEST_CASE("gpu-review-gpuhybrid-other-thread", "[gpu-review][gpuhybrid]")
{
    const int n = 300;
    const StiffnessMatrix A = block_path(n, 3);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("GPUHybrid");
    s->set_block_size(3);
    double residual = -1;
    std::thread([&]() { residual = rel_residual(A, run(*s, A, b), b); }).join();
    CHECK(residual >= 0);
    CHECK(residual < 1e-8);
}

// PCG stops on NaN instead of running to max_iter (default 10000).
TEST_CASE("gpu-review-gpuhybrid-nan-iterations", "[gpu-review][gpuhybrid]")
{
    const int n = 300;
    StiffnessMatrix A = block_path(n, 3);
    A.coeffRef(5, 5) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(n);
    auto s = make("GPUHybrid");
    s->set_block_size(3);
    s->set_parameters({{"GPUHybrid", {{"max_iter", 200}}}});
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    bool threw = false;
    try
    {
        x = run(*s, A, b);
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    if (!threw)
    {
        json info;
        s->get_info(info);
        CHECK(info["num_iterations"].get<int>() < 200);
    }
}

// Bad dofs present, then absent, then present again with another size; every preconditioner mode.
TEST_CASE("gpu-review-gpuhybrid-refactorize", "[gpu-review][gpuhybrid]")
{
    const bool decompose = GENERATE(true, false);
    const bool expand = GENERATE(true, false);
    const bool additive = GENERATE(true, false);
    auto s = make("GPUHybrid");
    s->set_block_size(3);
    s->set_parameters({{"GPUHybrid",
                        {{"decompose_subdomains", decompose},
                         {"expand_subdomains", expand},
                         {"additive_mode", additive},
                         {"max_iter", 2000},
                         {"relative_tolerance", 1e-10}}}});
    INFO("decompose " << decompose << " expand " << expand << " additive " << additive);
    for (const auto &[n, clusters] : std::vector<std::pair<int, int>>{{600, 5}, {600, 0}, {300, 2}, {900, 7}, {900, 7}})
    {
        const StiffnessMatrix A = stiff_path(n, clusters);
        const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
        CHECK(rel_residual(A, run(*s, A, b), b) < 1e-7);
    }
}
#endif

// ---------------------------------------------------------------------------- MAS
#if defined(POLYSOLVE_WITH_MAS)

// Up to 32 connected blocks make one bank, and M^-1 = A^-1 + P (P^T A P)^-1 P^T. Then M^-1 A
// only has the eigenvalues 1 and 2, and CG ends in two iterations whatever A is. This fails if
// the coarse residual of a bank with padding is polluted by the lanes that returned early.
TEST_CASE("gpu-review-mas-two-iterations", "[gpu-review][mas]")
{
    const int bs = GENERATE(1, 2, 3);
    const int blocks = GENERATE(1, 2, 5, 17, 31, 32);
    const bool full_tail = GENERATE(true, false);
    const int n = blocks * bs - (full_tail ? 0 : 1);
    if (n == 0 || (!full_tail && bs == 1))
        return;
    // Leave nonzero values in the registers and the memory pool.
    auto dirty = make("MAS");
    dirty->set_block_size(bs);
    const StiffnessMatrix D = block_path(4000 * bs, bs, 1);
    run(*dirty, D, 1e3 * Eigen::VectorXd::Ones(D.rows()));

    const StiffnessMatrix A = block_path(n, bs, 2);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto s = make("MAS");
    s->set_block_size(bs);
    s->set_parameters({{"MAS", {{"max_iter", 2}, {"absolute_tolerance", 0}, {"relative_tolerance", 1e-12}}}});
    const Eigen::VectorXd x = run(*s, A, b);
    INFO("block size " << bs << ", " << blocks << " blocks, " << n << " dofs, relative residual " << rel_residual(A, x, b));
    CHECK(rel_residual(A, x, b) < 1e-11);
}

// After a failed factorize the previous factorization must not be used.
TEST_CASE("gpu-review-mas-failed-factorize", "[gpu-review][mas]")
{
    const int n = 120;
    const StiffnessMatrix A = block_path(n, 3);
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(n);
    auto s = make("MAS");
    s->set_block_size(3);
    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-4);

    const StiffnessMatrix empty(n, n); // no entries: rejected
    CHECK_THROWS(s->factorize(empty));
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    CHECK_THROWS(s->solve(b, x));

    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-4);
}

// The input is checked with lazy_partitioning (the default of the JSON spec) too.
TEST_CASE("gpu-review-mas-lazy-validation", "[gpu-review][mas]")
{
    auto s = make("MAS");
    s->set_parameters({{"MAS", {{"lazy_partitioning", true}}}});
    s->set_block_size(3);
    const StiffnessMatrix A = block_path(120, 3); // 40 blocks
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(120);
    CHECK(rel_residual(A, run(*s, A, b), b) < 1e-3);

    s->set_block_size(4);
    const StiffnessMatrix A4 = block_path(160, 4); // 40 blocks again
    const Eigen::VectorXd b4 = Eigen::VectorXd::Ones(160);
    CHECK_THROWS(run(*s, A4, b4)); // "MAS only supports block size 1, 2, or 3."
}

// Sizes, patterns and block sizes that change under a lazily reused partition, disconnected
// graphs and nodes without neighbours, tiny systems, incomplete trailing blocks.
TEST_CASE("gpu-review-mas-reuse", "[gpu-review][mas]")
{
    const bool lazy = GENERATE(true, false);
    auto s = make("MAS");
    s->set_parameters({{"MAS", {{"lazy_partitioning", lazy}, {"max_iter", 2000}, {"absolute_tolerance", 0}, {"relative_tolerance", 1e-10}}}});
    int seed = 0;
    for (const auto &size : std::vector<std::pair<int, int>>{
             {3000, 3}, {3000, 3}, {2999, 3}, {2000, 2}, {1000, 1}, {1, 1}, {1, 3}, {97, 3}, {96, 3}, {99, 3}, {3000, 3}})
    {
        const int n = size.first, bs = size.second;
        s->set_block_size(bs);
        ++seed;
        for (const int kind : {0, 1, 2})
        {
            StiffnessMatrix A = block_path(n, bs, seed);
            if (kind == 1) // drop the couplings of two blocks in three: many small components
                A.prune([&](int i, int j, double) { return i / bs == j / bs || std::max(i / bs, j / bs) % 3 == 0; });
            if (kind == 2) // block diagonal: no neighbours at all
                A.prune([&](int i, int j, double) { return i / bs == j / bs; });
            const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
            INFO("n " << n << " block size " << bs << " kind " << kind);
            CHECK(rel_residual(A, run(*s, A, b), b) < 1e-8);
        }
    }
}

// The relative tolerance is 0 for a zero right-hand side: a large guess has to be dropped.
TEST_CASE("gpu-review-mas-zero-rhs", "[gpu-review][mas]")
{
    const int n = 1500;
    const StiffnessMatrix A = block_path(n, 3, 5);
    auto s = make("MAS");
    s->set_block_size(3);
    s->analyze_pattern(A, n);
    s->factorize(A);
    Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(n, -1e12, 2e12);
    s->solve(Eigen::VectorXd::Zero(n), x);
    CHECK(x.norm() == 0);
}

// Two instances with interleaved calls, and one of them destroyed.
TEST_CASE("gpu-review-mas-instances-interleaved", "[gpu-review][mas]")
{
    const StiffnessMatrix A = block_path(1500, 3, 5), B = block_path(800, 2, 6);
    const Eigen::VectorXd a = Eigen::VectorXd::LinSpaced(1500, 1, 2), b = Eigen::VectorXd::LinSpaced(800, 2, 1);
    const json params = {{"MAS", {{"absolute_tolerance", 0}, {"relative_tolerance", 1e-10}, {"max_iter", 2000}}}};
    auto s = make("MAS"), t = make("MAS");
    s->set_parameters(params);
    t->set_parameters(params);
    s->set_block_size(3);
    t->set_block_size(2);
    s->analyze_pattern(A, 1500);
    s->factorize(A);
    CHECK(rel_residual(B, run(*t, B, b), b) < 1e-8);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(1500);
    s->solve(a, x);
    CHECK(rel_residual(A, x, a) < 1e-8);
    t.reset();
    x.setZero();
    s->solve(a, x);
    CHECK(rel_residual(A, x, a) < 1e-8);
}
#endif
