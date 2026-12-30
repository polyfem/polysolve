//////////////////////////////////////////////////////////////////////////
#include <polysolve/Types.hpp>
#include <polysolve/linear/Solver.hpp>
#include <polysolve/mixed_integer/FixedSystem.hpp>
#include <polysolve/mixed_integer/Solver.hpp>

#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <catch2/catch.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <vector>
//////////////////////////////////////////////////////////////////////////

using namespace polysolve;
using namespace polysolve::mixed_integer;

namespace
{
    spdlog::logger &test_logger()
    {
        static std::shared_ptr<spdlog::logger> logger = [] {
            auto l = spdlog::stdout_color_mt("test_mixed_integer");
            l->set_level(spdlog::level::off); // the error tests log their errors
            return l;
        }();
        return *logger;
    }

    /// Uniform in [0, 1) from the raw output of mt19937, which the standard fixes (the
    /// standard distributions are not the same on every platform).
    double uniform(std::mt19937 &rng)
    {
        return rng() / 4294967296.0;
    }

    double uniform(std::mt19937 &rng, const double a, const double b)
    {
        return a + (b - a) * uniform(rng);
    }

    struct Problem
    {
        StiffnessMatrix A;
        Eigen::VectorXd b;
        std::vector<int> integers;
    };

    /// Weighted graph Laplacian of a random sparse graph, plus a diagonal shift: sparse,
    /// symmetric positive definite, with coupled variables.
    Problem random_problem(std::mt19937 &rng, const int n, const int num_integers, const double coupling = 1.0)
    {
        std::vector<Eigen::Triplet<double>> triplets;
        for (int i = 0; i < n; ++i)
            triplets.emplace_back(i, i, uniform(rng, 0.5, 1.5));
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < 2; ++k)
            {
                const int j = int(rng() % unsigned(n));
                if (j == i)
                    continue;
                const double w = coupling * uniform(rng, 0.1, 1.0);
                triplets.emplace_back(i, i, w);
                triplets.emplace_back(j, j, w);
                triplets.emplace_back(i, j, -w);
                triplets.emplace_back(j, i, -w);
            }
        }
        Problem p;
        p.A.resize(n, n);
        p.A.setFromTriplets(triplets.begin(), triplets.end());
        p.b.resize(n);
        for (int i = 0; i < n; ++i)
            p.b[i] = uniform(rng, -4, 4);

        std::vector<int> all(n);
        for (int i = 0; i < n; ++i)
            all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        p.integers.assign(all.begin(), all.begin() + num_integers);
        return p;
    }

    /// The structure of a cross field system on an r x c grid of faces: an angle theta_f per
    /// face and, per edge e = (f, g), the energy (theta_f - theta_g + kappa_e + pi/2 p_e)^2. The
    /// period jumps p_e are zero on a spanning tree of the faces and integer variables on the
    /// other (r - 1)(c - 1) edges; a soft term anchors theta_0.
    Problem grid_problem(std::mt19937 &rng, const int r, const int c)
    {
        const double period = std::acos(-1.0) / 2; // pi / 2 (M_PI is not standard C++)
        const int num_faces = r * c;
        const int n = num_faces + (r - 1) * (c - 1);
        std::vector<Eigen::Triplet<double>> triplets;
        Eigen::VectorXd b = Eigen::VectorXd::Zero(n);
        Problem prob;
        const auto add_edge = [&](const int f, const int g, const int p) {
            const double kappa = uniform(rng, -2, 2);
            std::vector<std::pair<int, double>> terms = {{f, 1.}, {g, -1.}};
            if (p >= 0)
                terms.emplace_back(p, period);
            // Hessian and right-hand side of (sum of terms + kappa)^2
            for (const auto &[i, ci] : terms)
            {
                for (const auto &[j, cj] : terms)
                    triplets.emplace_back(i, j, 2 * ci * cj);
                b[i] -= 2 * ci * kappa;
            }
        };
        int p = num_faces;
        for (int i = 0; i < r; ++i)
        {
            for (int j = 0; j < c; ++j)
            {
                const int f = i * c + j;
                if (j + 1 < c)
                    add_edge(f, f + 1, -1); // tree: rows
                if (i + 1 < r)
                {
                    if (j == 0)
                        add_edge(f, f + c, -1); // tree: first column
                    else
                    {
                        prob.integers.push_back(p);
                        add_edge(f, f + c, p++);
                    }
                }
            }
        }
        triplets.emplace_back(0, 0, 1.0);
        prob.A.resize(n, n);
        prob.A.setFromTriplets(triplets.begin(), triplets.end());
        prob.b = b;
        return prob;
    }

    double energy(const Problem &p, const Eigen::VectorXd &x)
    {
        return 0.5 * x.dot(p.A * x) - p.b.dot(x);
    }

    Eigen::VectorXd relaxed_solution(const Problem &p)
    {
        Eigen::MatrixXd A = p.A;
        return A.ldlt().solve(p.b);
    }

    /// The exact minimum over x with x_I integer, by enumeration. With z = x_I and the other
    /// variables eliminated, E(z) = 1/2 z^T S z - c^T z + const (S the Schur complement), and
    /// E(z) - E(z_c) = 1/2 (z - z_c)^T S (z - z_c) for the continuous minimizer z_c: every z
    /// with E(z) <= upper_bound satisfies |z_i - z_c,i| <= sqrt(2 (upper_bound - E(z_c)) (S^-1)_ii),
    /// so enumerating that box finds the minimum.
    double brute_force_minimum(const Problem &p, const double upper_bound, Eigen::VectorXd &best)
    {
        const int n = int(p.b.size());
        const int ni = int(p.integers.size());
        std::vector<char> is_integer(n, 0);
        for (int i : p.integers)
            is_integer[i] = 1;
        std::vector<int> C;
        for (int i = 0; i < n; ++i)
            if (!is_integer[i])
                C.push_back(i);
        const int nc = int(C.size());

        const Eigen::MatrixXd A = p.A;
        Eigen::MatrixXd A_II(ni, ni), A_IC(ni, nc), A_CC(nc, nc);
        Eigen::VectorXd b_I(ni), b_C(nc);
        for (int a = 0; a < ni; ++a)
        {
            b_I[a] = p.b[p.integers[a]];
            for (int d = 0; d < ni; ++d)
                A_II(a, d) = A(p.integers[a], p.integers[d]);
            for (int d = 0; d < nc; ++d)
                A_IC(a, d) = A(p.integers[a], C[d]);
        }
        for (int a = 0; a < nc; ++a)
        {
            b_C[a] = p.b[C[a]];
            for (int d = 0; d < nc; ++d)
                A_CC(a, d) = A(C[a], C[d]);
        }
        const auto A_CC_ldlt = A_CC.ldlt();
        const Eigen::MatrixXd S = nc > 0 ? Eigen::MatrixXd(A_II - A_IC * A_CC_ldlt.solve(A_IC.transpose())) : A_II;
        const Eigen::VectorXd c = nc > 0 ? Eigen::VectorXd(b_I - A_IC * A_CC_ldlt.solve(b_C)) : b_I;
        const double constant = nc > 0 ? -0.5 * b_C.dot(A_CC_ldlt.solve(b_C)) : 0.;
        const Eigen::MatrixXd S_inv = S.inverse();
        const Eigen::VectorXd z_c = S_inv * c;
        const double E_c = constant - 0.5 * c.dot(z_c);

        const double slack = std::max(upper_bound - E_c, 0.) + 1e-9;
        std::vector<long> lo(ni), hi(ni);
        for (int a = 0; a < ni; ++a)
        {
            const double r = std::sqrt(2 * slack * S_inv(a, a));
            lo[a] = long(std::ceil(z_c[a] - r));
            hi[a] = long(std::floor(z_c[a] + r));
        }

        double best_E = std::numeric_limits<double>::infinity();
        Eigen::VectorXd z(ni), best_z(ni);
        std::function<void(int)> enumerate = [&](const int a) {
            if (a == ni)
            {
                const double E = 0.5 * z.dot(S * z) - c.dot(z) + constant;
                if (E < best_E)
                {
                    best_E = E;
                    best_z = z;
                }
                return;
            }
            for (long v = lo[a]; v <= hi[a]; ++v)
            {
                z[a] = double(v);
                enumerate(a + 1);
            }
        };
        enumerate(0);

        best.resize(n);
        for (int a = 0; a < ni; ++a)
            best[p.integers[a]] = best_z[a];
        if (nc > 0)
        {
            const Eigen::VectorXd x_C = A_CC_ldlt.solve(b_C - A_IC.transpose() * best_z);
            for (int a = 0; a < nc; ++a)
                best[C[a]] = x_C[a];
        }
        return best_E;
    }

    std::unique_ptr<Solver> make_solver(const json &params = json::object(), const json &linear_params = json::object())
    {
        return Solver::create(params, linear_params, test_logger());
    }

    bool is_integral(const Eigen::VectorXd &x, const std::vector<int> &integers)
    {
        for (int i : integers)
            if (x[i] != std::round(x[i]))
                return false;
        return true;
    }

    /// Diagonal system with x_i = target_i: no variable is coupled to another
    Problem diagonal_problem(const std::vector<double> &target)
    {
        const int n = int(target.size());
        Problem p;
        p.A.resize(n, n);
        p.b.resize(n);
        for (int i = 0; i < n; ++i)
        {
            p.A.insert(i, i) = 2.0;
            p.b[i] = 2.0 * target[i];
            p.integers.push_back(i);
        }
        p.A.makeCompressed();
        return p;
    }

    /// Records the calls, and rounds down
    class FloorPolicy : public RoundingPolicy
    {
    public:
        std::int64_t propose(int, double value) override
        {
            ++proposals;
            return std::int64_t(std::floor(value));
        }
        std::int64_t commit(int var, double value) override
        {
            committed.push_back(var);
            return propose(var, value);
        }
        long proposals = 0;
        std::vector<int> committed;
    };
} // namespace

TEST_CASE("mixed_integer_json", "[mixed_integer]")
{
    // Defaults
    auto solver = make_solver();
    REQUIRE(solver->rounding_mode() == RoundingMode::Multiple);
    REQUIRE(solver->linear_solver_name() == "Eigen::SimplicialLDLT");
    REQUIRE(make_solver(json(nullptr), json(nullptr))->linear_solver_name() == "Eigen::SimplicialLDLT");

    REQUIRE(make_solver({{"rounding", "iterative"}})->rounding_mode() == RoundingMode::Iterative);
    REQUIRE(make_solver({{"rounding", "direct"}})->rounding_mode() == RoundingMode::Direct);
    REQUIRE(make_solver({{"rounding", "none"}})->rounding_mode() == RoundingMode::None);

    // Invalid parameters
    REQUIRE_THROWS_AS(make_solver({{"rounding", "sometimes"}}), std::runtime_error);
    REQUIRE_THROWS_AS(make_solver({{"not_an_option", 1}}), std::runtime_error);
    REQUIRE_NOTHROW(Solver::create({{"not_an_option", 1}}, json::object(), test_logger(), false));
    REQUIRE_THROWS_AS(make_solver({{"local_gauss_seidel", {{"max_iterations", -1}}}}), std::runtime_error);
    REQUIRE_THROWS_AS(make_solver(json::object(), {{"solver", "not_a_solver"}}), std::runtime_error);
}

TEST_CASE("mixed_integer_small", "[mixed_integer]")
{
    // 1D: x = 1.5 relaxed, nearest rounding away from zero
    {
        Problem p = diagonal_problem({1.5});
        Eigen::VectorXd x;
        auto solver = make_solver();
        solver->solve(p.A, p.b, p.integers, x);
        REQUIRE(x[0] == 2.0);
        REQUIRE(solver->info()["rounding_steps"] == 1);
    }

    // No integer variable: the relaxed solution
    {
        Problem p = diagonal_problem({1.5, -0.25});
        Eigen::VectorXd x;
        make_solver()->solve(p.A, p.b, {}, x);
        REQUIRE(x[0] == Approx(1.5));
        REQUIRE(x[1] == Approx(-0.25));
    }

    // Two coupled variables: x0 continuous, x1 integer
    {
        Problem p;
        p.A.resize(2, 2);
        p.A.insert(0, 0) = 2;
        p.A.insert(0, 1) = -1;
        p.A.insert(1, 0) = -1;
        p.A.insert(1, 1) = 2;
        p.b = Eigen::Vector2d(1, 0.4);
        p.integers = {1};
        Eigen::VectorXd x;
        make_solver()->solve(p.A, p.b, p.integers, x);
        // relaxed: x = (0.8, 0.6), x1 rounds to 1, then x0 = (1 + 1) / 2
        REQUIRE(x[1] == 1.0);
        REQUIRE(x[0] == Approx(1.0));
    }

    // Empty system
    {
        StiffnessMatrix A(0, 0);
        Eigen::VectorXd b(0), x;
        make_solver()->solve(A, b, {}, x);
        REQUIRE(x.size() == 0);
    }
}

TEST_CASE("mixed_integer_rounding_modes", "[mixed_integer]")
{
    // Independent variables with rounding errors 0.05, 0.1, 0.15, 0.3, 0.4: the threshold rule
    // decides how many are rounded per step.
    const Problem p = diagonal_problem({3.05, -1.1, 0.85, 7.3, 2.6});
    const std::vector<double> nearest = {3, -1, 1, 7, 3};

    const auto run = [&](const json &params) {
        auto solver = make_solver(params);
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x);
        for (int i = 0; i < 5; ++i)
            REQUIRE(x[i] == nearest[i]);
        return solver->info()["rounding_steps"].get<int>();
    };

    // {0.05, 0.1, 0.15} (0.3 < 0.5, + 0.3 is not), {0.3} (+ 0.4 is not), {0.4}
    REQUIRE(run({{"rounding", "multiple"}}) == 3);
    // {0.05, 0.1, 0.15, 0.3} (0.6 < 0.9, + 0.4 is not), {0.4}
    REQUIRE(run({{"rounding", "multiple"}, {"multiple_rounding_threshold", 0.9}}) == 2);
    // a zero threshold is iterative rounding
    REQUIRE(run({{"rounding", "multiple"}, {"multiple_rounding_threshold", 0.0}}) == 5);
    REQUIRE(run({{"rounding", "iterative"}}) == 5);
    REQUIRE(run({{"rounding", "direct"}}) == 1);

    // none: the relaxed solution
    auto solver = make_solver({{"rounding", "none"}});
    Eigen::VectorXd x;
    solver->solve(p.A, p.b, p.integers, x);
    REQUIRE(x[0] == Approx(3.05));
    REQUIRE(x[4] == Approx(2.6));
    REQUIRE(solver->info()["rounding_steps"] == 0);
}

TEST_CASE("mixed_integer_brute_force", "[mixed_integer]")
{
    // Energy gap to the exact optimum on small problems, for each rounding mode
    std::mt19937 rng(12345);
    const int num_problems = 40;
    std::vector<Problem> problems;
    for (int k = 0; k < num_problems; ++k)
    {
        const int num_integers = 1 + k % 10; // 1 to 10
        if (k % 4 == 3)
        {
            // grids with 2 to 10 period jumps
            const int grids[][2] = {{3, 2}, {3, 3}, {2, 5}, {3, 4}, {3, 5}, {4, 4}, {3, 6}, {2, 11}, {2, 9}, {4, 3}};
            problems.push_back(grid_problem(rng, grids[(k / 4) % 10][0], grids[(k / 4) % 10][1]));
        }
        else
            problems.push_back(random_problem(rng, num_integers + 8, num_integers, k % 2 ? 2.0 : 0.5));
    }

    for (const std::string rounding : {"multiple", "iterative", "direct"})
    {
        double max_gap = 0, sum_gap = 0;
        int num_optimal = 0;
        for (const Problem &p : problems)
        {
            auto solver = make_solver({{"rounding", rounding}});
            Eigen::VectorXd x;
            solver->solve(p.A, p.b, p.integers, x);
            REQUIRE(is_integral(x, p.integers));

            const double E = energy(p, x);
            REQUIRE(solver->info()["energy"].get<double>() == Approx(E).margin(1e-9));
            // the continuous variables minimize the energy for the integers found
            Eigen::VectorXd r = p.b - p.A * x;
            for (int i : p.integers)
                r[i] = 0;
            REQUIRE(r.lpNorm<Eigen::Infinity>() < 1e-8);

            const double E_relaxed = energy(p, relaxed_solution(p));
            Eigen::VectorXd best;
            const double E_best = brute_force_minimum(p, E, best);
            REQUIRE(E_best <= E + 1e-9);
            // relative to the energy that the integer constraints cost at the optimum
            const double gap = (E - E_best) / std::max(E_best - E_relaxed, 1e-12);
            max_gap = std::max(max_gap, gap);
            sum_gap += gap;
            if (E - E_best < 1e-9)
                ++num_optimal;
        }
        std::cout << "mixed_integer brute force (" << rounding << " rounding): " << num_optimal << "/" << num_problems
                  << " optimal, relative energy gap mean " << sum_gap / num_problems << ", max " << max_gap << std::endl;

        if (rounding == "direct")
            continue;
        // The greedy rounding is an approximation (at the time of writing: 35 and 36 of 40
        // optimal, mean gaps 0.026 and 0.024); these bound regressions.
        REQUIRE(num_optimal >= 3 * num_problems / 4);
        REQUIRE(sum_gap / num_problems < 0.1);
    }
}

TEST_CASE("mixed_integer_integrality", "[mixed_integer]")
{
    std::mt19937 rng(7);
    for (const std::string rounding : {"multiple", "iterative", "direct"})
    {
        const Problem p = random_problem(rng, 300, 120, 1.0);
        auto solver = make_solver({{"rounding", rounding}});
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x);
        // exactly integral: the committed integers, not a solver's approximation of them
        REQUIRE(is_integral(x, p.integers));
        REQUIRE(x.allFinite());
        REQUIRE(solver->info()["energy"].get<double>() >= solver->info()["relaxed_energy"].get<double>() - 1e-9);
    }
}

TEST_CASE("mixed_integer_update_levels", "[mixed_integer]")
{
    // Each level alone, with tight tolerances, gives the result of full solves only
    std::mt19937 rng(99);
    const Problem p = random_problem(rng, 400, 150, 1.0);
    const double tol = 1e-12;

    const auto run = [&](const json &params, json &info) {
        json all = params;
        all["rounding"] = "iterative";
        all["final_full_solve"] = false;
        auto solver = make_solver(all);
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x);
        REQUIRE(is_integral(x, p.integers));
        info = solver->info();
        return x;
    };

    json info_full, info_local, info_cg, info_default;
    const Eigen::VectorXd x_full = run(
        {{"local_gauss_seidel", {{"max_iterations", 0}}}, {"conjugate_gradient", {{"max_iterations", 0}}}}, info_full);
    CHECK(info_full["local_updates"] == 0);
    CHECK(info_full["cg_updates"] == 0);
    CHECK(info_full["full_updates"].get<int>() > 0);
    CHECK(info_full["local_iterations"] == 0);
    CHECK(info_full["cg_iterations"] == 0);

    const Eigen::VectorXd x_local = run(
        {{"local_gauss_seidel", {{"max_iterations", 100000000}, {"tolerance", tol}}},
         {"conjugate_gradient", {{"max_iterations", 0}}},
         {"full_solve_fallback", false}},
        info_local);
    CHECK(info_local["local_updates"].get<int>() > 0);
    CHECK(info_local["cg_updates"] == 0);
    CHECK(info_local["full_updates"] == 0);
    CHECK(info_local["unconverged_updates"] == 0);
    CHECK(info_local["full_solves"] == 1); // the relaxed solution

    const Eigen::VectorXd x_cg = run(
        {{"local_gauss_seidel", {{"max_iterations", 0}}},
         {"conjugate_gradient", {{"max_iterations", 100000}, {"tolerance", tol}}},
         {"full_solve_fallback", false}},
        info_cg);
    CHECK(info_cg["local_updates"] == 0);
    CHECK(info_cg["cg_updates"].get<int>() > 0);
    CHECK(info_cg["full_updates"] == 0);
    CHECK(info_cg["unconverged_updates"] == 0);

    for (int i : p.integers)
    {
        REQUIRE(x_local[i] == x_full[i]);
        REQUIRE(x_cg[i] == x_full[i]);
    }
    REQUIRE((x_local - x_full).lpNorm<Eigen::Infinity>() < 1e-8);
    REQUIRE((x_cg - x_full).lpNorm<Eigen::Infinity>() < 1e-8);

    // The defaults go through the levels as needed; every step is accounted for
    const Eigen::VectorXd x_default = run(json::object(), info_default);
    const int updates = info_default["local_updates"].get<int>() + info_default["cg_updates"].get<int>()
                        + info_default["full_updates"].get<int>() + info_default["unconverged_updates"].get<int>();
    CHECK(updates <= info_default["rounding_steps"].get<int>());
    CHECK(info_default["unconverged_updates"] == 0);

    // Without any level, only the fixed variables change
    json info_none;
    const Eigen::VectorXd x_none = run(
        {{"local_gauss_seidel", {{"max_iterations", 0}}},
         {"conjugate_gradient", {{"max_iterations", 0}}},
         {"full_solve_fallback", false}},
        info_none);
    CHECK(info_none["unconverged_updates"].get<int>() > 0);

    // A Gauss-Seidel that cannot converge in its budget falls back to conjugate gradient
    json info_fallback;
    run({{"local_gauss_seidel", {{"max_iterations", 1}, {"tolerance", 1e-14}}}}, info_fallback);
    CHECK(info_fallback["cg_updates"].get<int>() + info_fallback["full_updates"].get<int>() > 0);
}

TEST_CASE("mixed_integer_initial_guess", "[mixed_integer]")
{
    // Without the initial full solve, the iterative levels from the given guess
    std::mt19937 rng(3);
    const Problem p = random_problem(rng, 100, 30, 1.0);
    const json tight = {{"local_gauss_seidel", {{"tolerance", 1e-12}}}, {"conjugate_gradient", {{"tolerance", 1e-12}}}};
    Eigen::VectorXd x_ref, x;
    make_solver(tight)->solve(p.A, p.b, p.integers, x_ref);

    json params = tight;
    params["initial_full_solve"] = false;
    auto solver = make_solver(params);
    solver->solve(p.A, p.b, p.integers, x);
    REQUIRE(is_integral(x, p.integers));
    REQUIRE((x - x_ref).lpNorm<Eigen::Infinity>() < 1e-8);
}

TEST_CASE("mixed_integer_policy", "[mixed_integer]")
{
    // Rounding down: errors 0.9, 0.2, 0.6, so the order is 1, 2, 0
    const Problem p = diagonal_problem({0.9, 0.2, 0.6});

    {
        FloorPolicy policy;
        auto solver = make_solver({{"rounding", "iterative"}});
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x, &policy);
        REQUIRE(policy.committed == std::vector<int>{1, 2, 0});
        REQUIRE(x == Eigen::Vector3d(0, 0, 0));
        REQUIRE(policy.proposals == 3 + 2 + 1 + 3); // three steps, then the three commits
    }

    // The threshold applies to the policy's errors: {0.2} (+ 0.6 > 0.5), {0.6}, {0.9}
    {
        FloorPolicy policy;
        auto solver = make_solver();
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x, &policy);
        REQUIRE(policy.committed == std::vector<int>{1, 2, 0});
        REQUIRE(solver->info()["rounding_steps"] == 3);
    }

    // The committed value is the one fixed, whatever was proposed
    class CommitOther : public RoundingPolicy
    {
    public:
        std::int64_t propose(int, double value) override { return std::llround(value); }
        std::int64_t commit(int var, double) override { return 10 + var; }
    };
    {
        std::mt19937 rng(5);
        const Problem q = random_problem(rng, 30, 10, 1.0);
        CommitOther policy;
        Eigen::VectorXd x;
        make_solver()->solve(q.A, q.b, q.integers, x, &policy);
        for (int i : q.integers)
            REQUIRE(x[i] == 10 + i);
    }
}

TEST_CASE("mixed_integer_fixing_is_elimination", "[mixed_integer]")
{
    // Fixing by identity rows (eq. 10 with kept indices) gives the solution of the explicitly
    // reduced system, and keeps the sparsity pattern
    std::mt19937 rng(11);
    const Problem p = random_problem(rng, 60, 20, 1.0);
    const int n = int(p.b.size());

    FixedSystem system(p.A, p.b);
    const StiffnessMatrix initial = system.matrix();
    std::map<int, double> fixed;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    std::vector<int> neighbors;
    for (int i : p.integers)
    {
        const double value = std::round(uniform(rng, -5, 5));
        system.fix(i, value, x, neighbors);
        fixed[i] = value;
        REQUIRE(x[i] == value);
    }
    REQUIRE_THROWS_AS(system.fix(p.integers[0], 1.0, x, neighbors), std::invalid_argument);

    // same pattern: the symbolic factorization of the initial matrix stays valid
    const StiffnessMatrix &A = system.matrix();
    REQUIRE(A.nonZeros() == initial.nonZeros());
    REQUIRE(std::equal(A.outerIndexPtr(), A.outerIndexPtr() + n + 1, initial.outerIndexPtr()));
    REQUIRE(std::equal(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros(), initial.innerIndexPtr()));

    // solve with a factorization analyzed on the initial matrix
    Eigen::SimplicialLDLT<StiffnessMatrix> ldlt;
    ldlt.analyzePattern(initial);
    ldlt.factorize(A);
    REQUIRE(ldlt.info() == Eigen::Success);
    const Eigen::VectorXd x_fixed = ldlt.solve(system.rhs());

    // explicitly reduced system: A_FF x_F = b_F - A_FS v_S
    std::vector<int> free_vars;
    for (int i = 0; i < n; ++i)
        if (!fixed.count(i))
            free_vars.push_back(i);
    const Eigen::MatrixXd D = p.A;
    const int nf = int(free_vars.size());
    Eigen::MatrixXd A_FF(nf, nf);
    Eigen::VectorXd b_F(nf);
    for (int a = 0; a < nf; ++a)
    {
        b_F[a] = p.b[free_vars[a]];
        for (const auto &[j, v] : fixed)
            b_F[a] -= D(free_vars[a], j) * v;
        for (int d = 0; d < nf; ++d)
            A_FF(a, d) = D(free_vars[a], free_vars[d]);
    }
    const Eigen::VectorXd x_F = A_FF.ldlt().solve(b_F);
    for (int a = 0; a < nf; ++a)
        REQUIRE(x_fixed[free_vars[a]] == Approx(x_F[a]).margin(1e-10));
    for (const auto &[j, v] : fixed)
        REQUIRE(x_fixed[j] == Approx(v).margin(1e-12));

    // and the mixed-integer solution is the reduced solution for its integers
    Eigen::VectorXd x_mi;
    make_solver()->solve(p.A, p.b, p.integers, x_mi);
    FixedSystem check(p.A, p.b);
    Eigen::VectorXd y = Eigen::VectorXd::Zero(n);
    for (int i : p.integers)
        check.fix(i, x_mi[i], y, neighbors);
    Eigen::MatrixXd M = check.matrix();
    const Eigen::VectorXd y_solved = M.ldlt().solve(check.rhs());
    REQUIRE((y_solved - x_mi).lpNorm<Eigen::Infinity>() < 1e-9);
}

TEST_CASE("mixed_integer_linear_solvers", "[mixed_integer]")
{
    // The full solves can use any polysolve linear solver of the build
    std::mt19937 rng(21);
    const Problem p = random_problem(rng, 200, 60, 1.0);
    Eigen::VectorXd x_ref;
    make_solver()->solve(p.A, p.b, p.integers, x_ref);

    std::vector<std::string> names = {"Eigen::SimplicialLLT", "Eigen::SparseLU", "Eigen::AccelerateLDLT",
                                      "Eigen::AccelerateLLT", "Eigen::CholmodSimplicialLDLT",
                                      "Eigen::CholmodSupernodalLLT", "Eigen::PardisoLDLT", "Pardiso",
                                      "Eigen::UmfPackLU", "Eigen::LDLT"};
    const std::vector<std::string> available = linear::Solver::available_solvers();
    int tested = 0;
    for (const std::string &name : names)
    {
        if (std::find(available.begin(), available.end(), name) == available.end())
            continue;
        INFO(name);
        auto solver = make_solver(json::object(), {{"solver", name}});
        REQUIRE(solver->linear_solver_name() == name);
        Eigen::VectorXd x;
        solver->solve(p.A, p.b, p.integers, x);
        REQUIRE(solver->info()["linear_solver"] == name);
        REQUIRE(is_integral(x, p.integers));
        for (int i : p.integers)
            REQUIRE(x[i] == x_ref[i]);
        REQUIRE((x - x_ref).lpNorm<Eigen::Infinity>() < 1e-8);
        ++tested;
    }
    REQUIRE(tested >= 3);
}

TEST_CASE("mixed_integer_errors", "[mixed_integer]")
{
    auto solver = make_solver();
    Eigen::VectorXd x;

    // singular: the Laplacian of an edge, with a positive diagonal
    {
        StiffnessMatrix A(2, 2);
        A.insert(0, 0) = 1;
        A.insert(0, 1) = -1;
        A.insert(1, 0) = -1;
        A.insert(1, 1) = 1;
        const Eigen::Vector2d b(1, 0);
        REQUIRE_THROWS_AS(solver->solve(A, b, {0}, x), std::runtime_error);
    }

    // singular: a variable without equation
    {
        StiffnessMatrix A(3, 3);
        A.insert(0, 0) = 2;
        A.insert(2, 2) = 2;
        const Eigen::Vector3d b(1, 1, 1);
        REQUIRE_THROWS_AS(solver->solve(A, b, {0}, x), std::runtime_error);
    }

    // not symmetric (one triangle only)
    {
        StiffnessMatrix A(2, 2);
        A.insert(0, 0) = 2;
        A.insert(1, 0) = -1;
        A.insert(1, 1) = 2;
        const Eigen::Vector2d b(1, 0);
        REQUIRE_THROWS_AS(solver->solve(A, b, {0}, x), std::invalid_argument);
    }

    // sizes and indices
    {
        const Problem p = diagonal_problem({0.3, 0.7});
        REQUIRE_THROWS_AS(solver->solve(p.A, Eigen::Vector3d(1, 1, 1), {0}, x), std::invalid_argument);
        REQUIRE_THROWS_AS(solver->solve(p.A, p.b, {2}, x), std::invalid_argument);
        REQUIRE_THROWS_AS(solver->solve(p.A, p.b, {-1}, x), std::invalid_argument);
        // repeated indices are one variable
        solver->solve(p.A, p.b, {1, 1, 0, 1}, x);
        REQUIRE(x == Eigen::Vector2d(0, 1));
        REQUIRE(solver->info()["integer_variables"] == 2);
    }
}

TEST_CASE("mixed_integer_not_representable", "[mixed_integer]")
{
    // null: the default linear solver, as without "solver"
    auto solver = Solver::create(json::object(), {{"solver", nullptr}}, test_logger());
    Eigen::SparseMatrix<double> one(1, 1);
    one.insert(0, 0) = 1;
    const StiffnessMatrix A = one;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(1);
    // 1e20 is not a 64-bit integer: it was "rounded" to 9.2e18
    CHECK_THROWS(solver->solve(A, Eigen::VectorXd::Constant(1, 1e20), {0}, x));
}

TEST_CASE("mixed_integer_bad_initial_guess", "[mixed_integer]")
{
    Eigen::MatrixXd dense(2, 2);
    dense << 2, 1, 1, 2;
    const StiffnessMatrix A = dense.sparseView();
    const Eigen::VectorXd b = Eigen::VectorXd::Constant(2, 3); // minimizer: (1, 1)
    Eigen::VectorXd x = Eigen::VectorXd::Constant(2, std::numeric_limits<double>::quiet_NaN());
    Solver::create({{"initial_full_solve", false}}, json::object(), test_logger())->solve(A, b, {0}, x);
    CHECK((x - Eigen::VectorXd::Ones(2)).norm() < 1e-2);
}

TEST_CASE("mixed_integer_scale", "[mixed_integer]")
{
    // The tolerances of the iterative levels are relative: scaling the energy changes nothing
    Eigen::MatrixXd dense(3, 3);
    dense << 4, 1, 1, 1, 4, 1, 1, 1, 4;
    const Eigen::Vector3d target(0.8, 2.3, -1.4);
    const json params = {{"initial_full_solve", false}, {"final_full_solve", false}, {"full_solve_fallback", false}};
    Eigen::VectorXd expected;
    for (const double scale : {1., 1e-9, 1e9})
    {
        const Eigen::MatrixXd scaled = scale * dense;
        const StiffnessMatrix A = scaled.sparseView();
        Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
        Solver::create(params, json::object(), test_logger())->solve(A, scaled * target, {0}, x);
        if (scale == 1)
            expected = x;
        CHECK((x - expected).norm() < 1e-2);
        CHECK((A * x - scaled * target).tail(2).lpNorm<Eigen::Infinity>() < 2e-3 * (scaled * target).lpNorm<Eigen::Infinity>());
    }
}

TEST_CASE("mixed_integer_local_symmetry", "[mixed_integer][audit]")
{
    const double scale = GENERATE(1e-100, 1.0, 1e100);
    StiffnessMatrix A(3, 3);
    A.insert(0, 0) = scale * 1e12;
    A.insert(1, 1) = scale * 2;
    A.insert(2, 2) = scale * 3;
    A.insert(1, 2) = scale;
    const Eigen::VectorXd b = Eigen::VectorXd::Zero(3);
    CHECK_THROWS_AS(FixedSystem(A, b), std::invalid_argument);
    A.coeffRef(2, 1) = scale * (1 + 1e-10);
    REQUIRE_NOTHROW(FixedSystem(A, b));
    FixedSystem system(A, b);
    CHECK(system.matrix().coeff(1, 2) == system.matrix().coeff(2, 1));
    CHECK(system.matrix().coeff(1, 2) / scale == Approx(1 + 0.5e-10));
    A.coeffRef(2, 1) = scale * 0.9;
    CHECK_THROWS_AS(FixedSystem(A, b), std::invalid_argument);
}

TEST_CASE("mixed_integer_symmetric_extreme_coefficients", "[mixed_integer][audit]")
{
    const double value = GENERATE(std::numeric_limits<double>::denorm_min(),
                                 0.75 * std::numeric_limits<double>::max());
    StiffnessMatrix A(2, 2);
    A.insert(0, 0) = A.insert(1, 1) = value;
    A.insert(0, 1) = A.insert(1, 0) = value;
    FixedSystem system(A, Eigen::Vector2d::Zero());
    CHECK(system.matrix().coeff(0, 1) == value);
    CHECK(system.matrix().coeff(1, 0) == value);
}
