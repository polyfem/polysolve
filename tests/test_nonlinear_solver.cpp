//////////////////////////////////////////////////////////////////////////
#include "autodiff.h"
#include <polysolve/nonlinear/Solver.hpp>
#include <polysolve/nonlinear/BoxConstraintSolver.hpp>
#include <polysolve/nonlinear/Problem.hpp>
#include <polysolve/nonlinear/line_search/LineSearch.hpp>
#include <polysolve/Utils.hpp>
#include <polysolve/Types.hpp>
#include <polysolve/linear/Solver.hpp>

#include <spdlog/sinks/stdout_color_sinks.h>
#include <polysolve/JSONUtils.hpp>
#include <catch2/catch.hpp>

#include <jse/jse.h>
#include "nonlinear-solver-spec.hpp"

#include <functional>
#include <limits>
#include <utility>

//////////////////////////////////////////////////////////////////////////

using namespace polysolve;
using namespace polysolve::nonlinear;

DECLARE_DIFFSCALAR_BASE();

static const int N_RANDOM = 5;

typedef DScalar2<double, Eigen::VectorXd, Eigen::MatrixXd> AutodiffScalarHessian;
typedef Eigen::Matrix<AutodiffScalarHessian, Eigen::Dynamic, 1> AutodiffHessian;

class TestProblem : public Problem
{
public:
    virtual std::vector<TVector> solutions() = 0;
    virtual int size() = 0;

    virtual TVector min() = 0;
    virtual TVector max() = 0;

    virtual std::string name() = 0;
};

class AnalyticTestProblem : public TestProblem
{
protected:
    virtual AutodiffScalarHessian eval_fun(const AutodiffHessian &x) const = 0;

private:
    AutodiffScalarHessian wrap(const TVector &x)
    {
        DiffScalarBase::setVariableCount(x.size());

        AutodiffHessian dx(x.size());

        for (long i = 0; i < x.size(); ++i)
            dx(i) = AutodiffScalarHessian(i, x(i));

        return eval_fun(dx);
    }

public:
    double value(const TVector &x) override
    {
        return wrap(x).getValue();
    }
    void gradient(const TVector &x, TVector &gradv) override
    {
        gradv = wrap(x).getGradient();
    }
    void hessian(const TVector &x, THessian &hessian) override
    {
        hessian = wrap(x).getHessian().sparseView();
    }
    void hessian(const TVector &x, Eigen::MatrixXd &hessian) override
    {
        hessian = wrap(x).getHessian();
    }
};

// f=(x(0)+2)^2 + (x(1)-3)^2 +(x(2)-1)^2
// f'=2(x(0)+2), 2(x(1)-3), 2(x(2)-1)
// f'' identy
class QuadraticProblem : public TestProblem
{
public:
    double value(const TVector &x) override
    {
        return (x(0) + 2) * (x(0) + 2) + //
               (x(1) - 3) * (x(1) - 3) + //
               (x(2) - 1) * (x(2) - 1);
    }
    void gradient(const TVector &x, TVector &gradv) override
    {
        gradv.resize(3);
        gradv(0) = 2 * (x(0) + 2);
        gradv(1) = 2 * (x(1) - 3);
        gradv(2) = 2 * (x(2) - 1);
    }
    void hessian(const TVector &x, THessian &hessian) override
    {
        hessian.resize(3, 3);
        hessian = sparse_identity(hessian.rows(), hessian.cols());
        hessian *= 2;
    }
    void hessian(const TVector &x, Eigen::MatrixXd &hessian) override
    {
        hessian.resize(3, 3);
        hessian.setIdentity();
        hessian *= 2;
    }

    std::vector<TVector> solutions() override
    {
        TVector res(3, 1);
        res << -2, 3, 1;
        return {res};
    }

    TVector min() override
    {
        TVector res(3, 1);
        res << 0, 0, 0;
        return res;
    }
    TVector max() override
    {
        TVector res(3, 1);
        res << 1, 1, 1;
        return res;
    }

    int size() override { return 3; }
    std::string name() override { return "Quadratic"; }
};

class Rosenbrock : public AnalyticTestProblem
{
    AutodiffScalarHessian eval_fun(const AutodiffHessian &x) const override
    {
        AutodiffScalarHessian res = AutodiffScalarHessian(0.0);
        for (int i = 0; i < x.size() - 1; ++i)
            res += 100 * (x[i + 1] - x[i] * x[i]) * (x[i + 1] - x[i] * x[i]) + (1 - x[i]) * (1 - x[i]);

        return res;
    }

public:
    std::string name() override { return "Rosenbrock"; }

    int size() override { return 10; }

    std::vector<TVector> solutions() override
    {
        TVector res(size(), 1);
        res.setOnes();
        return {res};
    }

    TVector min() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= -5;
        return res;
    }
    TVector max() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= 5;
        return res;
    }
};

class Sphere : public AnalyticTestProblem
{
    AutodiffScalarHessian eval_fun(const AutodiffHessian &x) const override
    {
        AutodiffScalarHessian res = AutodiffScalarHessian(0.0);
        for (int i = 0; i < x.size(); ++i)
            res += x[i] * x[i];
        return res;
    }

public:
    std::string name() override { return "Sphere"; }
    int size() override { return 10; }

    std::vector<TVector> solutions() override
    {
        TVector res(size(), 1);
        res.setZero();
        return {res};
    }

    TVector min() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= -5;
        return res;
    }
    TVector max() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= 5;
        return res;
    }
};

class Beale : public AnalyticTestProblem
{
    AutodiffScalarHessian eval_fun(const AutodiffHessian &x) const override
    {
        return (1.5 - x[0] + x[0] * x[1]) * (1.5 - x[0] + x[0] * x[1]) +                 //
               (2.25 - x[0] + x[0] * x[1] * x[1]) * (2.25 - x[0] + x[0] * x[1] * x[1]) + //
               (2.625 - x[0] + x[0] * x[1] * x[1] * x[1]) * (2.625 - x[0] + x[0] * x[1] * x[1] * x[1]);
    }

public:
    std::string name() override { return "Beale"; }
    int size() override { return 2; }

    std::vector<TVector> solutions() override
    {
        TVector res(size(), 1);
        res << 3, 0.5;
        return {res};
    }

    TVector min() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= -2;
        return res;
    }
    TVector max() override
    {
        TVector res(size(), 1);
        res.setOnes();
        res *= 6;
        return res;
    }
};

class InequalityConstraint : public Problem
{
public:
    InequalityConstraint(const double upper_bound) : upper_bound_(upper_bound) {}
    double value(const TVector &x) override { return x(0) - upper_bound_; }
    void gradient(const TVector &x, TVector &gradv) override
    {
        gradv.setZero(x.size());
        gradv(0) = 1;
    }
    void hessian(const TVector &x, THessian &hessian) override {}

private:
    const double upper_bound_;
};

void test_solvers(const std::vector<std::string> &solvers, const int iters, const bool exceptions_are_errors)
{
    std::vector<std::unique_ptr<TestProblem>> problems;
    problems.push_back(std::make_unique<QuadraticProblem>());
    if (!exceptions_are_errors)
        problems.push_back(std::make_unique<Rosenbrock>());
    problems.push_back(std::make_unique<Sphere>());
    problems.push_back(std::make_unique<Beale>());

    json solver_params, linear_solver_params;
    solver_params["line_search"] = {};
    solver_params["max_iterations"] = iters;
    solver_params["rel_grad_norm_tol"] = 0;

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("test-logger");
    logger->set_level(spdlog::level::info);
    TestProblem::TVector g;
    for (auto &prob : problems)
    {
        for (auto solver_name : solvers)
        {
            if (solver_name == "BFGS" || solver_name == "DenseNewton")
                linear_solver_params["solver"] = "Eigen::LDLT";
            else
                linear_solver_params["solver"] = "Eigen::SimplicialLDLT";

            solver_params["solver"] = solver_name;

            for (const auto &ls : line_search::LineSearch::available_methods())
            {
                if (exceptions_are_errors && ls == "None")
                    continue;
                solver_params["line_search"]["method"] = ls;

                TestProblem::TVector x(prob->size());
                x.setZero();

                if (exceptions_are_errors)
                {
                    x.setRandom();
                    x /= 10;
                    x += prob->solutions()[0];
                }

                for (int i = 0; i < N_RANDOM; ++i)
                {
                    auto solver = Solver::create(solver_params,
                                                 linear_solver_params,
                                                 characteristic_length,
                                                 *logger);

                    try
                    {
                        solver->minimize(*prob, x);

                        double err = std::numeric_limits<double>::max();
                        for (auto sol : prob->solutions())
                            err = std::min(err, (x - sol).norm());
                        if (err >= 1e-7)
                        {
                            prob->gradient(x, g);
                            err = g.norm();
                        }
                        INFO("solver: " + solver_name + " LS: " + ls + " problem " + prob->name());
                        CHECK(err < 1e-7);
                        if (err >= 1e-7)
                            break;
                    }
                    catch (const std::exception &)
                    {
                        if (exceptions_are_errors)
                        {
                            INFO("solver: " + solver_name + " LS: " + ls + " problem " + prob->name());
                            CHECK(false);
                        }
                        else
                            break;
                    }

                    x.setRandom();
                    if (exceptions_are_errors)
                    {
                        x.setRandom();
                        x /= 10;
                        x += prob->solutions()[0];
                    }
                    else
                    {
                        x += prob->min();
                        x.array() *= (prob->max() - prob->min()).array();
                    }
                }
            }
        }
    }
}

void test_solvers_gradient_fd(const bool full_fd)
{
    std::unique_ptr<TestProblem> problem = std::make_unique<QuadraticProblem>();
    std::string solver_name = "L-BFGS";

    json solver_params, linear_solver_params;
    solver_params["line_search"] = {};
    solver_params["max_iterations"] = 100;
    if (full_fd)
        solver_params["advanced"]["apply_gradient_fd"] = "FullFiniteDiff";
    else
        solver_params["advanced"]["apply_gradient_fd"] = "DirectionalDerivative";
    solver_params["solver"] = solver_name;

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("gradient-fd-test-logger");
    logger->set_level(spdlog::level::info);
    TestProblem::TVector g;
    linear_solver_params["solver"] = "Eigen::LDLT";

    for (const auto &ls : line_search::LineSearch::available_methods())
    {
        solver_params["line_search"]["method"] = ls;

        TestProblem::TVector x(problem->size());
        x.setZero();

        for (int i = 0; i < N_RANDOM; ++i)
        {
            auto solver = Solver::create(solver_params,
                                         linear_solver_params,
                                         characteristic_length,
                                         *logger);

            try
            {
                solver->minimize(*problem, x);

                double err = std::numeric_limits<double>::max();
                for (auto sol : problem->solutions())
                    err = std::min(err, (x - sol).norm());
                if (err >= 1e-7)
                {
                    problem->gradient(x, g);
                    err = g.norm();
                }
                INFO("solver: " + solver_name + " LS: " + ls + " problem " + problem->name());
                CHECK(err < 1e-7);
                if (err >= 1e-7)
                    break;
            }
            catch (const std::exception &)
            {
                break;
            }

            x.setRandom();
            x += problem->min();
            x.array() *= (problem->max() - problem->min()).array();
        }
    }
}

TEST_CASE("nonlinear", "[solver]")
{
    test_solvers(Solver::available_solvers(), 1000, false);
    // test_solvers({"L-BFGS"}, 1000, false);
}

TEST_CASE("nonlinear-fallbacks", "[solver]")
{
    json solver_params = R"({"solver": [
        {
            "type": "Newton"
        },
        {
            "type": "RegularizedNewton"
        },
        {
            "type": "L-BFGS",
            "history_size": 10
        },
        {
            "type": "StochasticGradientDescent",
            "erase_component_probability": 0.5
        }
    ]
    })"_json;
    json linear_solver_params;
    linear_solver_params["solver"] = "Eigen::SimplicialLDLT";

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("nonlinear-fallbacks-test-logger");
    logger->set_level(spdlog::level::info);
    TestProblem::TVector g;
    auto prob = std::make_unique<QuadraticProblem>();

    TestProblem::TVector x(prob->size());
    x.setZero();

    for (int i = 0; i < N_RANDOM; ++i)
    {
        auto solver = Solver::create(solver_params,
                                     linear_solver_params,
                                     characteristic_length,
                                     *logger);

        solver->minimize(*prob, x);

        double err = std::numeric_limits<double>::max();
        for (auto sol : prob->solutions())
            err = std::min(err, (x - sol).norm());
        if (err >= 1e-7)
        {
            prob->gradient(x, g);
            err = g.norm();
        }
        CHECK(err < 1e-7);
        if (err >= 1e-7)
            break;

        x.setRandom();
    }
}

TEST_CASE("nonlinear-gradient-fd", "[solver]")
{
    test_solvers_gradient_fd(false);
    test_solvers_gradient_fd(true);
}

TEST_CASE("nonlinear-easier", "[solver]")
{
    test_solvers(Solver::available_solvers(), 5000, true);
}

TEST_CASE("nonlinear-box-constraint", "[solver]")
{
    std::vector<std::unique_ptr<TestProblem>> problems;
    problems.push_back(std::make_unique<QuadraticProblem>());
    problems.push_back(std::make_unique<Rosenbrock>());
    problems.push_back(std::make_unique<Sphere>());
    problems.push_back(std::make_unique<Beale>());

    json solver_params, linear_solver_params;
    solver_params["box_constraints"] = {};
    solver_params["iterations_per_strategy"] = {5, 5};
    solver_params["box_constraints"]["bounds"] = std::vector<double>({{0, 4}});
    solver_params["box_constraints"]["max_change"] = 4;

    solver_params["max_iterations"] = 1000;
    solver_params["line_search"] = {};

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("nonlinear-box-constraint-test-logger");
    logger->set_level(spdlog::level::info);

    for (auto &prob : problems)
    {
        for (auto solver_name : BoxConstraintSolver::available_solvers())
        {
            solver_params["solver"] = solver_name;

            for (const auto &ls : line_search::LineSearch::available_methods())
            {
                if (ls == "None" && solver_name != "MMA")
                    continue;
                if (solver_name == "MMA" && ls != "None")
                    continue;
                solver_params["line_search"]["method"] = ls;

                auto solver = BoxConstraintSolver::create(solver_params,
                                                          linear_solver_params,
                                                          characteristic_length,
                                                          *logger);

                QuadraticProblem::TVector x(prob->size());
                x.setConstant(3);

                for (int i = 0; i < N_RANDOM; ++i)
                {
                    try
                    {
                        solver->minimize(*prob, x);

                        INFO("solver: " + solver_params["solver"].get<std::string>() + " LS: " + ls);

                        Eigen::VectorXd gradv;
                        prob->gradient(x, gradv);
                        CHECK(solver->compute_grad_norm(*prob, x, gradv) < 1e-7);
                    }
                    catch (const std::exception &)
                    {
                        // INFO("solver: " + solver_name + " LS: " + ls + " problem " + prob->name());
                        // CHECK(false);
                        break;
                    }

                    x.setRandom();
                    x.array() += 3;
                }
            }
        }
    }
}

TEST_CASE("nonlinear-box-constraint-input", "[solver]")
{
    std::vector<std::unique_ptr<TestProblem>> problems;
    problems.push_back(std::make_unique<QuadraticProblem>());

    json solver_params, linear_solver_params;
    solver_params["box_constraints"] = {};

    solver_params["max_iterations"] = 1000;
    solver_params["line_search"] = {};

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("nonlinear-box-constraint-input-test-logger");
    logger->set_level(spdlog::level::err);

    for (auto &prob : problems)
    {
        for (auto solver_name : BoxConstraintSolver::available_solvers())
        {
            solver_params["solver"] = solver_name;

            for (const auto &ls : line_search::LineSearch::available_methods())
            {
                if (ls == "None" && solver_name != "MMA")
                    continue;
                if (solver_name == "MMA" && ls != "None")
                    continue;
                solver_params["line_search"]["method"] = ls;

                QuadraticProblem::TVector x(prob->size());
                x.setConstant(3);

                Eigen::MatrixXd bounds(2, x.size());
                bounds.row(0).array() = 0;
                bounds.row(1).array() = 4;
                solver_params["box_constraints"]["bounds"] = bounds;
                Eigen::MatrixXd max_change(1, x.size());
                max_change.array() = 4;
                solver_params["box_constraints"]["max_change"] = 4;

                auto solver = BoxConstraintSolver::create(solver_params,
                                                          linear_solver_params,
                                                          characteristic_length,
                                                          *logger);

                try
                {
                    solver->minimize(*prob, x);

                    INFO("solver: " + solver_params["solver"].get<std::string>() + " LS: " + ls);

                    Eigen::VectorXd gradv;
                    prob->gradient(x, gradv);
                    CHECK(solver->compute_grad_norm(*prob, x, gradv) < 1e-7);
                }
                catch (const std::exception &)
                {
                    // INFO("solver: " + solver_name + " LS: " + ls + " problem " + prob->name());
                    // CHECK(false);
                    break;
                }
            }
        }
    }
}

TEST_CASE("MMA", "[solver]")
{
    std::vector<std::unique_ptr<TestProblem>> problems;
    problems.push_back(std::make_unique<QuadraticProblem>());
    problems.push_back(std::make_unique<Rosenbrock>());
    problems.push_back(std::make_unique<Sphere>());
    problems.push_back(std::make_unique<Beale>());

    json solver_params, linear_solver_params;
    solver_params["box_constraints"] = {};
    solver_params["box_constraints"]["bounds"] = std::vector<double>({{0, 4}});
    solver_params["box_constraints"]["max_change"] = 4;

    solver_params["max_iterations"] = 1000;
    solver_params["line_search"] = {};

    const double characteristic_length = 1;

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("MMA-test-logger");
    logger->set_level(spdlog::level::info);

    for (auto &prob : problems)
    {
        solver_params["solver"] = "MMA";
        solver_params["line_search"]["method"] = "None";

        auto solver = BoxConstraintSolver::create(
            solver_params, linear_solver_params, characteristic_length, *logger);

        auto c = std::make_shared<InequalityConstraint>(solver_params["box_constraints"]["bounds"][1]);
        dynamic_cast<BoxConstraintSolver &>(*solver).add_constraint(c);

        QuadraticProblem::TVector x(prob->size());
        x.setConstant(3);

        for (int i = 0; i < N_RANDOM; ++i)
        {
            try
            {
                solver->minimize(*prob, x);

                INFO("solver: " + solver_params["solver"].get<std::string>());

                Eigen::VectorXd gradv;
                prob->gradient(x, gradv);
                CHECK(solver->compute_grad_norm(*prob, x, gradv) < 1e-7);
            }
            catch (const std::exception &)
            {
                // INFO("solver: " + solver_name + " LS: " + ls + " problem " + prob->name());
                // CHECK(false);
                break;
            }

            x.setRandom();
            x.array() += 3;
        }
    }
}

TEST_CASE("sample", "[solver]")
{
    Rosenbrock rb;

    Eigen::VectorXd alphas;
    Eigen::VectorXd fs;
    Eigen::VectorXi valid;

    Eigen::VectorXd dir(rb.size());
    dir.setOnes();
    for (int i = 0; i < N_RANDOM; ++i)
    {
        rb.sample_along_direction(rb.solutions()[0], dir, 0, 1, 10, alphas, fs, valid);
        dir.setRandom();

        for (int i = 1; i < fs.size(); ++i)
            CHECK(fs[0] <= fs[i]);
    }
}

TEST_CASE("iteration-callback", "[solver][callback]")
{
    Rosenbrock problem;

    json solver_params, linear_solver_params;
    solver_params["solver"] = "Newton";
    solver_params["line_search"] = {};
    solver_params["line_search"]["method"] = "Backtracking";
    solver_params["max_iterations"] = 100;
    solver_params["rel_grad_norm_tol"] = 0;
    linear_solver_params["solver"] = "Eigen::SimplicialLDLT";

    static std::shared_ptr<spdlog::logger> logger =
        spdlog::stdout_color_mt("callback-test");
    logger->set_level(spdlog::level::warn);

    auto solver = Solver::create(solver_params, linear_solver_params, 1, *logger);

    int n_calls = 0;
    bool alpha_ok = true;
    solver->set_iteration_callback([&](const Criteria &crit) -> bool {
        ++n_calls;
        alpha_ok = alpha_ok && std::isfinite(crit.alpha) && crit.alpha > 0;
        return crit.iterations >= 2; // request an early stop
    });

    TestProblem::TVector x(problem.size());
    x.setZero();
    REQUIRE_NOTHROW(solver->minimize(problem, x));

    // The callback fired each iteration with a finite line-search alpha and
    // stopped the solver early (Status::ObjectiveCustomStop does not throw).
    CHECK(n_calls >= 1);
    CHECK(n_calls <= 4);
    CHECK(alpha_ok);

    // The solver must have stopped before converging.
    TestProblem::TVector g;
    problem.gradient(x, g);
    CHECK(g.norm() > 1e-7);
}

TEST_CASE("track-info-off", "[solver]")
{
    // Turning /advanced/track_info off skips the bookkeeping (solver info, timings) and nothing
    // else: the iterates, the status and the iteration count are the same, bit for bit.
    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("track-info-test");
    logger->set_level(spdlog::level::warn);

    for (const std::string solver_name : {"DenseNewton", "Newton", "L-BFGS", "GradientDescent"})
    {
        json linear_solver_params;
        linear_solver_params["solver"] = solver_name == "Newton" ? "Eigen::SimplicialLDLT" : "Eigen::LDLT";

        for (const std::string line_search : {"Backtracking", "RobustArmijo"})
        {
            Rosenbrock problem;
            TestProblem::TVector x_start(problem.size());
            x_start.setLinSpaced(problem.size(), -1.2, 1.0);

            std::vector<TestProblem::TVector> x(2, x_start);
            std::vector<int> iterations(2), status(2);
            for (int track = 0; track < 2; ++track)
            {
                json solver_params;
                solver_params["solver"] = solver_name;
                solver_params["line_search"]["method"] = line_search;
                solver_params["max_iterations"] = 50;
                solver_params["allow_out_of_iterations"] = true;
                solver_params["advanced"]["track_info"] = bool(track);

                auto solver = Solver::create(solver_params, linear_solver_params, 1, *logger);
                try
                {
                    solver->minimize(problem, x[track]);
                }
                catch (const std::exception &)
                {
                    // A failed line search throws either way; compare where it stopped.
                }
                iterations[track] = solver->current_criteria().iterations;
                status[track] = int(solver->status());
                if (!track)
                    CHECK(!solver->info().contains("energy"));
                else
                    CHECK(solver->info().contains("energy"));
            }
            INFO(solver_name << " + " << line_search);
            CHECK(x[0] == x[1]);
            CHECK(iterations[0] == iterations[1]);
            CHECK(status[0] == status[1]);
        }
    }
}

namespace
{
    // f(x) = |x - c|^2, minimised at c. From x = 0 the Newton step is c
    // itself, so a line search along it accepts the full step unless the
    // problem objects. The hook and an optional "wall" (infinite energy past
    // x(0) > wall) let each case below object in a different way.
    class AcceptanceProblem : public Problem
    {
    public:
        TVector c = (TVector(2) << 2., 1.).finished();
        double wall = std::numeric_limits<double>::infinity();
        std::function<bool(const TVector &, const TVector &)> acceptable = [](const TVector &, const TVector &) { return true; };
        std::function<void()> on_max_step_size = [] {};
        int n_acceptable_calls = 0;

        // What the problem answers to the hooks that follow a rejection or a
        // step cap. As in Problem, reading one resets it.
        bool recompute = false;
        bool kept = false;
        int n_failed_after_rejection = 0;
        int n_line_search_begin = 0, n_line_search_end = 0;

        double value(const TVector &x) override
        {
            if (x(0) > wall)
                return std::numeric_limits<double>::infinity();
            return (x - c).squaredNorm();
        }
        void gradient(const TVector &x, TVector &grad) override { grad = 2 * (x - c); }
        void hessian(const TVector &x, THessian &hessian) override
        {
            hessian = sparse_identity(x.size(), x.size());
            hessian *= 2;
        }
        bool is_step_acceptable(const TVector &x0, const TVector &x1) override
        {
            ++n_acceptable_calls;
            return acceptable(x0, x1);
        }
        double max_step_size(const TVector &x0, const TVector &x1) override
        {
            on_max_step_size();
            return 1;
        }
        bool direction_needs_recompute() override { return std::exchange(recompute, false); }
        bool rejection_kept_problem() override { return std::exchange(kept, false); }
        void line_search_failed_after_rejection() override { ++n_failed_after_rejection; }
        void line_search_begin(const TVector &x0, const TVector &x1) override { ++n_line_search_begin; }
        void line_search_end() override { ++n_line_search_end; }
    };

    json line_search_params(const std::string &method)
    {
        json params;
        params["line_search"]["method"] = method;
        jse::JSE jse;
        const json rules = jse::embed::non_linear_spec::solver_spec::spec();
        REQUIRE(jse.verify_json(params, rules));
        return jse.inject_defaults(params, rules);
    }
} // namespace

TEST_CASE("line-search-step-acceptable", "[solver][line_search]")
{
    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("test-logger-acceptable");
    logger->set_level(spdlog::level::warn);

    // Every line search that backtracks; NoLineSearch never backtracks and so
    // cannot honor a rejection.
    for (const std::string method : {"Backtracking", "Armijo", "RobustArmijo"})
    {
        DYNAMIC_SECTION(method)
        {
            const auto ls = line_search::LineSearch::create(line_search_params(method), *logger);
            AcceptanceProblem problem;
            const Problem::TVector x = Problem::TVector::Zero(2);
            const Problem::TVector dx = problem.c - x;

            SECTION("default accepts the full step and is asked once")
            {
                CHECK(ls->line_search(x, dx, problem) == 1.0);
                CHECK(problem.n_acceptable_calls == 1);
            }

            SECTION("a rejection ends the line search")
            {
                problem.acceptable = [](const Problem::TVector &, const Problem::TVector &x1) { return x1(0) <= 1.2; };
                CHECK(std::isnan(ls->line_search(x, dx, problem)));
                CHECK(problem.n_acceptable_calls == 1);
            }

            SECTION("a rejection may change the problem for the next line search")
            {
                // As polyfem does when it refines a quadrature: the rejected
                // step makes the energy beyond it infinite. That line search
                // ends; the next one, on the changed problem, turns down the
                // trials past the wall through its own finiteness check, so
                // only the step it finally accepts reaches the hook again.
                problem.acceptable = [&](const Problem::TVector &, const Problem::TVector &x1) {
                    if (x1(0) <= 0.8)
                        return true;
                    problem.wall = 0.8;
                    return false;
                };
                CHECK(std::isnan(ls->line_search(x, dx, problem)));
                CHECK(problem.n_acceptable_calls == 1);

                const double step = ls->line_search(x, dx, problem);
                CHECK(step > 0);
                CHECK(step * dx(0) <= 0.8);
                CHECK(std::isfinite(problem.value(x + step * dx)));
                CHECK(problem.n_acceptable_calls == 2);
            }

            SECTION("a rejection that keeps the problem backtracks along the direction")
            {
                problem.acceptable = [&](const Problem::TVector &, const Problem::TVector &x1) {
                    problem.kept = x1(0) > 1.2;
                    return !problem.kept;
                };
                const double step = ls->line_search(x, dx, problem);
                CHECK(step > 0);
                CHECK(step * dx(0) <= 1.2);
                CHECK(problem.n_acceptable_calls > 1);
                CHECK(!ls->recompute_requested);
                CHECK(problem.n_failed_after_rejection == 0);
            }

            SECTION("a rejection may ask for a new direction")
            {
                problem.acceptable = [&](const Problem::TVector &, const Problem::TVector &) {
                    problem.recompute = true;
                    return false;
                };
                CHECK(std::isnan(ls->line_search(x, dx, problem)));
                CHECK(ls->recompute_requested);
                CHECK(problem.n_acceptable_calls == 1);
                // it stopped, it did not fail
                CHECK(problem.n_failed_after_rejection == 0);

                // the request does not outlive its line search
                problem.acceptable = [](const Problem::TVector &, const Problem::TVector &) { return true; };
                CHECK(ls->line_search(x, dx, problem) == 1.0);
                CHECK(!ls->recompute_requested);
            }

            SECTION("max_step_size may ask for a new direction")
            {
                problem.on_max_step_size = [&] { problem.recompute = true; };
                CHECK(std::isnan(ls->line_search(x, dx, problem)));
                CHECK(ls->recompute_requested);
                CHECK(problem.n_acceptable_calls == 0);
            }

            SECTION("the problem hears of a rejection that fails the line search")
            {
                CHECK(ls->line_search(x, dx, problem) == 1.0);
                CHECK(problem.n_failed_after_rejection == 0);

                problem.acceptable = [](const Problem::TVector &, const Problem::TVector &) { return false; };
                CHECK(std::isnan(ls->line_search(x, dx, problem)));
                CHECK(!ls->recompute_requested);
                CHECK(problem.n_failed_after_rejection == 1);
            }

            // however it ended
            CHECK(problem.n_line_search_begin == problem.n_line_search_end);
        }
    }
}

namespace
{
    std::shared_ptr<Solver> newton_solver(spdlog::logger &logger)
    {
        json solver_params, linear_solver_params;
        solver_params["solver"] = "Newton";
        solver_params["line_search"]["method"] = "Backtracking";
        solver_params["max_iterations"] = 100;
        linear_solver_params["solver"] = "Eigen::SimplicialLDLT";
        return Solver::create(solver_params, linear_solver_params, 1, logger);
    }
} // namespace

TEST_CASE("solver-direction-recompute", "[solver][line_search]")
{
    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("test-logger-recompute");
    logger->set_level(spdlog::level::warn);

    // The first line search moves the minimum, as refining a quadrature at x
    // changes the objective there, and asks for a new direction.
    class ChangingProblem : public AcceptanceProblem
    {
    public:
        int n_hessians = 0;
        std::vector<double> grad_norms;
        std::vector<TVector> steps;

        ChangingProblem()
        {
            on_max_step_size = [this] {
                if (c(0) == 2)
                {
                    c *= 4;
                    recompute = true;
                }
            };
        }
        void gradient(const TVector &x, TVector &grad) override
        {
            AcceptanceProblem::gradient(x, grad);
            grad_norms.push_back(grad.norm());
        }
        void hessian(const TVector &x, THessian &hessian) override
        {
            ++n_hessians;
            // off by a factor 2, so that Newton takes a few iterations
            hessian = sparse_identity(x.size(), x.size());
            hessian *= 4;
        }
        bool after_line_search_custom_operation(const TVector &x0, const TVector &x1) override
        {
            steps.push_back(x1);
            return false;
        }
    };

    ChangingProblem problem;
    const auto solver = newton_solver(*logger);
    Problem::TVector x = Problem::TVector::Zero(2);
    solver->minimize(problem, x);

    // It converged to the minimum of the changed problem...
    CHECK((x - problem.c).norm() < 1e-4);
    // ...whose direction, not the stale one, gave the first step...
    REQUIRE(!problem.steps.empty());
    CHECK((problem.steps.front() - problem.c / 2).norm() < 1e-12);
    // ...and the recompute cost one Hessian but no iteration.
    CHECK(problem.n_hessians == int(problem.steps.size()) + 1);

    // Relative tolerances still refer to the gradient the solve started from,
    // not to the one after the change, four times larger.
    const Criteria &criteria = solver->current_criteria();
    REQUIRE(criteria.iterations > 0);
    CHECK(criteria.gradNorm / criteria.relGradNorm == Approx(problem.grad_norms.front()));
}

TEST_CASE("solver-reference-norms-after-failed-direction", "[solver]")
{
    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("test-logger-reference");
    logger->set_level(spdlog::level::off);

    // The first Hessian is unusable, so the first direction fails and the
    // solver moves to its next strategy, still in iteration 0. The relative
    // step norm must refer to a direction that exists.
    class BadFirstHessian : public AcceptanceProblem
    {
    public:
        int n_hessians = 0;
        void hessian(const TVector &x, THessian &hessian) override
        {
            hessian = sparse_identity(x.size(), x.size());
            hessian *= n_hessians++ ? 4 : std::numeric_limits<double>::quiet_NaN();
        }
    };

    BadFirstHessian problem;
    const auto solver = newton_solver(*logger);
    std::vector<double> rel_x_deltas;
    solver->set_iteration_callback([&](const Criteria &criteria) {
        if (criteria.iterations > 0)
            rel_x_deltas.push_back(criteria.relXDelta);
        return false;
    });
    Problem::TVector x = Problem::TVector::Zero(2);
    solver->minimize(problem, x);

    CHECK((x - problem.c).norm() < 1e-4);
    REQUIRE(problem.n_hessians > 1);
    REQUIRE(!rel_x_deltas.empty());
    for (const double rel : rel_x_deltas)
        CHECK(std::isfinite(rel));
}

TEST_CASE("step-along-single-rounding", "[solver][line_search]")
{
    // Matches the fused multiply-add coefficient by coefficient...
    Eigen::VectorXd x = Eigen::VectorXd::Random(50), dx = Eigen::VectorXd::Random(50);
    const double s = 0.3712;
    const Eigen::VectorXd y = step_along(x, s, dx);
    for (Eigen::Index i = 0; i < x.size(); ++i)
        CHECK(y[i] == std::fma(s, dx[i], x[i]));

    // ...which is not what multiply-then-add gives: here the product rounds,
    // and cancelling against x exposes the lost bits.
    const double e = std::ldexp(1., -52);
    Eigen::VectorXd x1(1), dx1(1);
    x1 << -(1 + 2 * e);
    dx1 << 1 + e;
    // volatile keeps the compiler from contracting this into an FMA itself
    // (clang does so by default within an expression).
    volatile const double product = (1 + e) * dx1[0];
    const double sep = x1[0] + product;
    CHECK(sep == 0.);
    CHECK(step_along(x1, 1 + e, dx1)[0] == std::ldexp(1., -104));
}

TEST_CASE("product-rounded-down", "[solver][line_search]")
{
    srand(0);
    for (int i = 0; i < 10000; ++i)
    {
        const double a = std::abs(Eigen::VectorXd::Random(1)[0]);
        const double b = std::abs(Eigen::VectorXd::Random(1)[0]);
        const double p = product_rounded_down(a, b);
        // Never above the exact product...
        CHECK(std::fma(a, b, -p) >= 0);
        // ...and the next double up is.
        CHECK(std::fma(a, b, -std::nextafter(p, 2.)) < 0);
    }
    // Exact products are left alone, e.g. the power-of-two steps
    // backtracking produces with the default ratio.
    CHECK(product_rounded_down(0.25, 0.8125) == 0.203125);
}
