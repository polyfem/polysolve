//////////////////////////////////////////////////////////////////////////
#include "autodiff.h"
#include <polysolve/nonlinear/Solver.hpp>
#include <polysolve/nonlinear/BoxConstraintSolver.hpp>
#include <polysolve/nonlinear/Problem.hpp>
#include <polysolve/Utils.hpp>
#include <polysolve/Types.hpp>
#include <polysolve/linear/Solver.hpp>

#include <spdlog/sinks/stdout_color_sinks.h>
#include <polysolve/JSONUtils.hpp>
#include <catch2/catch.hpp>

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

TEST_CASE("newton-decrement-convergence", "[solver][newton-decrement]")
{
    QuadraticProblem problem;
    json solver_params = {
        {"solver", "Newton"},
        {"newton_decrement_tol", 1e-4},
        {"grad_norm_tol", 0},
        {"first_grad_norm_tol", 0},
        {"rel_grad_norm_tol", 0},
        {"allow_non_grad_convergence", true}};
    json linear_solver_params = {{"solver", "Eigen::SimplicialLDLT"}};
    spdlog::logger logger("newton-decrement-convergence");
    logger.set_level(spdlog::level::off);

    auto solver = Solver::create(solver_params, linear_solver_params, 1, logger);
    Problem::TVector x = Problem::TVector::Zero(problem.size());
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->status() == Status::NewtonDecrementTolerance);
    CHECK(solver->current_criteria().iterations == 1);
    CHECK((x - problem.solutions()[0]).norm() < 1e-12);

    x = problem.solutions()[0];
    x(2) += 1e-3;
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->status() == Status::NewtonDecrementTolerance);
    CHECK(solver->current_criteria().iterations == 0);
    CHECK(solver->current_criteria().newtonDecrement == Approx(1e-6));
}

TEST_CASE("newton-decrement-hessian", "[solver][newton-decrement]")
{
    // Model a projection with an eigenvalue floor of 4, above the raw Hessian 2I.
    class ProjectedQuadratic : public QuadraticProblem
    {
    public:
        void set_project_to_psd(bool value) override { projected = value; }
        void hessian(const TVector &x, THessian &hessian) override
        {
            QuadraticProblem::hessian(x, hessian);
            if (projected)
                hessian *= 2;
        }
        void hessian(const TVector &x, TMatrix &hessian) override
        {
            QuadraticProblem::hessian(x, hessian);
            if (projected)
                hessian *= 2;
        }

        bool projected = false;
    } problem;

    const std::string strategy = GENERATE(
        "Newton", "ProjectedNewton", "RegularizedNewton", "RegularizedProjectedNewton",
        "DenseNewton", "DenseProjectedNewton", "DenseRegularizedNewton", "DenseRegularizedProjectedNewton",
        "GradientDescent");
    const bool filtered = GENERATE(false, true);
    INFO(strategy << ", filtered=" << filtered);
    const bool dense = strategy.find("Dense") == 0;
    const bool projected = strategy.find("Projected") != std::string::npos;
    const bool regularized = strategy.find("Regularized") != std::string::npos;
    const double hessian_coefficient = (projected ? 4.0 : 2.0) + (regularized ? 2.0 : 0.0);
    json strategy_params = {{"type", strategy}};
    if (regularized)
        strategy_params["reg_weight_min"] = 2.0;
    json solver_params = {
        {"solver", json::array({strategy_params})},
        {"newton_decrement_tol", 100.0},
        {"allow_non_grad_convergence", true}};
    json linear_solver_params = {{"solver", dense ? "Eigen::LDLT" : "Eigen::SimplicialLDLT"}};
    spdlog::logger logger("newton-decrement-hessian");
    logger.set_level(spdlog::level::off);
    auto solver = Solver::create(solver_params, linear_solver_params, 1, logger);
    if (filtered)
        solver->set_direction_filter([](const Problem::TVector &, Problem::TVector &direction) {
            direction(0) = 0;
        });

    Problem::TVector x = Problem::TVector::Zero(problem.size());
    Problem::TVector grad;
    problem.gradient(x, grad);
    if (filtered)
        grad(0) = 0;
    const double direction_scale = strategy == "GradientDescent" ? 1.0 : 1.0 / hessian_coefficient;
    const double expected = 0.5 * hessian_coefficient * direction_scale * direction_scale * grad.squaredNorm();
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->status() == Status::NewtonDecrementTolerance);
    CHECK(solver->current_criteria().iterations == 0);
    CHECK(solver->current_criteria().newtonDecrement == Approx(expected));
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

namespace
{
    /// A Newton step for QuadraticProblem (whose Hessian is 2I) that we can
    /// cut short, the way an early-stopped iterative linear solve would.
    class PartialNewton : public DescentStrategy
    {
    public:
        PartialNewton(const double fraction, const bool finish_small_steps, const bool fail, spdlog::logger &logger)
            : DescentStrategy(json(), 1, logger), fraction_(fraction), finish_small_steps_(finish_small_steps), fail_(fail)
        {
        }

        std::string name() const override { return "PartialNewton"; }

        bool is_direction_exact() const override { return exact_; }

        bool compute_update_direction(Problem &, const TVector &, const TVector &grad, TVector &direction) override
        {
            ++n_directions;
            if (fail_)
                return false;

            const TVector newton = -grad / 2;
            direction = fraction_ * newton;
            exact_ = fraction_ == 1;
            if (!exact_ && finish_small_steps_ && step_size_would_converge(direction))
            {
                direction = newton;
                exact_ = true;
            }
            return true;
        }

        int n_directions = 0;

    private:
        const double fraction_;
        const bool finish_small_steps_;
        const bool fail_;
        bool exact_ = true;
    };
} // namespace

TEST_CASE("user-defined strategies can be combined with the built-in ones", "[solver]")
{
    // When the custom strategy cannot produce a direction, the solver should fall back to the strategy named in the
    // parameters.
    const bool custom_fails = GENERATE(false, true);

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("custom-strategy-test");
    logger->set_level(spdlog::level::warn);

    json solver_params, linear_solver_params;
    solver_params["solver"] = "Newton";
    linear_solver_params["solver"] = "Eigen::SimplicialLDLT";

    // We put our strategy in front of the ones PolySolve builds from the parameters, which then act as its fallbacks.
    const auto custom = std::make_shared<PartialNewton>(1, false, custom_fails, *logger);
    auto strategies = Solver::create_strategies(solver_params, linear_solver_params, 1, *logger);
    strategies.insert(strategies.begin(), custom);
    auto solver = Solver::create(solver_params, strategies, 1, *logger);

    QuadraticProblem problem;
    TestProblem::TVector x = TestProblem::TVector::Zero(problem.size());
    solver->minimize(problem, x);

    CAPTURE(custom_fails);
    CHECK(custom->n_directions > 0);
    CHECK((x - problem.solutions()[0]).norm() < 1e-7);
}

TEST_CASE("a small early-stopped direction does not end the solve", "[solver]")
{
    // Every direction is half a Newton step, so its length falls below the step tolerance while x is still a tolerance
    // away from the minimum. A strategy can either leave it at that (and the solver must carry on until the gradient
    // vanishes) or finish the Newton step once the half step would pass the step-size criterion.
    const bool finish_small_steps = GENERATE(false, true);

    static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("inexact-strategy-test");
    logger->set_level(spdlog::level::off);

    const double x_delta_tol = 1e-2;
    json solver_params;
    solver_params["x_delta_tol"] = x_delta_tol;
    solver_params["max_iterations"] = 200;

    const std::vector<std::shared_ptr<DescentStrategy>> strategies = {
        std::make_shared<PartialNewton>(0.5, finish_small_steps, false, *logger)};
    auto solver = Solver::create(solver_params, strategies, 1, *logger);

    QuadraticProblem problem;
    TestProblem::TVector x = TestProblem::TVector::Zero(problem.size());
    solver->minimize(problem, x);

    CAPTURE(finish_small_steps);
    CHECK(is_converged_status(solver->status()));
    // Far closer than the step tolerance: the step that would have ended the solve early was applied instead of
    // discarded.
    CHECK((x - problem.solutions()[0]).norm() < 1e-6 * x_delta_tol);
}

namespace
{
    /// Minimize with Newton, stopping on a step-size tolerance only, and return the status the solve ended with.
    Status minimize_to_step_tolerance(Problem &problem, TestProblem::TVector &x, const bool try_step)
    {
        static std::shared_ptr<spdlog::logger> logger = spdlog::stdout_color_mt("try-step-test");
        logger->set_level(spdlog::level::off);

        json solver_params, linear_solver_params;
        solver_params["solver"] = "Newton";
        solver_params["x_delta_tol"] = 1e-3;
        solver_params["grad_norm_tol"] = 1e-14;
        solver_params["rel_grad_norm_tol"] = 0;
        // Backtracking only accepts a strict decrease of the energy, so it fails when no step can decrease it.
        solver_params["line_search"]["method"] = "Backtracking";
        solver_params["advanced"]["x_delta_tol_try_step"] = try_step;
        linear_solver_params["solver"] = "Eigen::SimplicialLDLT";

        auto solver = Solver::create(solver_params, linear_solver_params, 1, *logger);
        solver->minimize(problem, x);
        return solver->status();
    }

    /// An energy that no step can decrease, although its gradient says otherwise. This is what a solve sees when it
    /// starts at its minimum and the decrease along the tiny Newton direction is lost to rounding. The large Hessian
    /// makes the Newton direction smaller than the step tolerance.
    class FlatProblem : public Problem
    {
    public:
        double value(const TVector &) override { return 1; }
        void gradient(const TVector &x, TVector &grad) override { grad = TVector::Ones(x.size()); }
        void hessian(const TVector &x, THessian &hessian) override
        {
            hessian = sparse_identity(x.size(), x.size());
            hessian *= 1e8;
        }
    };
} // namespace

TEST_CASE("x_delta_tol_try_step applies a direction small enough to stop instead of discarding it", "[solver]")
{
    const bool try_step = GENERATE(false, true);
    CAPTURE(try_step);

    SECTION("on the first iteration")
    {
        // We start so close to the minimum that the very first Newton step is smaller than the step tolerance. This is
        // what freezes a time-stepping simulation whose motion per time step is below the tolerance.
        QuadraticProblem problem;
        const TestProblem::TVector minimum = problem.solutions()[0];
        const TestProblem::TVector x0 = minimum + TestProblem::TVector::Constant(problem.size(), 1e-4);

        TestProblem::TVector x = x0;
        CHECK(is_converged_status(minimize_to_step_tolerance(problem, x, try_step)));
        if (try_step)
            CHECK((x - minimum).norm() < 1e-10); // the small step was taken
        else
            CHECK(x == x0); // the small step ended the solve and was discarded
    }

    SECTION("after earlier steps")
    {
        // Newton converges quadratically on Rosenbrock, so the step that is small enough to stop takes us much closer
        // to the minimum than where we stood when it was proposed.
        Rosenbrock problem;
        const TestProblem::TVector minimum = problem.solutions()[0];

        TestProblem::TVector x = TestProblem::TVector::Zero(problem.size());
        CHECK(is_converged_status(minimize_to_step_tolerance(problem, x, try_step)));

        TestProblem::TVector x_discarded = TestProblem::TVector::Zero(problem.size());
        minimize_to_step_tolerance(problem, x_discarded, false);

        if (try_step)
            CHECK((x - minimum).norm() < 0.1 * (x_discarded - minimum).norm());
        else
            CHECK(x == x_discarded); // the option is off by default, so nothing changes
    }

    SECTION("when no step can decrease the energy")
    {
        // The line search on the small direction fails. Since the direction was already below the tolerance, the
        // solve still ends as converged at the starting point instead of failing.
        FlatProblem problem;
        const TestProblem::TVector x0 = TestProblem::TVector::Zero(3);

        TestProblem::TVector x = x0;
        Status status = Status::NotStarted;
        REQUIRE_NOTHROW(status = minimize_to_step_tolerance(problem, x, try_step));
        CHECK(is_converged_status(status));
        CHECK(x == x0);
    }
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
