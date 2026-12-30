#include <catch2/catch.hpp>
#include <polysolve/linear/SaddlePointSolver.hpp>
#include <polysolve/linear/EigenSolver.hpp>
#include <polysolve/linear/FEMSolver.hpp>
#include <polysolve/linear/AMGCLParameters.hpp>
#include <Eigen/IterativeLinearSolvers>

#include <polysolve/nonlinear/Solver.hpp>
#include <polysolve/nonlinear/BoxConstraintSolver.hpp>
#include <polysolve/nonlinear/descent_strategies/ADAM.hpp>
#include <polysolve/nonlinear/descent_strategies/BFGS.hpp>
#include <polysolve/nonlinear/descent_strategies/LBFGS.hpp>
#include <polysolve/nonlinear/descent_strategies/Newton.hpp>
#include <polysolve/nonlinear/descent_strategies/box_constraints/MMA.hpp>
#include <polysolve/JSONUtils.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <thread>

namespace
{
    using namespace polysolve;
    using namespace polysolve::nonlinear;
    using Vector = Eigen::VectorXd;
    using Matrix = Eigen::MatrixXd;

    spdlog::logger &audit_logger()
    {
        static spdlog::logger logger("audit-regressions");
        return logger;
    }

    class AuditQuadratic : public Problem
    {
    public:
        AuditQuadratic(const Matrix &hessian, const Vector &center)
            : H(hessian), center(center) {}

        double value(const Vector &x) override { return 0.5 * (x - center).dot(H * (x - center)); }
        void gradient(const Vector &x, Vector &grad) override { grad = H * (x - center); }
        void hessian(const Vector &, THessian &hessian) override { hessian = H.sparseView(); }
        void hessian(const Vector &, TMatrix &hessian) override { hessian = H; }

        Matrix H;
        Vector center;
    };

    class AuditLinearConstraint : public Problem
    {
    public:
        AuditLinearConstraint(const Vector &normal, double offset) : normal(normal), offset(offset) {}
        double value(const Vector &x) override { return normal.dot(x) - offset; }
        void gradient(const Vector &, Vector &grad) override { grad = normal; }
        void hessian(const Vector &x, THessian &hessian) override
        {
            hessian.resize(x.size(), x.size());
            hessian.setZero();
        }
        Vector normal;
        double offset;
    };

    class AuditCachedQuadratic : public AuditQuadratic
    {
    public:
        using AuditQuadratic::AuditQuadratic;
        void solution_changed(const Vector &x) override { last_x = x; }
        void line_search_begin(const Vector &, const Vector &) override { ++begins; }
        void line_search_end() override { ++ends; }
        Vector last_x;
        int begins = 0, ends = 0;
    };
}

TEST_CASE("audit-part3-raw-gradient-before-norm", "[audit][solver]")
{
    const bool boxed = GENERATE(false, true);
    const double invalid = GENERATE(std::numeric_limits<double>::infinity(),
                                    -std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN());
    class InvalidGradient : public AuditQuadratic
    {
    public:
        InvalidGradient(double invalid) : AuditQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)), invalid(invalid) {}
        void gradient(const Vector &, Vector &g) override { g = Vector::Constant(1, invalid); }
        double grad_norm(const Vector &, NormType) const override { return 0; }
        double invalid;
    } problem(invalid);
    json params = {{"solver", boxed ? "L-BFGS-B" : "GradientDescent"},
                   {"box_constraints", {{"bounds", {0.0, 1.0}}}}};
    auto solver = boxed ? BoxConstraintSolver::create(params, {}, 1, audit_logger())
                        : Solver::create(params, {}, 1, audit_logger());
    Vector x = Vector::Constant(1, invalid < 0 ? 1 : 0);
    CHECK_THROWS(solver->minimize(problem, x));
    CHECK(solver->status() == Status::NanEncountered);
}

TEST_CASE("audit-mma-constraint-jacobian", "[audit][solver]")
{
    const bool reverse_constraints = GENERATE(false, true);
    AuditQuadratic problem(Matrix::Identity(2, 2), Vector::Constant(2, 2));
    MMA strategy(json::object(), 1, audit_logger());
    strategy.reset(2);
    const Vector x = Vector::Zero(2), grad = Vector::Constant(2, -2);
    const Vector lower = Vector::Constant(2, -1), upper = Vector::Ones(2);
    Vector values(2), jacobian(4), direction;
    for (int i = 0; i < 2; ++i)
    {
        const int coordinate = reverse_constraints ? 1 - i : i;
        const Vector normal = Vector::Unit(2, coordinate);
        const double bound = coordinate == 0 ? 0.2 : 0.3;
        strategy.add_constraint(std::make_shared<AuditLinearConstraint>(normal, bound));
        values(i) = -bound;
        // MMAAux's layout is variable-major: J[variable * m + constraint].
        for (int j = 0; j < 2; ++j)
            jacobian(j * 2 + i) = normal(j);
    }
    REQUIRE(strategy.compute_boxed_update_direction(problem, x, grad, lower, upper, direction));
    MMAAux reference(2, 2);
    Vector expected = x;
    reference.Update(expected.data(), grad.data(), values.data(), jacobian.data(), lower.data(), upper.data());
    CHECK((direction - expected).norm() < 1e-12);
    CHECK(direction(0) <= 0.2);
    CHECK(direction(1) <= 0.3);
}

TEST_CASE("audit-adam-recurrence", "[audit][solver]")
{
    const bool stochastic = GENERATE(false, true);
    const std::string key = stochastic ? "StochasticADAM" : "ADAM";
    json parameters = {{key, {{"alpha", 0.2}, {"beta_1", 0.8}, {"beta_2", 0.9}, {"epsilon", 1e-4}}}};
    if (stochastic)
        parameters[key]["erase_component_probability"] = 0;
    ADAM strategy(parameters, stochastic, 1, audit_logger());
    strategy.reset(3);
    AuditQuadratic problem(Matrix::Identity(3, 3), Vector::Zero(3));
    const Vector x = Vector::Zero(3);
    Vector direction; // A strategy must size its output, also in stochastic mode.
    const Matrix gradients = (Matrix(3, 5) << 1, -2, 3, 0, -1,
                               0, 0, 0, 0, 0,
                               -1e-9, 4e-9, -2e-9, 1e-9, 0).finished();
    double first_moment[3] = {}, second_moment[3] = {};
    for (int step = 0; step < gradients.cols(); ++step)
    {
        REQUIRE(strategy.compute_update_direction(problem, x, gradients.col(step), direction));
        REQUIRE(direction.allFinite());
        for (int j = 0; j < 3; ++j)
        {
            const double g = gradients(j, step);
            first_moment[j] = 0.8 * first_moment[j] + 0.2 * g;
            second_moment[j] = 0.9 * second_moment[j] + 0.1 * g * g;
            const double m = first_moment[j] / (1 - std::pow(0.8, step + 1));
            const double v = second_moment[j] / (1 - std::pow(0.9, step + 1));
            CHECK(direction(j) == Approx(-0.2 * m / (std::sqrt(v) + 1e-4)).margin(1e-14));
        }
    }
    strategy.reset(3);
    REQUIRE(strategy.compute_update_direction(problem, x, gradients.col(0), direction));
    CHECK(direction(0) == Approx(-0.2 / 1.0001));
}

TEST_CASE("audit-saddle-repeated-rhs", "[audit][linear]")
{
    const bool direct_inner_solvers = GENERATE(false, true);
    linear::SaddlePointSolver solver;
    if (direct_inner_solvers)
        solver.set_parameters({{"symmetric_solver_name", "Eigen::SparseLU"}, {"asymmetric_solver_name", "Eigen::SparseLU"}});
    Matrix A(2, 2);
    A << 2, 1, 1, 0;
    const StiffnessMatrix sparse = A.sparseView();
    solver.analyze_pattern(sparse, 1);
    solver.factorize(sparse);
    Vector x = Vector::Zero(2), b = Vector::Ones(2);
    solver.solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);
    b << 2, 3;
    x.setZero();
    solver.solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);
    b.setZero();
    x.setOnes();
    solver.solve(b, x);
    CHECK(x.norm() == 0);
    json info;
    solver.get_info(info);
    CHECK(info["num_iterations"] == 0);
    CHECK(info["final_res_norm"].get<double>() == 0);
}

#ifndef POLYSOLVE_LARGE_INDEX
TEST_CASE("audit-rectangular-least-squares", "[audit][linear]")
{
    auto solver = linear::Solver::create("Eigen::LeastSquaresConjugateGradient", "");
    using ExpectedSolver = linear::EigenIterative<Eigen::LeastSquaresConjugateGradient<StiffnessMatrix, Eigen::LeastSquareDiagonalPreconditioner<double>>>;
    REQUIRE(dynamic_cast<ExpectedSolver *>(solver.get()) != nullptr);
    solver->set_tolerance(1e-12);

    Matrix A(3, 2);
    A << 1, 0, 0, 1, 1, 1;
    Vector b(3);
    b << 1, 2, 4;
    StiffnessMatrix sparse = A.sparseView();
    Vector x = Vector::Zero(A.cols());
    solver->analyze_pattern(sparse, 2);
    solver->factorize(sparse);
    solver->solve(b, x);
    // Inconsistent overdetermined systems satisfy A^T(Ax-b)=0.
    CHECK((A.transpose() * (A * x - b)).norm() < 1e-10);
    CHECK(x(0) == Approx(4.0 / 3));
    CHECK(x(1) == Approx(7.0 / 3));
    CHECK((A * x - b).norm() > 0.1);

    A.resize(2, 3);
    A << 1, 0, 1, 0, 1, 0;
    b.resize(2);
    b << 1, 2;
    sparse = A.sparseView();
    x = Vector::Zero(A.cols());
    solver->analyze_pattern(sparse, 2);
    solver->factorize(sparse);
    solver->solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);
    // Equal column norms make the diagonal preconditioner identity, so a zero
    // initial guess yields the solution orthogonal to null(A).
    const Vector expected = (Vector(3) << 0.5, 2, 0.5).finished();
    CHECK((x - expected).norm() < 1e-10);

    Vector wrong_size = Vector::Zero(2);
    CHECK_THROWS_AS(solver->solve(b, wrong_size), std::invalid_argument);
}
#endif

TEST_CASE("audit-fem-large-slice", "[audit][linear]")
{
    // 65536^2 overflows a 32-bit integer to zero in the old reserve estimate.
    const int n = 65536;
    StiffnessMatrix A(n, n);
    A.setIdentity();
    Vector b = Vector::Ones(n), x = Vector::Zero(n);
    auto solver = linear::Solver::create("Eigen::SimplicialLDLT", "");
    REQUIRE_NOTHROW(linear::dirichlet_solve(*solver, A, b, {}, x, n, "", false, true));
    CHECK((x - Vector::Ones(n)).norm() < 1e-12);
}

TEST_CASE("audit-fem-empty-system", "[audit][linear]")
{
    StiffnessMatrix A(0, 0);
    Vector b(0), x(0);
    auto solver = linear::Solver::create("Eigen::SimplicialLDLT", "");
    Eigen::Vector4d spectrum;
    REQUIRE_NOTHROW(spectrum = linear::dirichlet_solve(*solver, A, b, {}, x, 0, "", false, true));
    CHECK(x.size() == 0);
    CHECK(spectrum.isZero());
}

TEST_CASE("audit-regularized-newton-reset", "[audit][solver]")
{
    AuditQuadratic problem(Matrix::Identity(1, 1), Vector::Ones(1));
    const json parameters = {{"RegularizedNewton", {{"residual_tolerance", 1e-8}, {"reg_weight_min", 0.1}, {"reg_weight_max", 100}, {"reg_weight_inc", 10}}}};
    RegularizedNewton strategy(true, false, parameters, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger(), NormType::EUCLIDEAN);
    Vector x = Vector::Zero(1), grad = Vector::Constant(1, -1), direction = Vector::Zero(1);
    strategy.reset(1);
    REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
    CHECK(direction(0) == Approx(1.0 / 1.1));
    // Same point and gradient, but a different Hessian in the next solve.
    problem.H(0, 0) = 2;
    problem.center(0) = 0.5;
    strategy.reset(1);
    REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
    CHECK(direction(0) == Approx(1.0 / 2.1));
}

TEST_CASE("audit-bfgs-current-secant", "[audit][solver]")
{
    const double curvature = GENERATE(2.0, -2.0);
    AuditQuadratic problem(curvature * Matrix::Identity(1, 1), Vector::Zero(1));
    BFGS strategy(json::object(), {{"solver", "Eigen::LDLT"}}, 1, audit_logger());
    strategy.reset(1);
    Vector x = Vector::Ones(1), grad = Vector::Constant(1, curvature), direction = Vector::Zero(1);
    REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
    x(0) = 0.5;
    problem.gradient(x, grad);
    REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
    // Positive curvature gives B=2 from the current secant. A negative
    // curvature pair must preserve the initial positive approximation B=1.
    const double expected = curvature > 0 ? -0.5 : 1.0;
    CHECK(direction(0) == Approx(expected));
    for (int retry = 0; retry < 3; ++retry)
    {
        REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
        REQUIRE(direction.allFinite());
        CHECK(direction(0) == Approx(expected));
    }
}

TEST_CASE("audit-lbfgs-curvature", "[audit][solver]")
{
    const double curvature = GENERATE(2.0, -2.0);
    AuditQuadratic problem(curvature * Matrix::Identity(1, 1), Vector::Zero(1));
    LBFGS strategy({{"L-BFGS", {{"history_size", 5}}}}, 1, audit_logger());
    strategy.reset(1);
    Vector x = Vector::Ones(1), grad = Vector::Constant(1, curvature), direction = Vector::Zero(1);
    REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
    x(0) = 0.5;
    problem.gradient(x, grad);
    const double expected = curvature > 0 ? -0.5 : 1;
    for (int retry = 0; retry < 4; ++retry)
    {
        REQUIRE(strategy.compute_update_direction(problem, x, grad, direction));
        REQUIRE(direction.allFinite());
        CHECK(direction(0) == Approx(expected));
        CHECK(direction.dot(grad) < 0);
    }
}

TEST_CASE("audit-line-search-shortened-endpoint", "[audit][solver]")
{
    const bool invalid_energy = GENERATE(false, true);
    class EndpointProblem : public AuditCachedQuadratic
    {
    public:
        EndpointProblem(bool invalid_energy)
            : AuditCachedQuadratic(Matrix::Identity(1, 1), Vector::Constant(1, -1)), invalid_energy(invalid_energy) {}
        bool is_step_valid(const Vector &, const Vector &x) override
        {
            return invalid_energy || x(0) < -0.9 || x(0) > -0.1;
        }
        double value(const Vector &x) override
        {
            if (invalid_energy && x(0) > -0.9 && x(0) < -0.1)
                return std::numeric_limits<double>::infinity();
            return AuditCachedQuadratic::value(x);
        }
        double max_step_size(const Vector &, const Vector &) override { return 0.5; }
        bool invalid_energy;
    } problem(invalid_energy);
    auto solver = Solver::create({{"solver", "GradientDescent"}, {"line_search", {{"method", "None"}}}}, {}, 1, audit_logger());
    auto search = solver->line_search();
    search->set_is_final_strategy(true);
    search->reset_times();
    const Vector x = Vector::Zero(1), direction = Vector::Constant(1, -1);
    problem.solution_changed(x);
    const double alpha = search->line_search(x, direction, problem);
    CHECK(std::isnan(alpha));
    CHECK(problem.begins == problem.ends);
    CHECK((problem.last_x - x).norm() == 0);
}

TEST_CASE("audit-line-search-callback-state", "[audit][solver]")
{
    const int mode = GENERATE(0, 1, 2, 3, 4, 5);
    INFO("mode=" << mode);
    class CallbackProblem : public AuditCachedQuadratic
    {
    public:
        CallbackProblem(int mode) : AuditCachedQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)), mode(mode) {}
        double max_step_size(const Vector &, const Vector &) override
        {
            if (mode == 1) return 0;
            if (mode == 2) return std::numeric_limits<double>::quiet_NaN();
            if (mode == 3) throw std::runtime_error("CCD failure");
            return mode == 5 ? 0.5 : 1;
        }
        bool is_step_valid(const Vector &, const Vector &x) override
        {
            return mode != 5 || x(0) < 0.1 || x(0) > 0.9;
        }
        double value(const Vector &x) override
        {
            return mode == 4 ? std::numeric_limits<double>::infinity() : AuditCachedQuadratic::value(x);
        }
        int mode;
    } problem(mode);
    auto solver = Solver::create({{"solver", "GradientDescent"}, {"line_search", {{"method", "None"}}}}, {}, 1, audit_logger());
    auto search = solver->line_search();
    search->set_is_final_strategy(true);
    search->reset_times();
    const Vector x = Vector::Zero(1), direction = Vector::Ones(1);
    problem.solution_changed(x);
    double alpha = std::numeric_limits<double>::quiet_NaN();
    if (mode == 3)
        REQUIRE_THROWS_AS(search->line_search(x, direction, problem), std::runtime_error);
    else
        alpha = search->line_search(x, direction, problem);
    CHECK(problem.begins == (mode == 4 ? 0 : 1));
    CHECK(problem.ends == problem.begins);
    if (mode == 0)
    {
        REQUIRE(alpha == 1);
        CHECK((problem.last_x - (x + alpha * direction)).norm() == 0);
    }
    else
    {
        CHECK(std::isnan(alpha));
        CHECK((problem.last_x - x).norm() == 0);
    }
}

TEST_CASE("audit-final-iterate-at-budget", "[audit][solver]")
{
    const int mode = GENERATE(0, 1, 2, 3);
    class BudgetProblem : public AuditQuadratic
    {
    public:
        BudgetProblem(int mode) : AuditQuadratic((mode == 1 ? 3 : 1) * Matrix::Identity(1, 1), Vector::Ones(1)), custom_stop(mode == 3) {}
        bool stop(const Vector &) override { return custom_stop; }
        bool custom_stop;
    } problem(mode);
    json params = {{"solver", mode == 1 ? "GradientDescent" : "Newton"}, {"max_iterations", 1},
                   {"allow_out_of_iterations", mode != 0}, {"line_search", {{"method", "None"}}}};
    auto solver = Solver::create(params, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    if (mode == 2)
        solver->set_iteration_callback([](const Criteria &) { return true; });
    Vector x = Vector::Zero(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->current_criteria().iterations == 1);
    if (mode == 0)
    {
        CHECK(x(0) == Approx(1));
        CHECK(solver->status() == Status::GradNormTolerance);
        CHECK(solver->current_criteria().gradNorm == 0);
        CHECK(solver->current_criteria().energy == 0);
    }
    else if (mode == 1)
    {
        CHECK(solver->status() == Status::IterationLimit);
        CHECK(solver->current_criteria().gradNorm == Approx(6));
        CHECK(solver->current_criteria().energy == Approx(6));
    }
    else
        CHECK(solver->status() == Status::ObjectiveCustomStop);
}

TEST_CASE("audit-dense-factorization-status", "[audit][linear]")
{
    auto solver = linear::Solver::create("Eigen::LLT", "");
    json info;
    solver->get_info(info);
    CHECK(info["solver_info"] == "NotFactorized");
    Matrix A = -Matrix::Identity(1, 1);
    CHECK_THROWS_AS(solver->factorize_dense(A), std::runtime_error);
    solver->get_info(info);
    CHECK(info["solver_info"] == "NumericalIssue");
    Vector x = Vector::Zero(1), b = Vector::Ones(1);
    CHECK_THROWS_AS(solver->solve(b, x), std::runtime_error);

    A(0, 0) = 2;
    REQUIRE_NOTHROW(solver->factorize_dense(A));
    REQUIRE_NOTHROW(solver->solve(b, x));
    CHECK(x(0) == Approx(0.5));
    solver->get_info(info);
    CHECK(info["solver_info"] == "Success");

    // An indefinite matrix is a valid LDLT input; only reject reported breakdowns.
    solver = linear::Solver::create("Eigen::LDLT", "");
    A(0, 0) = -1;
    REQUIRE_NOTHROW(solver->factorize_dense(A));
    REQUIRE_NOTHROW(solver->solve(b, x));
    CHECK(x(0) == Approx(-1));

    solver = linear::Solver::create("Eigen::FullPivLU", "");
    REQUIRE_NOTHROW(solver->factorize_dense(A));
    REQUIRE_NOTHROW(solver->solve(b, x));
    CHECK(x(0) == Approx(-1));
    solver->get_info(info);
    // Eigen 5 exposes info() here; older Eigen versions do not.
    CHECK((info["solver_info"] == "Success" || info["solver_info"] == "NotAvailable"));
}

TEST_CASE("audit-callback-snapshots", "[audit][solver]")
{
    const bool track_info = GENERATE(false, true);
    const int mode = GENERATE(0, 1, 2);
    class SnapshotProblem : public AuditCachedQuadratic
    {
    public:
        SnapshotProblem(int mode)
            : AuditCachedQuadratic((mode == 0 ? 1.0 : 0.5) * Matrix::Identity(1, 1), Vector::Ones(1)), mode(mode) {}
        void post_step(const PostStepData &data) override
        {
            // post_step may change the objective, so it runs before the energy and gradient at
            // data.x are evaluated: data.grad is the one at the start of the step.
            if (data.iter_num > 0)
            {
                gradient_error = std::max(gradient_error, (data.grad - H * (start_x - center)).norm());
                if (data.solver_info.contains("energy"))
                    energy_error = std::max(energy_error, std::abs(data.solver_info["energy"].get<double>() - value(start_x)));
            }
            start_x = data.x;
            CHECK(data.iter_num == snapshots);
            ++snapshots;
        }
        bool callback(const Criteria &criteria, const Vector &x) override
        {
            ++callbacks;
            callback_error = std::max(callback_error, std::abs(criteria.gradNorm - (H * (x - center)).norm()));
            return mode != 1;
        }
        Vector start_x;
        int mode, snapshots = 0, callbacks = 0;
        double gradient_error = 0, energy_error = 0, callback_error = 0;
    } problem(mode);
    json params = {{"solver", mode == 0 ? "Newton" : "GradientDescent"}, {"line_search", {{"method", "None"}}},
                   {"advanced", {{"track_info", track_info}}}};
    auto solver = Solver::create(params, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    double iteration_callback_error = 0;
    if (mode == 2)
        solver->set_iteration_callback([&](const Criteria &criteria) {
            iteration_callback_error = std::abs(criteria.gradNorm - (problem.H * (problem.last_x - problem.center)).norm());
            return true;
        });
    Vector x = Vector::Zero(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(problem.snapshots == 2);
    CHECK(problem.callbacks == 1);
    CHECK(problem.gradient_error == 0);
    CHECK(problem.energy_error == 0);
    CHECK(problem.callback_error == 0);
    CHECK(iteration_callback_error == 0);
    CHECK(solver->status() == (mode == 0 ? Status::GradNormTolerance : Status::ObjectiveCustomStop));
}

TEST_CASE("audit-mma-feasibility-and-kkt", "[audit][solver]")
{
    const int mode = GENERATE(0, 1, 2, 3, 4);
    INFO("mode=" << mode);
    AuditQuadratic problem(Matrix::Identity(1, 1), Vector::Zero(1));
    json params = {{"solver", "MMA"}, {"line_search", {{"method", "None"}}},
                   {"box_constraints", {{"bounds", {-2.0, 2.0}}, {"max_change", 4.0}}},
                   {"grad_norm_tol", 1e-6}, {"first_grad_norm_tol", 1e-6}, {"rel_grad_norm_tol", 0},
                   {"max_iterations", mode == 4 ? 10 : 200}, {"allow_out_of_iterations", true},
                   {"allow_non_grad_convergence", true}};
    if (mode == 2)
        params["first_grad_norm_tol"] = params["grad_norm_tol"] = 1000;
    if (mode == 3)
    {
        params["first_grad_norm_tol"] = params["grad_norm_tol"] = 0;
        params["x_delta_tol"] = 2;
    }
    auto solver = BoxConstraintSolver::create(params, {}, 1, audit_logger());
    auto &boxed = dynamic_cast<BoxConstraintSolver &>(*solver);
    const double required_x = mode == 4 ? 3.0 : 1.0;
    boxed.add_constraint(std::make_shared<AuditLinearConstraint>(Vector::Constant(1, -1), -required_x));
    Vector x = Vector::Constant(1, mode == 1 ? 1.0 : 0.0);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    if (mode == 4)
    {
        CHECK(solver->status() == Status::IterationLimit);
        CHECK_FALSE(is_converged_status(solver->status()));
    }
    else
    {
        CHECK(is_converged_status(solver->status()));
        CHECK(required_x - x(0) <= 1e-8);
        if (mode <= 1)
        {
            CHECK(solver->status() == Status::GradNormTolerance);
            CHECK(std::abs(x(0) - 1) < 1e-5);
            Vector grad;
            problem.gradient(x, grad);
            CHECK(grad.norm() > 0.9); // The objective gradient is nonzero at the constrained optimum.
            CHECK(boxed.compute_grad_norm(problem, x, grad) < 1e-6);
        }
    }
}

TEST_CASE("audit-box-disabled-move-limit", "[audit][solver]")
{
    const int dimension = GENERATE(1, 2);
    const int mode = GENERATE(0, 1, 2, 3);
    json params = {{"solver", "MMA"}, {"line_search", {{"method", "None"}}},
                   {"box_constraints", {{"bounds", {-2.0, 2.0}}}}};
    Vector expected_change = Vector::Constant(dimension, std::numeric_limits<double>::infinity());
    if (mode == 1 || mode == 2)
    {
        const double change = mode == 1 ? 0 : 0.25;
        params["box_constraints"]["max_change"] = change;
        expected_change.setConstant(change);
    }
    else if (mode == 3)
    {
        std::vector<double> change(dimension, -1);
        if (dimension == 2)
        {
            change[1] = 0.25;
            expected_change(1) = 0.25;
        }
        params["box_constraints"]["max_change"] = change;
    }
    auto solver = BoxConstraintSolver::create(params, {}, 1, audit_logger());
    auto &boxed = dynamic_cast<BoxConstraintSolver &>(*solver);
    const Vector x = Vector::Zero(dimension);
    Vector lower, upper;
    REQUIRE_NOTHROW(lower = boxed.get_lower_bound(x));
    REQUIRE_NOTHROW(upper = boxed.get_upper_bound(x));
    for (int i = 0; i < dimension; ++i)
    {
        CHECK(lower(i) == Approx(std::max(-2.0, -expected_change(i))).margin(1e-14));
        CHECK(upper(i) == Approx(std::min(2.0, expected_change(i))).margin(1e-14));
        CHECK(lower(i) <= upper(i));
    }
}

#ifdef POLYSOLVE_WITH_AMGCL
TEST_CASE("audit-amgcl-nonsymmetric-storage", "[audit][linear]")
{
    const int block_size = GENERATE(1, 2, 3);
    const int n = 2 * block_size;
    Matrix A = Matrix::Zero(n, n);
    A.topLeftCorner(block_size, block_size).diagonal().setConstant(2);
    A.bottomRightCorner(block_size, block_size).diagonal().setConstant(3);
    A.topRightCorner(block_size, block_size).setIdentity();
    const StiffnessMatrix sparse = A.sparseView();
    auto solver = linear::Solver::create("AMGCL", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"AMGCL", {{"solver", {{"type", "bicgstab"}, {"tol", 1e-12}}}, {"precond", {{"class", "dummy"}}}}}});
    solver->analyze_pattern(sparse, n);
    solver->factorize(sparse);
    const Vector b = A * Vector::Ones(n);
    Vector x = Vector::Zero(n);
    solver->solve(b, x);
    CHECK((A * x - b).norm() < 1e-10);
    CHECK((x - Vector::Ones(n)).norm() < 1e-10);
}

TEST_CASE("audit-amgcl-tolerance-setter", "[audit][linear]")
{
    const int block_size = GENERATE(1, 2, 3);
    const bool before_factorization = GENERATE(false, true);
    const int n = 60 * block_size;
    StiffnessMatrix A(n, n);
    for (int i = 0; i < n; ++i)
        A.insert(i, i) = 1 + i / block_size;
    A.makeCompressed();
    auto solver = linear::Solver::create("AMGCL", "");
    solver->set_block_size(block_size);
    solver->set_parameters({{"AMGCL", {{"solver", {{"type", "cg"}, {"tol", 0.5}}}, {"precond", {{"class", "dummy"}}}}}});
    if (before_factorization)
        solver->set_tolerance(1e-12);
    solver->analyze_pattern(A, n);
    solver->factorize(A);
    const Vector b = Vector::Ones(n);
    Vector x = Vector::Zero(n);
    if (!before_factorization)
    {
        solver->solve(b, x);
        CHECK((A * x - b).norm() / b.norm() > 1e-4);
        json before, after;
        solver->get_info(before);
        solver->set_tolerance(1e-12);
        solver->get_info(after);
        CHECK(after["final_res_norm"] == before["final_res_norm"]);
        x.setZero();
    }
    solver->solve(b, x);
    CHECK((A * x - b).norm() / b.norm() < 1e-10);
}
#endif

TEST_CASE("audit-amgcl-schur-defaults", "[audit][linear]")
{
    const bool supplied_velocity = GENERATE(false, true);
    const bool supplied_pressure = GENERATE(false, true);
    json out = {{"precond", {{"class", "amg"}}}, {"solver", {{"tol", 1e-5}}}};
    json input = {{"AMGCL", {{"precond", {{"class", "schur_pressure_correction"}}}}}};
    if (supplied_velocity)
        input["AMGCL"]["precond"]["usolver"] = {{"solver", {{"tol", 0.2}, {"maxiter", 7}}}};
    if (supplied_pressure)
        input["AMGCL"]["precond"]["psolver"] = {{"solver", {{"tol", 0.3}, {"maxiter", 9}}}};
    linear::detail::merge_amgcl_parameters(input, out);
    REQUIRE(out["precond"].contains("usolver"));
    REQUIRE(out["precond"].contains("psolver"));
    CHECK(out["precond"]["usolver"]["solver"]["tol"].get<double>() == Approx(supplied_velocity ? 0.2 : 1e-4));
    CHECK(out["precond"]["psolver"]["solver"]["tol"].get<double>() == Approx(supplied_pressure ? 0.3 : 1e-4));
    CHECK(out["precond"]["usolver"]["solver"]["maxiter"] == (supplied_velocity ? 7 : 100));
    CHECK(out["precond"]["psolver"]["solver"]["maxiter"] == (supplied_pressure ? 9 : 100));
}

#ifdef POLYSOLVE_WITH_HYPRE
TEST_CASE("audit-hypre-preconditioner-cycles", "[audit][linear]")
{
    const int side = 20, n = side * side;
    std::vector<Eigen::Triplet<double>> entries;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
        {
            const int i = y * side + x;
            entries.emplace_back(i, i, 4);
            if (x > 0) entries.emplace_back(i, i - 1, -1);
            if (x + 1 < side) entries.emplace_back(i, i + 1, -1);
            if (y > 0) entries.emplace_back(i, i - side, -1);
            if (y + 1 < side) entries.emplace_back(i, i + side, -1);
        }
    StiffnessMatrix A(n, n);
    A.setFromTriplets(entries.begin(), entries.end());
    const Vector b = Vector::Ones(n);
    double residual[2] = {};
    for (int pass = 0; pass < 2; ++pass)
    {
        auto solver = linear::Solver::create("Hypre", "");
        solver->set_parameters({{"Hypre", {{"max_iter", 1}, {"pre_max_iter", pass == 0 ? 1 : 3}, {"tolerance", 1e-14}}}});
        solver->analyze_pattern(A, n);
        solver->factorize(A);
        Vector x = Vector::Zero(n);
        REQUIRE_NOTHROW(solver->solve(b, x));
        residual[pass] = (A * x - b).norm();
        REQUIRE(std::isfinite(residual[pass]));
    }
    INFO("one cycle=" << residual[0] << ", three cycles=" << residual[1]);
    CHECK(residual[1] < 0.9 * residual[0]);
}
#endif

TEST_CASE("audit-fem-scale-independent-pruning", "[audit][linear]")
{
    const double scale = GENERATE(1.0, 1e-4);
    StiffnessMatrix A(3, 3);
    A.insert(0, 0) = scale;
    A.insert(1, 1) = scale * 1e-16;
    A.insert(2, 2) = 0; // An actually zero column should still be removed.
    A.makeCompressed();
    Vector b(3);
    b << scale, 2 * scale * 1e-16, 0;
    Vector x = Vector::Zero(3);
    auto solver = linear::Solver::create("Eigen::SimplicialLDLT", "");
    REQUIRE_NOTHROW(linear::dirichlet_solve(*solver, A, b, {}, x, 3, "", false, true));
    const Vector expected = (Vector(3) << 1, 2, 0).finished();
    CHECK((x - expected).norm() < 1e-12);
}

TEST_CASE("audit-fem-reduced-block-split", "[audit][linear]")
{
    class SplitSolver : public linear::Solver
    {
    public:
        SplitSolver() : inner(linear::Solver::create("Eigen::SimplicialLDLT", "")) {}
        std::string name() const override { return "SplitCheckingSolver"; }
        void analyze_pattern(const StiffnessMatrix &A, int split) override
        {
            observed_split = split;
            inner->analyze_pattern(A, split);
        }
        void factorize(const StiffnessMatrix &A) override { inner->factorize(A); }
        void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override { inner->solve(b, x); }
        int observed_split = -1;
        std::unique_ptr<linear::Solver> inner;
    } solver;
    StiffnessMatrix A(3, 3);
    A.insert(1, 1) = 2;
    A.insert(2, 2) = 3;
    A.makeCompressed();
    Vector b = (Vector(3) << 0, 2, 3).finished(), x = Vector::Zero(3);
    REQUIRE_NOTHROW(linear::dirichlet_solve(solver, A, b, {}, x, 2, "", false, true));
    CHECK(solver.observed_split == 1);
    CHECK((x - (Vector(3) << 0, 1, 1).finished()).norm() < 1e-12);
}

#ifndef POLYSOLVE_WITH_SPECTRA
TEST_CASE("audit-unavailable-spectrum", "[audit][linear]")
{
    StiffnessMatrix A(5, 5);
    A.setIdentity();
    Vector b = Vector::Ones(5), x = Vector::Zero(5);
    auto solver = linear::Solver::create("Eigen::SimplicialLDLT", "");
    Eigen::Vector4d spectrum;
    REQUIRE_NOTHROW(spectrum = linear::dirichlet_solve(*solver, A, b, {}, x, 5, "", true));
    CHECK((x - Vector::Ones(5)).norm() == 0);
    for (int i = 0; i < spectrum.size(); ++i)
        CHECK(std::isnan(spectrum(i)));
}
#endif

TEST_CASE("audit-fallback-iteration-count", "[audit][solver]")
{
    class IndefiniteProblem : public AuditQuadratic
    {
    public:
        IndefiniteProblem() : AuditQuadratic(-Matrix::Identity(1, 1), Vector::Zero(1)) {}
        void hessian(const Vector &x, THessian &hessian) override
        {
            ++newton_attempts;
            AuditQuadratic::hessian(x, hessian);
        }
        int newton_attempts = 0;
    } problem;
    const json params = {{"solver", "Newton"}, {"Newton", {{"use_psd_projection", false}, {"reg_weight_min", 0}}},
                         {"iterations_per_strategy", 1}, {"max_iterations", 3}, {"allow_out_of_iterations", true},
                         {"line_search", {{"method", "None"}}}};
    auto solver = Solver::create(params, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    Vector x = Vector::Ones(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    // Newton points uphill for this concave quadratic, so each accepted step
    // is gradient descent. A one-step fallback budget retries Newton each time.
    CHECK(problem.newton_attempts == 3);
    CHECK(x(0) == Approx(8));
    CHECK(solver->status() == Status::IterationLimit);
}

TEST_CASE("audit-energy-consecutive-step-count", "[audit][solver]")
{
    const int required_steps = GENERATE(1, 3);
    AuditQuadratic problem(0.5 * Matrix::Identity(1, 1), Vector::Ones(1));
    const json params = {{"solver", "GradientDescent"}, {"line_search", {{"method", "None"}}},
                         {"first_grad_norm_tol", 0}, {"grad_norm_tol", 0}, {"rel_grad_norm_tol", 0},
                         {"advanced", {{"f_delta_tol", 1}, {"f_delta_step_tol", required_steps}}},
                         {"allow_non_grad_convergence", true}};
    auto solver = Solver::create(params, {}, 1, audit_logger());
    for (int solve = 0; solve < 2; ++solve)
    {
        Vector x = Vector::Zero(1);
        REQUIRE_NOTHROW(solver->minimize(problem, x));
        CHECK(solver->status() == Status::FDeltaTolerance);
        CHECK(solver->current_criteria().iterations == required_steps);
        CHECK(solver->current_criteria().fDeltaCount == required_steps);
        CHECK(x(0) == Approx(1 - std::pow(0.5, required_steps)));
    }
}

TEST_CASE("audit-armijo-uphill-direction", "[audit][solver]")
{
    const std::string method = GENERATE("Armijo", "RobustArmijo");
    AuditCachedQuadratic problem(Matrix::Identity(1, 1), Vector::Zero(1));
    auto solver = Solver::create({{"solver", "ADAM"}, {"line_search", {{"method", method}}}},
                                 {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    auto search = solver->line_search();
    search->set_is_final_strategy(true);
    search->reset_times();
    const Vector x = Vector::Ones(1), uphill = Vector::Ones(1);
    problem.solution_changed(x);
    CHECK(std::isnan(search->line_search(x, uphill, problem)));
    CHECK(problem.begins == 1);
    CHECK(problem.ends == 1);
    CHECK((problem.last_x - x).norm() == 0);
}

TEST_CASE("audit-prefactorized-dirichlet-original-matrix", "[audit][linear]")
{
    Matrix dense(2, 2);
    dense << 2, 1, 1, 3;
    const StiffnessMatrix original = dense.sparseView();
    StiffnessMatrix factored = original;
    auto solver = linear::Solver::create("Eigen::SparseLU", "");
    REQUIRE_NOTHROW(linear::prefactorize(*solver, factored, {0}, 2));
    for (int load = 1; load <= 2; ++load)
    {
        Vector b = (Vector(2) << 2 * load, 5 * load).finished(), x = Vector::Zero(2);
        REQUIRE_NOTHROW(linear::dirichlet_solve_prefactorized(*solver, original, b, {0}, x));
        CHECK(x(0) == Approx(2 * load));
        CHECK(x(1) == Approx(load));
        CHECK(std::abs((original * x)(1) - 5 * load) < 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Regressions found while reviewing #142
// ---------------------------------------------------------------------------

TEST_CASE("audit-post-step-changes-objective", "[audit][solver]")
{
    // As an adaptive barrier stiffness: the objective changes in post_step.
    class StiffeningProblem : public AuditQuadratic
    {
    public:
        StiffeningProblem() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)) {}
        double value(const Vector &x) override { return 0.5 * kappa * std::pow(x(0) - 1, 2) + 0.5 * x(0) * x(0); }
        void gradient(const Vector &x, Vector &grad) override { grad = Vector::Constant(1, kappa * (x(0) - 1) + x(0)); }
        void hessian(const Vector &, THessian &hessian) override { hessian = Matrix::Constant(1, 1, kappa + 1).sparseView(); }
        void post_step(const PostStepData &data) override
        {
            if (data.iter_num == 1)
                kappa = 2;
        }
        double kappa = 1;
    } problem;
    auto solver = Solver::create({{"solver", "Newton"}}, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    Vector x = Vector::Zero(1), grad;
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    REQUIRE(problem.kappa == 2);
    problem.gradient(x, grad);
    CHECK(grad.norm() < 1e-9);
    CHECK(x(0) == Approx(2.0 / 3));
}

TEST_CASE("audit-line-search-does-not-repeat-work", "[audit][solver]")
{
    const std::string method = GENERATE("RobustArmijo", "Backtracking", "None");
    class CountingProblem : public AuditCachedQuadratic
    {
    public:
        CountingProblem() : AuditCachedQuadratic(Matrix::Identity(2, 2), Vector::Ones(2)) {}
        void solution_changed(const Vector &x) override { ++changes; AuditCachedQuadratic::solution_changed(x); }
        int changes = 0;
    } problem;
    auto solver = Solver::create({{"solver", "GradientDescent"}, {"line_search", {{"method", method}}}}, {}, 1, audit_logger());
    const Vector x = Vector::Zero(2), direction = Vector::Ones(2);
    REQUIRE(solver->line_search()->line_search(x, direction, problem) == 1);
    CHECK(problem.changes == 1);
    CHECK((problem.last_x - direction).norm() == 0);
}

TEST_CASE("audit-armijo-residual-problem", "[audit][solver]")
{
    // r(x) = -(x - c): the Newton direction has a positive product with r.
    class ResidualProblem : public AuditQuadratic
    {
    public:
        ResidualProblem() : AuditQuadratic(-Matrix::Identity(2, 2), (Vector(2) << 1, -2).finished()) {}
        bool is_residual() const override { return true; }
        double value(const Vector &x) override { return 0.5 * (H * (x - center)).squaredNorm(); }
    } problem;
    const std::string method = GENERATE("Armijo", "RobustArmijo");
    auto solver = Solver::create({{"solver", "Newton"}, {"line_search", {{"method", method}}}}, {{"solver", "Eigen::SimplicialLDLT"}}, 1, audit_logger());
    Vector x = Vector::Zero(2);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK((x - problem.center).norm() < 1e-9);
}

TEST_CASE("audit-mma-default-tolerances", "[audit][solver]")
{
    const int n = GENERATE(2, 500);
    const bool nan_gradient = GENERATE(false, true);
    const double constraint_scale = GENERATE(1.0, 1e6);
    class Objective : public AuditQuadratic
    {
    public:
        Objective(int n, bool nan_gradient) : AuditQuadratic(Matrix::Identity(n, n), Vector::Constant(n, 5)), nan_gradient(nan_gradient) {}
        void gradient(const Vector &x, Vector &grad) override
        {
            AuditQuadratic::gradient(x, grad);
            if (nan_gradient)
                grad(0) = std::numeric_limits<double>::quiet_NaN();
        }
        bool nan_gradient;
    } problem(n, nan_gradient);
    auto solver = BoxConstraintSolver::create({{"solver", "MMA"}, {"line_search", {{"method", "None"}}}, {"box_constraints", {{"bounds", {-2.0, 2.0}}, {"max_change", 4.0}}}}, {}, 1, audit_logger());
    // mean(x) <= 3 is never active in the box.
    dynamic_cast<BoxConstraintSolver &>(*solver).add_constraint(std::make_shared<AuditLinearConstraint>(Vector::Constant(n, constraint_scale / n), 3 * constraint_scale));
    Vector x = Vector::Zero(n);
    if (nan_gradient)
    {
        CHECK_THROWS(solver->minimize(problem, x));
        CHECK(solver->status() == Status::NanEncountered);
        return;
    }
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->status() == Status::GradNormTolerance);
    CHECK((x - Vector::Constant(n, 2)).norm() < 1e-9);
}

TEST_CASE("audit-mma-nonfinite-gradient-at-bound", "[audit][solver]")
{
    const int invalid_kind = GENERATE(0, 1, 2);
    const double invalid_gradient = invalid_kind == 0 ? std::numeric_limits<double>::quiet_NaN()
                                   : invalid_kind == 1 ? std::numeric_limits<double>::infinity()
                                                       : -std::numeric_limits<double>::infinity();
    class InvalidGradientProblem : public AuditQuadratic
    {
    public:
        explicit InvalidGradientProblem(double component)
            : AuditQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)), component(component) {}
        void gradient(const Vector &, Vector &grad) override { grad = Vector::Constant(1, component); }
        double component;
    } problem(invalid_gradient);
    auto solver = BoxConstraintSolver::create({{"solver", "MMA"}, {"line_search", {{"method", "None"}}},
                                              {"box_constraints", {{"bounds", {-2.0, 2.0}}}}},
                                             {}, 1, audit_logger());
    Vector x = Vector::Constant(1, invalid_kind == 2 ? 2.0 : -2.0);
    // Projection can clip +/- infinity to the current bound, producing a
    // false zero KKT residual. An invalid derivative cannot certify stationarity.
    Vector gradient;
    problem.gradient(x, gradient);
    CHECK(std::isnan(dynamic_cast<BoxConstraintSolver &>(*solver).compute_grad_norm(problem, x, gradient)));
    CHECK_THROWS(solver->minimize(problem, x));
    CHECK(solver->status() == Status::NanEncountered);
}

TEST_CASE("audit-lbfgs-nonconvex-valley", "[audit][solver]")
{
    class Rosenbrock : public AuditQuadratic
    {
    public:
        Rosenbrock() : AuditQuadratic(Matrix::Identity(2, 2), Vector::Ones(2)) {}
        double value(const Vector &x) override { return 100 * std::pow(x(1) - x(0) * x(0), 2) + std::pow(1 - x(0), 2); }
        void gradient(const Vector &x, Vector &grad) override
        {
            const double a = x(1) - x(0) * x(0);
            grad = (Vector(2) << -400 * x(0) * a - 2 * (1 - x(0)), 200 * a).finished();
        }
    } problem;
    auto solver = Solver::create({{"solver", "L-BFGS"}, {"max_iterations", 100}}, {}, 1, audit_logger());
    Vector x = (Vector(2) << -1.2, 1).finished();
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK((x - problem.center).norm() < 1e-6);
}

#ifndef POLYSOLVE_LARGE_INDEX
TEST_CASE("audit-least-squares-json-default-preconditioner", "[audit][linear]")
{
    auto solver = linear::Solver::create(json{{"solver", "Eigen::LeastSquaresConjugateGradient"}}, audit_logger());
    const Matrix A = (Vector(2) << 1, -1).finished().asDiagonal();
    const StiffnessMatrix sparse = A.sparseView();
    const Vector b = (Vector(2) << 1, -1).finished();
    Vector x = Vector::Zero(2);
    solver->analyze_pattern(sparse, 2);
    solver->factorize(sparse);
    solver->solve(b, x);
    CHECK((x - Vector::Ones(2)).norm() < 1e-9);
}
#endif

TEST_CASE("audit-saddle-small-rhs", "[audit][linear]")
{
    linear::SaddlePointSolver solver;
    solver.set_parameters({{"symmetric_solver_name", "Eigen::SparseLU"}, {"asymmetric_solver_name", "Eigen::SparseLU"}});
    Matrix A(2, 2);
    A << 2, 1, 1, 0;
    const StiffnessMatrix sparse = A.sparseView();
    solver.analyze_pattern(sparse, 1);
    solver.factorize(sparse);
    const Vector b = 1e-9 * Vector::Ones(2);
    Vector x = Vector::Zero(2);
    solver.solve(b, x);
    CHECK((A * x - b).norm() < 1e-10 * b.norm());
}

TEST_CASE("audit-mma-frozen-variable-and-constraint-cost", "[audit][solver]")
{
    class CountingConstraint : public AuditLinearConstraint
    {
    public:
        using AuditLinearConstraint::AuditLinearConstraint;
        void solution_changed(const Vector &) override { ++changes; }
        int changes = 0;
    };
    AuditQuadratic problem(Matrix::Identity(2, 2), Vector::Constant(2, 5));
    auto constraint = std::make_shared<CountingConstraint>(Vector::Constant(2, 1), 1.5);
    auto solver = BoxConstraintSolver::create({{"solver", "MMA"}, {"line_search", {{"method", "None"}}}, {"grad_norm_tol", 1e-6}, {"box_constraints", {{"bounds", {-2.0, 2.0}}, {"max_change", {0.0, 4.0}}}}}, {}, 1, audit_logger());
    dynamic_cast<BoxConstraintSolver &>(*solver).add_constraint(constraint);
    Vector x = Vector::Zero(2);
    // The first variable cannot move, so it is not stationary: run out of iterations at the constrained optimum.
    CHECK_THROWS(solver->minimize(problem, x));
    CHECK(solver->status() == Status::IterationLimit);
    CHECK(x(0) == 0);
    CHECK(x(1) == Approx(1.5).margin(1e-5));
    CHECK(constraint->changes == solver->current_criteria().iterations + 1); // one per iterate
}

#if defined(POLYSOLVE_WITH_HYPRE) || defined(POLYSOLVE_WITH_CPU_HYBRID) || defined(POLYSOLVE_WITH_AMGCL)
namespace
{
    StiffnessMatrix audit_laplacian(const int n)
    {
        std::vector<Eigen::Triplet<double>> t;
        for (int i = 0; i < n; ++i)
        {
            t.emplace_back(i, i, 3);
            if (i > 0)
            {
                t.emplace_back(i, i - 1, -1);
                t.emplace_back(i - 1, i, -1);
            }
        }
        StiffnessMatrix A(n, n);
        A.setFromTriplets(t.begin(), t.end());
        return A;
    }

    Eigen::VectorXd audit_solve(linear::Solver &solver, const StiffnessMatrix &A, const Eigen::VectorXd &b)
    {
        Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
        solver.analyze_pattern(A, A.rows());
        solver.factorize(A);
        solver.solve(b, x);
        return x;
    }
} // namespace
#endif

#ifdef POLYSOLVE_WITH_CPU_HYBRID
TEST_CASE("audit-cpu-hybrid-small-systems", "[audit][linear]")
{
    // Fewer rows than p * (p - 2), with p ranks, used to abort the process.
    auto solver = linear::Solver::create("CPUHybrid", "");
    for (const int n : {0, 1, 2, 3, 4, 5, 8, 12, 17, 24, 40, 100, 224})
    {
        const StiffnessMatrix A = audit_laplacian(n);
        const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
        INFO("n=" << n);
        CHECK((A * audit_solve(*solver, A, b) - b).norm() <= 1e-8 * b.norm());
    }
}

TEST_CASE("audit-cpu-hybrid-uncompressed-and-nan", "[audit][linear]")
{
    const int n = 600;
    StiffnessMatrix A = audit_laplacian(n);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto solver = linear::Solver::create("CPUHybrid", "");
    A.reserve(Eigen::VectorXi::Constant(n, 8)); // leaves gaps in the arrays
    REQUIRE_FALSE(A.isCompressed());
    CHECK((A * audit_solve(*solver, A, b) - b).norm() <= 1e-8 * b.norm());

    A.coeffRef(7, 7) = std::numeric_limits<double>::quiet_NaN();
    audit_solve(*solver, A, b);
    json info;
    solver->get_info(info);
    CHECK(info["num_iterations"].get<int>() < 10); // not max_iter
}
#endif

#ifdef POLYSOLVE_WITH_HYPRE
TEST_CASE("audit-hypre-reports-true-residual", "[audit][linear]")
{
    const int n = 300;
    StiffnessMatrix A = audit_laplacian(n);
    Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    auto solver = linear::Solver::create("Hypre", "");
    json info;
    const Eigen::VectorXd x = audit_solve(*solver, A, b);
    solver->get_info(info);
    CHECK(info["final_res_norm"].get<double>() == Approx((A * x - b).norm() / b.norm()).margin(1e-14));

    b(3) = std::numeric_limits<double>::quiet_NaN();
    audit_solve(*solver, A, b);
    solver->get_info(info);
    CHECK(!(info["final_res_norm"].get<double>() < 1)); // it was 0
}

TEST_CASE("audit-hypre-two-threads", "[audit][linear]")
{
    // One thread starts and stops the ranks while the other one solves alone.
    const StiffnessMatrix A = audit_laplacian(200);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(200, 1, 2);
    std::atomic<int> failures = 0;
    const auto work = [&] {
        for (int i = 0; i < 40; ++i)
        {
            auto solver = linear::Solver::create("Hypre", "");
            if (!((A * audit_solve(*solver, A, b) - b).norm() <= 1e-8 * b.norm()))
                ++failures;
        }
    };
    std::thread other(work);
    work();
    other.join();
    CHECK(failures == 0);
}
#endif

TEST_CASE("audit-json-ragged-matrix", "[audit][json]")
{
    const json ragged = json::parse("[[1, 2], [3, 4, 5]]");
    CHECK_THROWS(ragged.get<Eigen::MatrixXd>());
}

namespace
{
    // 2D Laplacian, plus shift on the diagonal
    StiffnessMatrix audit_grid(const int side, const double shift = 0.1)
    {
        std::vector<Eigen::Triplet<double>> t;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
            {
                const int k = y * side + x;
                t.emplace_back(k, k, 4 + shift);
                for (const int l : {x > 0 ? k - 1 : -1, y > 0 ? k - side : -1})
                    if (l >= 0)
                    {
                        t.emplace_back(k, l, -1);
                        t.emplace_back(l, k, -1);
                    }
            }
        StiffnessMatrix A(side * side, side * side);
        A.setFromTriplets(t.begin(), t.end());
        return A;
    }
} // namespace

TEST_CASE("audit-uncompressed-and-temporary-matrices", "[audit][linear]")
{
    // Inserting an entry leaves gaps in the arrays, which some libraries read directly. Others keep
    // a pointer to the matrix until the solve, when the caller may have destroyed it.
    StiffnessMatrix A = audit_grid(20);
    A.coeffRef(3, 300) = -0.5;
    A.coeffRef(300, 3) = -0.5;
    REQUIRE_FALSE(A.isCompressed());
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(A.rows(), 1, 2);
    for (const std::string &name : linear::Solver::available_solvers())
    {
        // cuDSS, MAS, ... have their own tests
        if (name.rfind("Eigen::", 0) != 0 && name != "Pardiso" && name != "AMGCL" && name != "Hypre" && name != "CPUHybrid")
            continue;
        auto solver = linear::Solver::create(name, "");
        if (solver->is_dense())
            continue;
        INFO(name);
        Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
        {
            auto temporary = std::make_unique<StiffnessMatrix>(A);
            solver->analyze_pattern(*temporary, A.rows());
            solver->factorize(*temporary);
            for (Eigen::Index i = 0; i < temporary->data().size(); ++i)
                temporary->valuePtr()[i] = std::numeric_limits<double>::quiet_NaN();
        }
        solver->solve(b, x);
        CHECK((A * x - b).norm() < 1e-6 * b.norm());
    }
}

TEST_CASE("audit-failed-preconditioner-throws", "[audit][linear]")
{
#ifndef POLYSOLVE_LARGE_INDEX
    StiffnessMatrix A = audit_grid(5);
    A.prune([](const Eigen::Index row, const Eigen::Index, const double) { return row != 7; }); // an empty row
    auto solver = linear::Solver::create("Eigen::GMRES", "Eigen::IncompleteLUT");
    solver->analyze_pattern(A, A.rows());
    CHECK_THROWS(solver->factorize(A)); // the solution was NaN
#endif
}

TEST_CASE("audit-minres-indefinite", "[audit][linear]")
{
#ifndef POLYSOLVE_LARGE_INDEX
    StiffnessMatrix A = audit_grid(12);
    for (int i = 0; i < A.rows(); i += 5)
        A.coeffRef(i, i) = -5;
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(A.rows(), 1, 2);
    auto solver = linear::Solver::create({{"solver", "Eigen::MINRES"}}, audit_logger());
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
    solver->analyze_pattern(A, A.rows());
    solver->factorize(A);
    solver->solve(b, x);
    CHECK((A * x - b).norm() < 1e-6 * b.norm());
#endif
}

TEST_CASE("audit-fem-empty-and-spectrum", "[audit][linear]")
{
    auto solver = linear::Solver::create("Eigen::SparseLU", "");
    {
        StiffnessMatrix empty(0, 0);
        Eigen::VectorXd f(0), u(0);
        linear::prefactorize(*solver, empty, {}, 0);
        linear::dirichlet_solve_prefactorized(*solver, empty, f, {}, u);
        CHECK(u.size() == 0);
    }
    for (const int n : {2, 30})
    {
        StiffnessMatrix A(n, n);
        for (int i = 0; i < n; ++i)
            A.insert(i, i) = i + 2;
        A.makeCompressed();
        Eigen::VectorXd f = Eigen::VectorXd::Ones(n), u;
        // too small for a spectrum: it threw, after the solve
        const Eigen::Vector4d spectrum = linear::dirichlet_solve(*solver, A, f, {}, u, n, "", true);
        CHECK((A * u - Eigen::VectorXd::Ones(n)).norm() < 1e-12);
#ifdef POLYSOLVE_WITH_SPECTRA
        if (n == 30)
            CHECK((spectrum - Eigen::Vector4d(2, 3, 30, 31)).norm() < 1e-6);
#endif
    }
}

#ifdef POLYSOLVE_WITH_AMGCL
TEST_CASE("audit-amgcl-block-size-after-parameters", "[audit][linear]")
{
    auto solver = linear::Solver::create({{"solver", "AMGCL"}, {"AMGCL", {{"solver", {{"maxiter", 2}}}}}}, audit_logger());
    const int block = GENERATE(1, 2, 3);
    solver->set_block_size(block);
    const StiffnessMatrix A = audit_grid(30, 0.001);
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(A.rows(), 1, 2);
    audit_solve(*solver, A, b);
    json info;
    solver->get_info(info);
    CHECK(info["num_iterations"].get<int>() <= 2);
}
#endif

TEST_CASE("audit-line-search-endpoint-cached-state", "[audit][solver]")
{
    // The energy only depends on what solution_changed computed, as in problems that cache their state.
    // The no-search method must still synchronize and validate its shortened endpoint.
    class CachedStateProblem : public AuditQuadratic
    {
    public:
        CachedStateProblem() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)) {}
        void solution_changed(const Vector &x) override { state = x(0); }
        double value(const Vector &) override
        {
            return state > 0.4 && state < 0.6 ? std::numeric_limits<double>::infinity() : 0.5 * state * state;
        }
        double max_step_size(const Vector &, const Vector &) override { return 0.5; }
        double state = 0;
    } problem;
    auto solver = Solver::create({{"solver", "GradientDescent"}}, {}, 1, audit_logger());
    auto search = solver->line_search();
    search->set_is_final_strategy(true);
    search->reset_times();
    CHECK(std::isnan(search->line_search(Vector::Zero(1), Vector::Ones(1), problem)));
    CHECK(problem.state == 0);
}

TEST_CASE("audit-fem-no-primal-unknowns-left", "[audit][linear]")
{
    // Every unknown of the first block is a zero column, so the reduced system has a first block of size 0.
    for (const std::string name : {"AMGCL", "Hypre", "CPUHybrid", "Eigen::SimplicialLDLT"})
    {
        const auto names = linear::Solver::available_solvers();
        if (std::find(names.begin(), names.end(), name) == names.end())
            continue;
        INFO(name);
        StiffnessMatrix A(2, 2);
        A.insert(1, 1) = 2;
        A.makeCompressed();
        Eigen::VectorXd b = Eigen::Vector2d(0, 2), x = Eigen::VectorXd::Zero(2);
        auto solver = linear::Solver::create(name, "");
        REQUIRE_NOTHROW(linear::dirichlet_solve(*solver, A, b, {}, x, 1, "", false, true));
        CHECK((x - Eigen::Vector2d(0, 1)).norm() < 1e-8);
    }
}

TEST_CASE("audit-linear-validation-is-optional", "[audit][solver]")
{
    const json linear_params = {{"solver", "Eigen::SimplicialLDLT"}, {"unknown", 1}};
    const auto create = [&](const bool strict) {
        return Solver::create({{"solver", "Newton"}}, linear_params, 1, audit_logger(), strict);
    };
    CHECK_THROWS(create(true));
    CHECK_NOTHROW(create(false)); // the flag did not reach the linear solver
}

TEST_CASE("audit-saddle-point-from-json", "[audit][linear]")
{
    const int n = 36, m = 9;
    StiffnessMatrix A(n + m, n + m);
    {
        std::vector<Eigen::Triplet<double>> t;
        const StiffnessMatrix laplacian = audit_grid(6);
        for (int k = 0; k < n; ++k)
            for (StiffnessMatrix::InnerIterator it(laplacian, k); it; ++it)
                t.emplace_back(it.row(), it.col(), it.value());
        for (int k = 0; k < m; ++k)
        {
            t.emplace_back(n + k, 4 * k, 1);
            t.emplace_back(4 * k, n + k, 1);
        }
        A.setFromTriplets(t.begin(), t.end());
    }
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n + m, 1, 2) * 1e3;
    const auto solve = [&](const json &parameters, const int first_block, Eigen::VectorXd &x) {
        auto solver = linear::Solver::create({{"solver", "SaddlePointSolver"}, {"SaddlePointSolver", parameters}}, audit_logger());
        solver->analyze_pattern(A, first_block);
        solver->factorize(A);
        x.setZero(b.size());
        solver->solve(b, x);
        json info;
        solver->get_info(info);
        return info;
    };
    Eigen::VectorXd x;
    const json info = solve(json::object(), n, x);
    CHECK((A * x - b).norm() < 1e-8);
    CHECK(info["final_res_norm"].get<double>() == Approx((A * x - b).norm() / b.norm()).margin(1e-14));
    CHECK(solve({{"max_iter", 1}}, n, x)["num_iterations"] == 1);
    CHECK_THROWS_AS(solve(json::object(), 0, x), std::invalid_argument);
}

#if defined(POLYSOLVE_WITH_HYPRE) || defined(POLYSOLVE_WITH_CPU_HYBRID)
TEST_CASE("audit-amg-block-mapping-and-theta", "[audit][linear]")
{
    // Anisotropic: which neighbors are strong depends on theta
    const int side = 24, n = side * side;
    StiffnessMatrix A = audit_grid(side);
    for (int k = 0; k < A.outerSize(); ++k)
        for (StiffnessMatrix::InnerIterator it(A, k); it; ++it)
            if (std::abs(it.row() - it.col()) == side)
                it.valueRef() = -0.35;
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 1, 2);
    for (const std::string name : {"Hypre", "CPUHybrid"})
    {
        const auto names = linear::Solver::available_solvers();
        if (std::find(names.begin(), names.end(), name) == names.end())
            continue;
        INFO(name);
        const auto solve = [&](const double theta) {
            auto solver = linear::Solver::create({{"solver", name}, {name, {{"theta", theta}}}}, audit_logger());
            const Eigen::VectorXd x = audit_solve(*solver, A, b);
            CHECK((A * x - b).norm() < 1e-6 * b.norm());
            json info;
            solver->get_info(info);
            CHECK(info["final_res_norm"].get<double>() == Approx((A * x - b).norm() / b.norm()).margin(1e-13));
            return x;
        };
        CHECK((solve(0.25) - solve(0.95)).norm() > 0); // it was ignored

        auto solver = linear::Solver::create(name, "");
        solver->set_block_size(2);
        Eigen::VectorXi mapping(n - 1);
        for (int i = 0; i < n - 1; ++i)
            mapping[i] = i % 2;
        solver->set_block_mapping(mapping); // too short: it was read past its end
        CHECK_THROWS_AS(audit_solve(*solver, A, b), std::invalid_argument);
        mapping.conservativeResize(n);
        mapping[n - 1] = 2; // not a function
        solver->set_block_mapping(mapping);
        CHECK_THROWS_AS(audit_solve(*solver, A, b), std::invalid_argument);
        mapping[n - 1] = 1;
        solver->set_block_mapping(mapping);
        CHECK((A * audit_solve(*solver, A, b) - b).norm() < 1e-6 * b.norm());
    }
}
#endif

#ifdef POLYSOLVE_WITH_CPU_HYBRID
TEST_CASE("audit-cpu-hybrid-parameter-types", "[audit][linear]")
{
    auto solver = linear::Solver::create("CPUHybrid", "");
    CHECK_THROWS_AS(solver->set_parameters({{"CPUHybrid", {{"max_iter", "ten"}}}}), std::invalid_argument); // it aborted
    const StiffnessMatrix A = audit_laplacian(50);
    const Eigen::VectorXd b = Eigen::VectorXd::Ones(50);
    CHECK((A * audit_solve(*solver, A, b) - b).norm() < 1e-6);
}
#endif

TEST_CASE("audit-part3-box-step-feasibility", "[audit][solver]")
{
    const std::string method = GENERATE("L-BFGS-B", "MMA");
    const double initial_alpha = GENERATE(0.5, 1.0, 2.0);
    const double move = GENERATE(-1.0, 0.1);
    const bool filtered = GENERATE(false, true);
    class BoundedEnergy : public AuditQuadratic
    {
    public:
        BoundedEnergy() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Constant(1, 2)) {}
        double value(const Vector &x) override
        {
            REQUIRE(x(0) >= lower);
            REQUIRE(x(0) <= upper);
            return AuditQuadratic::value(x);
        }
        double lower = 0, upper = 1;
    } problem;
    if (move >= 0) { problem.lower = 0.4; problem.upper = 0.6; }
    auto solver = BoxConstraintSolver::create(
        {{"solver", method}, {"max_iterations", 1}, {"allow_out_of_iterations", true},
         {"box_constraints", {{"bounds", {0.0, 1.0}}, {"max_change", move}}},
         {"line_search", {{"method", "None"}, {"default_init_step_size", initial_alpha}}}},
        {}, 1, audit_logger());
    if (filtered)
        solver->set_direction_filter([](const Vector &, Vector &d) { d *= 4; });
    Vector x = Vector::Constant(1, 0.5);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(x(0) > 0.5);
    CHECK(x(0) <= problem.upper);
}

TEST_CASE("audit-part3-saddle-singular-approximate-schur", "[audit][linear]")
{
    const bool direct = GENERATE(false, true);
    linear::SaddlePointSolver solver;
    if (direct)
        solver.set_parameters({{"symmetric_solver_name", "Eigen::SparseLU"}, {"asymmetric_solver_name", "Eigen::SparseLU"}});
    Matrix A(3, 3);
    A << 1, 0.5, 1, 0.5, 1, 0, 1, 0, 1;
    REQUIRE(std::abs(A.determinant()) > 0.1);
    REQUIRE(A.topLeftCorner(2, 2).llt().info() == Eigen::Success);
    StiffnessMatrix sparse = A.sparseView();
    solver.analyze_pattern(sparse, 2);
    Vector b = Vector::Ones(3), x = Vector::Zero(3);
    CHECK_THROWS([&] { solver.factorize(sparse); solver.solve(b, x); }());
    // Failure must not poison subsequent valid factorizations and solves.
    A(2, 2) = 0;
    sparse = A.sparseView();
    solver.analyze_pattern(sparse, 2);
    solver.factorize(sparse);
    REQUIRE_NOTHROW(solver.solve(b, x));
    CHECK((A * x - b).norm() < 1e-8);
}

TEST_CASE("audit-part3-general-constraint-support", "[audit][solver]")
{
    for (const std::string method : {"L-BFGS-B", "MMA"})
    {
        INFO(method);
        auto solver = BoxConstraintSolver::create(
            {{"solver", method}, {"line_search", {{"method", "None"}}},
             {"box_constraints", {{"bounds", {0.0, 2.0}}}}}, {}, 1, audit_logger());
        auto &boxed = dynamic_cast<BoxConstraintSolver &>(*solver);
        auto constraint = std::make_shared<AuditLinearConstraint>(Vector::Ones(1), 0.2);
        if (method == "MMA")
            CHECK_NOTHROW(boxed.add_constraint(constraint));
        else
            CHECK_THROWS_AS(boxed.add_constraint(constraint), std::invalid_argument);
        CHECK_THROWS_AS(boxed.add_constraint(nullptr), std::invalid_argument);
    }
}

TEST_CASE("audit-part3-stationary-line-search-contract", "[audit][solver]")
{
    const std::string method = GENERATE("Armijo", "Backtracking", "RobustArmijo", "ResidualBacktracking", "None");
    AuditCachedQuadratic problem(Matrix::Identity(1, 1), Vector::Zero(1));
    auto solver = Solver::create({{"solver", "GradientDescent"}, {"line_search", {{"method", method}}}}, {}, 1, audit_logger());
    Vector x = Vector::Zero(1), direction = Vector::Ones(1);
    problem.solution_changed(x);
    const double alpha = solver->line_search()->line_search(x, direction, problem);
    if (method == "None")
    {
        CHECK(alpha == 1);
        CHECK(problem.last_x == direction);
    }
    else
    {
        CHECK(std::isnan(alpha));
        CHECK(problem.last_x == x);
    }
    CHECK(problem.begins == 1);
    CHECK(problem.ends == 1);
}

TEST_CASE("audit-part3-stationary-adam-momentum", "[audit][solver]")
{
    class StationaryMomentum : public AuditQuadratic
    {
    public:
        StationaryMomentum() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Zero(1)) {}
        void post_step(const PostStepData &data) override
        {
            if (data.iter_num > 0)
                CHECK(value(data.x) < 1e-24);
        }
    } problem;
    auto solver = Solver::create(
        {{"solver", "ADAM"}, {"ADAM", {{"alpha", 1 + 1e-8}}},
         {"first_grad_norm_tol", 0}, {"grad_norm_tol", 0}, {"x_delta_tol", 0},
         {"max_iterations", 2}, {"allow_out_of_iterations", true},
         {"line_search", {{"method", "Armijo"}}}}, {}, 1, audit_logger());
    Vector x = Vector::Ones(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(std::abs(x(0)) < 1e-12);
}

TEST_CASE("audit-part3-norm-selection-and-overrides", "[audit][solver]")
{
    const NormType norm = GENERATE(NormType::EUCLIDEAN, NormType::L2, NormType::Linf);
    AuditQuadratic problem(Matrix::Identity(2, 2), Vector::Zero(2));
    const Vector g = Vector::Constant(2, 0.8);
    const double expected = norm == NormType::Linf ? 0.8 : std::sqrt(1.28);
    CHECK(problem.grad_norm(g, norm) == Approx(expected));
    CHECK(problem.step_norm(g, norm) == Approx(expected));
    CHECK(problem.grad_norm(Vector(), norm) == 0);
    CHECK(problem.step_norm(Vector(), norm) == 0);
    for (const std::string method : {"L-BFGS-B", "MMA"})
    {
        const std::string norm_name = norm == NormType::Linf ? "Linf" : norm == NormType::L2 ? "L2" : "Euclidean";
        auto solver = BoxConstraintSolver::create(
            {{"solver", method}, {"norm_type", norm_name}, {"line_search", {{"method", "None"}}},
             {"box_constraints", {{"bounds", {-2.0, 2.0}}}}}, {}, 1, audit_logger());
        CHECK(solver->compute_grad_norm(problem, Vector::Zero(2), g) == Approx(expected));
        class Weighted : public AuditQuadratic
        {
        public:
            Weighted() : AuditQuadratic(Matrix::Identity(2, 2), Vector::Zero(2)) {}
            double grad_norm(const Vector &g, NormType) const override { return 3 * g.norm(); }
        } weighted;
        CHECK(solver->compute_grad_norm(weighted, Vector::Zero(2), g) == Approx(3 * g.norm()));
    }
}

TEST_CASE("audit-part3-newton-model-revision", "[audit][solver]")
{
    class ChangingQuadratic : public AuditQuadratic
    {
    public:
        ChangingQuadratic() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Ones(1)) {}
        bool is_residual() const override { return true; }
        void post_step(const PostStepData &data) override
        {
            if (data.iter_num == 1)
                H(0, 0) = 4;
        }
    } problem;
    const json strategy = {{"type", "RegularizedNewton"}, {"residual_tolerance", 1e-5},
                           {"reg_weight_min", 1e-8}, {"reg_weight_max", 1e8}, {"reg_weight_inc", 10.0}};
    auto solver = Solver::create(
        {{"solver", json::array({strategy})}, {"x_delta_tol", 0}, {"max_iterations", 2},
         {"allow_out_of_iterations", true}, {"line_search", {{"method", "None"}}}},
        {{"solver", "Eigen::SparseLU"}}, 1, audit_logger());
    int filter_calls = 0;
    solver->set_direction_filter([&](const Vector &, Vector &d) {
        if (filter_calls++ < 2) d.setZero(); // freeze the direction and projected gradient once
    });
    Vector x = Vector::Zero(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(x(0) == Approx(4 / (4 + 1e-8)));

    class CountingQuadratic : public AuditQuadratic
    {
    public:
        CountingQuadratic() : AuditQuadratic(Matrix::Identity(1, 1), Vector::Ones(1)) {}
        void hessian(const Vector &x, THessian &h) override { ++assemblies; AuditQuadratic::hessian(x, h); }
        int assemblies = 0;
    } counted;
    RegularizedNewton newton(true, false, {{"RegularizedNewton", strategy}},
                             {{"solver", "Eigen::SparseLU"}}, 1, audit_logger(), NormType::L2);
    newton.reset(1);
    Vector direction = Vector::Zero(1), g = -Vector::Ones(1), origin = Vector::Zero(1);
    REQUIRE(newton.compute_update_direction(counted, origin, g, direction));
    REQUIRE(newton.handle_error());
    REQUIRE(newton.compute_update_direction(counted, origin, g, direction));
    newton.compute_newton_decrement(counted, origin, direction);
    CHECK(counted.assemblies == 1); // retry/decrement reuse survives
    counted.H(0, 0) = 4;
    newton.begin_iteration();
    REQUIRE(newton.compute_update_direction(counted, origin, g, direction));
    CHECK(counted.assemblies == 2);
    CHECK(direction(0) == Approx(1 / (4 + 1e-7)));
}

TEST_CASE("audit-part3-mma-constraint-revision", "[audit][solver]")
{
    class CountingConstraint : public AuditLinearConstraint
    {
    public:
        CountingConstraint() : AuditLinearConstraint(Vector::Ones(1), 1) {}
        double value(const Vector &x) override { ++evaluations; return AuditLinearConstraint::value(x); }
        int evaluations = 0;
    };
    auto constraint = std::make_shared<CountingConstraint>();
    class ChangingObjective : public AuditQuadratic
    {
    public:
        ChangingObjective(std::shared_ptr<CountingConstraint> c)
            : AuditQuadratic(Matrix::Identity(1, 1), Vector::Ones(1)), constraint(c) {}
        void post_step(const PostStepData &data) override
        {
            if (data.iter_num == 1) { center.setZero(); constraint->offset = -1; }
        }
        std::shared_ptr<CountingConstraint> constraint;
    } problem(constraint);
    auto solver = BoxConstraintSolver::create(
        {{"solver", "MMA"}, {"grad_norm_tol", 1e-5}, {"x_delta_tol", 0},
         {"max_iterations", 2}, {"allow_out_of_iterations", true},
         {"box_constraints", {{"bounds", {-2.0, 2.0}}}}, {"line_search", {{"method", "None"}}}},
        {}, 1, audit_logger());
    dynamic_cast<BoxConstraintSolver &>(*solver).add_constraint(constraint);
    solver->set_direction_filter([](const Vector &, Vector &d) { d.setZero(); });
    Vector x = Vector::Zero(1);
    REQUIRE_NOTHROW(solver->minimize(problem, x));
    CHECK(solver->status() == Status::IterationLimit);
    CHECK(constraint->evaluations == 3); // once per iterate, shared by KKT and subproblem
    CHECK(constraint->AuditLinearConstraint::value(x) == 1);

    MMA strategy(json::object(), 1, audit_logger());
    strategy.reset(1);
    constraint->offset = 1;
    strategy.add_constraint(constraint);
    Vector grad = -Vector::Ones(1), lower = -2 * Vector::Ones(1), upper = 2 * Vector::Ones(1), direction;
    REQUIRE(strategy.compute_boxed_update_direction(problem, x, grad, lower, upper, direction));
    auto second = std::make_shared<AuditLinearConstraint>(-Vector::Ones(1), 0.5);
    strategy.add_constraint(second); // the existing auxiliary model has the old count
    REQUIRE(strategy.compute_boxed_update_direction(problem, x, grad, lower, upper, direction));
    CHECK(direction.allFinite());
    CHECK(std::isfinite(strategy.lagrangian_stationarity(x, grad, lower, upper)));
}

#ifdef POLYSOLVE_WITH_HYPRE
TEST_CASE("audit-part3-newton-default-block-mapping", "[audit][solver]")
{
    class MappedQuadratic : public AuditQuadratic
    {
    public:
        MappedQuadratic(int n, bool explicit_mapping)
            : AuditQuadratic(4 * Matrix::Identity(n, n), Vector::LinSpaced(n, 1, 2)), explicit_mapping(explicit_mapping)
        {
            for (int i = 1; i < n; ++i)
                H(i - 1, i) = H(i, i - 1) = -1;
        }
        Eigen::VectorXi block_mapping() const override
        {
            if (!explicit_mapping) return Eigen::VectorXi();
            Eigen::VectorXi mapping(center.size());
            for (int i = 0; i < mapping.size(); ++i) mapping[i] = i < mapping.size() / 2 ? 0 : 1;
            return mapping;
        }
        bool explicit_mapping;
    };
    const json params = {{"Newton", {{"residual_tolerance", 1e-7}}}};
    const json linear_params = {{"solver", "Hypre"}, {"Hypre", {{"tolerance", 1e-12}}}};
    Newton reused(true, params, linear_params, 1, audit_logger(), NormType::L2, 2);
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        const int n = attempt == 2 ? 8 : 6;
        MappedQuadratic problem(n, attempt == 0);
        Vector x = Vector::Zero(n), grad, direction = Vector::Zero(n), fresh_direction = Vector::Zero(n);
        problem.gradient(x, grad);
        reused.reset(n);
        REQUIRE(reused.compute_update_direction(problem, x, grad, direction));
        Newton fresh(true, params, linear_params, 1, audit_logger(), NormType::L2, 2);
        fresh.reset(n);
        REQUIRE(fresh.compute_update_direction(problem, x, grad, fresh_direction));
        CHECK((direction - fresh_direction).norm() < 1e-8);
        CHECK((direction - problem.center).norm() < 1e-8);
    }
}
#endif
