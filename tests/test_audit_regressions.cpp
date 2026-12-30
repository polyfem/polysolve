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
#include <spdlog/spdlog.h>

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
    auto solver = Solver::create({{"solver", "GradientDescent"}}, {}, 1, audit_logger());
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
            gradient_error = std::max(gradient_error, (data.grad - H * (data.x - center)).norm());
            if (data.solver_info.contains("energy"))
                energy_error = std::max(energy_error, std::abs(data.solver_info["energy"].get<double>() - value(data.x)));
            CHECK(data.iter_num == snapshots);
            ++snapshots;
        }
        bool callback(const Criteria &criteria, const Vector &x) override
        {
            ++callbacks;
            callback_error = std::max(callback_error, std::abs(criteria.gradNorm - (H * (x - center)).norm()));
            return mode != 1;
        }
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
