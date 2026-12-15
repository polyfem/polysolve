
#include "Solver.hpp"

#include "PostStepData.hpp"

#include "nonlinear-solver-spec.hpp"

#include "descent_strategies/BFGS.hpp"
#include "descent_strategies/Newton.hpp"
#include "descent_strategies/ADAM.hpp"
#include "descent_strategies/GradientDescent.hpp"
#include "descent_strategies/LBFGS.hpp"

#include <polysolve/Utils.hpp>

#include <jse/jse.h>

#include <spdlog/spdlog.h>
#if defined(SPDLOG_FMT_EXTERNAL)
#include <fmt/color.h>
#else
#include <spdlog/fmt/bundled/color.h>
#endif
#include <spdlog/fmt/ostr.h>

#include <finitediff.hpp>

#include <iomanip>
#include <fstream>

namespace polysolve::nonlinear
{
    namespace
    {
        std::shared_ptr<DescentStrategy> create_solver(
            const std::string &solver_name, const json &solver_params,
            const json &linear_solver_params,
            const double characteristic_length,
            spdlog::logger &logger,
            const NormType norm_type,
            const int dimension)
        {
            if (solver_name == "BFGS")
            {
                return std::make_shared<BFGS>(
                    solver_params, linear_solver_params,
                    characteristic_length, logger, dimension);
            }

            else if (solver_name == "DenseNewton" || solver_name == "dense_newton")
            {
                return std::make_shared<Newton>(false, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "DenseProjectedNewton")
            {
                return std::make_shared<ProjectedNewton>(false, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "DenseRegularizedNewton")
            {
                return std::make_shared<RegularizedNewton>(false, false, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "DenseRegularizedProjectedNewton")
            {
                return std::make_shared<RegularizedNewton>(false, true, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }

            else if (solver_name == "Newton" || solver_name == "SparseNewton" || solver_name == "sparse_newton")
            {
                return std::make_shared<Newton>(true, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "ProjectedNewton")
            {
                return std::make_shared<ProjectedNewton>(true, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "RegularizedNewton")
            {
                return std::make_shared<RegularizedNewton>(true, false, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }
            else if (solver_name == "RegularizedProjectedNewton")
            {
                return std::make_shared<RegularizedNewton>(true, true, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
            }

            else if (solver_name == "LBFGS" || solver_name == "L-BFGS")
            {
                return std::make_shared<LBFGS>(solver_params, characteristic_length, logger);
            }

            else if (solver_name == "StochasticGradientDescent" || solver_name == "stochastic_gradient_descent")
            {
                return std::make_shared<GradientDescent>(solver_params, true, characteristic_length, logger);
            }
            else if (solver_name == "GradientDescent" || solver_name == "gradient_descent")
            {
                return std::make_shared<GradientDescent>(solver_params, false, characteristic_length, logger);
            }

            else if (solver_name == "ADAM" || solver_name == "adam")
            {
                return std::make_shared<ADAM>(solver_params, false, characteristic_length, logger);
            }
            else if (solver_name == "StochasticADAM" || solver_name == "stochastic_adam")
            {
                return std::make_shared<ADAM>(solver_params, true, characteristic_length, logger);
            }
            else
                throw std::runtime_error("Unrecognized solver type: " + solver_name);
        }

    } // namespace

    NLOHMANN_JSON_SERIALIZE_ENUM(
        FiniteDiffStrategy,
        {{FiniteDiffStrategy::NONE, "None"},
         {FiniteDiffStrategy::DIRECTIONAL_DERIVATIVE, "DirectionalDerivative"},
         {FiniteDiffStrategy::FULL_FINITE_DIFF, "FullFiniteDiff"}})

    NLOHMANN_JSON_SERIALIZE_ENUM(
        NormType,
        {{NormType::EUCLIDEAN, "Euclidean"},
         {NormType::L2, "L2"},
         {NormType::Linf, "Linf"}})

    namespace
    {
        /// @brief Check the parameters against the solver spec and fill in the defaults
        json validate_solver_params(const json &solver_params, spdlog::logger &logger, const bool strict_validation)
        {
            return validate_and_inject_defaults(
                solver_params, "nonlinear solver", strict_validation,
                [] { return jse::embed::non_linear_spec::solver_spec::spec(); }, logger);
        }
    } // namespace

    // Static constructor
    std::unique_ptr<Solver> Solver::create(
        const json &solver_params,
        const json &linear_solver_params,
        const double characteristic_length,
        spdlog::logger &logger,
        const bool strict_validation,
        const NormType norm_type,
        const int dimension)
    {
        return create(
            solver_params,
            create_strategies(solver_params, linear_solver_params, characteristic_length, logger, strict_validation, norm_type, dimension),
            characteristic_length, logger, strict_validation);
    }

    std::unique_ptr<Solver> Solver::create(
        const json &solver_params_in,
        const std::vector<std::shared_ptr<DescentStrategy>> &strategies,
        const double characteristic_length,
        spdlog::logger &logger,
        const bool strict_validation)
    {
        const json solver_params = validate_solver_params(solver_params_in, logger, strict_validation);

        auto solver = std::make_unique<Solver>(solver_params, characteristic_length, logger);

        for (const auto &s : strategies)
        {
            solver->add_strategy(s);
        }

        solver->set_strategies_iterations(solver_params);
        return solver;
    }

    std::vector<std::shared_ptr<DescentStrategy>> Solver::create_strategies(
        const json &solver_params_in,
        const json &linear_solver_params,
        const double characteristic_length,
        spdlog::logger &logger,
        const bool strict_validation,
        const NormType norm_type,
        const int dimension)
    {
        const json solver_params = validate_solver_params(solver_params_in, logger, strict_validation);

        std::vector<std::shared_ptr<DescentStrategy>> strategies;

        if (solver_params["solver"].is_array())
        {
            for (const auto &j : solver_params["solver"])
            {
                const std::string solver_name = j["type"];
                strategies.push_back(create_solver(solver_name, j, linear_solver_params, characteristic_length, logger, norm_type, dimension));
            }
        }
        else
        {
            const std::string solver_name = solver_params["solver"];

            if (solver_name == "DenseNewton" || solver_name == "dense_newton")
            {
                auto n = Newton::create_solver(false, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
                strategies.insert(strategies.end(), n.begin(), n.end());
            }
            else if (solver_name == "Newton" || solver_name == "SparseNewton" || solver_name == "sparse_newton")
            {
                auto n = Newton::create_solver(true, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension);
                strategies.insert(strategies.end(), n.begin(), n.end());
            }
            else
            {
                strategies.push_back(create_solver(solver_name, solver_params, linear_solver_params, characteristic_length, logger, norm_type, dimension));
            }

            if (solver_name != "GradientDescent" && solver_name != "gradient_descent")
            {
                strategies.push_back(std::make_shared<GradientDescent>(
                    solver_params, false, characteristic_length, logger));
            }
        }

        return strategies;
    }

    std::vector<std::string> Solver::available_solvers()
    {
        return {"BFGS",
                "DenseNewton",
                "Newton",
                "ADAM",
                "StochasticADAM",
                "GradientDescent",
                "StochasticGradientDescent",
                "L-BFGS"};
    }

    Solver::Solver(const json &solver_params,
                   const double characteristic_length,
                   spdlog::logger &logger)
        : m_logger(logger), characteristic_length(characteristic_length)
    {
        m_current.reset();

        m_stop.xDelta = solver_params["x_delta_tol"];
        m_stop.fDelta = solver_params["advanced"]["f_delta_tol"];
        m_stop.gradNorm = solver_params["grad_norm_tol"];
        m_stop.firstGradNorm = solver_params["first_grad_norm_tol"];
        m_stop.xDeltaDotGrad = -solver_params["advanced"]["derivative_along_delta_x_tol"].get<double>();
        m_stop.relGradNorm = solver_params["rel_grad_norm_tol"];
        m_stop.relXDelta = solver_params["rel_x_delta_tol"];
        m_stop.newtonDecrement = solver_params["newton_decrement_tol"];

        m_stop.iterations = solver_params["max_iterations"];
        allow_out_of_iterations = solver_params["allow_out_of_iterations"];
        allow_non_grad_convergence = solver_params["allow_non_grad_convergence"];
        x_delta_tol_try_step = solver_params["advanced"]["x_delta_tol_try_step"];

        m_stop.fDeltaCount = solver_params["advanced"]["f_delta_step_tol"];

        m_track_info = solver_params["advanced"]["track_info"];

        m_descent_strategy = 0;

        m_norm_type = solver_params["norm_type"];

        set_line_search(solver_params);

        gradient_fd_strategy = solver_params["advanced"]["apply_gradient_fd"];
        gradient_fd_eps = solver_params["advanced"]["gradient_fd_eps"];
    }

    void Solver::set_strategies_iterations(const json &solver_params)
    {
        m_iter_per_strategy.assign(m_strategies.size() + 1, 1);
        if (solver_params["iterations_per_strategy"].is_array())
        {
            m_iter_per_strategy.resize(m_strategies.size() + 1);
            if (solver_params["iterations_per_strategy"].size() != m_iter_per_strategy.size())
                log_and_throw_error(m_logger, "Invalit iter_per_strategy size: {}!={}", solver_params["iterations_per_strategy"].size(), m_iter_per_strategy.size());

            m_iter_per_strategy = solver_params["iterations_per_strategy"].get<std::vector<int>>();
        }
        else
            m_iter_per_strategy.assign(m_strategies.size() + 1, solver_params["iterations_per_strategy"].get<int>());
    }

    void Solver::set_line_search(const json &params)
    {
        m_line_search = line_search::LineSearch::create(params, m_logger);
        solver_info["line_search"] = params["line_search"]["method"];
        m_line_search->use_grad_norm_tol = params["line_search"]["use_grad_norm_tol"];
        m_line_search->norm_type = params["norm_type"];
        m_line_search->track_info = m_track_info;
    }

    void Solver::minimize(Problem &objFunc, TVector &x)
    {
        constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

        reset_stopping_criteria(objFunc, m_norm_type);

        int previous_strategy = m_descent_strategy;
        int current_strategy_iter = 0;
        // ---------------------------
        // Initialize the minimization
        // ---------------------------
        reset(x.size()); // place for children to initialize their fields

        TVector &grad = m_grad;
        TVector &delta_x = m_delta_x;
        grad.setZero(x.rows());
        delta_x.setZero(x.rows());

        // Set these to nan to indicate they have not been computed yet
        double old_energy = NaN;
        {
            POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "constraint set update", constraint_set_update_time, m_logger);
            objFunc.solution_changed(x);
        }

        // The solve's time is read by solver_info, and by the messages at the end (from err down
        // to trace, the level of the stopwatch's own). Reading the clock is not free when the
        // solve has a few unknowns.
        std::optional<StopWatch> stop_watch;
        if (m_track_info || m_logger.should_log(spdlog::level::err))
            stop_watch.emplace("nonlinear solver", total_time, m_logger);

        // The arguments of a log call are evaluated even when the level is off, and these ones
        // evaluate the energy and format the criteria.
        if (m_logger.should_log(spdlog::level::debug))
            m_logger.debug(
                "Starting {} with {} solve {}={:g} (stopping criteria: {})",
                descent_strategy_name(), m_line_search->name(), log::f0(), objFunc(x), m_stop_rescaled.print_message());

        if (m_track_info)
            update_solver_info(objFunc(x));
        objFunc.post_step(PostStepData(m_current.iterations, solver_info, x, grad));

        // Both are set in the first iteration, before anything reads them.
        double initial_grad_norm = NaN;
        double initial_delta_x_norm = NaN;

        // Strategies that stop their linear solve early use this to find out if a rough direction is small enough to
        // end the solve, in which case they finish their solve first (see DescentStrategy::is_direction_exact). It
        // applies the same step-size tests as checkConvergence.
        const auto step_size_would_converge = [&](const TVector &direction) {
            const double norm = objFunc.step_norm(direction, m_norm_type);
            return (m_stop_rescaled.xDelta > 0 && norm < m_stop_rescaled.xDelta)
                   || (m_stop_rescaled.relXDelta > 0 && m_current.iterations > 0
                       && norm / initial_delta_x_norm < m_stop_rescaled.relXDelta);
        };
        for (auto &s : m_strategies)
        {
            s->set_step_size_convergence_test(step_size_would_converge);
        }

        // Whether the direction behind the most recent update of x was exact, i.e. not stopped early. It has no meaning
        // until the first update.
        bool applied_direction_was_exact = false;

        do
        {
            m_line_search->set_is_final_strategy(m_descent_strategy == m_strategies.size() - 1);

            // --- Energy ------------------------------------------------------

            double energy;
            {
                POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "compute objective function", obj_fun_time, m_logger);
                energy = objFunc(x);
            }
            m_current.energy = energy;

            if (!std::isfinite(energy))
            {
                m_status = Status::NanEncountered;
                log_and_throw_error(m_logger, "[{}][{}] f(x) is nan or inf; stopping", descent_strategy_name(), m_line_search->name());
                break;
            }

            m_current.fDelta = std::abs(old_energy - energy);

            // --- Gradient ----------------------------------------------------
            {
                POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "compute gradient", grad_time, m_logger);
                objFunc.gradient(x, grad);
            }

            {
                POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "verify gradient", grad_time, m_logger);
                verify_gradient(objFunc, x, grad);
            }

            m_current.gradNorm = compute_grad_norm(objFunc, x, grad);
            if (m_current.iterations == 0)
            {
                initial_grad_norm = m_current.gradNorm;
                m_current.relGradNorm = NaN;
            }
            else
            {
                m_current.relGradNorm = m_current.gradNorm / initial_grad_norm;
            }

            if (std::isnan(m_current.gradNorm))
            {
                m_status = Status::NanEncountered;
                log_and_throw_error(m_logger, "[{}][{}] Gradient is nan; stopping", descent_strategy_name(), m_line_search->name());
            }

            // Check convergence without these values to avoid impossible linear solves.
            m_current.xDelta = NaN;
            m_current.xDeltaDotGrad = NaN;
            m_current.relXDelta = NaN;
            m_current.newtonDecrement = NaN;
            m_status = checkConvergence(m_stop_rescaled, m_current);
            if (m_status != Status::Continue)
                break;

            // --- Update direction --------------------------------------------

            bool update_direction_successful;
            {
                POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "compute update direction", update_direction_time, m_logger);
                update_direction_successful = compute_update_direction(objFunc, x, grad, delta_x);
            }

            // Optional caller-installed filter (e.g. projecting out the
            // closing components of contact pairs pinned at a numerical
            // floor) applied before the direction is vetted and searched.
            if (m_direction_filter && update_direction_successful)
                m_direction_filter(x, delta_x);

            // We ask now because a failure below can switch strategies before this direction is applied.
            const bool direction_is_exact = m_strategies[m_descent_strategy]->is_direction_exact();

            m_current.xDelta = objFunc.step_norm(delta_x, m_norm_type);
            if (m_current.iterations == 0)
            {
                initial_delta_x_norm = m_current.xDelta;
                m_current.relXDelta = NaN;
            }
            else
            {
                m_current.relXDelta = m_current.xDelta / initial_delta_x_norm;
            }

            if (!update_direction_successful || std::isnan(m_current.xDelta))
            {
                const auto current_name = descent_strategy_name();
                if (!m_strategies[m_descent_strategy]->handle_error())
                    ++m_descent_strategy;

                if (m_descent_strategy >= m_strategies.size())
                {
                    m_status = Status::UpdateDirectionFailed;
                    log_and_throw_error(
                        m_logger, "[{}][{}] {} on last strategy; stopping",
                        current_name, m_line_search->name(), status_message(m_status));
                }

                m_logger.debug(
                    "[{}][{}] {}; reverting to {}", current_name, m_line_search->name(),
                    status_message(Status::UpdateDirectionFailed), descent_strategy_name());
                m_status = Status::Continue;
                continue;
            }

            // With a direction filter installed, descent must be measured on
            // the constrained manifold: project the steepest-descent
            // direction through the same filter and test against that.
            // Otherwise a correctly filtered direction is rejected against
            // gradient components that live in the removed subspace.
            if (m_direction_filter)
            {
                TVector neg_grad = -grad;
                m_direction_filter(x, neg_grad);
                m_current.xDeltaDotGrad = -delta_x.dot(neg_grad);
            }
            else
                m_current.xDeltaDotGrad = delta_x.dot(grad);

            if (m_stop_rescaled.newtonDecrement > 0)
            {
                try
                {
                    THessian hessian;
                    objFunc.hessian(x, hessian);
                    m_current.newtonDecrement = 0.5 * x.dot(hessian * x);
                }
                catch (const std::runtime_error &e)
                {
                    m_logger.error("Error computing Newton decrement: {}", e.what());
                    m_current.newtonDecrement = NaN;
                }
            }

            if (!objFunc.is_residual() && m_strategies[m_descent_strategy]->is_direction_descent() && m_current.gradNorm != 0 && m_current.xDeltaDotGrad >= 0)
            {
                const std::string current_name = descent_strategy_name();

                if (!m_strategies[m_descent_strategy]->handle_error())
                    ++m_descent_strategy;

                if (m_descent_strategy >= m_strategies.size())
                {
                    m_status = Status::NotDescentDirection;
                    log_and_throw_error(
                        m_logger, "[{}][{}] {} on last strategy ({}={:g}; {}={:g}; {}={:g}≥0); stopping",
                        current_name, m_line_search->name(), status_message(m_status),
                        log::norm(log::delta("x")), objFunc.step_norm(delta_x, m_norm_type),
                        log::norm("g"), compute_grad_norm(objFunc, x, grad),
                        log::delta("x") + log::dot() + "g", m_current.xDeltaDotGrad);
                }
                else
                {
                    m_status = Status::Continue;
                    m_logger.debug(
                        "[{}][{}] {} ({}={:g}; {}={:g}; {}={:g}{}0); reverting to {}",
                        current_name, m_line_search->name(), status_message(Status::NotDescentDirection),
                        log::norm(log::delta("x")), objFunc.step_norm(delta_x, m_norm_type),
                        log::norm("g"), compute_grad_norm(objFunc, x, grad),
                        log::delta("x") + log::dot() + "g", m_current.xDeltaDotGrad, log::ge(),
                        descent_strategy_name());
                }
                continue;
            }

            // --- Check convergence -------------------------------------------

            // The step-size criteria test a direction before we apply it, so the direction that ends the solve is
            // discarded. That is fine when it is the negligible remainder after an exact step. After an early-stopped
            // step it is not: the direction can be small only because the linear solve was cut short, and discarding it
            // throws away everything that solve had not reached yet. So we only let the step size end the solve once an
            // exact direction has been applied, at the cost of one more iteration for inexact strategies. Before the
            // first update there is nothing to look back on, so we go by the proposed direction itself, which keeps the
            // behavior of exact strategies unchanged.
            const bool step_size_is_meaningful = m_current.iterations == 0 ? direction_is_exact : applied_direction_was_exact;
            if (step_size_is_meaningful)
            {
                m_status = checkConvergence(m_stop_rescaled, m_current);
            }
            else
            {
                // NaN never satisfies a criterion.
                Criteria without_step_size = m_current;
                without_step_size.xDelta = NaN;
                without_step_size.relXDelta = NaN;
                m_status = checkConvergence(m_stop_rescaled, without_step_size);
            }

            // With x_delta_tol_try_step we apply a direction that is small enough to stop before stopping, instead of
            // discarding it. We remember why we are stopping and finish the iteration first.
            Status status_after_step = Status::Continue;
            if (x_delta_tol_try_step && (m_status == Status::XDeltaTolerance || m_status == Status::RelXDeltaTolerance))
            {
                status_after_step = m_status;
                m_status = Status::Continue;
            }

            if (m_status != Status::Continue)
                break;

            // --- Variable update ---------------------------------------------

            if (m_logger.should_log(spdlog::level::trace))
                m_logger.trace(
                    "[{}][{}] pre LS iter={:d} f={:g} {}={:g}",
                    descent_strategy_name(), m_line_search->name(),
                    m_current.iterations, energy, log::norm(log::grad("f")), m_current.gradNorm);

            // Perform a line_search to compute step scale
            double rate;
            {
                POLYSOLVE_SCOPED_STOPWATCH_IF(m_track_info, "line search", line_search_time, m_logger);
                rate = m_line_search->line_search(x, delta_x, objFunc);
            }
            m_current.alpha = rate;

            if (std::isnan(rate) && status_after_step != Status::Continue)
            {
                // The direction is already below the tolerance, so a line search that cannot decrease the energy
                // along it is expected (e.g. we started at the minimum). We stop as converged at the current x.
                m_logger.debug(
                    "[{}][{}] Line search on a direction below the step tolerance failed; stopping at the current x",
                    descent_strategy_name(), m_line_search->name());
                m_status = status_after_step;
                break;
            }

            if (std::isnan(rate))
            {
                const auto current_name = descent_strategy_name();
                assert(m_status == Status::Continue);
                if (!m_strategies[m_descent_strategy]->handle_error())
                    ++m_descent_strategy;
                if (m_descent_strategy >= m_strategies.size())
                {
                    // Line search failed on gradient descent, so quit!
                    m_status = Status::LineSearchFailed;
                    log_and_throw_error(m_logger, "[{}][{}] Line search failed on last strategy; stopping", current_name, m_line_search->name());
                }

                m_logger.debug("[{}] Line search failed; reverting to {}", current_name, descent_strategy_name());
                continue;
            }

            {
                TVector &x1 = m_next_x;
                x1 = x + rate * delta_x;
                if (objFunc.after_line_search_custom_operation(x, x1))
                    objFunc.solution_changed(x1);
                x = x1;
            }
            applied_direction_was_exact = direction_is_exact;

            old_energy = energy;

            // Reset this for the next iterations
            // if the strategy got changed, we start counting
            if (m_descent_strategy != previous_strategy)
                current_strategy_iter = 0;
            // if we did enough lower strategy, we revert back to normal
            if (m_descent_strategy != 0 && current_strategy_iter >= m_iter_per_strategy[m_descent_strategy])
            {
                const auto current_name = descent_strategy_name();
                const std::string prev_strategy_name = descent_strategy_name();

                m_descent_strategy = 0;
                for (auto &s : m_strategies)
                    s->reset(x.size());

                m_logger.debug(
                    "[{}][{}] {} was successful for {} iterations; resetting to {}",
                    current_name, m_line_search->name(), prev_strategy_name, current_strategy_iter, descent_strategy_name());
            }

            previous_strategy = m_descent_strategy;
            ++current_strategy_iter;

            // -----------
            // Post update
            // -----------
            const double step = (rate * delta_x).norm();
            m_current.step = step;

            // m_logger.debug("[{}][{}] rate={:g} ‖step‖={:g}",
            //                descent_strategy_name(), m_line_search->name(), rate, step);

            if (m_track_info)
                update_solver_info(energy);
            objFunc.post_step(PostStepData(m_current.iterations, solver_info, x, grad));

            if (objFunc.stop(x))
            {
                m_status = Status::ObjectiveCustomStop;
                m_logger.debug("[{}][{}] Objective decided to stop", descent_strategy_name(), m_line_search->name());
            }

            m_current.fDeltaCount = (m_current.fDelta < m_stop_rescaled.fDelta) ? (m_current.fDeltaCount + 1) : 0;

            if (m_iteration_callback && m_iteration_callback(m_current))
            {
                m_status = Status::ObjectiveCustomStop;
                m_logger.debug("[{}][{}] Iteration callback decided to stop", descent_strategy_name(), m_line_search->name());
            }

            if (m_logger.should_log(spdlog::level::debug))
                m_logger.debug(
                    "[{}][{}] {} (stopping criteria: {})",
                    descent_strategy_name(), m_line_search->name(), m_current.print_message(), m_stop_rescaled.print_message());

            if (++m_current.iterations >= m_stop_rescaled.iterations)
                m_status = Status::IterationLimit;

            // We took the step that was small enough to stop, so we stop now. We report convergence even if this was
            // also the last allowed iteration, since the solve did converge.
            if (status_after_step != Status::Continue && (m_status == Status::Continue || m_status == Status::IterationLimit))
            {
                m_status = status_after_step;
            }
        } while (objFunc.callback(m_current, x) && (m_status == Status::Continue));

        if (stop_watch)
            stop_watch->stop();

        // The test refers to objFunc and to our locals, so we take it back before they go away.
        for (auto &s : m_strategies)
        {
            s->set_step_size_convergence_test(nullptr);
        }

        // -----------
        // Log results
        // -----------

        if (!allow_out_of_iterations && m_status == Status::IterationLimit)
            log_and_throw_error(m_logger, "[{}][{}] Reached iteration limit (limit={})", descent_strategy_name(), m_line_search->name(), m_stop_rescaled.iterations);
        if (m_status == Status::NanEncountered)
            log_and_throw_error(m_logger, "[{}][{}] Failed to find minimizer", descent_strategy_name(), m_line_search->name());

        const double tot_time = stop_watch ? stop_watch->getElapsedTimeInSec() : 0;
        const bool succeeded = m_status == Status::GradNormTolerance || m_status == Status::RelGradNormTolerance
                               || (allow_non_grad_convergence && is_converged_status(m_status));
        const auto finished_level = succeeded ? spdlog::level::info : spdlog::level::err;
        if (m_logger.should_log(finished_level))
            m_logger.log(
                finished_level,
                "[{}][{}] Finished: {} took {:g}s ({}) (stopping criteria: {})",
                descent_strategy_name(), m_line_search->name(), status_message(m_status), tot_time,
                m_current.print_message(), m_stop_rescaled.print_message());

        if (m_logger.should_log(spdlog::level::debug))
            log_times();
        if (m_track_info)
            update_solver_info(objFunc(x));
    }

    void Solver::reset(const int ndof)
    {
        m_current.reset();
        m_descent_strategy = 0;
        m_status = Status::NotStarted;

        if (m_track_info)
        {
            const std::string line_search_name = solver_info["line_search"];
            solver_info = json();
            solver_info["line_search"] = line_search_name;
            solver_info["iterations"] = 0;
        }

        for (auto &s : m_strategies)
            s->reset(ndof);

        reset_times();
    }

    void Solver::reset_times()
    {
        total_time = 0;
        obj_fun_time = 0;
        grad_time = 0;
        update_direction_time = 0;
        line_search_time = 0;
        constraint_set_update_time = 0;
        if (m_line_search)
            m_line_search->reset_times();
        for (auto &s : m_strategies)
            s->reset_times();
    }

    void Solver::update_solver_info(const double energy)
    {
        solver_info["status"] = status();
        solver_info["energy"] = energy;
        solver_info["iterations"] = m_current.iterations;
        solver_info["xDelta"] = m_current.xDelta;
        solver_info["fDelta"] = m_current.fDelta;
        solver_info["gradNorm"] = m_current.gradNorm;

        double per_iteration = m_current.iterations ? m_current.iterations : 1;

        solver_info["total_time"] = total_time;
        solver_info["time_obj_fun"] = obj_fun_time / per_iteration;
        solver_info["time_grad"] = grad_time / per_iteration;
        // Do not save update_direction_time as it is redundant with the strategies
        solver_info["time_line_search"] = line_search_time / per_iteration;
        solver_info["time_constraint_set_update"] = constraint_set_update_time / per_iteration;

        for (auto &s : m_strategies)
            s->update_solver_info(solver_info, per_iteration);
        if (m_line_search)
            m_line_search->update_solver_info(solver_info, per_iteration);
    }

    void Solver::log_times() const
    {
        m_logger.debug(
            "[{}] f: {:.2e}s, grad_f: {:.2e}s, update_direction: {:.2e}s, "
            "line_search: {:.2e}s, constraint_set_update: {:.2e}s",
            fmt::format(fmt::fg(fmt::terminal_color::magenta), "timing"),
            obj_fun_time, grad_time, update_direction_time, line_search_time,
            constraint_set_update_time);
        for (auto &s : m_strategies)
            s->log_times();
        if (m_line_search)
            m_line_search->log_times();
    }

    void Solver::verify_gradient(Problem &objFunc, const TVector &x, const TVector &grad)
    {
        if (gradient_fd_strategy == FiniteDiffStrategy::NONE)
            return; // before evaluating the energy below, which nothing else would use

        bool match = false;
        double J = objFunc(x);

        switch (gradient_fd_strategy)
        {
        case FiniteDiffStrategy::NONE:
            return;
        case FiniteDiffStrategy::DIRECTIONAL_DERIVATIVE:
        {
            TVector direc = grad.normalized();
            TVector x2 = x + direc * gradient_fd_eps;
            TVector x1 = x - direc * gradient_fd_eps;

            objFunc.solution_changed(x2);
            double J2 = objFunc(x2);

            objFunc.solution_changed(x1);
            double J1 = objFunc(x1);

            double fd_centered = (J2 - J1) / 2 / gradient_fd_eps;
            double fd_right = (J2 - J) / gradient_fd_eps;
            double fd_left = (J - J1) / gradient_fd_eps;
            double analytic = direc.dot(grad);

            match = abs(fd_centered - analytic) < 1e-8 || abs(fd_centered - analytic) < 1e-4 * abs(analytic);

            // Log error in either case to make it more visible in the logs.
            if (match)
                m_logger.debug("step size: {}, finite difference: {} {} {}, derivative: {}", gradient_fd_eps, fd_centered, fd_left, fd_right, analytic);
            else
                m_logger.error("step size: {}, finite difference: {} {} {}, derivative: {}", gradient_fd_eps, fd_centered, fd_left, fd_right, analytic);
        }
        break;
        case FiniteDiffStrategy::FULL_FINITE_DIFF:
        {
            TVector grad_fd;
            fd::finite_gradient(
                x, [&](const TVector &x_) {
                    objFunc.solution_changed(x_);
                    return objFunc(x_);
                },
                grad_fd, fd::AccuracyOrder::SECOND, gradient_fd_eps);

            match = (grad_fd - grad).norm() < 1e-8 || (grad_fd - grad).norm() < 1e-4 * (grad).norm();

            if (match)
                m_logger.debug("step size: {}, all gradient components match finite difference", gradient_fd_eps);
            else
                m_logger.error("step size: {}, all gradient components do not match finite difference", gradient_fd_eps);
        }
        break;
        default:
            log_and_throw_error(m_logger, "Unrecognized gradient verification strategy: {}", static_cast<int>(gradient_fd_strategy));
        }

        objFunc.solution_changed(x);
    }
} // namespace polysolve::nonlinear
