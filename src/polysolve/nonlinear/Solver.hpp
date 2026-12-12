#pragma once

#include "Criteria.hpp"
#include "descent_strategies/DescentStrategy.hpp"
// Line search methods
#include "line_search/LineSearch.hpp"

namespace spdlog
{
    class logger;
}

namespace polysolve::nonlinear
{
    enum class FiniteDiffStrategy
    {
        NONE = 0,
        DIRECTIONAL_DERIVATIVE = 1,
        FULL_FINITE_DIFF = 2
    };

    class Solver
    {
    public:
        using Scalar = typename Problem::Scalar;
        using TVector = typename Problem::TVector;
        using THessian = typename Problem::THessian;

    public:
        // --- Static methods -------------------------------------------------

        /// @brief Create a solver with the descent strategies named in the parameters
        /// @param solver_params JSON of solver parameters (validated against the solver spec)
        /// @param linear_solver_params JSON of linear solver parameters
        /// @param characteristic_length used to scale tolerances
        /// @param logger
        /// @param strict_validation If true, reject parameters that are not in the spec
        /// @param norm_type Norm used by the stopping criteria
        /// @param dimension
        static std::unique_ptr<Solver> create(
            const json &solver_params,
            const json &linear_solver_params,
            const double characteristic_length,
            spdlog::logger &logger,
            const bool strict_validation = true,
            const NormType norm_type = NormType::EUCLIDEAN,
            const int dimension = 1);

        /// @brief Create a solver that uses the given descent strategies
        ///
        /// The parameters can only name the strategies PolySolve implements, so this is how we get a user-defined
        /// DescentStrategy into a solver. To keep PolySolve's strategies as fallbacks, build them with
        /// create_strategies() and put the custom ones in front.
        ///
        /// @param solver_params JSON of solver parameters (validated against the solver spec). Its "solver" entry is ignored.
        /// @param strategies Strategies in the order the solver tries them. If "iterations_per_strategy" is an array,
        ///                   it needs one more entry than there are strategies here.
        /// @param characteristic_length used to scale tolerances
        /// @param logger
        /// @param strict_validation If true, reject parameters that are not in the spec
        static std::unique_ptr<Solver> create(
            const json &solver_params,
            const std::vector<std::shared_ptr<DescentStrategy>> &strategies,
            const double characteristic_length,
            spdlog::logger &logger,
            const bool strict_validation = true);

        /// @brief Create the descent strategies named in the parameters, in the order the solver would try them
        ///
        /// This is the list create() builds for itself, including the gradient descent fallback it appends when
        /// "solver" is a single name.
        ///
        /// @param solver_params JSON of solver parameters (validated against the solver spec)
        /// @param linear_solver_params JSON of linear solver parameters
        /// @param characteristic_length used to scale tolerances
        /// @param logger
        /// @param strict_validation If true, reject parameters that are not in the spec
        /// @param norm_type Norm used by the stopping criteria
        /// @param dimension
        static std::vector<std::shared_ptr<DescentStrategy>> create_strategies(
            const json &solver_params,
            const json &linear_solver_params,
            const double characteristic_length,
            spdlog::logger &logger,
            const bool strict_validation = true,
            const NormType norm_type = NormType::EUCLIDEAN,
            const int dimension = 1);

        /// @brief List available solvers
        static std::vector<std::string> available_solvers();

    public:
        /// @brief Construct a new Nonlinear Solver object
        /// @param solver_params JSON of solver parameters
        /// @param characteristic_length used to scale tolerances
        /// @param logger
        Solver(const json &solver_params,
               const double characteristic_length,
               spdlog::logger &logger);

        virtual ~Solver() = default;

        /// @brief Add a descent strategy to the solver
        /// @param s Descent strategy
        void add_strategy(const std::shared_ptr<DescentStrategy> &s)
        {
            s->track_info = m_track_info;
            m_strategies.push_back(s);
        }

        /// @brief Minimize the objective function
        /// @param objFunc Objective function
        /// @param x Initial guess
        void minimize(Problem &objFunc, TVector &x);

        // ====================================================================
        // Getters and setters
        // ====================================================================

        Criteria &stop_criteria() { return m_stop; }
        const Criteria &stop_criteria() const { return m_stop; }
        const Criteria &current_criteria() const { return m_current; }
        Status status() const { return m_status; }

        void set_strategies_iterations(const json &solver_params);
        void set_line_search(const json &params);
        const json &info() const { return solver_info; }

        void set_iteration_callback(std::function<bool(const Criteria &)> callback) { m_iteration_callback = callback; }

        /// @brief Set a filter applied to every computed update direction
        ///        before it is vetted and line-searched (e.g. one-sided
        ///        projection of constraint-violating components).
        void set_direction_filter(std::function<void(const TVector &, TVector &)> filter) { m_direction_filter = filter; }

        /// @brief If true the solver will not throw an error if the maximum number of iterations is reached
        bool allow_out_of_iterations = false;

        /// @brief If true, converging via a non-gradient criterion (e.g., x/f delta tolerance) is logged as a success instead of an error
        bool allow_non_grad_convergence = false;

        /// @brief If true, a direction small enough to end the solve by its step size is applied before we stop
        ///
        /// We test the step size of a direction before applying it, so by default the direction that ends the solve
        /// is discarded. We already paid for that direction, though, and applying it costs only one more line search,
        /// so with this on we line search it and take the step before stopping. This also keeps a time-stepping
        /// simulation from freezing: when the motion of a time step is below the tolerance, discarding it leaves the
        /// state unchanged, the integrator derives zero velocity, and the next time step proposes the same tiny step.
        ///
        /// The line search on such a direction may well fail, for instance when the solve starts at its minimum and no
        /// step decreases the energy. Since the direction is already below the tolerance, we treat that as expected and
        /// stop as converged instead of falling back to the next strategy.
        bool x_delta_tol_try_step = false;

        /// @brief Get the line search object
        const std::shared_ptr<line_search::LineSearch> &line_search() const { return m_line_search; };

        virtual double compute_grad_norm(const Problem &objFunc, const TVector &x, const TVector &grad) const
        {
            return objFunc.grad_norm(grad, m_norm_type);
        }

    protected:
        /// @brief Compute direction in which the argument should be updated
        /// @param objFunc Problem to be minimized
        /// @param x Current input (n x 1)
        /// @param grad Gradient at current step (n x 1)
        /// @param[out] direction Current update direction (n x 1)
        /// @return True if update direction was found, False otherwises
        virtual bool compute_update_direction(
            Problem &objFunc,
            const TVector &x,
            const TVector &grad,
            TVector &direction)
        {
            return m_strategies[m_descent_strategy]->compute_update_direction(objFunc, x, grad, direction);
        }

        void reset_stopping_criteria(Problem &objFunc, NormType norm_type)
        {
            m_stop_rescaled.reset();
            m_stop_rescaled.iterations = m_stop.iterations;
            m_stop_rescaled.xDelta = m_stop.xDelta * objFunc.step_norm_rescaling(norm_type);
            m_stop_rescaled.fDelta = m_stop.fDelta * objFunc.energy_norm_rescaling(norm_type);
            m_stop_rescaled.gradNorm = m_stop.gradNorm * objFunc.grad_norm_rescaling(norm_type);
            m_stop_rescaled.firstGradNorm = m_stop.firstGradNorm * objFunc.grad_norm_rescaling(norm_type);
            m_stop_rescaled.xDeltaDotGrad = m_stop.xDeltaDotGrad * objFunc.energy_norm_rescaling(norm_type);
            m_stop_rescaled.relGradNorm = m_stop.relGradNorm;
            m_stop_rescaled.relXDelta = m_stop.relXDelta;
            m_stop_rescaled.newtonDecrement = m_stop.newtonDecrement * objFunc.energy_norm_rescaling(norm_type);
        }

        /// @brief Stopping criteria
        Criteria m_stop;

        Criteria m_stop_rescaled;

        /// @brief Current criteria

        Criteria m_current;
        /// @brief Current status
        Status m_status = Status::NotStarted;

        /// @brief Index into m_strategies
        int m_descent_strategy;

        /// @brief Logger to use
        spdlog::logger &m_logger;

        NormType m_norm_type;

        // ====================================================================
        //                        Finite Difference Utilities
        // ====================================================================

        FiniteDiffStrategy gradient_fd_strategy = FiniteDiffStrategy::NONE;
        double gradient_fd_eps = 1e-7;
        /// @brief Check gradient versus finite difference results
        /// @param objFunc Problem defining relevant objective function
        /// @param x Current input (n x 1)
        /// @param grad Current gradient (n x 1)
        virtual void verify_gradient(Problem &objFunc, const TVector &x, const TVector &grad) final;

    private:
        // ====================================================================
        //                        Solver parameters
        // ====================================================================

        const double characteristic_length;

        // ====================================================================
        //                           Solver state
        // ====================================================================

        /// @brief Reset the solver at the start of a minimization
        /// @param ndof number of degrees of freedom
        void reset(const int ndof);

        std::string descent_strategy_name() const { return m_strategies[m_descent_strategy]->name(); };

        std::shared_ptr<line_search::LineSearch> m_line_search;
        std::vector<std::shared_ptr<DescentStrategy>> m_strategies;

        std::vector<int> m_iter_per_strategy;

        std::function<bool(const Criteria &)> m_iteration_callback = nullptr;

        std::function<void(const TVector &, TVector &)> m_direction_filter = nullptr;

        // ====================================================================
        //                            Solver info
        // ====================================================================

        /// @brief Update solver info JSON object
        /// @param energy
        void update_solver_info(const double energy);

        /// @brief Reset timing members to 0
        void reset_times();

        /// @brief Log time taken in different phases of the solve
        void log_times() const;

        /// The gradient, the update direction and the next iterate of minimize(), kept so that a
        /// solve of a few unknowns does not allocate them again every time.
        TVector m_grad, m_delta_x, m_next_x;

        json solver_info;
        /// /advanced/track_info: keep solver_info and the timings up to date. Off, info() and the
        /// PostStepData's info are not updated, and nothing is timed.
        bool m_track_info = true;

        // Timers
        double total_time;
        double obj_fun_time;
        double grad_time;
        double update_direction_time;
        double line_search_time;
        double constraint_set_update_time;

        // ====================================================================
        //                                 END
        // ====================================================================
    };
} // namespace polysolve::nonlinear
