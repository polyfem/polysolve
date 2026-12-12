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

        // Static constructor
        //
        // @param[in]  solver   Solver type
        // @param[in]  precond  Preconditioner for iterative solvers
        //
        static std::unique_ptr<Solver> create(
            const json &solver_params,
            const json &linear_solver_params,
            const double characteristic_length,
            spdlog::logger &logger,
            const bool strict_validation = true,
            const NormType norm_type = NormType::EUCLIDEAN,
            const int dimension = 1);

        /// @brief Check the parameters against the solver spec and fill in the defaults
        ///
        /// create() does this for the solver it builds. A user-defined LineSearch reads its settings (step ratio,
        /// iteration limits, ...) from the complete parameters in its constructor, so this is how we get them for a
        /// line search we build ourselves and pass to set_line_search().
        ///
        /// @param solver_params JSON of solver parameters
        /// @param logger
        /// @param strict_validation If true, reject parameters that are not in the spec
        /// @return The parameters with every default filled in
        static json validate_params(
            const json &solver_params,
            spdlog::logger &logger,
            const bool strict_validation = true);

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

        /// @brief Use the given line search in place of the one named in the parameters
        ///
        /// The parameters can only name the line searches PolySolve implements, so this is how we get a user-defined
        /// LineSearch into a solver. Build it from validate_params(), which has the settings its constructor reads.
        ///
        /// The solver sets the line search's norm_type to its own, so both measure with the same norm. The caller
        /// sets use_grad_norm_tol, which only the built-in searches read.
        ///
        /// @param line_search Line search to use (not null)
        void set_line_search(const std::shared_ptr<line_search::LineSearch> &line_search);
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
