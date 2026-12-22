#pragma once

#include <polysolve/Types.hpp>

#include "Criteria.hpp"
#include "PostStepData.hpp"

#include <memory>
#include <vector>

namespace polysolve::nonlinear
{

    enum class NormType
    {
        EUCLIDEAN = 0,
        L2 = 1,
        Linf = 2
    };

    /// @brief Class defining optimization problem to be solved. To be defined by user code
    class Problem
    {
    public:
        static constexpr int Dim = Eigen::Dynamic;
        using Scalar = double;
        using TVector = Eigen::Matrix<Scalar, Dim, 1>;
        using TMatrix = Eigen::Matrix<Scalar, Dim, Dim>;
        using THessian = StiffnessMatrix;

    public:
        Problem() {}
        virtual ~Problem() = default;

        virtual bool is_residual() const { return false; }

        /// @brief Number of scalar components per node (e.g., 1 for scalar problems,
        /// 2 or 3 for vector-valued problems). Used as the block size for
        /// multigrid-style linear solvers.
        virtual int dimension() const { return 1; }

        /// @brief Per-row function (block) assignment for multigrid-style linear
        /// solvers, passed through to Solver::set_block_mapping. An empty vector
        /// (the default) means the solver should fall back to its own default
        /// mapping instead of a problem-specific one.
        virtual Eigen::VectorXi block_mapping() const { return Eigen::VectorXi(); }

        /// @brief Initialize the problem.
        /// @param x0 Initial guess.
        virtual void init(const TVector &x0) {}

        /// @brief Compute the value of the function at x.
        /// @param x Degrees of freedom.
        /// @return The value of the function at x.
        Scalar operator()(const TVector &x) { return value(x); }

        /// @brief Compute the value of the function at x.
        /// @param x Degrees of freedom.
        /// @return The value of the function at x.
        virtual Scalar value(const TVector &x) = 0;

        /// @brief Compute the gradient of the function at x.
        /// @param[in] x Degrees of freedom.
        /// @param[out] grad Gradient of the function at x.
        virtual void gradient(const TVector &x, TVector &grad) = 0;

        /// @brief Compute the Hessian of the function at x.
        /// @param[in] x Degrees of freedom.
        /// @param[out] hessian Hessian of the function at x.
        virtual void hessian(const TVector &x, TMatrix &hessian)
        {
            throw std::runtime_error("Dense Hessian not implemented.");
        }

        /// @brief Compute the Hessian of the function at x.
        /// @param[in] x Degrees of freedom.
        /// @param[out] hessian Hessian of the function at x.
        virtual void hessian(const TVector &x, THessian &hessian) = 0;

        /// @brief Determine if the step from x0 to x1 is valid.
        /// @param x0 Starting point.
        /// @param x1 Ending point.
        /// @return True if the step is valid, false otherwise.
        virtual bool is_step_valid(const TVector &x0, const TVector &x1) { return true; }

        /// @brief Determine a maximum step size from x0 to x1.
        /// @param x0 Starting point.
        /// @param x1 Ending point.
        /// @return Maximum step size.
        virtual double max_step_size(const TVector &x0, const TVector &x1) { return 1; }

        /// Asked right after max_step_size(), and after is_step_acceptable()
        /// rejected a step: true if the objective changed at x0 (e.g. its
        /// quadrature was refined) so that the current direction is stale.
        /// The line search then stops without a step and the solver
        /// recomputes the direction at the same x, without changing strategy.
        /// Reading it resets it.
        ///
        /// A recompute does not count as an iteration, so no iteration limit
        /// stops a problem that always asks for one: the problem must bound
        /// how many it requests between accepted steps.
        virtual bool direction_needs_recompute() { return false; }

        /// Asked after is_step_acceptable() rejected a step: true if the
        /// rejection left the objective unchanged, so the line search keeps
        /// backtracking along the same direction (as for a non-finite energy)
        /// instead of ending. Reading it resets it.
        virtual bool rejection_kept_problem() { return false; }

        /// Called when a rejected trial ends the line search in failure.
        virtual void line_search_failed_after_rejection() {}

        // --- Callbacks ------------------------------------------------------

        /// @brief Callback function for the start of a line search.
        /// @param x0 Starting point.
        /// @param x1 Ending point.
        virtual void line_search_begin(const TVector &x0, const TVector &x1) {}

        /// @brief Callback function for the end of a line search.
        virtual void line_search_end() {}

        /// @brief Callback function for the end of a step.
        /// @param data Post step data.
        virtual void post_step(const PostStepData &data) {}

        /// @brief Set the project to PSD flag.
        /// @param val True if the problem should be projected to PSD, false otherwise.
        virtual void set_project_to_psd(bool val) {}

        /// @brief Callback function for when the solution changes.
        /// @param new_x New solution.
        virtual void solution_changed(const TVector &new_x) {}

        virtual bool after_line_search_custom_operation(const TVector &x0, const TVector &x1) { return false; }

        /// @brief Last word on a step the line search is about to accept.
        ///
        /// Called once a trial step has passed the line search's descent
        /// criteria, before it is accepted. Returning false rejects it and
        /// ends the line search as failed, so the solver computes a new
        /// direction. Unlike is_step_valid(), which runs on every trial point,
        /// this runs only on steps that would otherwise be taken, so it suits
        /// checks too expensive to run per trial.
        ///
        /// Before returning false the problem may change its own
        /// discretization (e.g. refine a quadrature where the step was found
        /// invalid, so that the energy there is no longer finite). Ending the
        /// line search keeps each one on a single, fixed problem: the change
        /// only affects the directions and line searches that follow.
        ///
        /// Line searches that never backtrack (NoLineSearch) cannot honor a
        /// rejection and do not call this.
        /// @param x0 Current solution.
        /// @param x1 Step the line search is about to accept.
        /// @return True to accept the step, false to reject it.
        virtual bool is_step_acceptable(const TVector &x0, const TVector &x1) { return true; }

        /// @brief Callback function used to determine if the solver should stop.
        /// @param state Current state of the solver.
        /// @param x Current solution.
        /// @return True if the solver should stop, false otherwise.
        virtual bool callback(const Criteria &state, const TVector &x) { return true; }

        /// @brief Callback function used Determine if the solver should stop.
        /// @param x Current solution.
        /// @return True if the solver should stop, false otherwise.
        virtual bool stop(const TVector &x) { return false; }

        virtual double grad_norm_rescaling(const NormType norm_type) const { return 1; }
        virtual double step_norm_rescaling(const NormType norm_type) const { return 1; }
        virtual double energy_norm_rescaling(const NormType norm_type) const { return 1; }

        virtual double grad_norm(const TVector &grad, const NormType norm_type) const { return grad.norm(); }
        virtual double step_norm(const TVector &x, const NormType norm_type) const { return x.norm(); }

        /// --- Misc ----------------------------------------------------------

        /// @brief Sample the function along a direction.
        /// @param[in] x Starting point.
        /// @param[in] direction Direction to sample along.
        /// @param[in] start Starting step size.
        /// @param[in] end Ending step size.
        /// @param[in] num_samples Number of samples to take.
        /// @param[out] alphas Sampled step sizes.
        /// @param[out] fs Sampled function values.
        /// @param[out] valid If each sample is valid.
        void sample_along_direction(
            const Problem::TVector &x,
            const Problem::TVector &direction,
            const double start,
            const double end,
            const int num_samples,
            Eigen::VectorXd &alphas,
            Eigen::VectorXd &fs,
            Eigen::VectorXi &valid);
    };
} // namespace polysolve::nonlinear
