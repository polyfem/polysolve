#pragma once

#include <polysolve/Utils.hpp>

#include <polysolve/nonlinear/Problem.hpp>

namespace polysolve::nonlinear
{

    class DescentStrategy
    {
    public:
        using TVector = Problem::TVector;
        using Scalar = Problem::Scalar;

        /// @brief Constructor 
        /// @param solver_params_ JSON of solver parameters
        /// @param characteristic_length 
        /// @param logger 
        DescentStrategy(const json &solver_params_,
                        const double characteristic_length,
                        spdlog::logger &logger)
            : m_logger(logger)
        {
        }
        virtual ~DescentStrategy() {}
        virtual std::string name() const = 0;

        virtual void reset(const int ndof) {}
        /// Start a new accepted iterate after post_step has updated the model.
        /// Retries at the same iterate do not call this: numerical model data
        /// may be shared by retries, but must not outlive an accepted step.
        virtual void begin_iteration() {}
        virtual void reset_times() {}

        /// @brief Update solver info after finding descent direction
        /// @param solver_info JSON of solver parameters
        /// @param per_iteration Number of iterations (used to normalize timings)
        virtual void update_solver_info(json &solver_info, const double per_iteration) {}
        virtual void log_times() const {}

        virtual bool is_direction_descent() { return true; }
        virtual bool handle_error() { return false; }

        /// @brief Compute descent direction along which to do line search
        /// @param objFunc Problem to be minimized
        /// @param x Current input (n x 1)
        /// @param grad Current gradient (n x 1)
        /// @param direction Current descent direction (n x 1)
        /// @return True if a descent direction was successfully found
        virtual bool compute_update_direction(
            Problem &objFunc,
            const TVector &x,
            const TVector &grad,
            TVector &direction) = 0;

        /// @brief Compute 1/2 direction^T H direction using this strategy's Hessian.
        virtual double compute_newton_decrement(
            Problem &objFunc, const TVector &x, const TVector &direction)
        {
            Problem::THessian hessian;
            objFunc.hessian(x, hessian);
            return 0.5 * direction.dot(hessian * direction);
        }

        /// Keep timings and per-iteration info for update_solver_info (set by the Solver from
        /// /advanced/track_info).
        bool track_info = true;

    protected:
        spdlog::logger &m_logger;
    };
} // namespace polysolve::nonlinear
