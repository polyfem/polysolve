

#include "Armijo.hpp"

namespace polysolve::nonlinear::line_search
{
    Armijo::Armijo(const json &params, spdlog::logger &logger)
        : Superclass(params, logger)
    {
        c = params["line_search"]["Armijo"]["c"];
    }

    double Armijo::compute_descent_step_size(
        const TVector &x, const TVector &delta_x, Problem &objFunc,
        bool use_grad_norm, double old_energy, const TVector &old_grad,
        double starting_step_size)
    {
        // Momentum strategies can legitimately supply a direction that is not
        // a descent direction. Reject it so the outer solver can fall back.
        // The "gradient" of a residual problem says nothing about descent.
        if (!objFunc.is_residual() && !(delta_x.dot(old_grad) <= 0))
            return std::numeric_limits<double>::quiet_NaN();
        return Superclass::compute_descent_step_size(x, delta_x, objFunc, use_grad_norm,
                                                     old_energy, old_grad, starting_step_size);
    }

    void Armijo::init_compute_descent_step_size(
        const TVector &delta_x,
        const TVector &old_grad)
    {
        armijo_criteria = std::min(0.0, c * delta_x.dot(old_grad)); // positive only for residual problems
    }

    bool Armijo::criteria(
        const TVector &delta_x,
        Problem &objFunc,
        const bool use_grad_norm,
        const double old_energy,
        const TVector &old_grad,
        const TVector &new_x,
        const double new_energy,
        const double step_size) const
    {
        return new_energy <= old_energy + step_size * armijo_criteria;
    }

}; // namespace polysolve::nonlinear::line_search
