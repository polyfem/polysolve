#include "NoLineSearch.hpp"
#include <polysolve/Utils.hpp>

namespace polysolve::nonlinear::line_search
{
    NoLineSearch::NoLineSearch(const json &params, spdlog::logger &logger)
        : Superclass(params, logger)
    {
    }

    double NoLineSearch::compute_descent_step_size(
        const TVector &x,
        const TVector &delta_x,
        Problem &objFunc,
        const bool,
        const double,
        const TVector &,
        const double starting_step_size)
    {
        step_along(x, starting_step_size, delta_x, m_trial_x);
        change_solution(objFunc, m_trial_x);
        return starting_step_size;
    }
} // namespace polysolve::nonlinear::line_search
