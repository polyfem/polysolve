#pragma once

#include <polysolve/Types.hpp>

namespace polysolve::nonlinear
{

    class PostStepData
    {
    public:
        PostStepData(const int iter_num,
                     const json &solver_info,
                     const Eigen::VectorXd &x,
                     const Eigen::VectorXd &grad);

        const int iter_num; ///< Number of accepted updates (zero for the initial point).
        const json &solver_info;
        const Eigen::VectorXd &x;
        const Eigen::VectorXd &grad; ///< Gradient at the start of the step (zero for the initial point), not at x.
    };
} // namespace polysolve::nonlinear
