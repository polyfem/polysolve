#include "MMA.hpp"

#include <sstream>

namespace polysolve::nonlinear
{
    MMA::MMA(const json &solver_params,
             const double characteristic_length,
             spdlog::logger &logger)
        : Superclass(solver_params, characteristic_length, logger)
    {
    }

    void MMA::reset(const int ndof)
    {
        Superclass::reset(ndof);
        mma.reset();
    }

    double MMA::constraint_violation(const TVector &x) const
    {
        double violation = 0;
        for (const auto &constraint : constraints_)
        {
            constraint->solution_changed(x);
            const double value = constraint->value(x);
            if (!std::isfinite(value))
                return std::numeric_limits<double>::infinity();
            violation = std::max(violation, value);
        }
        return violation;
    }

    double MMA::kkt_residual(const TVector &x, const TVector &grad,
                             const TVector &lower_bound, const TVector &upper_bound) const
    {
        TVector lagrangian_grad = grad, constraint_grad;
        double residual = 0;
        for (int i = 0; i < constraints_.size(); ++i)
        {
            constraints_[i]->solution_changed(x);
            const double value = constraints_[i]->value(x);
            constraints_[i]->gradient(x, constraint_grad);
            const double multiplier = mma ? mma->multipliers()[i] : 0;
            if (!std::isfinite(value) || !std::isfinite(multiplier) || !constraint_grad.allFinite())
                return std::numeric_limits<double>::infinity();
            lagrangian_grad += multiplier * constraint_grad;
            residual = std::max({residual, value, -multiplier, std::abs(multiplier * value)});
        }
        // Projection encodes the box-bound normal cone in Lagrangian stationarity.
        const double stationarity = ((x - lagrangian_grad).cwiseMax(lower_bound).cwiseMin(upper_bound) - x).norm();
        return std::max(residual, stationarity);
    }

    bool MMA::compute_boxed_update_direction(
        Problem &objFunc,
        const TVector &x,
        const TVector &grad,
        const TVector &lower_bound,
        const TVector &upper_bound,
        TVector &direction)
    {
        const int m = constraints_.size();

        if (!mma)
            mma = std::make_shared<MMAAux>(x.size(), m);

        Eigen::VectorXd g, gradv, dg;
        g.setZero(m);
        gradv.setZero(x.size());
        dg.setZero(m * x.size());
        for (int i = 0; i < m; i++)
        {
            constraints_[i]->solution_changed(x);
            g(i) = constraints_[i]->value(x);
            constraints_[i]->gradient(x, gradv);
            dg(Eigen::seqN(i, gradv.size(), m)) = gradv;
        }
        std::stringstream ss;
        ss << g.transpose();
        m_logger.trace("Constraint values are {}", ss.str());
        auto y = x;
        mma->Update(y.data(), grad.data(), g.data(), dg.data(), lower_bound.data(), upper_bound.data());
        direction = y - x;

        // maybe remove me
        // else if (grad.squaredNorm() != 0 && direction.dot(grad) > 0)
        // {
        //     polyfem::logger().error("Direction is not a descent direction, stop.");
        //     throw std::runtime_error("Direction is not a descent direction, stop.");
        // }

        return true;
    }
} // namespace polysolve::nonlinear
