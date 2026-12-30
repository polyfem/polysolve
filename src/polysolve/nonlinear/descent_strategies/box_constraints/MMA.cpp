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
        begin_iteration();
    }

    void MMA::begin_iteration()
    {
        constraints_cached_ = false;
        constraints_x_.resize(0);
    }

    void MMA::add_constraint(const std::shared_ptr<Problem> &constraint)
    {
        if (!constraint)
            throw std::invalid_argument("An MMA constraint must not be null");
        constraints_.push_back(constraint);
        // MMAAux fixes its constraint count at construction. Preserve registered
        // constraints, but rebuild the auxiliary model for the new layout.
        mma.reset();
        begin_iteration();
    }

    void MMA::evaluate_constraints(const TVector &x) const
    {
        // The stopping criteria and the subproblem use the same values: with PDE constraints,
        // each evaluation can cost a forward and an adjoint solve.
        if (constraints_cached_ && constraints_x_.size() == x.size() && constraints_x_ == x && constraint_values_.size() == constraints_.size())
            return;
        constraints_cached_ = false;
        constraints_x_.resize(0); // in case of exceptions
        constraint_values_.resize(constraints_.size());
        constraint_gradients_.resize(x.size(), constraints_.size());
        TVector gradient(x.size());
        for (int i = 0; i < constraints_.size(); ++i)
        {
            constraints_[i]->solution_changed(x);
            constraint_values_(i) = constraints_[i]->value(x);
            constraints_[i]->gradient(x, gradient);
            constraint_gradients_.col(i) = gradient;
        }
        constraints_x_ = x;
        constraints_cached_ = true;
    }

    double MMA::constraint_violation(const TVector &x) const
    {
        evaluate_constraints(x);
        if (!constraint_values_.allFinite())
            return std::numeric_limits<double>::infinity();
        return constraint_values_.size() == 0 ? 0 : std::max(0.0, constraint_values_.maxCoeff());
    }

    double MMA::complementarity_violation(const TVector &x) const
    {
        if (!mma || constraints_.empty())
            return 0;
        evaluate_constraints(x);
        return multipliers().cwiseProduct(constraint_values_).lpNorm<Eigen::Infinity>();
    }

    double MMA::complementarity_accuracy() const { return mma ? mma->complementarity_accuracy() : 0; }

    Eigen::Map<const Eigen::VectorXd> MMA::multipliers() const
    {
        return {mma->multipliers().data(), Eigen::Index(mma->multipliers().size())};
    }

    double MMA::lagrangian_stationarity(const TVector &x, const TVector &grad,
                                        const TVector &lower_bound, const TVector &upper_bound,
                                        const Problem *problem, const NormType norm_type) const
    {
        TVector lagrangian_grad = grad;
        if (mma && !constraints_.empty())
        {
            evaluate_constraints(x);
            lagrangian_grad += constraint_gradients_ * multipliers();
        }
        // Projection would clip infinities to finite bounds and could turn an
        // invalid derivative into an apparently stationary point.
        if (!lagrangian_grad.allFinite())
            return std::numeric_limits<double>::quiet_NaN();
        // Projection encodes the box-bound normal cone in Lagrangian stationarity.
        // A NaN in any of the gradients propagates to the norm, and stops the solver.
        const TVector projected = (x - lagrangian_grad).cwiseMax<Eigen::PropagateNaN>(lower_bound).cwiseMin<Eigen::PropagateNaN>(upper_bound) - x;
        return problem ? problem->grad_norm(projected, norm_type) : projected.norm();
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

        evaluate_constraints(x);
        const Eigen::VectorXd &g = constraint_values_;
        const Eigen::MatrixXd dg = constraint_gradients_.transpose(); // variable-major: dg(constraint, variable)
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
