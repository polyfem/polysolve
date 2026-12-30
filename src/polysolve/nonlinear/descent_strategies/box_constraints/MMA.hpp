#pragma once

#include "MMAAux.hpp"
#include "BoxedDescentStrategy.hpp"

namespace polysolve::nonlinear
{
    class MMA : public BoxedDescentStrategy
    {
    public:
        using Superclass = BoxedDescentStrategy;

        MMA(const json &solver_params,
            const double characteristic_length,
            spdlog::logger &logger);

        /// Adding a constraint restarts the auxiliary MMA model and its multipliers.
        void add_constraint(const std::shared_ptr<Problem> &constraint);

        std::string name() const override { return "MMA"; }

    public:
        bool is_direction_descent() override { return false; }

        double constraint_violation(const TVector &x) const;
        /// Largest |multiplier * constraint value|.
        double complementarity_violation(const TVector &x) const;
        /// Smallest complementarity violation the interior-point dual solve can deliver.
        double complementarity_accuracy() const;
        /// Norm of the gradient of the Lagrangian, projected on the box.
        double lagrangian_stationarity(const TVector &x, const TVector &grad,
                                       const TVector &lower_bound, const TVector &upper_bound,
                                       const Problem *problem = nullptr, NormType norm_type = NormType::EUCLIDEAN) const;

    private:
        /// Evaluate all the constraints and their gradients at x, once.
        void evaluate_constraints(const TVector &x) const;
        Eigen::Map<const Eigen::VectorXd> multipliers() const;

        mutable TVector constraints_x_; ///< Point the constraints have been evaluated at (empty if none)
        mutable bool constraints_cached_ = false;
        mutable Eigen::VectorXd constraint_values_;
        mutable Eigen::MatrixXd constraint_gradients_; ///< One column per constraint

        std::shared_ptr<MMAAux> mma;

        std::vector<std::shared_ptr<Problem>> constraints_;

    public:
        void reset(const int ndof) override;
        void begin_iteration() override;

        bool compute_boxed_update_direction(
            Problem &objFunc,
            const TVector &x,
            const TVector &grad,
            const TVector &lower_bound,
            const TVector &upper_bound,
            TVector &direction) override;
    };

} // namespace polysolve::nonlinear
