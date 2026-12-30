#pragma once

#include "Backtracking.hpp"

namespace polysolve::nonlinear::line_search
{
    class Armijo : public Backtracking
    {
    public:
        using Superclass = Backtracking;
        using typename Superclass::Scalar;
        using typename Superclass::TVector;

        Armijo(const json &params, spdlog::logger &logger);

        virtual std::string name() const override { return "Armijo"; }

        double compute_descent_step_size(
            const TVector &x, const TVector &delta_x, Problem &objFunc,
            bool use_grad_norm, double old_energy, const TVector &old_grad,
            double starting_step_size) override;

    protected:
        virtual void init_compute_descent_step_size(
            const TVector &delta_x,
            const TVector &old_grad) override;

        virtual bool criteria(
            const TVector &delta_x,
            Problem &objFunc,
            const bool use_grad_norm,
            const double old_energy,
            const TVector &old_grad,
            const TVector &new_x,
            const double new_energy,
            const double step_size) const override;

        double c;
        double armijo_criteria; ///< cached value: c * delta_x.dot(old_grad)
    };
} // namespace polysolve::nonlinear::line_search
