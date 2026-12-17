#pragma once

#include <cstdint>

namespace polysolve::mixed_integer
{
    /// @brief Chooses the integer that an integer variable is fixed to.
    ///
    /// Before each rounding step the solver asks the policy, for every integer variable that is
    /// still free, which integer it would fix the variable to (propose()), and ranks the
    /// variables by their rounding error |propose(var, x_var) - x_var|: the greedy order and
    /// the multiple rounding threshold use these errors. The variables it then rounds are fixed,
    /// one after the other, to the integer commit() returns.
    ///
    /// The default policy, NearestRounding, rounds to the nearest integer. A policy can instead
    /// depend on its own state, for instance on the values committed so far.
    class RoundingPolicy
    {
    public:
        virtual ~RoundingPolicy() = default;

        /// @brief Integer that variable var, of current value `value`, would be fixed to.
        ///
        /// Called for every free integer variable before every rounding step, so possibly many
        /// times for the same variable: a proposal is not a decision.
        /// @param var Index of the variable in the system
        /// @param value Its current value
        virtual std::int64_t propose(int var, double value) = 0;

        /// @brief Fixes variable var, of current value `value`: returns the integer it is fixed to.
        ///
        /// Called exactly once per integer variable, in the order in which the variables are
        /// fixed. The default commits the proposal.
        virtual std::int64_t commit(int var, double value) { return propose(var, value); }
    };

    /// @brief Rounds to the nearest integer, halfway cases away from zero (std::llround).
    class NearestRounding : public RoundingPolicy
    {
    public:
        std::int64_t propose(int var, double value) override;
    };

} // namespace polysolve::mixed_integer
