#pragma once

#include <polysolve/Types.hpp>
#include <polysolve/mixed_integer/RoundingPolicy.hpp>

#include <memory>
#include <string>
#include <vector>

namespace spdlog
{
    class logger;
}

namespace polysolve::linear
{
    class Solver;
}

namespace polysolve::mixed_integer
{
    class FixedSystem;

    /// How the integer variables are rounded
    enum class RoundingMode
    {
        /// Greedy rounding, several variables per step (simultaneous rounding)
        Multiple,
        /// Greedy rounding, one variable per step
        Iterative,
        /// Every variable at once, from the relaxed solution
        Direct,
        /// No rounding: the relaxed solution
        None
    };

    /// @brief Approximate solver for quadratic mixed-integer problems,
    ///
    ///     minimize 1/2 x^T A x - b^T x  subject to  x_i integer for i in I,
    ///
    /// with A symmetric positive definite, by the greedy rounding of D. Bommes, H. Zimmer and
    /// L. Kobbelt, "Practical Mixed-Integer Optimization for Geometry Processing", Curves and
    /// Surfaces 2010, LNCS 6920, 2012.
    ///
    /// The solver computes the relaxed solution (every variable real), then repeatedly fixes the
    /// integer variables whose rounding error is the smallest and updates the other variables,
    /// until every integer variable is fixed. An update tries, in order, the three levels of the
    /// paper: Gauss-Seidel restricted to the variables with a residual above a tolerance
    /// (starting from the neighbors of the variables just fixed), conjugate gradient, and a full
    /// solve. Fixed variables keep their index, with an identity row and column, so the full
    /// solves reuse one symbolic factorization.
    ///
    /// The full solves use a polysolve linear solver, chosen by the linear solver parameters
    /// (Eigen::SimplicialLDLT by default). The rounding can be customized with a RoundingPolicy.
    ///
    /// Linear equality constraints Cx = d (Section 2 of the paper) are not supported yet; they
    /// would come as a separate solve_constrained(), which eliminates them before rounding.
    class Solver
    {
    public:
        /// @brief Creates a solver.
        ///
        /// @param params Solver parameters, validated against mixed-integer-solver-spec.json
        /// @param linear_solver_params Parameters of the polysolve linear solver used for the
        ///        full solves (see linear-solver-spec.json), e.g.
        ///        {"solver": "Eigen::AccelerateLDLT"}. Without "solver" (or with null),
        ///        Eigen::SimplicialLDLT.
        /// @param logger Logger for messages and errors
        /// @param strict_validation Reject unknown parameters
        /// @throws std::runtime_error if the parameters are invalid
        static std::unique_ptr<Solver> create(
            const json &params,
            const json &linear_solver_params,
            spdlog::logger &logger,
            bool strict_validation = true);

        /// The linear solver used by default for the full solves
        static std::string default_linear_solver() { return "Eigen::SimplicialLDLT"; }

        ~Solver();
        Solver(const Solver &) = delete;
        Solver &operator=(const Solver &) = delete;

        /// @brief Minimizes 1/2 x^T A x - b^T x with x_i integer for i in integer_vars.
        ///
        /// On return the integer variables hold exact integers (unless the rounding is none).
        /// Information on the solve is in info() afterwards.
        ///
        /// @param A Symmetric matrix, both triangles stored, positive definite on the variables
        ///        that are not fixed (the relaxed system must be solvable)
        /// @param b Right-hand side
        /// @param integer_vars Indices of the integer variables (repeats are ignored)
        /// @param[in,out] x Solution. On input, the initial guess (zero if x has the wrong
        ///        size): the start of the iterative levels when initial_full_solve is off, and
        ///        of an iterative linear solver.
        /// @param policy Chooses the integers the variables are fixed to; nullptr for
        ///        NearestRounding. Must stay valid during the call.
        /// @throws std::invalid_argument on inconsistent sizes, an index out of range or a
        ///         matrix that is not symmetric
        /// @throws std::runtime_error if a full solve fails, e.g. on a singular system
        void solve(
            const StiffnessMatrix &A,
            const Eigen::VectorXd &b,
            const std::vector<int> &integer_vars,
            Eigen::VectorXd &x,
            RoundingPolicy *policy = nullptr);

        /// @brief Information on the last solve:
        ///
        /// - "rounding_steps": rounding steps (one per variable with iterative rounding)
        /// - "integer_variables": number of integer variables
        /// - "local_updates", "cg_updates", "full_updates": updates after a rounding step done by
        ///   each level; "unconverged_updates": updates no enabled level completed
        /// - "local_iterations", "cg_iterations": iterations of the two iterative levels
        /// - "full_solves": full solves, those of the updates included
        /// - "relaxed_energy", "energy": 1/2 x^T A x - b^T x of the relaxed solution and of the
        ///   result
        /// - "linear_solver": name of the linear solver of the full solves
        /// - "time_total", "time_rounding", "time_local", "time_cg", "time_full" (the last
        ///   includes "time_analyze", of the symbolic factorization): seconds
        const json &info() const { return m_info; }

        RoundingMode rounding_mode() const { return m_rounding; }

        /// Name of the linear solver used for the full solves
        std::string linear_solver_name() const;

    private:
        Solver(const json &params, const json &linear_solver_params, spdlog::logger &logger, bool strict_validation);

        /// One rounding step: fixes the chosen variables, in order, to the values the policy
        /// commits, and appends the free variables whose equations changed to `neighbors`.
        void commit(
            FixedSystem &system,
            const std::vector<int> &chosen,
            RoundingPolicy &policy,
            Eigen::VectorXd &x,
            std::vector<int> &neighbors);

        /// Restores Ax = b after the equations of `seeds` changed: local Gauss-Seidel, then
        /// conjugate gradient, then a full solve.
        void update(FixedSystem &system, const std::vector<int> &seeds, Eigen::VectorXd &x);

        /// Level 1: returns true if it converged
        bool local_gauss_seidel(const FixedSystem &system, const std::vector<int> &seeds, Eigen::VectorXd &x);

        /// Level 2: returns true if it converged
        bool conjugate_gradient(const FixedSystem &system, Eigen::VectorXd &x);

        /// Level 3: factorizes the current system (the symbolic factorization once) and solves.
        void full_solve(const FixedSystem &system, Eigen::VectorXd &x);

        spdlog::logger &m_logger;
        std::unique_ptr<linear::Solver> m_linear_solver;

        // Parameters
        RoundingMode m_rounding;
        double m_threshold;
        bool m_initial_full_solve;
        bool m_final_full_solve;
        bool m_full_solve_fallback;
        double m_residual_tolerance;
        long m_local_max_iterations;
        double m_local_tolerance;
        long m_cg_max_iterations;
        double m_cg_tolerance;

        // State of the current solve
        double m_residual_scale; ///< what the two tolerances above are relative to
        bool m_pattern_analyzed = false;
        bool m_solution_is_exact = false; ///< x solves the current system with the full solver
        std::vector<char> m_in_queue;     ///< local Gauss-Seidel queue membership

        // Statistics of the current solve
        long m_rounding_steps = 0;
        long m_local_updates = 0, m_cg_updates = 0, m_full_updates = 0, m_unconverged_updates = 0;
        long m_local_iterations = 0, m_cg_iterations = 0, m_full_solves = 0;
        double m_time_rounding = 0, m_time_local = 0, m_time_cg = 0, m_time_full = 0, m_time_analyze = 0;

        json m_info;
    };

} // namespace polysolve::mixed_integer
