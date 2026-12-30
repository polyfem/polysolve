#pragma once

////////////////////////////////////////////////////////////////////////////////
#include "EigenSolver.hpp"
#include <iostream>
#include <type_traits>
#include <utility>
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// Direct solvers
////////////////////////////////////////////////////////////////////////////////
namespace polysolve::linear
{
    namespace detail
    {
        template <typename T, typename = void>
        struct has_computation_info : std::false_type {};

        template <typename T>
        struct has_computation_info<T, std::void_t<decltype(std::declval<const T &>().info())>> : std::true_type {};

        // Solvers that keep pointers to the factorized matrix and read it again in solve.
        template <typename T>
        struct keeps_matrix_reference : std::false_type {};

        inline const char *computation_info(Eigen::ComputationInfo info)
        {
            switch (info)
            {
            case Eigen::Success: return "Success";
            case Eigen::NumericalIssue: return "NumericalIssue";
            case Eigen::NoConvergence: return "NoConvergence";
            case Eigen::InvalidInput: return "InvalidInput";
            default: return "Unknown";
            }
        }
    }

    // Get info on the last solve step
    template <typename SparseSolver>
    void EigenDirect<SparseSolver>::get_info(json &params) const
    {
        switch (m_Solver.info())
        {
        case Eigen::Success:
            params["solver_info"] = "Success";
            break;
        case Eigen::NumericalIssue:
            params["solver_info"] = "NumericalIssue";
            break;
        case Eigen::NoConvergence:
            params["solver_info"] = "NoConvergence";
            break;
        case Eigen::InvalidInput:
            params["solver_info"] = "InvalidInput";
            break;
        default:
            assert(false);
        }
    }

    template <typename SparseSolver>
    const StiffnessMatrix &EigenDirect<SparseSolver>::input_matrix(const StiffnessMatrix &A)
    {
        if (A.isCompressed() && !detail::keeps_matrix_reference<SparseSolver>::value)
            return A;
        m_A = A;
        m_A.makeCompressed();
        return m_A;
    }

    // Analyze sparsity pattern
    template <typename SparseSolver>
    void EigenDirect<SparseSolver>::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        m_Solver.analyzePattern(input_matrix(A));
    }

    // Factorize system matrix
    template <typename SparseSolver>
    void EigenDirect<SparseSolver>::factorize(const StiffnessMatrix &A)
    {
        m_Solver.factorize(input_matrix(A));
        if (m_Solver.info() != Eigen::Success)
        {
            throw std::runtime_error(std::string("[EigenDirect] ") + detail::computation_info(m_Solver.info()) + " encountered.");
        }
    }

    // Solve the linear system
    template <typename SparseSolver>
    void EigenDirect<SparseSolver>::solve(
        const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        x = m_Solver.solve(b);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Iterative solvers
    ////////////////////////////////////////////////////////////////////////////////

    // Set solver parameters
    template <typename SparseSolver>
    void EigenIterative<SparseSolver>::set_parameters(const json &params)
    {
        const std::string solver_name = name();
        if (params.contains(solver_name))
        {
            if (params[solver_name].contains("max_iter"))
            {
                m_Solver.setMaxIterations(params[solver_name]["max_iter"]);
            }
            if (params[solver_name].contains("tolerance"))
            {
                m_Solver.setTolerance(params[solver_name]["tolerance"]);
            }
        }
    }

    // Get info on the last solve step
    template <typename SparseSolver>
    void EigenIterative<SparseSolver>::get_info(json &params) const
    {
        params["solver_iter"] = m_Solver.iterations();
        params["solver_error"] = m_Solver.error();
    }

    // Analyze sparsity pattern
    template <typename SparseSolver>
    void EigenIterative<SparseSolver>::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
    {
        m_Solver.analyzePattern(A);
    }

    // Factorize system matrix
    template <typename SparseSolver>
    void EigenIterative<SparseSolver>::factorize(const StiffnessMatrix &A)
    {
        m_A = A;
        m_Solver.factorize(m_A);
        if (m_Solver.info() != Eigen::Success) // status of the preconditioner
        {
            throw std::runtime_error("[" + m_Name + "] " + detail::computation_info(m_Solver.info()) + " while computing the preconditioner.");
        }
    }

    // Solve the linear system
    template <typename SparseSolver>
    void EigenIterative<SparseSolver>::solve(
        const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        if (b.size() != m_A.rows() || x.size() != m_A.cols())
            throw std::invalid_argument("[EigenIterative] RHS and solution dimensions do not match the matrix.");
        x = m_Solver.solveWithGuess(b, x);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Dense solvers
    ////////////////////////////////////////////////////////////////////////////////

    // Get info on the last solve step
    template <typename DenseSolver>
    void EigenDenseSolver<DenseSolver>::get_info(json &params) const
    {
        if (!m_computed)
            params["solver_info"] = "NotFactorized";
        else if constexpr (detail::has_computation_info<DenseSolver>::value)
            params["solver_info"] = detail::computation_info(m_Solver.info());
        else
            params["solver_info"] = "NotAvailable";
    }

    template <typename DenseSolver>
    void EigenDenseSolver<DenseSolver>::factorize(const StiffnessMatrix &A)
    {
        factorize_dense(Eigen::MatrixXd(A));
    }

    // Factorize system matrix
    template <typename DenseSolver>
    void EigenDenseSolver<DenseSolver>::factorize_dense(const Eigen::MatrixXd &A)
    {
        m_computed = false;
        m_Solver.compute(A);
        m_computed = true;
        if constexpr (detail::has_computation_info<DenseSolver>::value)
        {
            if (m_Solver.info() != Eigen::Success)
                throw std::runtime_error(std::string("[EigenDenseSolver] ") + detail::computation_info(m_Solver.info()));
        }
    }

    // Solve the linear system
    template <typename DenseSolver>
    void EigenDenseSolver<DenseSolver>::solve(
        const Ref<const VectorXd> b, Ref<VectorXd> x)
    {
        if (!m_computed)
            throw std::runtime_error("[EigenDenseSolver] Matrix has not been factorized.");
        if constexpr (detail::has_computation_info<DenseSolver>::value)
        {
            if (m_Solver.info() != Eigen::Success)
                throw std::runtime_error("[EigenDenseSolver] Cannot solve with a failed factorization.");
        }
        x = m_Solver.solve(b);
        if (!x.allFinite())
            throw std::runtime_error("[EigenDenseSolver] Solve returned non-finite values.");
    }
} // namespace polysolve::linear
