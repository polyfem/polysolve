#pragma once

#include <polysolve/Types.hpp>

#include <vector>

namespace polysolve::mixed_integer
{
    /// @brief The system Ax = b of the energy 1/2 x^T A x - b^T x, in which variables are fixed
    /// one at a time by identity rows.
    ///
    /// Fixing x_j = v adds the constraint x_j = v (Bommes et al. 2012, Section 3): v times
    /// column j of A moves to the right-hand side (their eq. 10), and row and column j become
    /// those of the identity, with b_j = v, so that no variable is renumbered (Section 3.2).
    /// The solution of the system is then the minimizer of the energy over the free variables,
    /// with the fixed variables at their values.
    ///
    /// The zeroed entries stay stored, as explicit zeros: the sparsity pattern of the system
    /// never changes, and a direct solver can reuse its symbolic factorization after every
    /// fixing. The matrix keeps both triangles and every diagonal entry.
    class FixedSystem
    {
    public:
        using Index = StiffnessMatrix::StorageIndex;

        /// @param A Symmetric matrix, with both triangles stored. Asymmetries of rounding
        ///          error size (relative 1e-8 within each coefficient pair) are averaged away.
        /// @param b Right-hand side
        /// @throws std::invalid_argument if A is not square or not symmetric, or if b has the
        ///         wrong size
        FixedSystem(const StiffnessMatrix &A, const Eigen::VectorXd &b);

        /// Number of variables, fixed or free
        int size() const { return int(m_b.size()); }

        /// Current matrix, with the identity rows and columns of the fixed variables
        const StiffnessMatrix &matrix() const { return m_A; }

        /// Current right-hand side
        const Eigen::VectorXd &rhs() const { return m_b; }

        bool is_fixed(const int var) const { return m_fixed[var]; }

        /// Fixed variables, in the order they were fixed
        const std::vector<int> &fixed_variables() const { return m_fixed_variables; }

        /// @brief Fixes x_var = value.
        ///
        /// Sets x[var] = value, and appends to `neighbors` the free variables whose equation
        /// changes (the nonzeros of column var): only their residuals change.
        /// @pre var is free
        void fix(int var, double value, Eigen::VectorXd &x, std::vector<int> &neighbors);

        /// Residual b_i - (Ax)_i of equation i of the current system
        double residual(int i, const Eigen::VectorXd &x) const;

        /// A_ii of the current system
        double diagonal(const int i) const { return m_A.valuePtr()[m_diagonal[i]]; }

        /// Calls f(j, A_ij) for the stored entries of row i of the current system (the
        /// diagonal included), which by symmetry are those of column i.
        template <typename Function>
        void for_each_in_row(const int i, Function &&f) const
        {
            const Index *outer = m_A.outerIndexPtr();
            const Index *inner = m_A.innerIndexPtr();
            const double *values = m_A.valuePtr();
            for (Index p = outer[i]; p < outer[i + 1]; ++p)
                f(int(inner[p]), values[p]);
        }

        /// Energy 1/2 x^T A x - b^T x of the original system (before any fixing)
        double energy(const Eigen::VectorXd &x) const;

    private:
        StiffnessMatrix m_A;
        Eigen::VectorXd m_b;

        /// Values of the original matrix, in the storage order of m_A
        std::vector<double> m_original_values;
        Eigen::VectorXd m_original_b;

        /// For each stored entry (i, j), the position of the entry (j, i)
        std::vector<Index> m_transpose;
        /// For each column, the position of its diagonal entry
        std::vector<Index> m_diagonal;

        std::vector<char> m_fixed;
        std::vector<int> m_fixed_variables;
    };

} // namespace polysolve::mixed_integer
