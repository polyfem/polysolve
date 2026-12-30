#include "FixedSystem.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace polysolve::mixed_integer
{
    FixedSystem::FixedSystem(const StiffnessMatrix &A, const Eigen::VectorXd &b)
    {
        if (A.rows() != A.cols())
            throw std::invalid_argument(
                "[mixed_integer] the matrix is not square: " + std::to_string(A.rows()) + " x " + std::to_string(A.cols()));
        if (b.size() != A.rows())
            throw std::invalid_argument(
                "[mixed_integer] the right-hand side has size " + std::to_string(b.size()) + ", the matrix " + std::to_string(A.rows()) + " rows");
        if (!b.allFinite())
            throw std::invalid_argument("[mixed_integer] the right-hand side has non-finite values");

        // The pattern of A + A^T + I with the values of A: an entry stored only on one side of
        // the diagonal, or a missing diagonal entry, becomes an explicit zero. The pattern is
        // then symmetric, which lets fix() zero a row and a column together.
        const Index n = A.rows();
        std::vector<Eigen::Triplet<double, Index>> triplets;
        triplets.reserve(2 * size_t(A.nonZeros()) + size_t(n));
        for (Index j = 0; j < A.outerSize(); ++j)
        {
            for (StiffnessMatrix::InnerIterator it(A, j); it; ++it)
            {
                if (!std::isfinite(it.value()))
                    throw std::invalid_argument("[mixed_integer] the matrix has non-finite values");
                triplets.emplace_back(it.row(), it.col(), it.value());
                triplets.emplace_back(it.col(), it.row(), 0.0);
            }
        }
        for (Index i = 0; i < n; ++i)
            triplets.emplace_back(i, i, 0.0);
        m_A.resize(n, n);
        m_A.setFromTriplets(triplets.begin(), triplets.end());
        m_A.makeCompressed();
        triplets = {};

        const Index *outer = m_A.outerIndexPtr();
        const Index *inner = m_A.innerIndexPtr();
        double *values = m_A.valuePtr();

        // Position of the transpose of every entry. Column j holds the entries (i, j); going
        // through the columns in order meets the entries (j, i) of each column i by increasing
        // row j, so a cursor per column finds them.
        m_transpose.resize(size_t(m_A.nonZeros()));
        m_diagonal.resize(size_t(n));
        std::vector<Index> next(outer, outer + n);
        for (Index j = 0; j < n; ++j)
        {
            for (Index p = outer[j]; p < outer[j + 1]; ++p)
            {
                const Index i = inner[p];
                const Index q = next[i]++;
                if (q >= outer[i + 1] || inner[q] != j)
                    throw std::logic_error("[mixed_integer] the sparsity pattern is not symmetric");
                m_transpose[p] = q;
                if (i == j)
                    m_diagonal[j] = p;
            }
        }

        // Compare each pair locally: an unrelated stiff diagonal must not
        // license changing a nonsymmetric block. Normalize before subtracting
        // so the comparison also works near the limits of double.
        for (Index p = 0; p < m_A.nonZeros(); ++p)
        {
            const double a = values[p], b = values[m_transpose[p]];
            const double scale = std::max(std::abs(a), std::abs(b));
            if (scale > 0 && std::abs(a / scale - b / scale) > 1e-8)
                throw std::invalid_argument("[mixed_integer] the matrix is not symmetric at an off-diagonal pair; store both triangles");
        }
        for (Index p = 0; p < m_A.nonZeros(); ++p)
        {
            const Index q = m_transpose[p];
            if (p < q)
                values[p] = values[q] = values[p] + 0.5 * (values[q] - values[p]);
        }

        m_original_values.assign(values, values + m_A.nonZeros());
        m_b = b;
        m_original_b = b;
        m_fixed.assign(size_t(n), 0);
    }

    void FixedSystem::fix(const int var, const double value, Eigen::VectorXd &x, std::vector<int> &neighbors)
    {
        if (var < 0 || var >= size())
            throw std::invalid_argument("[mixed_integer] variable " + std::to_string(var) + " is out of range");
        if (m_fixed[var])
            throw std::invalid_argument("[mixed_integer] variable " + std::to_string(var) + " is already fixed");

        const Index *outer = m_A.outerIndexPtr();
        const Index *inner = m_A.innerIndexPtr();
        double *values = m_A.valuePtr();
        for (Index p = outer[var]; p < outer[var + 1]; ++p)
        {
            const int k = int(inner[p]);
            if (k == var)
                continue;
            // b_k -= A_k,var * value (eq. 10): the term of x_var moves to the right-hand side.
            // The entries of fixed variables are already zero.
            if (values[p] != 0)
            {
                m_b[k] -= values[p] * value;
                neighbors.push_back(k);
            }
            values[p] = 0;
            values[m_transpose[p]] = 0;
        }
        values[m_diagonal[var]] = 1;
        m_b[var] = value;
        x[var] = value;

        m_fixed[var] = 1;
        m_fixed_variables.push_back(var);
    }

    double FixedSystem::residual(const int i, const Eigen::VectorXd &x) const
    {
        double r = m_b[i];
        for_each_in_row(i, [&](const int j, const double a) { r -= a * x[j]; });
        return r;
    }

    double FixedSystem::energy(const Eigen::VectorXd &x) const
    {
        const Index *outer = m_A.outerIndexPtr();
        const Index *inner = m_A.innerIndexPtr();
        double quadratic = 0;
        for (Index j = 0; j < m_A.outerSize(); ++j)
        {
            double column = 0;
            for (Index p = outer[j]; p < outer[j + 1]; ++p)
                column += m_original_values[p] * x[inner[p]];
            quadratic += column * x[j];
        }
        return 0.5 * quadratic - m_original_b.dot(x);
    }

} // namespace polysolve::mixed_integer
